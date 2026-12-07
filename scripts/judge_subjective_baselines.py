"""Model-assisted comparative review of the frozen subjective baseline answers."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from urllib.request import Request, urlopen


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("experiments/results/subjective_baseline/test_frozen_2026-12-07"))
    parser.add_argument("--benchmark", type=Path, default=Path("datasets/subjective/textbook_subjective_benchmark_v1_test.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("experiments/results/subjective_baseline/test_frozen_2026-12-07/model_judgments.jsonl"))
    parser.add_argument("--summary", type=Path, default=Path("experiments/results/subjective_baseline/test_frozen_2026-12-07/model_judge_summary.json"))
    parser.add_argument("--model", default="llama3.2:latest")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    benchmark = {row["question_id"]: row for row in load(args.benchmark)}
    methods = ("llm_only", "bm25", "dense", "hybrid")
    answers = {}
    for method in methods:
        rows = load(args.results_dir / f"{method}.jsonl")
        answers[method] = {row["question_id"]: row for row in rows}
    ids = sorted(benchmark)
    abstention_ids = {qid for qid, row in benchmark.items() if row.get("expected_abstention")}
    partial = args.out.with_suffix(".partial.jsonl")
    done_rows = load(partial) if partial.exists() else (load(args.out) if args.out.exists() else [])
    done = {row["question_id"] for row in done_rows if set(row.get("scores", {})) == set(methods) and not row.get("error")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    endpoint = args.base_url.rstrip("/") + "/api/chat"
    score_schema = {
        "type": "object",
        "properties": {"scores": {"type": "object", "properties": {
            method: {"type": "object", "properties": {
                "correctness": {"type": "integer", "minimum": 1, "maximum": 5},
                "completeness": {"type": "integer", "minimum": 1, "maximum": 5},
                "faithfulness": {"anyOf": [{"type": "integer", "minimum": 1, "maximum": 5}, {"type": "null"}]},
                "citation_support": {"anyOf": [{"type": "integer", "minimum": 1, "maximum": 5}, {"type": "null"}]},
                "abstained_correctly": {"type": "boolean"},
                "unsupported_claims": {"type": "boolean"}
            }, "required": ["correctness", "completeness", "faithfulness", "citation_support", "abstained_correctly", "unsupported_claims"]}
            for method in methods
        }, "required": list(methods)}},
        "required": ["scores"]
    }

    with partial.open("a", encoding="utf-8", newline="\n") as output:
        for position, qid in enumerate(ids, start=1):
            if qid in done:
                continue
            source = benchmark[qid]
            candidate_blocks = []
            for method in methods:
                row = answers[method][qid]
                evidence = []
                cited = set(row.get("citations", []))
                for item in row.get("retrieval_results", []):
                    if not cited or item.get("chunk_id") in cited:
                        evidence.append({"chunk_id": item.get("chunk_id"), "text": (item.get("text") or "")[:1200]})
                    if len(evidence) >= 3:
                        break
                candidate_blocks.append({
                    "candidate": method,
                    "answer": row.get("answer", ""),
                    "evidence_status": row.get("evidence_status"),
                    "citations": row.get("citations", []),
                    "retrieved_evidence": evidence,
                })
            prompt = {
                "question": source["question"],
                "reference_answer": source.get("reference_answer", ""),
                "expected_abstention": bool(source.get("expected_abstention", False)),
                "candidates": candidate_blocks,
            }
            system = (
                "Review answer quality for a research benchmark, not clinical care. "
                "Score each candidate against the question and reference answer. "
                "For RAG candidates, assess whether retrieved evidence supports its claims and citations. "
                "Do not reward verbosity. A correct abstention on an expected-abstention item is best; "
                "an unsupported confident answer is a serious error. Scores are model-assisted and not expert validation. "
                "Score every candidate exactly once under its provided candidate name: llm_only, bm25, dense, hybrid. "
                "Use integer scores from 1 (poor) to 5 (excellent). For llm_only, faithfulness and citation_support may be null."
            )
            payload = {"model": args.model, "stream": False, "format": score_schema, "options": {"temperature": 0}, "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ]}
            request = Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urlopen(request, timeout=args.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                score_map = json.loads(body["message"]["content"])["scores"]
                if set(score_map) != set(methods):
                    raise ValueError(f"Judge returned candidate keys {sorted(score_map)}")
                result = {"question_id": qid, "scores": score_map, "judge_model": args.model, "model_assisted": True}
            except Exception as exc:
                result = {"question_id": qid, "scores": {}, "judge_model": args.model, "error": f"{type(exc).__name__}: {exc}"}
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            done.add(qid)
            print(f"judge: {len(done)}/{len(ids)}", flush=True)

    latest = {}
    if args.out.exists():
        latest.update({row["question_id"]: row for row in load(args.out)})
    if partial.exists():
        latest.update({row["question_id"]: row for row in load(partial)})
    final_rows = [latest[qid] for qid in ids if qid in latest]
    score_names = ("correctness", "completeness", "faithfulness", "citation_support")
    summary = {"question_count": len(final_rows), "judge_model": args.model, "model_assisted_only": True, "systems": {}, "paired_bootstrap": {}, "limitations": ["Same local model family generated and judged the answers.", "Scores are not clinician review or clinical validation.", "Reference answers may not exhaustively cover acceptable responses."]}
    for method in methods:
        summary["systems"][method] = {}
        for score_name in score_names:
            values = [row["scores"].get(method, {}).get(score_name) for row in final_rows if row.get("scores", {}).get(method, {}).get(score_name) is not None]
            summary["systems"][method][score_name] = round(statistics.mean(values), 3) if values else None
        controls = [answers[method][qid] for qid in abstention_ids if qid in answers[method]]
        summary["systems"][method]["correct_abstention_rate"] = round(statistics.mean(row.get("evidence_status") == "abstained" for row in controls), 3) if controls else None
        summary["systems"][method]["unsupported_claim_rate"] = round(statistics.mean(bool(row["scores"].get(method, {}).get("unsupported_claims")) for row in final_rows), 3)
    rng = random.Random(args.seed)
    raw_p_values = {}
    for candidate in methods[1:]:
        paired = [(row["scores"].get("llm_only", {}).get("correctness"), row["scores"].get(candidate, {}).get("correctness")) for row in final_rows]
        paired = [(float(a), float(b)) for a, b in paired if a is not None and b is not None]
        diffs = [b - a for a, b in paired]
        samples = sorted(statistics.mean(diffs[rng.randrange(len(diffs))] for _ in diffs) for _ in range(args.bootstrap_samples)) if diffs else []
        summary["paired_bootstrap"][f"{candidate}_minus_llm_only_correctness"] = {
            "mean_difference": round(statistics.mean(diffs), 3) if diffs else None,
            "ci95": [round(samples[int(.025 * len(samples))], 3), round(samples[min(len(samples)-1, int(.975 * len(samples)))], 3)] if samples else None,
            "paired_questions": len(diffs),
        }
        raw_p_values[candidate] = min(1.0, 2 * (min(sum(value <= 0 for value in samples), sum(value >= 0 for value in samples)) + 1) / (len(samples) + 1)) if samples else 1.0
    ordered_p = sorted(raw_p_values.items(), key=lambda item: item[1])
    adjusted = {}
    running_max = 0.0
    for rank, (candidate, p_value) in enumerate(ordered_p, start=1):
        running_max = max(running_max, min(1.0, (len(ordered_p) - rank + 1) * p_value))
        adjusted[candidate] = round(running_max, 6)
    for candidate, p_value in raw_p_values.items():
        key = f"{candidate}_minus_llm_only_correctness"
        summary["paired_bootstrap"][key]["bootstrap_p_two_sided"] = round(p_value, 6)
        summary["paired_bootstrap"][key]["holm_adjusted_p"] = adjusted[candidate]
    summary["paired_bootstrap_note"] = "Paired bootstrap on model-judge 1–5 correctness scores; two-sided bootstrap tail estimate with Holm adjustment across three RAG-vs-LLM-only comparisons. These are model-assisted exploratory statistics, not clinical validation."
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if len(final_rows) == len(ids) and all(not row.get("error") for row in final_rows):
        args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in final_rows), encoding="utf-8")
        if partial.exists():
            partial.unlink()
    print(json.dumps({"summary": str(args.summary), "judged": len(final_rows), "errors": sum(bool(row.get("error")) for row in final_rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
