"""RAGChecker claim-level metrics (Ru et al., NeurIPS 2024, Appendix B) for MedRAGent outputs.

Atomic claims are extracted by the local generator LLM (llama3.2 via Ollama, cached per text;
sentence split as fallback). Entailment is decided by an NLI cross-encoder (the NLI-checker
configuration of RefChecker) instead of a 70B LLM checker. Following SummaC, each claim is checked
against single premise sentences (plus the best two-sentence window) and counts as entailed if any
unit entails it; only the units with the highest content-word overlap (at least 25% of the claim's
words) are sent to the model.

Usage:
    python evaluations/ragchecker_eval.py score --run-dir experiments/results/v3/test
    python evaluations/ragchecker_eval.py report --root experiments/results/v3 --splits test test_verified
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SYSTEMS = ("llm_only", "bm25", "dense", "hybrid", "iterative", "corrective", "hierarchical", "controller")
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
EXTRACTOR_MODEL = "llama3.2:latest"
MIN_LEXICAL_OVERLAP = 0.25
TOP_WINDOWS = 3
TOP_WINDOWS_PER_CHUNK = 2
STOP_WORDS = set(
    "a an and are as at be been by can for from has have in into is it its may of on or that the their "
    "these this those to was were which with also such than other most more often due".split()
)
EXTRACTION_PROMPT = (
    "Break the passage into atomic factual claims. Each claim must be one short, self-contained sentence "
    "stating a single fact exactly as the passage states it, with pronouns replaced by the entity they refer "
    "to. Split lists and conjunctions into separate claims. Do not add facts, and do not reverse cause and "
    "effect. Ignore hedging, disclaimers and citation markers.\n\n"
    "Example passage: Metformin lowers hepatic glucose output and is first-line therapy for type 2 diabetes; "
    "it can cause lactic acidosis.\n"
    'Example claims: ["Metformin lowers hepatic glucose output.", "Metformin is first-line therapy for type 2 '
    'diabetes.", "Metformin can cause lactic acidosis."]\n\n'
    "Passage: <<TEXT>>\n\nReturn JSON with a single key \"claims\" holding the list of claims."
)
CLAIMS_SCHEMA = {"type": "object", "properties": {"claims": {"type": "array", "items": {"type": "string"}}}, "required": ["claims"]}
METRICS = ("precision", "recall", "f1", "claim_recall", "context_precision", "context_utilization",
           "noise_sensitivity_relevant", "noise_sensitivity_irrelevant", "hallucination",
           "self_knowledge", "faithfulness", "n_claims")

# Published RAGChecker numbers (Table 3 = 10-domain average, Table 9 = BioASQ biomedical domain).
PUBLISHED = {
    "Table 9 (BioASQ)": {
        "BM25 + Llama3-8B": [64.1, 34.5, 38.5, 82.1, 39.4, 41.0, 21.6, 5.8, 5.7, 0.5, 93.8],
        "BM25 + GPT-4": [66.1, 43.2, 46.5, 82.1, 39.4, 51.0, 25.0, 5.4, 3.4, 0.7, 95.9],
        "E5-Mistral + Llama3-70B": [69.9, 37.3, 43.5, 84.4, 45.2, 43.0, 22.2, 5.7, 2.2, 0.4, 97.3],
        "E5-Mistral + GPT-4": [65.7, 44.0, 46.7, 84.4, 45.2, 50.5, 26.2, 5.9, 2.2, 0.3, 97.5],
    },
    "Table 3 (10-domain avg)": {
        "BM25 + Llama3-8B": [52.1, 43.9, 42.1, 74.0, 52.3, 54.9, 31.3, 6.1, 9.8, 1.8, 88.4],
        "E5-Mistral + GPT-4": [62.0, 53.0, 52.7, 83.5, 61.8, 60.4, 28.9, 3.5, 5.7, 1.4, 92.9],
    },
}


def load_jsonl(path: Path, allow_partial_tail: bool = False) -> list[dict[str, Any]]:
    lines = [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    rows = []
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if allow_partial_tail and index == len(lines) - 1:
                break  # generator is still writing this row
            raise
    return rows


def content_words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9]+", text.lower())) - STOP_WORDS


def clean_text(text: str) -> str:
    text = re.sub(r"\[[A-Za-z0-9\-]+_[A-Za-z0-9_\-]+\]", " ", text or "")  # chunk-id citations only
    text = text.replace("[", "(").replace("]", ")")  # Gray's "[V1]" vs answers' "(V1)"
    return re.sub(r"[*#`]+", " ", text)


def sentences(text: str) -> list[str]:
    out = []
    for line in re.split(r"\n+", clean_text(text)):
        line = re.sub(r"^\s*(?:[-•]|\d+[.)])\s*", "", line).strip()
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])|;\s+", line):
            part = re.sub(r"\s+", " ", part).strip(" :-")
            if len(part.split()) >= 3:
                out.append(part)
    return out


def premise_units(text: str) -> tuple[list[str], list[str]]:
    """Single sentences plus two-sentence windows (for claims spanning a sentence boundary)."""
    sents = sentences(text)
    return sents, [f"{sents[i]} {sents[i + 1]}" for i in range(len(sents) - 1)]


class ClaimExtractor:
    """LLM atomic-claim extraction, cached on disk by text hash."""

    def __init__(self, cache_path: Path, model: str = EXTRACTOR_MODEL, base_url: str = "http://127.0.0.1:11434") -> None:
        from src.llm_only import OllamaClient

        self.client = OllamaClient(model, base_url, 0.0, 300)
        self.cache_path = cache_path
        self.cache: dict[str, list[str]] = {}
        if cache_path.exists():
            for row in load_jsonl(cache_path):
                self.cache[row["hash"]] = row["claims"]

    def __call__(self, text: str) -> list[str]:
        text = re.sub(r"\s+", " ", clean_text(text)).strip()
        if not text:
            return []
        key = hashlib.sha1(text.encode("utf-8")).hexdigest()
        if key not in self.cache:
            claims: list[str] = []
            try:
                raw = json.loads(self.client.generate(EXTRACTION_PROMPT.replace("<<TEXT>>", text), CLAIMS_SCHEMA))
                claims = [c.strip() for c in raw.get("claims", []) if isinstance(c, str) and len(c.split()) >= 3]
            except (OSError, RuntimeError, ValueError):
                pass
            source = "llm"
            if not claims:
                claims, source = sentences(text), "sentence_fallback"
            claims = list(dict.fromkeys(claims))
            self.cache[key] = claims
            with self.cache_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps({"hash": key, "source": source, "claims": claims}, ensure_ascii=False) + "\n")
        return self.cache[key]


class EntailmentChecker:
    def __init__(self, model_name: str = NLI_MODEL) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device="cpu")
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail_index = labels["entailment"]
        self.cache: dict[tuple[str, str], bool] = {}
        self.pending: dict[tuple[str, str], None] = {}

    @staticmethod
    def candidates(claim: str, premises: list[str], top: int) -> list[str]:
        words = content_words(claim)
        if not words:
            return []
        scored = sorted(((len(words & content_words(p)) / len(words), p) for p in premises), key=lambda x: -x[0])
        return [p for overlap, p in scored[:top] if overlap >= MIN_LEXICAL_OVERLAP]

    def _units(self, claim: str, premises: tuple[list[str], list[str]], top: int) -> list[str]:
        sents, wins = premises
        return self.candidates(claim, sents, top) + self.candidates(claim, wins, 1)

    def request(self, claim: str, premises: tuple[list[str], list[str]], top: int) -> None:
        for premise in self._units(claim, premises, top):
            if (premise, claim) not in self.cache:
                self.pending[(premise, claim)] = None

    def run_pending(self) -> None:
        pairs = list(self.pending)
        self.pending.clear()
        if not pairs:
            return
        scores = self.model.predict(pairs, batch_size=64, show_progress_bar=False)
        for pair, row in zip(pairs, scores):
            self.cache[pair] = int(row.argmax()) == self.entail_index

    def entailed(self, claim: str, premises: tuple[list[str], list[str]], top: int) -> bool:
        return any(self.cache[(p, claim)] for p in self._units(claim, premises, top))


def score_row(row: dict[str, Any], checker: EntailmentChecker, extractor: ClaimExtractor) -> dict[str, Any]:
    abstained = row.get("evidence_status") == "abstained"
    answer_claims = [] if abstained else extractor(row.get("answer", ""))
    gt_claims = extractor(row.get("reference_answer", ""))
    chunks = [premise_units(c.get("text", "")) for c in row.get("retrieval_results") or [] if c.get("text")]
    gt_windows = premise_units(row.get("reference_answer", ""))
    answer_windows = premise_units(row.get("answer", "")) if answer_claims else ([], [])

    def checks(claims: list[str], own: tuple[list[str], list[str]], run: bool) -> tuple[list[bool], list[list[bool]]]:
        if not run:
            for c in claims:
                checker.request(c, own, TOP_WINDOWS)
                for ws in chunks:
                    checker.request(c, ws, TOP_WINDOWS_PER_CHUNK)
            return [], []
        return ([checker.entailed(c, own, TOP_WINDOWS) for c in claims],
                [[checker.entailed(c, ws, TOP_WINDOWS_PER_CHUNK) for ws in chunks] for c in claims])

    checks(answer_claims, gt_windows, False)
    checks(gt_claims, answer_windows, False)
    checker.run_pending()
    a_in_gt, a_in_chunk = checks(answer_claims, gt_windows, True)
    g_in_m, g_in_chunk = checks(gt_claims, answer_windows, True)
    relevant = [any(g_in_chunk[gi][ci] for gi in range(len(gt_claims))) for ci in range(len(chunks))]

    n_a, n_g = len(answer_claims), len(gt_claims)
    out: dict[str, Any] = {
        "question_id": row["question_id"],
        "evidence_status": row.get("evidence_status"),
        "abstained": abstained,
        "n_claims": n_a,
        "n_gt_claims": n_g,
        "n_chunks": len(chunks),
    }
    precision = sum(a_in_gt) / n_a if n_a else 0.0
    recall = sum(g_in_m) / n_g if n_g else None
    out["precision"] = precision if n_a else None
    out["recall"] = recall
    out["f1"] = (2 * precision * recall / (precision + recall) if precision + recall else 0.0) if recall is not None else None
    if chunks and n_g:
        covered = [any(r) for r in g_in_chunk]
        out["claim_recall"] = sum(covered) / n_g
        out["context_precision"] = sum(relevant) / len(chunks)
        out["context_utilization"] = (
            sum(1 for gi, cov in enumerate(covered) if cov and g_in_m[gi]) / sum(covered) if any(covered) else None
        )
    else:
        out["claim_recall"] = out["context_precision"] = out["context_utilization"] = None
    if n_a:
        in_any = [any(r) for r in a_in_chunk]
        in_rel = [any(r[ci] for ci in range(len(chunks)) if relevant[ci]) for r in a_in_chunk]
        in_irr = [any(r[ci] for ci in range(len(chunks)) if not relevant[ci]) for r in a_in_chunk]
        out["faithfulness"] = sum(in_any) / n_a
        out["noise_sensitivity_relevant"] = sum(1 for i in range(n_a) if not a_in_gt[i] and in_rel[i]) / n_a
        out["noise_sensitivity_irrelevant"] = sum(1 for i in range(n_a) if not a_in_gt[i] and in_irr[i]) / n_a
        out["hallucination"] = sum(1 for i in range(n_a) if not a_in_gt[i] and not in_any[i]) / n_a
        out["self_knowledge"] = sum(1 for i in range(n_a) if a_in_gt[i] and not in_any[i]) / n_a
    else:
        for key in ("faithfulness", "noise_sensitivity_relevant", "noise_sensitivity_irrelevant", "hallucination", "self_knowledge"):
            out[key] = None
    out["answer_claims"] = [{"claim": c, "in_gt": a_in_gt[i], "in_chunks": any(a_in_chunk[i])} for i, c in enumerate(answer_claims)]
    out["gt_claims"] = [{"claim": c, "in_answer": g_in_m[i], "in_chunks": any(g_in_chunk[i])} for i, c in enumerate(gt_claims)]
    return out


def score(run_dir: Path, systems: list[str]) -> None:
    out_dir = run_dir / "ragchecker"
    out_dir.mkdir(parents=True, exist_ok=True)
    checker = EntailmentChecker()
    extractor = ClaimExtractor(run_dir.parent / "claims_cache.jsonl")
    for system in systems:
        source = run_dir / f"{system}.jsonl"
        if not source.exists():
            print(f"skip {system}: {source} missing", flush=True)
            continue
        target = out_dir / f"{system}.jsonl"
        done = {r["question_id"] for r in load_jsonl(target)} if target.exists() else set()
        rows = [r for r in load_jsonl(source, allow_partial_tail=True)
                if not r.get("expected_abstention") and r["question_id"] not in done]
        with target.open("a", encoding="utf-8", newline="\n") as handle:
            for i, row in enumerate(rows, start=1):
                handle.write(json.dumps(score_row(row, checker, extractor), ensure_ascii=False) + "\n")
                handle.flush()
                if i % 25 == 0 or i == len(rows):
                    print(f"{run_dir.name}/{system}: {len(done) + i} scored", flush=True)


def mean(values: list[float | None]) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def bootstrap_ci(values: list[float], rounds: int = 2000, seed: int = 13) -> list[float]:
    rng = random.Random(seed)
    stats = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(rounds))
    return [round(100 * stats[int(0.025 * rounds)], 1), round(100 * stats[int(0.975 * rounds)], 1)]


def summarize(rows: list[dict[str, Any]], source_rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"answerable_questions": len(rows)}
    for metric in METRICS:
        value = mean([r.get(metric) for r in rows])
        summary[metric] = None if value is None else round(value if metric == "n_claims" else 100 * value, 1)
    f1 = [r["f1"] for r in rows if r.get("f1") is not None]
    summary["f1_ci95"] = bootstrap_ci(f1) if f1 else None
    answered = [r for r in rows if not r["abstained"]]
    summary["answered_only_f1"] = round(100 * mean([r["f1"] for r in answered]), 1) if answered else None
    summary["abstention_rate_answerable"] = round(100 * (1 - len(answered) / len(rows)), 1) if rows else None
    controls = [r for r in source_rows if r.get("expected_abstention")]
    summary["out_of_corpus_controls"] = len(controls)
    summary["correct_abstention_on_controls"] = (
        round(100 * sum(r.get("evidence_status") == "abstained" for r in controls) / len(controls), 1) if controls else None
    )
    summary["mean_latency_ms"] = round(mean([r.get("latency_ms") for r in source_rows]), 1) if source_rows else None
    return summary


def paired_test(a: dict[str, float], b: dict[str, float]) -> dict[str, Any]:
    from scipy.stats import wilcoxon

    ids = sorted(set(a) & set(b))
    diffs = [a[i] - b[i] for i in ids]
    if not ids or all(d == 0 for d in diffs):
        return {"n": len(ids), "mean_delta": 0.0, "p_value": 1.0}
    return {"n": len(ids), "mean_delta": round(100 * sum(diffs) / len(ids), 1), "p_value": float(wilcoxon(diffs).pvalue)}


def holm(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    adjusted, running = {}, 0.0
    for rank, (key, p) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * p))
        adjusted[key] = running
    return adjusted


def report(root: Path, out_json: Path, out_md: Path, split_names: list[str]) -> None:
    available = {"test": ["test"], "dev": ["dev"], "all_500": ["test", "dev"]}
    splits = {name: available.get(name, [name]) for name in split_names}
    result: dict[str, Any] = {
        "method": {
            "framework": "RAGChecker (Ru et al., NeurIPS 2024), metric formulas from Appendix B",
            "claim_extraction": f"atomic claims by {EXTRACTOR_MODEL} (temperature 0, cached per text); sentence split if extraction fails",
            "entailment_checker": (f"{NLI_MODEL} (argmax = entailment) over single premise sentences plus the best "
                                   f"two-sentence window; per claim, the top-{TOP_WINDOWS} sentences (top-{TOP_WINDOWS_PER_CHUNK} "
                                   f"per chunk) with >= {int(100 * MIN_LEXICAL_OVERLAP)}% content-word overlap are checked"),
            "abstentions": "Abstained answers have zero claims: recall = F1 = 0 on answerable questions; precision and generator metrics exclude them.",
            "statistics": "Wilcoxon signed-rank on per-question F1, Holm-Bonferroni corrected; bootstrap 95% CI (2000 resamples).",
        },
        "splits": {},
        "published_ragchecker": PUBLISHED,
    }
    for split, parts in splits.items():
        per_system: dict[str, Any] = {}
        f1_by_system: dict[str, dict[str, float]] = {}
        for system in SYSTEMS:
            rows, source = [], []
            for part in parts:
                scored = root / part / "ragchecker" / f"{system}.jsonl"
                raw = root / part / f"{system}.jsonl"
                if scored.exists() and raw.exists():
                    rows += load_jsonl(scored)
                    source += load_jsonl(raw)
            if not rows:
                continue
            per_system[system] = summarize(rows, source)
            f1_by_system[system] = {r["question_id"]: r["f1"] for r in rows if r.get("f1") is not None}
        tests: dict[str, Any] = {}
        for baseline in ("llm_only", "bm25"):
            if baseline not in f1_by_system:
                continue
            raw_tests = {s: paired_test(f1_by_system[s], f1_by_system[baseline]) for s in f1_by_system if s != baseline}
            adjusted = holm({s: t["p_value"] for s, t in raw_tests.items()})
            for s, t in raw_tests.items():
                t["p_holm"] = round(adjusted[s], 6)
                t["p_value"] = round(t["p_value"], 6)
            tests[f"f1_vs_{baseline}"] = raw_tests
        result["splits"][split] = {"systems": per_system, "paired_tests": tests}
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown(result, root.name), encoding="utf-8")
    print(f"wrote {out_json} and {out_md}")


LABELS = {
    "llm_only": "LLM-only (no retrieval)", "bm25": "BM25 RAG", "dense": "Dense RAG", "hybrid": "Hybrid RRF RAG",
    "iterative": "Iterative RAG", "corrective": "Corrective RAG (CRAG)", "hierarchical": "Textbook-hierarchical RAG",
    "controller": "Agentic controller",
}
COLUMNS = [("precision", "Prec.↑"), ("recall", "Rec.↑"), ("f1", "F1↑"), ("claim_recall", "CR↑"),
           ("context_precision", "CP↑"), ("context_utilization", "CU↑"), ("noise_sensitivity_relevant", "NS(I)↓"),
           ("noise_sensitivity_irrelevant", "NS(II)↓"), ("hallucination", "Hallu.↓"), ("self_knowledge", "SK↓"),
           ("faithfulness", "Faith.↑"), ("n_claims", "#Claim")]


def fmt(value: Any) -> str:
    return "–" if value is None else (f"{value:.1f}" if isinstance(value, float) else str(value))


def render_markdown(result: dict[str, Any], version: str = "v2") -> str:
    lines = [f"# RAGChecker evaluation of MedRAGent ({version} outputs)", ""]
    lines += [f"- **{k.replace('_', ' ').title()}:** {v}" for k, v in result["method"].items()]
    lines.append("")
    for split, data in result["splits"].items():
        n = next(iter(data["systems"].values()), {}).get("answerable_questions", 0)
        lines += [f"## Split: {split} ({n} answerable questions)", ""]
        lines.append("| System | " + " | ".join(h for _, h in COLUMNS) + " | F1 95% CI | Abstain (answerable) % | Correct abstain (controls) % |")
        lines.append("|---|" + "---:|" * (len(COLUMNS) + 3))
        for system, s in data["systems"].items():
            cells = [fmt(s.get(k)) for k, _ in COLUMNS]
            ci = s.get("f1_ci95")
            lines.append(f"| {LABELS[system]} | " + " | ".join(cells)
                         + f" | {f'{ci[0]}–{ci[1]}' if ci else '–'} | {fmt(s.get('abstention_rate_answerable'))} | {fmt(s.get('correct_abstention_on_controls'))} |")
        for name, tests in data["paired_tests"].items():
            lines += ["", f"Paired F1 test, {name.replace('_', ' ')} (Wilcoxon, Holm-corrected):", "",
                      "| System | n | Mean ΔF1 (points) | p (Holm) |", "|---|---:|---:|---:|"]
            for system, t in tests.items():
                lines.append(f"| {LABELS[system]} | {t['n']} | {t['mean_delta']:+.1f} | {t['p_holm']:.4f} |")
        lines.append("")
    lines += ["## Published RAGChecker numbers (context only, different corpus and checker)", "",
              "| Table | System | " + " | ".join(h for _, h in COLUMNS[:-1]) + " |", "|---|---|" + "---:|" * (len(COLUMNS) - 1)]
    for table, systems in result["published_ragchecker"].items():
        for system, values in systems.items():
            lines.append(f"| {table} | {system} | " + " | ".join(f"{v:.1f}" for v in values) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("score")
    s.add_argument("--run-dir", type=Path, required=True)
    s.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=SYSTEMS)
    r = sub.add_parser("report")
    r.add_argument("--root", type=Path, default=PROJECT_ROOT / "experiments" / "results" / "v3")
    r.add_argument("--out-json", type=Path, default=PROJECT_ROOT / "results" / "ragchecker_v3_summary.json")
    r.add_argument("--out-md", type=Path, default=PROJECT_ROOT / "results" / "RAGCHECKER_RESULTS.md")
    r.add_argument("--splits", nargs="+", default=["test"],
                   help="test, dev, all_500, or the name of any scored run folder under --root (e.g. test_verified)")
    args = parser.parse_args()
    if args.command == "score":
        score(args.run_dir, args.systems)
    else:
        report(args.root, args.out_json, args.out_md, args.splits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
