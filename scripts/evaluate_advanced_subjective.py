"""Evaluate Phase D retrieval workflows on the frozen 18-textbook test set."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.systems import AdvancedSystems


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def token_f1(prediction: str, reference: str) -> float | None:
    predicted = Counter(re.findall(r"[a-z0-9]+", prediction.lower()))
    expected = Counter(re.findall(r"[a-z0-9]+", reference.lower()))
    overlap = sum((predicted & expected).values())
    if not predicted or not expected:
        return None
    precision = overlap / sum(predicted.values())
    recall = overlap / sum(expected.values())
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def retrieval_metrics(retrieved_ids: list[str], gold_ids: list[str]) -> dict[str, float | None]:
    if not gold_ids:
        return {"hit": None, "recall": None, "mrr": None}
    gold = set(gold_ids)
    ranks = [rank for rank, chunk_id in enumerate(retrieved_ids, start=1) if chunk_id in gold]
    return {
        "hit": float(bool(ranks)),
        "recall": len(set(retrieved_ids) & gold) / len(gold),
        "mrr": 1 / ranks[0] if ranks else 0.0,
    }


def citation_faithfulness(answer: str, citations: list[str], chunks: list[dict[str, Any]]) -> float:
    stop_words = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "in", "is", "it", "of", "on", "or", "the", "to", "was", "were",
        "what", "which", "with",
    }
    cited_ids = set(citations)
    cited_text = " ".join(
        chunk.get("text", "")
        for chunk in chunks
        if chunk.get("chunk_id") in cited_ids
    ).lower()
    evidence_terms = set(re.findall(r"[a-z0-9]+", cited_text)) - stop_words
    claims = [part.strip() for part in re.split(r"(?<=[.!?])\s+", answer) if part.strip()]
    if not claims:
        return 0.0
    supported = 0
    for claim in claims:
        terms = set(re.findall(r"[a-z0-9]+", claim.lower())) - stop_words
        if terms and len(terms & evidence_terms) / len(terms) >= 0.15:
            supported += 1
    return supported / len(claims)


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"rows": 0}
    labeled = [row for row in rows if row["retrieval_metrics"]["hit"] is not None]
    controls = [row for row in rows if row["expected_abstention"]]
    correct_abstentions = sum(row["evidence_status"] == "abstained" for row in controls)

    def mean_metric(metric: str, records: list[dict[str, Any]]) -> float | None:
        values = [record["retrieval_metrics"][metric] for record in records]
        values = [value for value in values if value is not None]
        return round(sum(values) / len(values), 4) if values else None

    return {
        "rows": len(rows),
        "errors": sum(bool(row.get("error")) for row in rows),
        "labeled_questions": len(labeled),
        "mean_hit_at_5": mean_metric("hit", labeled),
        "mean_recall_at_5": mean_metric("recall", labeled),
        "mean_mrr": mean_metric("mrr", labeled),
        "mean_latency_ms": round(sum(row["latency_ms"] for row in rows) / len(rows), 3),
        "mean_citation_faithfulness": round(
            sum(row["citation_faithfulness"] for row in rows) / len(rows), 4
        ),
        "abstention_rate": round(
            sum(row["evidence_status"] == "abstained" for row in rows) / len(rows), 4
        ),
        "expected_abstention_questions": len(controls),
        "correct_abstention_rate": (
            round(correct_abstentions / len(controls), 4) if controls else None
        ),
        "overanswering_rate_on_controls": (
            round((len(controls) - correct_abstentions) / len(controls), 4)
            if controls
            else None
        ),
        "mean_reference_token_f1": round(
            sum(row["reference_token_f1"] or 0.0 for row in rows) / len(rows), 4
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "subjective" / "textbook_subjective_benchmark_v1_test.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "results" / "phase_d" / "step_d2_test_frozen_2026-12-08",
    )
    parser.add_argument(
        "--bm25-index",
        type=Path,
        default=PROJECT_ROOT / "indexes" / "full_textbooks" / "bm25_full_textbooks.pkl",
    )
    parser.add_argument(
        "--dense-index",
        type=Path,
        default=PROJECT_ROOT / "indexes" / "full_textbooks_dense" / "dense_full_textbooks.faiss",
    )
    parser.add_argument(
        "--dense-metadata",
        type=Path,
        default=PROJECT_ROOT / "indexes" / "full_textbooks_dense" / "dense_index_metadata.json",
    )
    parser.add_argument("--generator-model", default="llama3.2:latest")
    parser.add_argument("--reranker-model", default=None,
                        help="Optional cross-encoder (e.g. BAAI/bge-reranker-base) that re-ranks the top-20 RRF pool")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--systems",
        nargs="+",
        choices=("iterative", "corrective", "hierarchical", "controller"),
        default=("iterative", "corrective", "hierarchical", "controller"),
    )
    args = parser.parse_args()
    if args.top_k <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("top-k and optional limit must be positive")

    questions = load_jsonl(args.input)
    if args.limit is not None:
        questions = questions[: args.limit]
    if not questions:
        raise ValueError("benchmark has no questions")

    systems = AdvancedSystems(
        bm25_index=args.bm25_index,
        dense_index=args.dense_index,
        dense_metadata=args.dense_metadata,
        generator_model=args.generator_model,
        base_url=args.base_url,
        top_k=args.top_k,
        reranker_model=args.reranker_model,
    )
    metadata = systems.metadata
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, Any] = {}

    for system in args.systems:
        output_path = args.output_dir / f"{system}.jsonl"
        existing = load_jsonl(output_path) if output_path.exists() else []
        rows_by_id = {row["question_id"]: row for row in existing}
        with output_path.open("a", encoding="utf-8", newline="\n") as output:
            for position, item in enumerate(questions, start=1):
                question_id = item.get("question_id") or item.get("id")
                question = item.get("question")
                if not isinstance(question_id, str) or not isinstance(question, str) or not question.strip():
                    raise ValueError(f"Benchmark row {position} has invalid question fields")
                if question_id in rows_by_id:
                    continue
                expected_ids = item.get("expected_doc_ids", item.get("supporting_chunk_ids", []))
                expected_ids = [str(value) for value in expected_ids] if isinstance(expected_ids, list) else []
                started = time.perf_counter()
                run = systems.run(system, question)
                response, retrieved, audit = run.response, run.retrieved, run.audit

                row = {
                    "question_id": question_id,
                    "system_name": system,
                    "question": question,
                    "answer": response.answer,
                    "reference_answer": item.get("reference_answer", ""),
                    "evidence_status": response.evidence_status,
                    "citations": response.citations,
                    "retrieved_chunk_ids": [chunk.chunk_id for chunk in retrieved],
                    "retrieval_results": [chunk.as_dict() for chunk in retrieved],
                    "expected_doc_ids": expected_ids,
                    "expected_abstention": bool(item.get("expected_abstention", not expected_ids)),
                    "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                    "model": args.generator_model,
                    "reranker": args.reranker_model,
                    "error": response.error,
                    "retrieval_metrics": retrieval_metrics(
                        [chunk.chunk_id for chunk in retrieved], expected_ids
                    ),
                    "citation_faithfulness": citation_faithfulness(
                        response.answer,
                        response.citations,
                        [chunk.as_dict() for chunk in retrieved],
                    ),
                    "reference_token_f1": token_f1(
                        response.answer, str(item.get("reference_answer", ""))
                    ),
                    "audit": audit,
                }
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                rows_by_id[question_id] = row
                print(f"{system}: {len(rows_by_id)}/{len(questions)}", flush=True)

        rows = [rows_by_id[item["question_id"]] for item in questions]
        summaries[system] = summarize_rows(rows)

    report = {
        "benchmark": str(args.input),
        "question_count": len(questions),
        "generator_model": args.generator_model,
        "reranker_model": args.reranker_model,
        "embedding_model": metadata["model_name"],
        "top_k": args.top_k,
        "systems": summaries,
        "methodology": {
            "hybrid_fusion": (
                "Equal-weight RRF over the top-20 candidate pool when a reranker is configured; "
                "otherwise RRF with BM25 weight 0.3, dense weight 0.7, k=60."
            ),
            "controller_budget": (
                "Four retrieval operations maximum per question; evidence grading and "
                "final answer generation requests are separate model calls."
            ),
            "hierarchical": (
                "With reranker: retrieve the equal-weight top-20 RRF candidate pool, "
                "rank textbook parents by reciprocal candidate rank, cross-encoder-rerank "
                "candidates within the two leading textbooks, and retain top-k. "
                "Without reranker: retrieve 100 weighted-RRF candidates, rank textbook "
                "parents, and retain top-k from the two leading textbooks. This is distinct "
                "from the legacy single-textbook RAPTOR prototype."
            ),
            "faithfulness": (
                "Lexical citation-support diagnostic; not a clinical-quality "
                "or expert faithfulness judgment."
            ),
            "reference_token_f1": "Lexical diagnostic only; not clinical correctness.",
        },
    }
    report_path = args.output_dir / "step_d2_summary.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "systems": summaries}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
