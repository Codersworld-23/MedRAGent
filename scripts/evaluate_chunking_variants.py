"""Compare chunk variants using source-textbook retrieval on frozen development data.

Exact gold passage IDs belong to the original MedRAG chunking. For alternate
boundaries this reports source-textbook hit/recall/MRR, not exact passage recall.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from src.bm25 import BM25Retriever
from src.data import TextChunk

VARIANTS = {
    "medrag_existing": "variant1_medrag_existing.jsonl",
    "fixed_512_64": "variant2_fixed_512_64.jsonl",
    "sentence_300_500": "variant3_sentence_300_500.jsonl",
    "parent_900": "variant4_parents.jsonl",
    "child_180": "variant4_children.jsonl",
}


def percent(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    return round(sorted(values)[min(len(values) - 1, int((len(values) - 1) * quantile))], 3)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant-dir", type=Path, default=PROJECT_ROOT / "datasets" / "chunk_variants")
    parser.add_argument("--dev", type=Path, default=PROJECT_ROOT / "datasets" / "subjective" / "textbook_subjective_benchmark_v1_dev.jsonl")
    parser.add_argument("--index-dir", type=Path, default=PROJECT_ROOT / "indexes" / "chunk_variants_bm25")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "experiments" / "analysis" / "chunking_ablation.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--variants", nargs="*", choices=list(VARIANTS), default=list(VARIANTS))
    args = parser.parse_args()
    args.index_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    with args.dev.open(encoding="utf-8") as handle:
        questions = [json.loads(line) for line in handle if line.strip()]
    questions = [row for row in questions if not row.get("expected_abstention")][: args.limit]
    if not questions:
        raise ValueError("No grounded development questions found")

    # Textbook identifiers are prefixes of every corpus chunk ID.
    from src.data import FULL_TEXTBOOK_NAMES
    def gold_books(row: dict[str, Any]) -> set[str]:
        result = set()
        for chunk_id in row.get("expected_doc_ids", []):
            for name in FULL_TEXTBOOK_NAMES:
                if chunk_id.startswith(name + "_"):
                    result.add(name)
                    break
        return result

    report: dict[str, Any] = {
        "evaluation": "BM25 source-textbook routing on frozen test questions" if args.dev.stem.endswith("_test") else "BM25 source-textbook routing on frozen development questions",
        "question_count": len(questions),
        "top_k": args.top_k,
        "exact_passage_recall_available_for_alternate_boundaries": False,
        "note": "Gold IDs identify original chunks; alternate chunk boundaries are compared at textbook-source level only.",
        "variants": {},
    }
    for name in args.variants:
        filename = VARIANTS[name]
        source_path = args.variant_dir / filename
        if not source_path.exists():
            raise FileNotFoundError(source_path)
        chunks: list[TextChunk] = []
        with source_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                chunks.append(TextChunk(
                    chunk_id=row["chunk_id"], title=row.get("textbook_name", ""),
                    text=row["text"], source_file=row.get("source_file", ""),
                    metadata={"variant": row.get("variant"), "parent_id": row.get("parent_id")},
                    textbook_name=row.get("textbook_name", ""),
                ))
        build_start = time.perf_counter()
        retriever = BM25Retriever(chunks)
        build_seconds = time.perf_counter() - build_start
        index_path = args.index_dir / f"{name}.pkl"
        with index_path.open("wb") as handle:
            pickle.dump(retriever, handle, protocol=pickle.HIGHEST_PROTOCOL)
        latencies: list[float] = []
        hits = 0
        reciprocal_ranks: list[float] = []
        recalls: list[float] = []
        for row in questions:
            expected = gold_books(row)
            started = time.perf_counter()
            results = retriever.retrieve(row["question"], args.top_k)
            latencies.append((time.perf_counter() - started) * 1000)
            ranked_books = [chunk.textbook_name for chunk in results]
            found = set(ranked_books) & expected
            hits += bool(found)
            recalls.append(len(found) / len(expected) if expected else 0.0)
            ranks = [rank for rank, book in enumerate(ranked_books, 1) if book in expected]
            reciprocal_ranks.append(1 / ranks[0] if ranks else 0.0)
        report["variants"][name] = {
            "chunk_count": len(chunks),
            "bm25_build_seconds": round(build_seconds, 3),
            "persisted_index_mb": round(index_path.stat().st_size / 1024 / 1024, 2),
            "source_textbook_hit_at_k": round(hits / len(questions), 4),
            "source_textbook_recall_at_k": round(statistics.mean(recalls), 4),
            "source_textbook_mrr_at_k": round(statistics.mean(reciprocal_ranks), 4),
            "query_latency_ms_p50": percent(latencies, 0.50),
            "query_latency_ms_p95": percent(latencies, 0.95),
        }
        print(f"{name}: {len(chunks):,} chunks; build={build_seconds:.1f}s; hit@{args.top_k}={hits / len(questions):.3f}", flush=True)
        del retriever, chunks

    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
