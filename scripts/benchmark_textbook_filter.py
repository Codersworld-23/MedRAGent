"""Demonstrate textbook metadata filtering with the full-corpus BM25 index API."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bm25 import BM25Retriever
from src.data import load_full_textbook_chunks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", default="What are the major classes of antihypertensive drugs and how do they work?")
    parser.add_argument("--textbooks", nargs="+", default=["InternalMed_Harrison", "Pharmacology_Katzung"])
    parser.add_argument("--out", type=Path, default=Path("experiments/analysis/textbook_filter_demo.json"))
    args = parser.parse_args()
    chunks = load_full_textbook_chunks(Path("datasets/MedRAG/chunk"))
    t0 = time.perf_counter(); full = BM25Retriever(chunks); full_build = time.perf_counter() - t0
    t0 = time.perf_counter(); filtered_chunks = [c for c in chunks if c.textbook_name in args.textbooks]; filtered = BM25Retriever(filtered_chunks); filtered_build = time.perf_counter() - t0
    full_rows = full.retrieve(args.question, 5)
    filtered_rows = filtered.retrieve(args.question, 5)
    result = {
        "question": args.question,
        "allowed_textbooks": args.textbooks,
        "full_corpus_chunks": len(chunks),
        "filtered_corpus_chunks": len(filtered_chunks),
        "full_bm25_build_seconds": round(full_build, 3),
        "filtered_bm25_build_seconds": round(filtered_build, 3),
        "unfiltered_top5": [{"chunk_id": r.chunk_id, "textbook": r.textbook_name, "score": r.score} for r in full_rows],
        "filtered_top5": [{"chunk_id": r.chunk_id, "textbook": r.textbook_name, "score": r.score} for r in filtered_rows],
        "filter_respected": all(r.textbook_name in args.textbooks for r in filtered_rows),
        "note": "This verifies routing by known textbook metadata, not medical answer quality.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
