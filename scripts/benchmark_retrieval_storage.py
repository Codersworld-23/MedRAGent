"""Measure persisted/in-memory BM25 and persisted FAISS retrieval on dev queries."""

from __future__ import annotations

import argparse
import json
import pickle
import statistics
import sys
import time
from pathlib import Path

import faiss
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from src.data import load_full_textbook_chunks
from src.embeddings import OllamaEmbeddingClient
from src.bm25 import BM25Retriever


def percentile(values: list[float], p: float) -> float:
    return round(sorted(values)[min(len(values) - 1, int((len(values) - 1) * p))], 3)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=PROJECT_ROOT / "datasets" / "subjective" / "textbook_subjective_benchmark_v1_dev.jsonl")
    parser.add_argument("--chunk-dir", type=Path, default=PROJECT_ROOT / "datasets" / "MedRAG" / "chunk")
    parser.add_argument("--bm25", type=Path, default=PROJECT_ROOT / "indexes" / "full_textbooks" / "bm25_full_textbooks.pkl")
    parser.add_argument("--faiss-index", type=Path, default=PROJECT_ROOT / "indexes" / "full_textbooks_dense" / "dense_full_textbooks.faiss")
    parser.add_argument("--metadata", type=Path, default=PROJECT_ROOT / "indexes" / "full_textbooks_dense" / "dense_index_metadata.json")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "experiments" / "analysis" / "storage_backend_ablation.json")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.questions.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [row for row in rows if not row.get("expected_abstention")][:args.limit]
    chunks = load_full_textbook_chunks(args.chunk_dir)

    t0 = time.perf_counter()
    with args.bm25.open("rb") as handle:
        persisted_bm25 = pickle.load(handle)
    persisted_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    in_memory_bm25 = BM25Retriever(chunks)
    rebuild_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    dense = faiss.read_index(str(args.faiss_index))
    dense_load = time.perf_counter() - t0
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    embedder = OllamaEmbeddingClient(metadata["model_name"], args.base_url)

    latencies = {"bm25_persisted": [], "bm25_memory": [], "dense_faiss": [], "rrf_fusion_only": []}
    for row in rows:
        query = row["question"]
        t0 = time.perf_counter(); bm25_a = persisted_bm25.retrieve(query, 5); latencies["bm25_persisted"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter(); bm25_b = in_memory_bm25.retrieve(query, 5); latencies["bm25_memory"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        vector = np.asarray(embedder.embed([query]), dtype=np.float32)
        faiss.normalize_L2(vector)
        _, indexes = dense.search(vector, 5)
        dense_ids = [chunks[int(i)].chunk_id for i in indexes[0]]
        latencies["dense_faiss"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        ranks_a = {chunk.chunk_id: chunk.rank for chunk in bm25_a}
        ranks_b = {chunk_id: rank for rank, chunk_id in enumerate(dense_ids, 1)}
        _ = sorted(set(ranks_a) | set(ranks_b), key=lambda cid: -((1/(60+ranks_a[cid]) if cid in ranks_a else 0) + (1/(60+ranks_b[cid]) if cid in ranks_b else 0)))[:5]
        latencies["rrf_fusion_only"].append((time.perf_counter() - t0) * 1000)

    result = {
        "question_count": len(rows),
        "storage": {
            "bm25_persisted_mb": round(args.bm25.stat().st_size / 1024 / 1024, 2),
            "dense_faiss_mb": round(args.faiss_index.stat().st_size / 1024 / 1024, 2),
            "bm25_persisted_load_seconds": round(persisted_load, 3),
            "bm25_rebuild_seconds": round(rebuild_time, 3),
            "dense_faiss_load_seconds": round(dense_load, 3),
            "dense_model": metadata["model_name"],
            "vector_count": dense.ntotal,
            "vector_dimension": dense.d,
        },
        "latency_ms": {
            name: {"p50": percentile(values, .50), "p95": percentile(values, .95), "mean": round(statistics.mean(values), 3)}
            for name, values in latencies.items()
        },
        "note": "rrf_fusion_only is merge cost and excludes BM25/dense retrieval; dense_faiss includes embedding API and FAISS search. BM25 persistence preserves the same in-memory index structure. ChromaDB was unavailable in the environment and concurrent throughput was not measured.",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
