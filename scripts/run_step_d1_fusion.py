"""Step D.1: Fusion exploration & Cross-Encoder reranking ablation over the 18-book corpus."""

from __future__ import annotations

import json
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bm25 import RetrievedChunk
from src.embeddings import OllamaEmbeddingClient
from src.reranker import CrossEncoderReranker, fuse_weighted_rrf


def normalize_id(cid: str) -> str:
    return re.sub(r"[_\-\s]+", "_", cid.strip()).lower()


def eval_hits(retrieved: list[RetrievedChunk], gold_ids: list[str]) -> dict[str, float]:
    norm_gold = {normalize_id(g) for g in gold_ids}
    norm_ret = [normalize_id(r.chunk_id) for r in retrieved]
    hit = 1.0 if any(r in norm_gold for r in norm_ret) else 0.0
    matched = sum(1 for r in norm_ret if r in norm_gold)
    recall = min(1.0, matched / max(1, len(norm_gold)))
    mrr = 0.0
    for rank, r in enumerate(norm_ret, start=1):
        if r in norm_gold:
            mrr = 1.0 / rank
            break
    return {"hit": hit, "recall": recall, "mrr": mrr}


def main() -> int:
    test_jsonl = PROJECT_ROOT / "datasets" / "subjective" / "textbook_subjective_benchmark_v1_dev.jsonl"
    bm25_path = PROJECT_ROOT / "indexes" / "full_textbooks" / "bm25_full_textbooks.pkl"
    faiss_path = PROJECT_ROOT / "indexes" / "full_textbooks_dense" / "dense_full_textbooks.faiss"
    meta_path = PROJECT_ROOT / "indexes" / "full_textbooks_dense" / "dense_index_metadata.json"
    out_path = PROJECT_ROOT / "experiments" / "analysis" / "step_d1_fusion_ablation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading 18-book BM25, FAISS, and metadata...")
    with bm25_path.open("rb") as f:
        bm25 = pickle.load(f)
    faiss_index = faiss.read_index(str(faiss_path))
    with meta_path.open("r", encoding="utf-8") as f:
        chunk_manifest = json.load(f)["chunks"]

    embed_model = OllamaEmbeddingClient("nomic-embed-text:latest", base_url="http://localhost:11434")
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")

    questions = [json.loads(line) for line in test_jsonl.open("r", encoding="utf-8") if line.strip()]
    questions = [q for q in questions if (q.get("expected_doc_ids") or q.get("source_chunk_ids"))]
    print(f"Evaluating Step D.1 fusion methods on {len(questions)} subjective questions...")

    configs = [
        "bm25_only",
        "dense_only",
        "rrf_equal_1.0_1.0",
        "rrf_weighted_0.3_0.7",
        "rrf_weighted_0.7_0.3",
        "hybrid_reranker_top20",
    ]
    metrics: dict[str, list[dict[str, float]]] = {c: [] for c in configs}
    latencies: dict[str, list[float]] = {c: [] for c in configs}

    for idx, q in enumerate(questions, start=1):
        query = q["question"]
        gold_ids = q.get("expected_doc_ids") or q.get("source_chunk_ids", [])

        # BM25 top-20
        t0 = time.perf_counter()
        bm25_top20 = bm25.retrieve(query, top_k=20)
        bm25_ms = (time.perf_counter() - t0) * 1000

        # Dense top-20
        t0 = time.perf_counter()
        q_vec = np.asarray(embed_model.embed([query]), dtype=np.float32)
        faiss.normalize_L2(q_vec)
        scores, indices = faiss_index.search(q_vec, 20)
        dense_top20: list[RetrievedChunk] = []
        for rank, (c_idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if 0 <= c_idx < len(chunk_manifest):
                item = chunk_manifest[c_idx]
                dense_top20.append(
                    RetrievedChunk(
                        chunk_id=item["chunk_id"],
                        title=item["title"],
                        text=bm25.chunks[c_idx].text,
                        rank=rank,
                        score=float(score),
                        source_file=item["source_file"],
                        textbook_name=item["textbook_name"],
                        retrieval_method="dense",
                    )
                )
        dense_ms = (time.perf_counter() - t0) * 1000

        # 1. BM25 only
        metrics["bm25_only"].append(eval_hits(bm25_top20[:5], gold_ids))
        latencies["bm25_only"].append(bm25_ms)

        # 2. Dense only
        metrics["dense_only"].append(eval_hits(dense_top20[:5], gold_ids))
        latencies["dense_only"].append(dense_ms)

        # 3-5. Weighted RRF variants
        for cfg_name, bw, dw in (
            ("rrf_equal_1.0_1.0", 1.0, 1.0),
            ("rrf_weighted_0.3_0.7", 0.3, 0.7),
            ("rrf_weighted_0.7_0.3", 0.7, 0.3),
        ):
            t_f = time.perf_counter()
            fused = fuse_weighted_rrf(bm25_top20, dense_top20, bm25_weight=bw, dense_weight=dw, rrf_k=60, top_k=5)
            fuse_ms = (time.perf_counter() - t_f) * 1000
            metrics[cfg_name].append(eval_hits(fused, gold_ids))
            latencies[cfg_name].append(bm25_ms + dense_ms + fuse_ms)

        # 6. Hybrid Top-20 + Cross-Encoder Reranker -> Top-5
        t_r = time.perf_counter()
        candidates = fuse_weighted_rrf(bm25_top20, dense_top20, bm25_weight=1.0, dense_weight=1.0, rrf_k=60, top_k=20)
        reranked = reranker.rerank(query, candidates, top_k=5)
        rerank_ms = (time.perf_counter() - t_r) * 1000
        metrics["hybrid_reranker_top20"].append(eval_hits(reranked, gold_ids))
        latencies["hybrid_reranker_top20"].append(bm25_ms + dense_ms + rerank_ms)

        if idx % 20 == 0 or idx == len(questions):
            print(f"Processed {idx}/{len(questions)}...")

    summary: dict[str, Any] = {}
    print("\n" + "=" * 86)
    print(f"{'Method':<24} | {'Hit Rate':>8} | {'Recall@5':>8} | {'MRR':>8} | {'Mean Latency':>12}")
    print("-" * 86)
    for cfg in configs:
        m = metrics[cfg]
        hit_r = sum(x["hit"] for x in m) / len(m)
        rec_r = sum(x["recall"] for x in m) / len(m)
        mrr_r = sum(x["mrr"] for x in m) / len(m)
        lat_r = sum(latencies[cfg]) / len(latencies[cfg])
        summary[cfg] = {
            "hit_rate": round(hit_r, 4),
            "recall_at_5": round(rec_r, 4),
            "mrr": round(mrr_r, 4),
            "mean_latency_ms": round(lat_r, 2),
            "questions": len(m),
        }
        print(f"{cfg:<24} | {hit_r:>8.3f} | {rec_r:>8.3f} | {mrr_r:>8.3f} | {lat_r:>9.1f} ms")
    print("=" * 86)

    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Step D.1 report to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
