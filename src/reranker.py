"""Step D.1: Weighted RRF fusion and Cross-Encoder reranking for MedRAGent."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence

from src.bm25 import RetrievedChunk


def fuse_weighted_rrf(
    bm25_results: Sequence[RetrievedChunk],
    dense_results: Sequence[RetrievedChunk],
    *,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Fuse BM25 and dense rankings using weighted Reciprocal Rank Fusion."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    by_id: dict[str, RetrievedChunk] = {}
    for chunk in bm25_results:
        by_id.setdefault(chunk.chunk_id, chunk)
    for chunk in dense_results:
        by_id.setdefault(chunk.chunk_id, chunk)

    bm25_ranks = {chunk.chunk_id: chunk.rank for chunk in bm25_results}
    dense_ranks = {chunk.chunk_id: chunk.rank for chunk in dense_results}

    def score_fn(chunk_id: str) -> float:
        score = 0.0
        if chunk_id in bm25_ranks:
            score += bm25_weight / (rrf_k + bm25_ranks[chunk_id])
        if chunk_id in dense_ranks:
            score += dense_weight / (rrf_k + dense_ranks[chunk_id])
        return score

    ranked = sorted(
        by_id.values(),
        key=lambda chunk: (-score_fn(chunk.chunk_id), chunk.chunk_id),
    )[:top_k]

    return [
        replace(
            chunk,
            rank=rank,
            score=score_fn(chunk.chunk_id),
            retrieval_method=f"weighted_rrf_{bm25_weight:.1f}_{dense_weight:.1f}",
        )
        for rank, chunk in enumerate(ranked, start=1)
    ]


class CrossEncoderReranker:
    """Rerank candidate chunks with a sentence-transformers CrossEncoder."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(model_name, device=device)

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        pairs = [(query, chunk.text) for chunk in candidates]
        scores = self.model.predict(pairs)
        scored = sorted(
            zip(candidates, scores),
            key=lambda pair: (-float(pair[1]), pair[0].chunk_id),
        )[:top_k]
        return [
            replace(
                chunk,
                rank=rank,
                score=float(score),
                retrieval_method="hybrid_reranked",
            )
            for rank, (chunk, score) in enumerate(scored, start=1)
        ]
