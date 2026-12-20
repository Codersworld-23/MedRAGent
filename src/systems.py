"""The four advanced MedRAGent systems, shared by the evaluation script and the web UI."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.bm25 import RetrievedChunk
from src.controller import RetrievalController
from src.corrective import CorrectiveRAGPipeline
from src.embeddings import OllamaEmbeddingClient
from src.iterative import IterativeResult, IterativeRetriever
from src.llm_only import OllamaClient
from src.subjective import SubjectiveResponse, run_subjective_question

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ADVANCED_SYSTEMS = ("iterative", "corrective", "hierarchical", "controller")
DEFAULT_BM25 = PROJECT_ROOT / "indexes" / "full_textbooks" / "bm25_full_textbooks.pkl"
DEFAULT_FAISS = PROJECT_ROOT / "indexes" / "full_textbooks_dense" / "dense_full_textbooks.faiss"
DEFAULT_METADATA = PROJECT_ROOT / "indexes" / "full_textbooks_dense" / "dense_index_metadata.json"
DEFAULT_RERANKER = "BAAI/bge-reranker-base"
RERANK_POOL = 20


@dataclass
class SystemRun:
    response: SubjectiveResponse
    retrieved: list[RetrievedChunk]
    audit: dict[str, Any] | None


def _chunks_from_results(results: list[dict[str, Any]], method: str) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id=result["chunk_id"],
            title=result["title"],
            text=result["text"],
            rank=result["rank"],
            score=result["score"],
            source_file=result.get("source_file", ""),
            textbook_name=result.get("textbook_name", ""),
            retrieval_method=result.get("retrieval_method", method),
        )
        for result in results
    ]


class RerankedIterative:
    """Iterative retrieval over a wide RRF pool, re-ranked once against the original question."""

    def __init__(self, base: IterativeRetriever, rerank, pool: int = RERANK_POOL) -> None:
        self.base, self.rerank, self.pool = base, rerank, pool

    def retrieve(self, question: str, rounds: int = 3, top_k: int = 5) -> IterativeResult:
        result = self.base.retrieve(question, rounds=rounds, top_k=self.pool)
        return replace(result, final_chunks=self.rerank(question, result.final_chunks, top_k))


class AdvancedSystems:
    """Hybrid RRF (BM25 0.3 / dense 0.7) plus iterative, corrective, hierarchical and controller.

    With ``reranker_model`` set, every final evidence list of at most ten chunks is chosen by a
    cross-encoder from a pool of the top twenty RRF candidates. The RRF score is kept on each
    chunk, so the score-based abstention thresholds behave exactly as without re-ranking.
    """

    def __init__(
        self,
        *,
        bm25_index: Path = DEFAULT_BM25,
        dense_index: Path = DEFAULT_FAISS,
        dense_metadata: Path = DEFAULT_METADATA,
        generator_model: str = "llama3.2:latest",
        base_url: str = "http://127.0.0.1:11434",
        top_k: int = 5,
        reranker_model: str | None = None,
    ) -> None:
        metadata = json.loads(Path(dense_metadata).read_text(encoding="utf-8"))
        if metadata.get("backend") != "ollama":
            raise ValueError(f"Unsupported dense embedding backend: {metadata.get('backend')}")
        if metadata.get("model_name") != "nomic-embed-text:latest":
            raise ValueError("Dense embedding model differs from the frozen benchmark index")
        self.metadata = metadata
        self.top_k = top_k
        self.generator_model = generator_model
        self.generator = OllamaClient(generator_model, base_url, temperature=0.2)
        self.corrective_pipeline = CorrectiveRAGPipeline(
            bm25_path=bm25_index,
            faiss_path=dense_index,
            metadata_path=dense_metadata,
            embedding_base_url=base_url,
            llm_client=self.generator,
            bm25_weight=0.3,
            dense_weight=0.7,
        )
        self.bm25 = self.corrective_pipeline.bm25
        self.chunks = self.bm25.chunks
        self.dense_index = self.corrective_pipeline.faiss_index
        self.embedder = self.corrective_pipeline.embedding_model
        if not isinstance(self.embedder, OllamaEmbeddingClient):
            raise ValueError("The frozen dense index requires an Ollama embedding client")
        if len(self.chunks) != metadata.get("total_chunks"):
            raise ValueError("Persisted BM25 index does not match the full textbook corpus")
        self.reranker_model = reranker_model
        self.reranker = None
        if reranker_model:
            from sentence_transformers import CrossEncoder

            self.reranker = CrossEncoder(reranker_model, device="cpu", max_length=512)
            # CRAG retrieves through the same re-ranked search; its corpus-similarity gate is unchanged.
            self.corrective_pipeline.hybrid_search = self.hybrid_search
            self.iterative_retriever = RerankedIterative(IterativeRetriever(self.pool_search), self.rerank)
        else:
            self.iterative_retriever = IterativeRetriever(self.hybrid_search)
        self.controller = RetrievalController(
            self.hybrid_search,
            iterative=self.iterative_retriever,
            corrective=self._corrective_retrieve,
            evidence_grader=lambda question, evidence: (
                self.corrective_pipeline.grade_evidence(question, evidence).status
            ),
            call_budget=4,
            hybrid_threshold=0.005,
        )

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        if not candidates or self.reranker is None:
            return candidates[:top_k]
        scores = self.reranker.predict([(query, c.text) for c in candidates], batch_size=RERANK_POOL,
                                       show_progress_bar=False)
        order = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), candidates[i].chunk_id))
        return [
            replace(candidates[i], rank=rank, retrieval_method=f"{candidates[i].retrieval_method}+rerank")
            for rank, i in enumerate(order[:top_k], start=1)
        ]

    def hybrid_search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if self.reranker is not None and top_k <= 10:
            return self.rerank(query, self.pool_search(query, top_k=RERANK_POOL), top_k)
        return self.rrf_search(query, top_k=top_k)

    def pool_search(self, query: str, top_k: int = RERANK_POOL) -> list[RetrievedChunk]:
        """Candidate pool for re-ranking: equal-weight RRF, the best pool on the dev split
        (bge-reranker Hit@5 0.792 over equal weights vs 0.747 over 0.3/0.7)."""
        return self.rrf_search(query, top_k=top_k, weights=(1.0, 1.0))

    def rrf_search(self, query: str, top_k: int = 5, weights: tuple[float, float] = (0.3, 0.7)) -> list[RetrievedChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        bm25_hits = self.bm25.retrieve(query, top_k=top_k)
        vector = np.asarray(self.embedder.embed([query]), dtype=np.float32)
        if vector.shape != (1, self.dense_index.d):
            raise ValueError("Query embedding dimension does not match dense index")
        faiss.normalize_L2(vector)
        scores, indices = self.dense_index.search(vector, min(top_k, len(self.chunks)))
        dense_hits = []
        for rank, (index, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if index < 0:
                continue
            chunk = self.chunks[int(index)]
            dense_hits.append(
                RetrievedChunk(
                    chunk.chunk_id, chunk.title, chunk.text, rank, float(score),
                    chunk.source_file, chunk.textbook_name, "dense",
                )
            )
        candidates = {chunk.chunk_id: chunk for chunk in bm25_hits + dense_hits}
        bm25_ranks = {chunk.chunk_id: chunk.rank for chunk in bm25_hits}
        dense_ranks = {chunk.chunk_id: chunk.rank for chunk in dense_hits}

        bm25_weight, dense_weight = weights

        def score(chunk_id: str) -> float:
            return (
                bm25_weight / (60 + bm25_ranks[chunk_id]) if chunk_id in bm25_ranks else 0.0
            ) + (
                dense_weight / (60 + dense_ranks[chunk_id]) if chunk_id in dense_ranks else 0.0
            )

        ranked = sorted(candidates.values(), key=lambda item: (-score(item.chunk_id), item.chunk_id))
        return [
            RetrievedChunk(
                item.chunk_id, item.title, item.text, rank, score(item.chunk_id),
                item.source_file, item.textbook_name, f"hybrid_rrf_{bm25_weight:g}_{dense_weight:g}",
            )
            for rank, item in enumerate(ranked[:top_k], start=1)
        ]

    def _corrective_retrieve(
        self, question: str, current_chunks: list[RetrievedChunk], call_limit: int
    ) -> tuple[list[RetrievedChunk], int]:
        grade = self.corrective_pipeline.grade_evidence(question, current_chunks)
        if call_limit < 1 or not grade.missing_entities:
            return current_chunks, 0
        revised_query = self.corrective_pipeline.reformulate_query(question, grade.missing_entities)
        retry = self.hybrid_search(revised_query, top_k=self.top_k)
        unique = {item.chunk_id: item for item in current_chunks + retry}
        return list(unique.values())[: self.top_k], 1

    def run(self, system: str, question: str) -> SystemRun:
        if system == "iterative":
            retrieval = self.iterative_retriever.retrieve(question, rounds=3, top_k=self.top_k)
            response = run_subjective_question(
                question, method="hybrid", retrieved=retrieval.final_chunks,
                client=self.generator, model=self.generator_model, hybrid_threshold=0.005,
            )
            return SystemRun(response, retrieval.final_chunks, {
                "rounds_executed": retrieval.rounds_executed,
                "all_queries": retrieval.all_queries,
            })
        if system == "corrective":
            response, corrective_audit = self.corrective_pipeline.run(
                question, top_k=self.top_k, model_name=self.generator_model,
            )
            return SystemRun(
                response, _chunks_from_results(response.retrieval_results, "corrective"), corrective_audit.as_dict()
            )
        if system == "hierarchical":
            candidates = (
                self.pool_search(question, top_k=RERANK_POOL)
                if self.reranker is not None
                else self.hybrid_search(question, top_k=100)
            )
            textbook_scores: Counter[str] = Counter()
            for rank, candidate in enumerate(candidates, start=1):
                textbook_scores[candidate.textbook_name] += 1 / rank
            selected_textbooks = {name for name, _ in textbook_scores.most_common(2)}
            selected_candidates = [
                c for c in candidates if c.textbook_name in selected_textbooks
            ]
            retrieved = (
                self.rerank(question, selected_candidates, self.top_k)
                if self.reranker is not None
                else selected_candidates[: self.top_k]
            )
            response = run_subjective_question(
                question, method="hybrid", retrieved=retrieved,
                client=self.generator, model=self.generator_model, hybrid_threshold=0.005,
            )
            return SystemRun(response, retrieved, {
                "hierarchy": "textbook parent nodes over 18 source textbooks",
                "selected_textbooks": sorted(selected_textbooks),
                "candidate_pool": len(candidates),
                "reranker": self.reranker_model,
            })
        if system == "controller":
            result = self.controller.answer(
                question, client=self.generator, model=self.generator_model, top_k=self.top_k,
            )
            return SystemRun(
                result.response, _chunks_from_results(result.response.retrieval_results, "controller"), {
                    "route": result.route,
                    "route_reason": result.reason,
                    "retrieval_calls": result.retrieval_calls,
                },
            )
        raise ValueError(f"Unknown system: {system}")
