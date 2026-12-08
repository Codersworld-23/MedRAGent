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

import faiss
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bm25 import RetrievedChunk
from src.controller import RetrievalController
from src.corrective import CorrectiveRAGPipeline
from src.embeddings import OllamaEmbeddingClient
from src.iterative import IterativeRetriever
from src.llm_only import OllamaClient
from src.subjective import run_subjective_question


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

    metadata = json.loads(args.dense_metadata.read_text(encoding="utf-8"))
    if metadata.get("backend") != "ollama":
        raise ValueError(f"Unsupported dense embedding backend: {metadata.get('backend')}")
    if metadata.get("model_name") != "nomic-embed-text:latest":
        raise ValueError("Dense embedding model differs from the frozen benchmark index")
    generator = OllamaClient(args.generator_model, args.base_url, temperature=0.2)
    corrective_pipeline = CorrectiveRAGPipeline(
        bm25_path=args.bm25_index,
        faiss_path=args.dense_index,
        metadata_path=args.dense_metadata,
        embedding_base_url=args.base_url,
        llm_client=generator,
        bm25_weight=0.3,
        dense_weight=0.7,
    )
    bm25 = corrective_pipeline.bm25
    chunks = bm25.chunks
    dense_index = corrective_pipeline.faiss_index
    embedder = corrective_pipeline.embedding_model
    if not isinstance(embedder, OllamaEmbeddingClient):
        raise ValueError("The frozen dense index requires an Ollama embedding client")
    if len(chunks) != metadata.get("total_chunks"):
        raise ValueError("Persisted BM25 index does not match the full textbook corpus")

    def hybrid_search(query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        bm25_hits = bm25.retrieve(query, top_k=top_k)
        vector = np.asarray(embedder.embed([query]), dtype=np.float32)
        if vector.shape != (1, dense_index.d):
            raise ValueError("Query embedding dimension does not match dense index")
        faiss.normalize_L2(vector)
        scores, indices = dense_index.search(vector, min(top_k, len(chunks)))
        dense_hits = []
        for rank, (index, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if index < 0:
                continue
            chunk = chunks[int(index)]
            dense_hits.append(
                RetrievedChunk(
                    chunk.chunk_id,
                    chunk.title,
                    chunk.text,
                    rank,
                    float(score),
                    chunk.source_file,
                    chunk.textbook_name,
                    "dense",
                )
            )
        candidates = {chunk.chunk_id: chunk for chunk in bm25_hits + dense_hits}
        bm25_ranks = {chunk.chunk_id: chunk.rank for chunk in bm25_hits}
        dense_ranks = {chunk.chunk_id: chunk.rank for chunk in dense_hits}

        def score(chunk_id: str) -> float:
            return (
                0.3 / (60 + bm25_ranks[chunk_id]) if chunk_id in bm25_ranks else 0.0
            ) + (
                0.7 / (60 + dense_ranks[chunk_id]) if chunk_id in dense_ranks else 0.0
            )

        ranked = sorted(candidates.values(), key=lambda item: (-score(item.chunk_id), item.chunk_id))
        return [
            RetrievedChunk(
                item.chunk_id,
                item.title,
                item.text,
                rank,
                score(item.chunk_id),
                item.source_file,
                item.textbook_name,
                "hybrid_rrf_0.3_0.7",
            )
            for rank, item in enumerate(ranked[:top_k], start=1)
        ]

    iterative_retriever = IterativeRetriever(hybrid_search)

    def corrective_retrieve(
        question: str, current_chunks: list[RetrievedChunk], call_limit: int
    ) -> tuple[list[RetrievedChunk], int]:
        grade = corrective_pipeline.grade_evidence(question, current_chunks)
        if call_limit < 1 or not grade.missing_entities:
            return current_chunks, 0
        revised_query = corrective_pipeline.reformulate_query(
            question, grade.missing_entities
        )
        retry = hybrid_search(revised_query, top_k=args.top_k)
        unique = {item.chunk_id: item for item in current_chunks + retry}
        return list(unique.values())[: args.top_k], 1

    controller = RetrievalController(
        hybrid_search,
        iterative=iterative_retriever,
        corrective=corrective_retrieve,
        evidence_grader=lambda question, evidence: (
            corrective_pipeline.grade_evidence(question, evidence).status
        ),
        call_budget=4,
        hybrid_threshold=0.005,
    )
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
                audit: dict[str, Any] | None = None

                if system == "iterative":
                    retrieval = iterative_retriever.retrieve(
                        question, rounds=3, top_k=args.top_k
                    )
                    retrieved = retrieval.final_chunks
                    response = run_subjective_question(
                        question,
                        method="hybrid",
                        retrieved=retrieved,
                        client=generator,
                        model=args.generator_model,
                        hybrid_threshold=0.005,
                    )
                    audit = {
                        "rounds_executed": retrieval.rounds_executed,
                        "all_queries": retrieval.all_queries,
                    }
                elif system == "corrective":
                    response, corrective_audit = corrective_pipeline.run(
                        question,
                        top_k=args.top_k,
                        model_name=args.generator_model,
                    )
                    retrieved = [
                        RetrievedChunk(
                            chunk_id=result["chunk_id"],
                            title=result["title"],
                            text=result["text"],
                            rank=result["rank"],
                            score=result["score"],
                            source_file=result.get("source_file", ""),
                            textbook_name=result.get("textbook_name", ""),
                            retrieval_method=result.get("retrieval_method", "corrective"),
                        )
                        for result in response.retrieval_results
                    ]
                    audit = corrective_audit.as_dict()
                elif system == "hierarchical":
                    candidates = hybrid_search(question, top_k=100)
                    textbook_scores: Counter[str] = Counter()
                    for rank, candidate in enumerate(candidates, start=1):
                        textbook_scores[candidate.textbook_name] += 1 / rank
                    selected_textbooks = {
                        name for name, _ in textbook_scores.most_common(2)
                    }
                    retrieved = [
                        candidate
                        for candidate in candidates
                        if candidate.textbook_name in selected_textbooks
                    ][: args.top_k]
                    response = run_subjective_question(
                        question,
                        method="hybrid",
                        retrieved=retrieved,
                        client=generator,
                        model=args.generator_model,
                        hybrid_threshold=0.005,
                    )
                    audit = {
                        "hierarchy": "textbook parent nodes over 18 source textbooks",
                        "selected_textbooks": sorted(selected_textbooks),
                        "candidate_pool": len(candidates),
                    }
                else:
                    controller_result = controller.answer(
                        question,
                        client=generator,
                        model=args.generator_model,
                        top_k=args.top_k,
                    )
                    response = controller_result.response
                    retrieved = [
                        RetrievedChunk(
                            chunk_id=result["chunk_id"],
                            title=result["title"],
                            text=result["text"],
                            rank=result["rank"],
                            score=result["score"],
                            source_file=result.get("source_file", ""),
                            textbook_name=result.get("textbook_name", ""),
                            retrieval_method=result.get("retrieval_method", "controller"),
                        )
                        for result in response.retrieval_results
                    ]
                    audit = {
                        "route": controller_result.route,
                        "route_reason": controller_result.reason,
                        "retrieval_calls": controller_result.retrieval_calls,
                    }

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
        "embedding_model": metadata["model_name"],
        "top_k": args.top_k,
        "systems": summaries,
        "methodology": {
            "hybrid_fusion": "RRF with BM25 weight 0.3, dense weight 0.7, k=60",
            "controller_budget": (
                "Four retrieval operations maximum per question; evidence grading and "
                "final answer generation requests are separate model calls."
            ),
            "hierarchical": (
                "Two-level textbook hierarchy: retrieve 100 hybrid candidates, "
                "rank textbook parents by reciprocal candidate rank, then retain "
                "top-k chunks from the two leading textbooks. This is distinct "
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
