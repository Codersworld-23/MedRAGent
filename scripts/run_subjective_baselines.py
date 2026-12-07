"""Run LLM-only, BM25, dense, and hybrid RAG on a subjective JSONL benchmark.

The benchmark must use `expected_doc_ids` (or `supporting_chunk_ids`) for gold
textbook evidence. Outputs are resumable JSONL files with one row per question.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import faiss
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from medragent.bm25 import BM25Retriever, RetrievedChunk
from medragent.data import TextChunk, load_full_textbook_chunks
from medragent.llm_only import OllamaClient
from medragent.subjective import run_subjective_question
from src.embeddings import OllamaEmbeddingClient


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def token_f1(prediction: str, reference: str) -> float | None:
    pred = Counter(re.findall(r"[a-z0-9]+", prediction.lower()))
    gold = Counter(re.findall(r"[a-z0-9]+", reference.lower()))
    overlap = sum((pred & gold).values())
    if not pred or not gold:
        return None
    precision, recall = overlap / sum(pred.values()), overlap / sum(gold.values())
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def evidence_ids(record: dict[str, Any]) -> list[str]:
    value = record.get("expected_doc_ids", record.get("supporting_chunk_ids", []))
    return [str(item) for item in value] if isinstance(value, list) else []


def retrieval_metrics(retrieved: list[str], gold: list[str]) -> dict[str, float | None]:
    if not gold:
        return {"hit": None, "recall": None, "mrr": None, "ndcg": None}
    gold_set = set(gold)
    ranks = [i for i, item in enumerate(retrieved, start=1) if item in gold_set]
    dcg = sum(1 / math.log2(rank + 1) for rank in ranks)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(gold_set), len(retrieved)) + 1))
    return {
        "hit": float(bool(ranks)),
        "recall": len(set(retrieved) & gold_set) / len(gold_set),
        "precision": len(set(retrieved) & gold_set) / len(set(retrieved)) if retrieved else 0.0,
        "mrr": 1 / ranks[0] if ranks else 0.0,
        "ndcg": dcg / idcg if idcg else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "datasets" / "subjective" / "textbook_subjective_benchmark_v1.jsonl")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "experiments" / "results" / "subjective_baseline")
    parser.add_argument("--chunk-dir", type=Path, default=PROJECT_ROOT / "datasets" / "MedRAG" / "chunk")
    parser.add_argument("--chunk-jsonl", type=Path, help="Optional normalized chunk-variant JSONL")
    parser.add_argument("--bm25-index", type=Path, default=PROJECT_ROOT / "indexes" / "full_textbooks" / "bm25_full_textbooks.pkl")
    parser.add_argument("--dense-index", type=Path, default=PROJECT_ROOT / "indexes" / "full_textbooks_dense" / "dense_full_textbooks.faiss")
    parser.add_argument("--dense-metadata", type=Path, default=PROJECT_ROOT / "indexes" / "full_textbooks_dense" / "dense_index_metadata.json")
    parser.add_argument("--generator-model", default="llama3.2:latest")
    parser.add_argument("--embedding-model", default="nomic-embed-text:latest")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--context-chars", type=int, default=9000)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--methods", nargs="+", choices=["llm_only", "bm25", "dense", "hybrid"], default=["llm_only", "bm25", "dense", "hybrid"])
    args = parser.parse_args()
    if args.top_k <= 0 or args.context_chars <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("top-k, context chars, and optional limit must be positive")

    questions = load_jsonl(args.input)
    if args.limit is not None:
        questions = questions[: args.limit]
    if not questions:
        raise ValueError("benchmark has no questions")
    if args.chunk_jsonl:
        chunks = []
        with args.chunk_jsonl.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                chunks.append(TextChunk(
                    chunk_id=item["chunk_id"], title=item.get("textbook_name", ""),
                    text=item["text"], source_file=item.get("source_file", ""),
                    metadata={"variant": item.get("variant"), "parent_id": item.get("parent_id")},
                    textbook_name=item.get("textbook_name", ""),
                ))
    else:
        chunks = load_full_textbook_chunks(args.chunk_dir)
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    bm25 = None
    if any(method in args.methods for method in ("bm25", "hybrid")):
        if args.bm25_index.exists():
            with args.bm25_index.open("rb") as handle:
                bm25 = pickle.load(handle)
            if not isinstance(bm25, BM25Retriever) or len(bm25.chunks) != len(chunks):
                raise ValueError("Persisted BM25 index does not match the full corpus")
        else:
            bm25 = BM25Retriever(chunks)

    dense_index = None
    dense_model = None
    dense_metadata: dict[str, Any] = {}
    if any(method in args.methods for method in ("dense", "hybrid")):
        if not args.dense_index.exists() or not args.dense_metadata.exists():
            raise FileNotFoundError("Build and verify the full-corpus dense index first")
        dense_metadata = json.loads(args.dense_metadata.read_text(encoding="utf-8"))
        if dense_metadata.get("total_chunks") != len(chunks):
            raise ValueError("Dense index metadata does not match textbook corpus")
        if dense_metadata.get("model_name") != args.embedding_model:
            raise ValueError("--embedding-model must match dense index metadata")
        dense_index = faiss.read_index(str(args.dense_index))
        if dense_index.ntotal != len(chunks):
            raise ValueError("Dense FAISS vector count does not match corpus")
        if dense_metadata.get("backend") == "ollama":
            dense_model = OllamaEmbeddingClient(args.embedding_model, args.base_url)
        elif dense_metadata.get("backend") == "sentence-transformers":
            from sentence_transformers import SentenceTransformer
            dense_model = SentenceTransformer(args.embedding_model, device="cpu")
        else:
            raise ValueError(f"Unsupported dense embedding backend: {dense_metadata.get('backend')}")

    generation_client = OllamaClient(args.generator_model, args.base_url, args.temperature, 300)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_question: dict[str, dict[str, Any]] = {}

    for method in args.methods:
        output_path = args.output_dir / f"{method}.jsonl"
        existing = load_jsonl(output_path) if output_path.exists() else []
        completed = {row["question_id"] for row in existing}
        output_rows = list(existing)
        with output_path.open("a", encoding="utf-8", newline="\n") as handle:
            for position, item in enumerate(questions, start=1):
                question_id = item.get("question_id") or item.get("id")
                question = item.get("question") or item.get("body")
                if not isinstance(question_id, str) or not isinstance(question, str) or not question.strip():
                    raise ValueError(f"Benchmark row {position} needs question_id and question")
                if question_id in completed:
                    continue
                gold_ids = evidence_ids(item)
                retrieved: list[RetrievedChunk] = []
                started = time.perf_counter()
                if method in {"bm25", "hybrid"}:
                    bm25_results = bm25.retrieve(question, args.top_k) if bm25 else []
                else:
                    bm25_results = []
                dense_results: list[RetrievedChunk] = []
                if method in {"dense", "hybrid"}:
                    if isinstance(dense_model, OllamaEmbeddingClient):
                        vector = np.asarray(dense_model.embed([question]), dtype=np.float32)
                    else:
                        vector = np.asarray(dense_model.encode([question], convert_to_numpy=True, normalize_embeddings=False), dtype=np.float32)
                    faiss.normalize_L2(vector)
                    scores, indices = dense_index.search(vector, min(args.top_k, len(chunks)))
                    for rank, (index, score) in enumerate(zip(indices[0], scores[0]), start=1):
                        chunk = chunks[int(index)]
                        dense_results.append(RetrievedChunk(chunk.chunk_id, chunk.title, chunk.text, rank, float(score), chunk.source_file, chunk.textbook_name, "dense"))
                if method == "bm25":
                    retrieved = bm25_results
                elif method == "dense":
                    retrieved = dense_results
                elif method == "hybrid":
                    all_candidates = {chunk.chunk_id: chunk for chunk in bm25_results + dense_results}
                    bm25_ranks = {chunk.chunk_id: chunk.rank for chunk in bm25_results}
                    dense_ranks = {chunk.chunk_id: chunk.rank for chunk in dense_results}
                    ranked = sorted(
                        all_candidates.values(),
                        key=lambda chunk: (
                            -((1 / (60 + bm25_ranks[chunk.chunk_id]) if chunk.chunk_id in bm25_ranks else 0)
                              + (1 / (60 + dense_ranks[chunk.chunk_id]) if chunk.chunk_id in dense_ranks else 0)),
                            chunk.chunk_id,
                        ),
                    )[: args.top_k]
                    retrieved = [RetrievedChunk(chunk.chunk_id, chunk.title, chunk.text, rank, (1 / (60 + bm25_ranks[chunk.chunk_id]) if chunk.chunk_id in bm25_ranks else 0) + (1 / (60 + dense_ranks[chunk.chunk_id]) if chunk.chunk_id in dense_ranks else 0), chunk.source_file, chunk.textbook_name, "hybrid_rrf") for rank, chunk in enumerate(ranked, start=1)]

                if method == "llm_only":
                    prompt = (
                        "Answer the user's open-ended medical knowledge question using your general knowledge. "
                        "This is an educational benchmark, not a patient-specific diagnosis. Keep the answer concise.\n\n"
                        f"Question: {question.strip()}\n\nAnswer:"
                    )
                    error = None
                    try:
                        answer = generation_client.generate(prompt).strip()
                    except (OSError, RuntimeError, ValueError) as exc:
                        answer = ""
                        error = f"{type(exc).__name__}: {exc}"
                    result = {
                        "question_id": question_id,
                        "system_name": "llm_only",
                        "question": question,
                        "answer": answer,
                        "reference_answer": item.get("reference_answer", ""),
                        "evidence_status": "unsupported",
                        "citations": [],
                        "retrieved_chunk_ids": [],
                        "retrieval_results": [],
                        "expected_doc_ids": gold_ids,
                        "expected_abstention": bool(item.get("expected_abstention", not gold_ids)),
                        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                        "model": args.generator_model,
                        "error": error,
                    }
                else:
                    char_budget = args.context_chars
                    bounded: list[RetrievedChunk] = []
                    for chunk in retrieved:
                        if char_budget <= 0:
                            break
                        text = chunk.text[:char_budget]
                        char_budget -= len(text)
                        bounded.append(RetrievedChunk(chunk.chunk_id, chunk.title, text, chunk.rank, chunk.score, chunk.source_file, chunk.textbook_name, chunk.retrieval_method))
                    response = run_subjective_question(
                        question,
                        method="hybrid" if method == "hybrid" else method,
                        retrieved=bounded,
                        client=generation_client,
                        model=args.generator_model,
                    )
                    result = {
                        "question_id": question_id,
                        "system_name": f"{method}_rag",
                        "question": question,
                        "answer": response.answer,
                        "reference_answer": item.get("reference_answer", ""),
                        "evidence_status": response.evidence_status,
                        "citations": response.citations,
                        "retrieved_chunk_ids": response.retrieved_chunk_ids,
                        "retrieval_results": response.retrieval_results,
                        "expected_doc_ids": gold_ids,
                        "expected_abstention": bool(item.get("expected_abstention", not gold_ids)),
                        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                        "model": args.generator_model,
                        "error": response.error,
                    }
                result["reference_token_f1"] = token_f1(result["answer"], result["reference_answer"])
                result["token_usage"] = dict(generation_client.last_usage)
                result["retrieval_metrics_at_k"] = retrieval_metrics(result["retrieved_chunk_ids"], gold_ids)
                result["candidate_recall"] = (
                    len(set(result["retrieved_chunk_ids"]) & set(gold_ids)) / len(gold_ids)
                    if gold_ids else None
                )
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                output_rows.append(result)
                completed.add(question_id)
                print(f"{method}: {len(completed)}/{len(questions)}", flush=True)
        per_question[method] = {row["question_id"]: row for row in output_rows}

    report: dict[str, Any] = {
        "benchmark": str(args.input),
        "question_count": len(questions),
        "generator_model": args.generator_model,
        "embedding_model": dense_metadata.get("model_name"),
        "top_k": args.top_k,
        "context_chars": args.context_chars,
        "temperature": args.temperature,
        "systems": {},
        "evaluation_note": "Reference token F1 is lexical diagnostic only; generated-answer clinical quality is not established by it.",
    }
    for method in args.methods:
        rows = list(per_question[method].values())
        labeled = [row for row in rows if row["retrieval_metrics_at_k"]["hit"] is not None]
        abstention_controls = [row for row in rows if row["expected_abstention"]]
        correct_abstentions = sum(row["evidence_status"] == "abstained" for row in abstention_controls)
        report["systems"][method] = {
            "rows": len(rows),
            "errors": sum(bool(row.get("error")) for row in rows),
            "answer_coverage": sum(bool(row["answer"]) for row in rows) / len(rows) if rows else 0.0,
            "mean_latency_ms": round(sum(row["latency_ms"] for row in rows) / len(rows), 3) if rows else None,
            "citation_presence": sum(bool(row["citations"]) for row in rows) / len(rows) if rows else 0.0,
            "mean_reference_token_f1": round(sum(row["reference_token_f1"] or 0 for row in rows) / len(rows), 4) if rows else None,
            "retrieval_labeled_questions": len(labeled),
            "hit_rate": round(sum(row["retrieval_metrics_at_k"]["hit"] or 0 for row in labeled) / len(labeled), 4) if labeled else None,
            "recall_at_k": round(sum(row["retrieval_metrics_at_k"]["recall"] or 0 for row in labeled) / len(labeled), 4) if labeled else None,
            "precision_at_k": (
                round(sum(
                    len(set(row["retrieved_chunk_ids"]) & set(row["expected_doc_ids"])) / len(set(row["retrieved_chunk_ids"]))
                    for row in labeled if row["retrieved_chunk_ids"]
                ) / sum(bool(row["retrieved_chunk_ids"]) for row in labeled), 4)
                if method != "llm_only" and any(row["retrieved_chunk_ids"] for row in labeled) else None
            ),
            "mrr": round(sum(row["retrieval_metrics_at_k"]["mrr"] or 0 for row in labeled) / len(labeled), 4) if labeled else None,
            "ndcg_at_k": round(sum(row["retrieval_metrics_at_k"]["ndcg"] or 0 for row in labeled) / len(labeled), 4) if labeled else None,
            "abstention_rate": round(sum(row["evidence_status"] == "abstained" for row in rows) / len(rows), 4) if rows else None,
            "correct_abstention_rate": round(correct_abstentions / len(abstention_controls), 4) if abstention_controls else None,
            "overanswering_rate_on_controls": round((len(abstention_controls) - correct_abstentions) / len(abstention_controls), 4) if abstention_controls else None,
        }
    report_path = args.output_dir / "common_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "systems": report["systems"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
