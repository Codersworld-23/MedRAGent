"""Step E.1: External validation of MedRAGent on PubMedQA (pqa_labeled)."""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_advanced_subjective import citation_faithfulness, token_f1
from src.bm25 import BM25Retriever, RetrievedChunk
from src.controller import RetrievalController


def extract_yes_no_maybe(text: str) -> str:
    """Extract normalized final decision ('yes', 'no', 'maybe') from model output."""
    lowered = text.strip().lower()
    match = re.search(r"\b(yes|no|maybe)\b", lowered)
    return match.group(1) if match else "maybe"


def macro_f1_decisions(golds: list[str], preds: list[str]) -> float:
    """Compute unweighted macro-F1 across yes/no/maybe labels."""
    labels = ("yes", "no", "maybe")
    scores: list[float] = []
    for label in labels:
        tp = sum(1 for g, p in zip(golds, preds) if g == label and p == label)
        fp = sum(1 for g, p in zip(golds, preds) if g != label and p == label)
        fn = sum(1 for g, p in zip(golds, preds) if g == label and p != label)
        denom = 2 * tp + fp + fn
        if tp + fn > 0:
            scores.append((2 * tp / denom) if denom else 0.0)
    return round(sum(scores) / len(scores), 4) if scores else 0.0


def build_bm25_answer(question: str, chunks: list[RetrievedChunk]) -> tuple[str, str]:
    """Deterministic extractive synthesis + yes/no/maybe heuristic when no LLM is active."""
    if not chunks:
        return "Insufficient evidence in the 18-textbook corpus.", "maybe"
    top_text = chunks[0].text.strip()
    snippet = top_text[:360].rsplit(" ", 1)[0] + ("..." if len(top_text) > 360 else "")
    lowered = " ".join(c.text.lower() for c in chunks[:3])
    neg_markers = ("contraindicated", "not recommended", "no evidence", "does not", "ineffective", "avoid")
    pos_markers = ("effective", "recommended", "first-line", "indicated", "associated with", "improves")
    neg_hits = sum(1 for m in neg_markers if m in lowered)
    pos_hits = sum(1 for m in pos_markers if m in lowered)
    decision = "no" if neg_hits > pos_hits else ("yes" if pos_hits > 0 else "maybe")
    return f"Based on textbook evidence ({chunks[0].textbook_name}): {snippet}", decision


def evaluate_pubmedqa(
    records: list[dict[str, Any]],
    bm25: BM25Retriever,
    *,
    top_k: int = 5,
    mode: str = "bm25",
    ollama_base_url: str = "http://127.0.0.1:11434",
    generator_model: str = "llama3.2:latest",
    bm25_path: Path | None = None,
    faiss_path: Path | None = None,
    metadata_path: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run external validation on PubMedQA records and return summary + per-row trace."""
    rows: list[dict[str, Any]] = []
    golds: list[str] = []
    preds: list[str] = []

    controller = None
    generator = None
    if mode == "frozen":
        from src.corrective import CorrectiveRAGPipeline
        from src.llm_only import OllamaClient
        import faiss
        import numpy as np

        generator = OllamaClient(generator_model, ollama_base_url, temperature=0.2)
        crag = CorrectiveRAGPipeline(
            bm25_path=bm25_path or (PROJECT_ROOT / "indexes" / "full_textbooks" / "bm25_full_textbooks.pkl"),
            faiss_path=faiss_path or (PROJECT_ROOT / "indexes" / "full_textbooks_dense" / "dense_full_textbooks.faiss"),
            metadata_path=metadata_path or (PROJECT_ROOT / "indexes" / "full_textbooks_dense" / "dense_index_metadata.json"),
            embedding_base_url=ollama_base_url,
            llm_client=generator,
        )
        embedder = crag.embedding_model
        dense_index = crag.faiss_index

        def hybrid_search(query: str, top_k: int = 5) -> list[RetrievedChunk]:
            bm25_hits = bm25.retrieve(query, top_k=top_k)
            vector = np.asarray(embedder.embed([query]), dtype=np.float32)
            faiss.normalize_L2(vector)
            scores, indices = dense_index.search(vector, top_k)
            dense_hits = [
                RetrievedChunk(
                    chunk_id=bm25.chunks[idx].chunk_id,
                    title=bm25.chunks[idx].title,
                    text=bm25.chunks[idx].text,
                    rank=rank,
                    score=float(score),
                    source_file=bm25.chunks[idx].source_file,
                    textbook_name=bm25.chunks[idx].textbook_name,
                    retrieval_method="dense",
                )
                for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1)
                if 0 <= idx < len(bm25.chunks)
            ]
            fused: dict[str, tuple[float, RetrievedChunk]] = {}
            for weight, hits in ((0.3, bm25_hits), (0.7, dense_hits)):
                for rank, chunk in enumerate(hits, start=1):
                    prev_score, prev_chunk = fused.get(chunk.chunk_id, (0.0, chunk))
                    fused[chunk.chunk_id] = (prev_score + weight / (60 + rank), prev_chunk)
            ordered = sorted(fused.values(), key=lambda item: item[0], reverse=True)[:top_k]
            return [chunk for _, chunk in ordered]

        controller = RetrievalController(hybrid_search=hybrid_search)

    for rec in records:
        t0 = time.perf_counter()
        question = rec["question"]
        gold_decision = str(rec["final_decision"]).strip().lower()
        long_answer = str(rec.get("long_answer", "")).strip()

        if mode == "frozen" and controller is not None and generator is not None:
            ctrl_res = controller.answer(question, client=generator, model=generator_model, top_k=top_k)
            resp = ctrl_res.response
            answer = resp.answer
            pred_decision = extract_yes_no_maybe(answer)
            citations = resp.citations
            evidence_status = resp.evidence_status
            route = ctrl_res.route
            chunks_dicts = resp.retrieval_results
        else:
            intent, _ = RetrievalController.classify(question)
            if intent == "out_of_scope":
                chunks = []
                answer = "Abstained: query classified as out-of-scope for medical textbooks."
                pred_decision = "maybe"
                evidence_status = "abstained"
            else:
                chunks = bm25.retrieve(question, top_k=top_k)
                answer, pred_decision = build_bm25_answer(question, chunks)
                evidence_status = "supported" if chunks and chunks[0].score > 0 else "abstained"
            citations = [c.chunk_id for c in chunks[:3]]
            route = intent
            chunks_dicts = [
                {
                    "chunk_id": c.chunk_id,
                    "textbook_name": c.textbook_name,
                    "score": c.score,
                    "text": c.text,
                }
                for c in chunks
            ]

        latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        faith = citation_faithfulness(answer, citations, chunks_dicts) if citations else 0.0
        f1 = token_f1(answer, long_answer) if long_answer else None
        golds.append(gold_decision)
        preds.append(pred_decision)

        rows.append(
            {
                "pubid": rec.get("pubid"),
                "question": question,
                "gold_decision": gold_decision,
                "pred_decision": pred_decision,
                "correct_decision": pred_decision == gold_decision,
                "route": route,
                "evidence_status": evidence_status,
                "citations": citations,
                "citation_faithfulness": round(faith, 4),
                "long_answer_token_f1": round(f1, 4) if f1 is not None else None,
                "latency_ms": latency_ms,
                "answer": answer,
            }
        )

    n = len(rows)
    summary = {
        "dataset": "qiaojin/PubMedQA (pqa_labeled)",
        "mode": mode,
        "rows": n,
        "top_k": top_k,
        "decision_accuracy": round(sum(r["correct_decision"] for r in rows) / n, 4) if n else 0.0,
        "decision_macro_f1": macro_f1_decisions(golds, preds),
        "gold_distribution": dict(Counter(golds)),
        "pred_distribution": dict(Counter(preds)),
        "abstention_rate": round(sum(r["evidence_status"] == "abstained" for r in rows) / n, 4) if n else 0.0,
        "mean_citation_faithfulness": round(sum(r["citation_faithfulness"] for r in rows) / n, 4) if n else 0.0,
        "mean_long_answer_token_f1": round(
            sum(r["long_answer_token_f1"] or 0.0 for r in rows) / n, 4
        )
        if n
        else 0.0,
        "mean_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 3) if n else 0.0,
    }
    return summary, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=100, help="Number of PubMedQA pqa_labeled items to evaluate")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mode", choices=("bm25", "frozen"), default="bm25")
    parser.add_argument(
        "--bm25-index",
        type=Path,
        default=PROJECT_ROOT / "indexes" / "full_textbooks" / "bm25_full_textbooks.pkl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "results" / "phase_e",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--generator-model", default="llama3.2:latest")
    args = parser.parse_args()

    from datasets import load_dataset

    split_spec = f"train[:{args.limit}]" if args.limit > 0 else "train"
    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split=split_spec)
    records = [dict(row) for row in ds]

    with args.bm25_index.open("rb") as handle:
        bm25 = pickle.load(handle)
    summary, rows = evaluate_pubmedqa(
        records,
        bm25,
        top_k=args.top_k,
        mode=args.mode,
        ollama_base_url=args.base_url,
        generator_model=args.generator_model,
        bm25_path=args.bm25_index,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / f"pubmedqa_{args.mode}_summary.json"
    rows_path = args.output_dir / f"pubmedqa_{args.mode}_rows.jsonl"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
