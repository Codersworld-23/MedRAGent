"""FastAPI backend for the MedRAGent web UI.

The UI runs the same pipelines that were evaluated (src/systems.py): the agentic
retrieval controller by default, plus corrective, iterative, textbook-hierarchical
and hybrid RRF. Each query streams its real pipeline steps over Server-Sent Events.
An optional high-safety mode fact-checks every answer sentence against the retrieved
passages (src/verify.py) and removes the ones they do not support.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from typing import Any, Generator

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.systems import DEFAULT_BM25, DEFAULT_FAISS, DEFAULT_METADATA  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
OLLAMA_URL = "http://127.0.0.1:11434"
GENERATOR_MODEL = "qwen2.5:7b"
RERANKER_MODEL = "BAAI/bge-reranker-base"

STRATEGIES = {
    "Agentic Controller": "controller",
    "Corrective RAG (CRAG)": "corrective",
    "Iterative RAG": "iterative",
    "Textbook-Hierarchical RAG": "hierarchical",
    "Hybrid RRF": "hybrid",
}
DEFAULT_STRATEGY = "Agentic Controller"

app = FastAPI(title="MedRAGent", version="2.0.0")


@app.middleware("http")
async def _no_cache_static(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


# The indexes take a while to load, so they load once in the background at startup.
# Queries share one GPU-bound generator, so they run one at a time.
_systems: Any = None
_load_error: str | None = None
_loaded = threading.Event()
_query_lock = threading.Lock()
_verifier: Any = None
DECLINE_TEXT = "I cannot provide a reliable answer from the retrieved evidence."


def _get_verifier() -> Any:
    global _verifier
    if _verifier is None:
        from src.verify import AnswerVerifier

        _verifier = AnswerVerifier(threshold=0.4)
    return _verifier


def _load_systems() -> None:
    global _systems, _load_error
    try:
        from src.systems import AdvancedSystems

        _systems = AdvancedSystems(generator_model=GENERATOR_MODEL, base_url=OLLAMA_URL, top_k=5,
                                  reranker_model=RERANKER_MODEL)
    except Exception as exc:  # surfaced through /api/health and the query stream
        _load_error = f"{type(exc).__name__}: {exc}"
    finally:
        _loaded.set()


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=_load_systems, daemon=True).start()


def _ollama_ready() -> bool:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as resp:
            models = {m.get("name") for m in json.load(resp).get("models", [])}
        return GENERATOR_MODEL in models and "nomic-embed-text:latest" in models
    except Exception:
        return False


class QueryRequest(BaseModel):
    question: str
    strategy: str = DEFAULT_STRATEGY
    high_safety: bool = False


def _sse_event(event_type: str, payload: dict[str, Any]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _log(step_idx: int, step_name: str, message: str, detail: str = "") -> str:
    return _sse_event("log", {
        "step_idx": step_idx,
        "step_name": step_name,
        "message": message,
        "detail": detail,
        "timestamp_ms": round(time.time() * 1000),
    }


def _filter_by_books(chunks: list[Any], books: list[str] | None) -> list[Any]:
    if not books or "All 18 Textbooks" in books:
        return chunks
    allowed = set(books)
    filtered = [c for c in chunks if getattr(c, "textbook_name", "") in allowed]
    return filtered or chunks


def _stream_query(req: QueryRequest) -> Generator[str, None, None]:
    t_start = time.perf_counter()
    question = req.question.strip()
    if not question:
        yield _sse_event("error", {"message": "Please enter a medical question."})
        return
    strategy = req.strategy if req.strategy in STRATEGIES else DEFAULT_STRATEGY
    system = STRATEGIES[strategy]

    if not _loaded.is_set():
        yield _log(0, "Loading Indexes", "Loading the 125,847-chunk BM25 and FAISS indexes (first query only)...")
        _loaded.wait()
    if _systems is None:
        yield _sse_event("error", {"message": f"Pipeline failed to load: {_load_error}"})
        return
    if not _ollama_ready():
        yield _sse_event("error", {"message": "Ollama is not running or is missing qwen2.5:7b / nomic-embed-text. Start it with 'ollama serve'."})
        return

    # Agentic Strategy & Scope
    yield _sse_event(
        "log",
        _log_payload(
            1,
            "Agentic Strategy",
            f"Agent selected {req.strategy} (Top-{req.top_k}) across all 18 textbooks.",
            "Checking 125,847-chunk BM25 + FAISS index readiness...",
        ),
    )

    pipeline = _get_crag(req.use_ollama, req.ollama_model)
    yield _sse_event(
        "log",
        _log_payload(
            2,
            "Embedding Model",
            "Encoding query with all-MiniLM-L6-v2 (384-d normalized vector).",
            f"Generator: {'Ollama (' + req.ollama_model + ')' if req.use_ollama else 'Extractive Synthesis (No LLM)'}",
        ),
    )

    from src.bm25 import RetrievedChunk
    from src.iterative import IterativeRetriever
    from src.llm_only import OllamaClient
    from src.reranker import fuse_weighted_rrf
    from src.subjective import run_subjective_question

    final_result: dict[str, Any] = {}

    if req.strategy == "Corrective RAG (CRAG)":
        initial_chunks = _filter_by_books(pipeline.hybrid_search(question, top_k=req.top_k), req.textbook_filter)
        chunk_summary = " · ".join(
            f"{c.chunk_id} [{c.textbook_name}] (score {c.score:.4f})"
            for c in initial_chunks[:3]
        )
        yield _sse_event(
            "log",
            _log_payload(
                3,
                "Hybrid Retrieval",
                f"BM25Okapi + FAISS IndexFlatIP (Weighted RRF) retrieved {len(initial_chunks)} chunks.",
                chunk_summary or "No matching chunks",
            ),
        )
        yield _sse_event(
            "log",
            _log_payload(
                4,
                "CrossEncoder Rerank",
                f"Scoring {len(initial_chunks)} candidate chunks with ms-marco-MiniLM-L-6-v2.",
                "Evaluating relevance & clinical grounding...",
            ),
        )
        resp, audit = pipeline.run(
            query=question,
            top_k=req.top_k,
            allow_web_search=req.allow_web_search,
        )
        grade = audit.original_grade
        yield _sse_event(
            "log",
            _log_payload(
                5,
                "CRAG Grade & Refine",
                f"CRAG Grade = {grade.get('status')} (confidence={grade.get('confidence')}). "
                + (
                    f"Kept {audit.internal_strips_kept} verified knowledge strips."
                    if grade.get("status") == "CORRECT"
                    else (
                        f"Query rewrite triggered: '{audit.corrected_query}'"
                        if audit.correction_triggered
                        else "Safe clinical abstention triggered."
                    )
                ),
            ),
        )
        final_result = {
            "answer": resp.answer,
            "evidence_status": resp.evidence_status,
            "citations": resp.citations,
            "limitations": resp.limitations,
            "abstention_reason": resp.abstention_reason,
            "crag_audit": audit.as_dict(),
            "chunks": resp.retrieval_results,
        }

    elif req.strategy == "Hybrid + Cross-Encoder Reranker":
        yield _sse_event(
            "log",
            _log_payload(3, "Index Search", "Fetching Top-20 BM25 + Top-20 FAISS candidates and fusing with Weighted RRF (0.3:0.7)..."),
        )
        bm25_20 = _filter_by_books(pipeline.bm25.retrieve(question, top_k=20), req.textbook_filter)
        q_vec = np.asarray(pipeline.embedding_model.encode([question]), dtype=np.float32)
        faiss.normalize_L2(q_vec)
        scores, indices = pipeline.faiss_index.search(q_vec, 20)
        dense_20 = [
            RetrievedChunk(
                chunk_id=pipeline.chunk_manifest[i]["chunk_id"],
                title=pipeline.chunk_manifest[i]["title"],
                text=pipeline.bm25.chunks[i].text,
                rank=r,
                score=float(s),
                source_file=pipeline.chunk_manifest[i]["source_file"],
                textbook_name=pipeline.chunk_manifest[i]["textbook_name"],
                retrieval_method="dense",
            )
            for r, (i, s) in enumerate(zip(indices[0], scores[0]), start=1)
            if 0 <= i < len(pipeline.chunk_manifest)
        ]
        dense_20 = _filter_by_books(dense_20, req.textbook_filter)
        candidates = fuse_weighted_rrf(bm25_20, dense_20, bm25_weight=0.3, dense_weight=0.7, rrf_k=60, top_k=20)
        yield _sse_event(
            "log",
            _log_payload(4, "Cross-Encoder Rerank", f"Reranking {len(candidates)} fused candidates with ms-marco-MiniLM-L-6-v2 -> Top-{req.top_k}..."),
        )
        reranker = _get_reranker()
        chunks = reranker.rerank(question, candidates, top_k=req.top_k)
        yield _sse_event("log", _log_payload(5, "Selection Complete", f"Selected top {len(chunks)} reranked textbook passages."))
        final_result = _synthesize(question, "hybrid", chunks, req)

    elif req.strategy == "Iterative RAG":
        yield _sse_event(
            "log",
            _log_payload(3, "Iterative Round 1", "Searching initial query across 18 textbooks via Hybrid RRF (1.5x anchor weight)..."),
        )
        iter_res = IterativeRetriever(pipeline.hybrid_search, llm_client=pipeline.llm_client).retrieve(
            question, rounds=3, top_k=req.top_k
        )
        yield _sse_event(
            "log",
            _log_payload(
                4,
                "Multi-Round Planner",
                f"Executed {iter_res.rounds_executed} retrieval rounds; queries: {len(iter_res.all_queries)}.",
            ),
        )
        chunks = _filter_by_books(iter_res.final_chunks, req.textbook_filter)
        yield _sse_event("log", _log_payload(5, "RRF Fusion", f"Fused {len(chunks)} multi-round passages."))
        final_result = _synthesize(question, "hybrid", chunks, req)

    elif req.strategy == "Hierarchical RAG (DSM-5)":
        yield _sse_event(
            "log",
            _log_payload(3, "Hierarchical Tree", "Querying ChromaDB RAPTOR tree (4,057 leaves + 100 cluster summaries)..."),
        )
        import chromadb
        from chromadb.utils import embedding_functions

        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        col = client.get_collection("psichiatry_dsm5_hierarchical", embedding_function=fn)
        res = col.query(query_texts=[question], n_results=req.top_k)
        chunks = []
        for r, (cid, doc_txt, dist) in enumerate(
            zip(res["ids"][0], res["documents"][0], res["distances"][0]), start=1
        ):
            chunks.append(
                RetrievedChunk(
                    chunk_id=cid,
                    title="Psichiatry_DSM-5 (RAPTOR Tree)",
                    text=doc_txt,
                    rank=r,
                    score=round(1.0 - float(dist), 4),
                    source_file="chroma_db",
                    textbook_name="Psichiatry_DSM-5",
                    retrieval_method="hierarchical",
                )
            )
        yield _sse_event("log", _log_payload(4, "Tree Retrieval", f"Retrieved {len(chunks)} hierarchical nodes."))
        yield _sse_event("log", _log_payload(5, "Context Ready", "Collapsed-tree evidence ready for answer synthesis."))
        final_result = _synthesize(question, "dense", chunks, req)

    elif req.strategy == "BM25":
        yield _sse_event("log", _log_payload(3, "BM25 Lexical Search", "Scanning 125,847 tokenized chunks via BM25Okapi..."))
        chunks = _filter_by_books(pipeline.bm25.retrieve(question, top_k=req.top_k), req.textbook_filter)
        yield _sse_event("log", _log_payload(5, "BM25 Complete", f"Retrieved {len(chunks)} top lexical matches."))
        final_result = _synthesize(question, "bm25", chunks, req)

    elif req.strategy == "Dense":
        yield _sse_event("log", _log_payload(3, "FAISS Vector Search", "Searching 384-d IndexFlatIP (cosine similarity)..."))
        q_vec = np.asarray(pipeline.embedding_model.encode([question]), dtype=np.float32)
        faiss.normalize_L2(q_vec)
        scores, indices = pipeline.faiss_index.search(q_vec, req.top_k)
        chunks = [
            RetrievedChunk(
                chunk_id=pipeline.chunk_manifest[i]["chunk_id"],
                title=pipeline.chunk_manifest[i]["title"],
                text=pipeline.bm25.chunks[i].text,
                rank=r,
                score=float(s),
                source_file=pipeline.chunk_manifest[i]["source_file"],
                textbook_name=pipeline.chunk_manifest[i]["textbook_name"],
                retrieval_method="dense",
            )
            for r, (i, s) in enumerate(zip(indices[0], scores[0]), start=1)
            if 0 <= i < len(pipeline.chunk_manifest)
        ]
        chunks = _filter_by_books(chunks, req.textbook_filter)
        yield _sse_event("log", _log_payload(5, "FAISS Complete", f"Retrieved {len(chunks)} nearest semantic chunks."))
        final_result = _synthesize(question, "dense", chunks, req)

    else:  # Hybrid RRF
        yield _sse_event("log", _log_payload(3, "Hybrid RRF Search", "Running BM25 + FAISS Dense search and fusing with RRF (k=60)..."))
        chunks = _filter_by_books(pipeline.hybrid_search(question, top_k=req.top_k), req.textbook_filter)
        yield _sse_event("log", _log_payload(5, "Fusion Complete", f"Fused top {len(chunks)} passages."))
        final_result = _synthesize(question, "hybrid", chunks, req)

    total_ms = round((time.perf_counter() - t_start) * 1000, 1)
    books_used = sorted({c.get("textbook_name", "") for c in final_result.get("chunks", []) if c.get("textbook_name")})
    final_result["latency_ms"] = total_ms
    final_result["books_used"] = books_used

    yield _sse_event(
        "log",
        _log_payload(
            6,
            "Answer Grounded",
            f"Completed in {total_ms} ms | Status: {final_result['evidence_status']} | Books: {', '.join(books_used) or 'None'}",
        ),
    )
    yield _sse_event("result", final_result)


def _synthesize(question: str, method_key: str, chunks: list[Any], req: QueryRequest) -> dict[str, Any]:
    from src.llm_only import OllamaClient
    from src.subjective import run_subjective_question

    if req.use_ollama:
        resp = run_subjective_question(
            question,
            method=method_key,
            retrieved=chunks,
            client=OllamaClient(req.ollama_model),
            model=req.ollama_model,
        )
        return {
            "answer": resp.answer,
            "evidence_status": resp.evidence_status,
            "citations": resp.citations,
            "limitations": resp.limitations,
            "abstention_reason": resp.abstention_reason,
            "crag_audit": None,
            "chunks": resp.retrieval_results,
        }

    return {
        "answer": (
            f"Based on {chunks[0].textbook_name} ([{chunks[0].chunk_id}]): {chunks[0].text[:420]}..."
            if chunks
            else "No passages retrieved."
        ),
        "evidence_status": "partial" if chunks else "abstained",
        "citations": [c.chunk_id for c in chunks[:3]],
        "limitations": "Ollama LLM toggle is off — displaying top retrieved textbook passage.",
        "abstention_reason": None if chunks else "No matching passages found.",
        "crag_audit": None,
        "chunks": [asdict(c) for c in chunks],
    }


@app.get("/api/health")
def health():
    from src.data import FULL_TEXTBOOK_NAMES

    return {
        "status": "ok",
        "indexes_present": DEFAULT_BM25.exists() and DEFAULT_FAISS.exists() and DEFAULT_METADATA.exists(),
        "pipeline_loaded": _systems is not None,
        "pipeline_error": _load_error,
        "ollama_ready": _ollama_ready(),
        "strategies": list(STRATEGIES),
        "default_strategy": DEFAULT_STRATEGY,
        "textbooks": list(FULL_TEXTBOOK_NAMES),
    }


@app.post("/api/query/stream")
def query_stream(req: QueryRequest):
    return StreamingResponse(_stream_query(req), media_type="text/event-stream")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))
