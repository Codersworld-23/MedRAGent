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
    })


def _chunk_summary(chunks: list[Any], limit: int = 3) -> str:
    return " · ".join(f"{c.chunk_id} [{c.textbook_name}]" for c in chunks[:limit]) or "no passages"


def _pipeline_logs(system: str, question: str, run: Any) -> Generator[str, None, None]:
    audit = run.audit or {}
    if system == "controller":
        route = audit.get("route")
        explain = {
            "hybrid": "single hybrid retrieval was enough",
            "iterative": "multi-round iterative retrieval for a multi-hop question",
            "corrective": "evidence was weak, so the corrective loop re-queried",
            "abstain": "evidence was insufficient, so the agent abstained",
        }.get(route, "")
        yield _log(3, "Route Taken", f"Route = {route} ({explain}).", f"Reason: {audit.get('route_reason')}")
        yield _log(4, "Budget Used", f"{audit.get('retrieval_calls')} of 4 retrieval calls used.",
                   _chunk_summary(run.retrieved))
    elif system == "corrective":
        grade = audit.get("original_grade") or {}
        yield _log(3, "Initial Retrieval", f"Hybrid RRF retrieved {len(audit.get('original_retrieved_ids') or [])} chunks.",
                   ", ".join((audit.get("original_retrieved_ids") or [])[:3]))
        yield _log(4, "Evidence Grade", f"Grade = {grade.get('status')} (confidence {grade.get('confidence')}).",
                   grade.get("reason", ""))
        if audit.get("correction_triggered"):
            yield _log(5, "Corrective Re-query", f"Query rewritten: {audit.get('corrected_query')}",
                       audit.get("correction_reason") or "")
        else:
            yield _log(5, "Corrective Re-query", "No correction needed.")
    elif system == "iterative":
        queries = audit.get("all_queries") or []
        yield _log(3, "Iterative Retrieval", f"{audit.get('rounds_executed')} rounds, {len(queries)} queries.",
                   " | ".join(queries[:4]))
        yield _log(4, "Fused Evidence", f"Kept {len(run.retrieved)} passages.", _chunk_summary(run.retrieved))
    elif system == "hierarchical":
        yield _log(3, "Textbook Selection",
                   f"Scored {audit.get('candidate_pool')} candidates by source textbook.",
                   "Selected: " + ", ".join(audit.get("selected_textbooks") or []))
        yield _log(4, "Leaf Retrieval", f"Kept {len(run.retrieved)} passages from the selected textbooks.",
                   _chunk_summary(run.retrieved))
    else:
        yield _log(3, "Hybrid Retrieval", f"BM25 0.3 + dense 0.7 RRF retrieved {len(run.retrieved)} passages.",
                   _chunk_summary(run.retrieved))


def _run_hybrid(systems: Any, question: str) -> Any:
    from src.subjective import run_subjective_question
    from src.systems import SystemRun

    retrieved = systems.hybrid_search(question, top_k=systems.top_k)
    response = run_subjective_question(
        question, method="hybrid", retrieved=retrieved, client=systems.generator,
        model=systems.generator_model, hybrid_threshold=0.005,
    )
    return SystemRun(response, retrieved, None)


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

    if system == "controller":
        from src.controller import RetrievalController

        intent, reason = RetrievalController.classify(question)
        yield _log(1, "Agent: Classify Intent", f"Intent = {intent}.", reason)
    else:
        yield _log(1, "Strategy", f"{strategy} over all 18 textbooks.")
    yield _log(2, "Retrieve", "Embedding the query (nomic-embed-text, 768-d) and searching BM25 + FAISS...")

    if not _query_lock.acquire(blocking=False):
        yield _log(2, "Queued", "Another question is running; waiting for the generator...")
        _query_lock.acquire()
    try:
        run = _run_hybrid(_systems, question) if system == "hybrid" else _systems.run(system, question)
    except Exception as exc:
        yield _sse_event("error", {"message": f"{type(exc).__name__}: {exc}"})
        return
    finally:
        _query_lock.release()

    yield from _pipeline_logs(system, question, run)

    response = run.response
    answer, status, citations = response.answer, response.evidence_status, list(response.citations)
    limitations, abstention_reason = response.limitations, response.abstention_reason
    verification = None
    if req.high_safety and status != "abstained":
        result = _get_verifier().verify(answer, [c.text for c in run.retrieved])
        verification = {"kept": result.kept, "dropped": result.dropped, "scores": result.scores}
        yield _log(5, "Fact-check", f"Kept {len(result.kept)} of {len(result.kept) + len(result.dropped)} sentences "
                   "supported by the passages.", " | ".join(f"removed: {s}" for s in result.dropped)[:400])
        if result.kept:
            answer = result.answer
        else:
            answer, status, citations = DECLINE_TEXT, "abstained", []
            abstention_reason = "No answer sentence was supported by the retrieved passages (high-safety mode)."
            limitations = "High-safety mode removed every unsupported sentence."
    chunks = [
        {
            "chunk_id": c.chunk_id,
            "textbook_name": c.textbook_name,
            "title": c.title,
            "score": c.score,
            "text": c.text,
        }
        for c in run.retrieved
    ]
    total_ms = round((time.perf_counter() - t_start) * 1000, 1)
    books_used = sorted({c["textbook_name"] for c in chunks if c["chunk_id"] in citations})
    abstained = status == "abstained"
    yield _log(6, "Abstained" if abstained else "Answer Grounded",
               f"Finished in {total_ms / 1000:.1f} s · status {status}",
               f"Cited: {', '.join(citations) or 'none'}")
    yield _sse_event("result", {
        "answer": answer,
        "evidence_status": status,
        "citations": citations,
        "limitations": limitations,
        "abstention_reason": abstention_reason,
        "audit": run.audit,
        "verification": verification,
        "high_safety": req.high_safety,
        "chunks": chunks,
        "latency_ms": total_ms,
        "books_used": books_used,
        "strategy": strategy,
    })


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
