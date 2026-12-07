"""Simple Streamlit UI for MedRAGent (leaves backend connections in src/ untouched)."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BM25_PATH = ROOT / "indexes" / "full_textbooks" / "bm25_full_textbooks.pkl"
FAISS_PATH = ROOT / "indexes" / "full_textbooks_dense" / "dense_full_textbooks.faiss"
META_PATH = ROOT / "indexes" / "full_textbooks_dense" / "dense_index_metadata.json"

STRATEGIES = [
    "Corrective RAG (CRAG)",
    "Hybrid RRF",
    "Iterative RAG",
    "BM25",
    "Dense",
    "Hierarchical RAG (Unfinished - Pseudo)",
    "Agent Controller (Unfinished - Pseudo)",
]

PSEUDO_EXAMPLES: dict[str, dict[str, Any]] = {
    "Corrective RAG (CRAG)": {
        "answer": (
            "Biochemical screening uses plasma-free or 24-hour urinary fractionated metanephrines "
            "[InternalMed_Harrison_8812]. Preoperatively, alpha-blockade (phenoxybenzamine) must "
            "precede beta-blockade to prevent unopposed alpha-mediated vasoconstriction "
            "[Pharmacology_Katzung_3319]."
        ),
        "evidence_status": "supported",
        "citations": ["InternalMed_Harrison_8812", "Pharmacology_Katzung_3319"],
        "limitations": "Pseudo example shown (local indexes not loaded).",
        "crag_audit": {
            "original_grade": {
                "status": "AMBIGUOUS",
                "confidence": 0.52,
                "reason": "Missing preoperative pharmacology mechanism.",
                "missing_entities": ["alpha-blockade", "beta-blockade"],
            },
            "correction_triggered": True,
            "corrected_query": "pheochromocytoma alpha-blockade before beta-blockade phenoxybenzamine",
        },
        "chunks": [
            {
                "chunk_id": "InternalMed_Harrison_8812",
                "textbook_name": "InternalMed_Harrison",
                "score": 0.0295,
                "text": "Initial biochemical confirmation relies on plasma-free or 24-hour urinary metanephrines.",
            },
            {
                "chunk_id": "Pharmacology_Katzung_3319",
                "textbook_name": "Pharmacology_Katzung",
                "score": 0.0324,
                "text": "Phenoxybenzamine must be started before beta-blockers to avoid unopposed alpha-1 vasoconstriction.",
            },
        ],
    },
    "Hierarchical RAG (Unfinished - Pseudo)": {
        "answer": (
            "Major Depressive Disorder requires >=5 symptoms over 2 weeks including depressed mood "
            "or anhedonia [Psichiatry_DSM-5_summary_L2_14]."
        ),
        "evidence_status": "supported",
        "citations": ["Psichiatry_DSM-5_summary_L2_14"],
        "limitations": "Unfinished 18-textbook hierarchical module — pseudo preview only.",
        "crag_audit": None,
        "chunks": [
            {
                "chunk_id": "Psichiatry_DSM-5_summary_L2_14",
                "textbook_name": "Psichiatry_DSM-5",
                "score": 0.892,
                "text": "RAPTOR Level-2 cluster summary: >=5 of 9 symptoms for >=2 weeks with depressed mood or anhedonia.",
            }
        ],
    },
    "Agent Controller (Unfinished - Pseudo)": {
        "answer": (
            "Controller classified query as multi-part and routed to Corrective RAG within a 3-call budget."
        ),
        "evidence_status": "partial",
        "citations": ["InternalMed_Harrison_8812"],
        "limitations": "Unfinished Step D.5 controller router — pseudo preview only.",
        "crag_audit": None,
        "chunks": [
            {
                "chunk_id": "InternalMed_Harrison_8812",
                "textbook_name": "InternalMed_Harrison",
                "score": 0.0295,
                "text": "Route decision: complex query -> Corrective RAG (2/3 retrieval calls used).",
            }
        ],
    },
}


@st.cache_resource
def load_crag_pipeline(use_ollama: bool, ollama_model: str):
    from src.corrective import CorrectiveRAGPipeline
    from src.llm_only import OllamaClient

    llm = OllamaClient(model=ollama_model) if use_ollama else None
    return CorrectiveRAGPipeline(
        bm25_path=BM25_PATH,
        faiss_path=FAISS_PATH,
        metadata_path=META_PATH,
        llm_client=llm,
    )


def run_live(question: str, strategy: str, top_k: int, use_ollama: bool, ollama_model: str) -> dict[str, Any]:
    """Call existing src/ backend without modifying it."""
    from src.iterative import IterativeRetriever
    from src.llm_only import OllamaClient
    from src.subjective import run_subjective_question

    pipeline = load_crag_pipeline(use_ollama, ollama_model)

    if strategy == "Corrective RAG (CRAG)":
        resp, audit = pipeline.run(query=question, top_k=top_k)
        return {
            "answer": resp.answer,
            "evidence_status": resp.evidence_status,
            "citations": resp.citations,
            "limitations": resp.limitations,
            "crag_audit": audit.as_dict(),
            "chunks": resp.retrieval_results,
        }

    if strategy == "Iterative RAG":
        iter_res = IterativeRetriever(pipeline.hybrid_search, llm_client=pipeline.llm_client).retrieve(
            question, rounds=3, top_k=top_k
        )
        chunks = iter_res.final_chunks
        method_key = "hybrid"
    elif strategy == "BM25":
        chunks = pipeline.bm25.retrieve(question, top_k=top_k)
        method_key = "bm25"
    elif strategy == "Dense":
        import faiss
        import numpy as np
        from src.bm25 import RetrievedChunk

        q_vec = np.asarray(pipeline.embedding_model.encode([question]), dtype=np.float32)
        faiss.normalize_L2(q_vec)
        scores, indices = pipeline.faiss_index.search(q_vec, top_k)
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
        method_key = "dense"
    else:
        chunks = pipeline.hybrid_search(question, top_k=top_k)
        method_key = "hybrid"

    if use_ollama:
        resp = run_subjective_question(
            question, method=method_key, retrieved=chunks, client=OllamaClient(ollama_model), model=ollama_model
        )
        return {
            "answer": resp.answer,
            "evidence_status": resp.evidence_status,
            "citations": resp.citations,
            "limitations": resp.limitations,
            "crag_audit": None,
            "chunks": resp.retrieval_results,
        }

    return {
        "answer": chunks[0].text[:350] + "..." if chunks else "No passages retrieved.",
        "evidence_status": "partial" if chunks else "abstained",
        "citations": [c.chunk_id for c in chunks[:2]],
        "limitations": "Ollama disabled; showing top retrieved passage.",
        "crag_audit": None,
        "chunks": [asdict(c) for c in chunks],
    }


def main() -> None:
    st.set_page_config(page_title="MedRAGent", layout="centered")
    st.title("MedRAGent")
    st.caption("Research prototype over 18 medical textbooks — not for clinical use.")

    with st.sidebar:
        strategy = st.selectbox("Strategy", STRATEGIES)
        top_k = st.slider("Top-K", 1, 10, 5)
        use_ollama = st.checkbox("Use Ollama LLM", value=False)
        ollama_model = st.text_input("Ollama Model", value="llama3.2:latest", disabled=not use_ollama)
        has_indexes = BM25_PATH.exists() and FAISS_PATH.exists() and META_PATH.exists()
        st.caption(f"Local indexes: {'Found' if has_indexes else 'Not found (using pseudo preview)'}")

    question = st.text_area(
        "Medical Question",
        value="How is pheochromocytoma diagnosed and why must alpha-blockade precede beta-blockade?",
    )

    if st.button("Run", type="primary") and question.strip():
        is_unfinished = "Unfinished" in strategy
        if not has_indexes or is_unfinished:
            result = PSEUDO_EXAMPLES.get(strategy, PSEUDO_EXAMPLES["Corrective RAG (CRAG)"])
            st.info("Showing pseudo example (backend unfinished or local indexes missing).")
        else:
            result = run_live(question, strategy, top_k, use_ollama, ollama_model)

        st.subheader("Answer")
        st.write(result["answer"])
        st.write(f"**Evidence Status:** `{result['evidence_status']}`")
        if result["citations"]:
            st.write("**Citations:** " + ", ".join(f"`{c}`" for c in result["citations"]))
        if result["limitations"]:
            st.caption(result["limitations"])

        if result.get("crag_audit"):
            st.subheader("Corrective RAG Trace")
            audit = result["crag_audit"]
            grade = audit.get("original_grade", {})
            st.write(
                f"Grade: **{grade.get('status')}** (confidence `{grade.get('confidence')}`) | "
                f"Retry triggered: **{audit.get('correction_triggered')}**"
            )
            if grade.get("missing_entities"):
                st.write("Missing entities: " + ", ".join(f"`{e}`" for e in grade["missing_entities"]))
            if audit.get("corrected_query"):
                st.write(f"Reformulated query: `{audit['corrected_query']}`")

        st.subheader("Retrieved Passages")
        for c in result["chunks"]:
            with st.expander(f"{c.get('textbook_name', '')} — {c.get('chunk_id', '')} (score {c.get('score', 0):.4f})"):
                st.write(c.get("text", ""))

        st.download_button(
            "Download JSON Audit",
            data=json.dumps({"question": question, "strategy": strategy, **result}, indent=2),
            file_name="medragent_audit.json",
            mime="application/json",
        )


if __name__ == "__main__":
    main()
