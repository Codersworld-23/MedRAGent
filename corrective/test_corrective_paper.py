"""
Tests for Paper-Faithful Corrective RAG (CRAG, arXiv:2401.15884v3) over the 18-textbook corpus.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from corrective.corrective_rag import CorrectiveRAGPipeline


def test_corrective_rag_paper_pipeline():
    bm25_path = PROJECT_ROOT / "indexes" / "full_textbooks" / "bm25_full_textbooks.pkl"
    faiss_path = PROJECT_ROOT / "indexes" / "full_textbooks_dense" / "dense_full_textbooks.faiss"
    metadata_path = PROJECT_ROOT / "indexes" / "full_textbooks_dense" / "dense_index_metadata.json"

    print("\n--- 1. Initializing Paper-Faithful CRAG Pipeline ---")
    pipeline = CorrectiveRAGPipeline(
        bm25_path=bm25_path,
        faiss_path=faiss_path,
        metadata_path=metadata_path,
        embedding_model_name="all-MiniLM-L6-v2",
        evaluator_model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    print(f"Pipeline initialized with evaluator: {pipeline.evaluator.model_name}")

    # Test Case 1: In-Scope Medical Query (CORRECT -> Decompose-Filter-Recompose)
    print("\n--- 2. Testing In-Scope Medical Query (Knowledge Refinement) ---")
    in_scope_query = "What are the clinical diagnostic criteria for major depressive disorder in DSM-5?"
    resp_med, audit_med = pipeline.run(in_scope_query, top_k=3)

    print(f"Query: {in_scope_query}")
    print(f"Grade: {audit_med.original_grade['status']} (score={audit_med.original_grade['confidence']})")
    print(f"Internal Strips Kept: {audit_med.internal_strips_kept}")
    print(f"Evidence Status: {resp_med.evidence_status}")
    print(f"Citations: {resp_med.citations}")
    print(f"Latency: {resp_med.latency_ms:.2f} ms")

    assert resp_med.evidence_status in {"supported", "partial"}
    assert len(resp_med.citations) > 0
    assert audit_med.internal_strips_kept > 0, "Decompose-then-recompose must keep refined strips"

    # Test Case 2: Out-of-Scope Query with allow_web_search=False (Closed-Corpus Safe Abstention)
    print("\n--- 3. Testing Out-of-Scope Query (Closed-Corpus Safe Abstention) ---")
    out_of_scope_query = "How to configure a Kubernetes cluster with Docker on Ubuntu?"
    resp_ood, audit_ood = pipeline.run(out_of_scope_query, top_k=3, allow_web_search=False)

    print(f"Query: {out_of_scope_query}")
    print(f"Grade: {audit_ood.original_grade['status']} (score={audit_ood.original_grade['confidence']})")
    print(f"Evidence Status: {resp_ood.evidence_status}")
    print(f"Abstention Reason: {resp_ood.abstention_reason}")

    assert resp_ood.evidence_status == "abstained", "Closed-corpus out-of-scope query must abstain"
    assert len(resp_ood.citations) == 0

    # Test Case 3: Paper-Exact Web Search Fallback (allow_web_search=True on INCORRECT)
    print("\n--- 4. Testing Paper-Exact Web Search Fallback (Section 4.5) ---")
    resp_web, audit_web = pipeline.run(out_of_scope_query, top_k=3, allow_web_search=True)
    print(f"Query: {out_of_scope_query}")
    print(f"Rewritten Query: {audit_web.corrected_query}")
    print(f"External Docs Used: {audit_web.external_docs_used}")
    print(f"Evidence Status: {resp_web.evidence_status}")
    print(f"Citations: {resp_web.citations}")

    assert audit_web.external_docs_used > 0, "Web search fallback should retrieve external docs"
    assert len(resp_web.citations) > 0

    print("\nALL PAPER-FAITHFUL CRAG TESTS PASSED SUCCESSFULLY! ✅")


if __name__ == "__main__":
    test_corrective_rag_paper_pipeline()
