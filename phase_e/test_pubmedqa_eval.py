"""Unit tests for Step E.1 PubMedQA external validation helpers."""

from __future__ import annotations

from phase_e.evaluate_pubmedqa import evaluate_pubmedqa, extract_yes_no_maybe, macro_f1_decisions
from src.bm25 import RetrievedChunk


class _FakeBM25:
    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id="harrison_001",
                title="Pheochromocytoma",
                text="Alpha-adrenergic blockade is recommended and effective preoperatively.",
                rank=1,
                score=12.4,
                source_file="InternalMed_Harrison.pdf",
                textbook_name="InternalMed_Harrison",
                retrieval_method="bm25",
            )
        ][:top_k]


def test_extract_yes_no_maybe() -> None:
    assert extract_yes_no_maybe("Yes, the intervention improves survival.") == "yes"
    assert extract_yes_no_maybe("No evidence supports routine screening.") == "no"
    assert extract_yes_no_maybe("The findings remain uncertain.") == "maybe"


def test_macro_f1_decisions() -> None:
    assert macro_f1_decisions(["yes", "no", "maybe"], ["yes", "no", "maybe"]) == 1.0
    assert macro_f1_decisions(["yes", "no"], ["no", "yes"]) == 0.0


def test_evaluate_pubmedqa_bm25_mode() -> None:
    records = [
        {
            "pubid": "1001",
            "question": "Is alpha blockade recommended before pheochromocytoma surgery?",
            "long_answer": "Alpha-adrenergic blockade is recommended before surgery.",
            "final_decision": "yes",
        },
        {
            "pubid": "1002",
            "question": "How do I deploy a kubernetes cluster?",
            "long_answer": "Not applicable.",
            "final_decision": "no",
        },
    ]
    summary, rows = evaluate_pubmedqa(records, _FakeBM25(), mode="bm25", top_k=3)
    assert summary["rows"] == 2
    assert rows[0]["pred_decision"] == "yes"
    assert rows[0]["evidence_status"] == "supported"
    assert rows[1]["evidence_status"] == "abstained"
