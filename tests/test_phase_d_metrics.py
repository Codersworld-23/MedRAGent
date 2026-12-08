"""Tests for Phase D frozen-benchmark metrics."""

from __future__ import annotations

import unittest

from scripts.evaluate_advanced_subjective import (
    citation_faithfulness,
    retrieval_metrics,
)
from scripts.evaluate_all_systems_subjective import paired_comparison


class PhaseDMetricTests(unittest.TestCase):
    def test_retrieval_metrics_use_unique_retrieved_gold_ids(self) -> None:
        metrics = retrieval_metrics(
            ["unrelated", "gold-a", "gold-a"],
            ["gold-a", "gold-b"],
        )
        self.assertEqual(metrics, {"hit": 1.0, "recall": 0.5, "mrr": 0.5})

    def test_unlabeled_control_has_no_retrieval_metrics(self) -> None:
        self.assertEqual(
            retrieval_metrics(["chunk-a"], []),
            {"hit": None, "recall": None, "mrr": None},
        )

    def test_faithfulness_requires_cited_support(self) -> None:
        chunks = [
            {
                "chunk_id": "supported",
                "text": "The pancreas produces insulin and regulates blood glucose.",
            },
            {
                "chunk_id": "uncited",
                "text": "The kidney filters blood and produces urine.",
            },
        ]
        answer = "The pancreas produces insulin. Quasars emit radiation."
        self.assertEqual(
            citation_faithfulness(answer, ["supported"], chunks),
            0.5,
        )

    def test_paired_comparison_uses_matched_question_ids(self) -> None:
        system = {
            "q1": {
                "retrieved_chunk_ids": ["gold"],
                "expected_doc_ids": ["gold"],
                "retrieval_metrics": {"hit": 1.0, "recall": 1.0, "mrr": 1.0},
                "citation_faithfulness": 1.0,
                "latency_ms": 100.0,
                "evidence_status": "supported",
                "reference_token_f1": 0.8,
            },
            "q2": {
                "retrieved_chunk_ids": [],
                "expected_doc_ids": [],
                "retrieval_metrics": {"hit": None, "recall": None, "mrr": None},
                "citation_faithfulness": 0.0,
                "latency_ms": 80.0,
                "evidence_status": "abstained",
                "reference_token_f1": 0.0,
            },
        }
        hybrid = {
            "q1": {
                "retrieved_chunk_ids": [],
                "expected_doc_ids": ["gold"],
                "retrieval_metrics_at_k": {"hit": 0.0, "recall": 0.0, "mrr": 0.0},
                "citation_faithfulness": 0.0,
                "latency_ms": 200.0,
                "evidence_status": "abstained",
                "reference_token_f1": 0.2,
            }
        }
        result = paired_comparison(system, hybrid)
        self.assertEqual(result["paired_questions"], 1)
        self.assertEqual(
            result["metrics"]["hit_at_5"]["mean_paired_delta"],
            1.0,
        )
        self.assertEqual(
            result["metrics"]["latency_ms"]["mean_paired_delta"],
            100.0,
        )


if __name__ == "__main__":
    unittest.main()
