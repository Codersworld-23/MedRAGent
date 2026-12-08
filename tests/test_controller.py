"""Tests for bounded deterministic retrieval routing."""

from __future__ import annotations

import json
import unittest

from src.bm25 import RetrievedChunk
from src.controller import RetrievalController
from src.iterative import IterativeRetriever


class FakeSubjectiveClient:
    def generate(self, prompt: str, response_format=None) -> str:
        citations = (
            response_format["properties"]["citations"]["items"]["enum"]
            if response_format
            else []
        )
        return json.dumps(
            {
                "answer": "The retrieved textbook evidence supports this response.",
                "evidence_status": "supported",
                "citations": citations[:1],
                "limitations": "",
                "abstention_reason": None,
            }
        )


def retrieved_chunk(score: float = 0.03) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="Anatomy_Gray_1",
        title="Anatomy",
        text="Anatomy describes clinical structures and diagnostic findings. " * 3,
        rank=1,
        score=score,
        source_file="Anatomy_Gray.jsonl",
        textbook_name="Anatomy_Gray",
        retrieval_method="hybrid_rrf",
    )


class ControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = FakeSubjectiveClient()

    def test_classifies_factual_multi_hop_and_clear_out_of_scope(self) -> None:
        self.assertEqual(
            RetrievalController.classify("What is the function of the pancreas?")[0],
            "factual",
        )
        self.assertEqual(
            RetrievalController.classify(
                "Compare the mechanisms and explain the relationship between the conditions."
            )[0],
            "multi_hop",
        )
        self.assertEqual(
            RetrievalController.classify("How do I configure a Kubernetes cluster?")[0],
            "out_of_scope",
        )
        self.assertEqual(
            RetrievalController.classify("What is the capital of France?")[0],
            "out_of_scope",
        )

    def test_out_of_scope_abstains_without_retrieval(self) -> None:
        calls = []
        controller = RetrievalController(
            lambda *args, **kwargs: calls.append((args, kwargs)) or []
        )
        result = controller.answer(
            "How do I configure a Kubernetes cluster?",
            client=self.client,
            model="test",
        )
        self.assertEqual(result.route, "abstain")
        self.assertEqual(result.retrieval_calls, 0)
        self.assertEqual(result.response.evidence_status, "abstained")
        self.assertEqual(calls, [])

    def test_multi_hop_retrieval_respects_budget(self) -> None:
        calls = []

        def search(question: str, top_k: int = 5) -> list[RetrievedChunk]:
            calls.append(question)
            return [retrieved_chunk()]

        controller = RetrievalController(
            search,
            iterative=IterativeRetriever(search),
            call_budget=2,
        )
        result = controller.answer(
            "Compare the mechanisms and explain the sequence.",
            client=self.client,
            model="test",
        )
        self.assertEqual(result.route, "iterative")
        self.assertLessEqual(result.retrieval_calls, 2)
        self.assertLessEqual(len(calls), 2)
        self.assertEqual(result.response.evidence_status, "supported")

    def test_insufficient_evidence_uses_corrective_with_remaining_budget(self) -> None:
        calls = []

        def search(question: str, top_k: int = 5) -> list[RetrievedChunk]:
            calls.append(question)
            return [retrieved_chunk(score=0.001)]

        def correct(
            question: str,
            current: list[RetrievedChunk],
            remaining: int,
        ) -> tuple[list[RetrievedChunk], int]:
            self.assertEqual(remaining, 2)
            self.assertEqual(len(current), 1)
            return [retrieved_chunk(score=0.03)], 1

        controller = RetrievalController(
            search,
            corrective=correct,
            call_budget=3,
        )
        result = controller.answer(
            "What does this anatomy passage describe?",
            client=self.client,
            model="test",
        )
        self.assertEqual(result.route, "corrective")
        self.assertEqual(result.retrieval_calls, 2)
        self.assertEqual(result.response.evidence_status, "supported")

    def test_controller_rechecks_corrective_evidence_and_abstains(self) -> None:
        initial = retrieved_chunk()
        calls = []

        def search(question: str, top_k: int = 5) -> list[RetrievedChunk]:
            return [initial]

        def grade(question: str, chunks: list[RetrievedChunk]) -> str:
            return "INCORRECT"

        def correct(
            question: str,
            current: list[RetrievedChunk],
            remaining: int,
        ) -> tuple[list[RetrievedChunk], int]:
            calls.append(remaining)
            return [retrieved_chunk()], 1

        controller = RetrievalController(
            search,
            corrective=correct,
            evidence_grader=grade,
            call_budget=2,
        )
        result = controller.answer(
            "What does this anatomy passage describe?",
            client=self.client,
            model="test",
        )
        self.assertEqual(calls, [1])
        self.assertEqual(result.route, "abstain")
        self.assertEqual(result.retrieval_calls, 2)
        self.assertEqual(result.response.evidence_status, "abstained")
        self.assertEqual(result.response.retrieved_chunk_ids, [initial.chunk_id])


if __name__ == "__main__":
    unittest.main()
