"""Deterministic, bounded routing across MedRAGent retrieval strategies."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Callable

from src.bm25 import RetrievedChunk
from src.iterative import IterativeRetriever
from src.subjective import (
    SubjectiveLLMClient,
    SubjectiveResponse,
    evaluate_abstention,
    run_subjective_question,
)


@dataclass(frozen=True)
class ControllerResult:
    response: SubjectiveResponse
    route: str
    reason: str
    retrieval_calls: int


class RetrievalController:
    """Choose one retrieval workflow and enforce a hard retrieval-call budget."""

    _OUT_OF_SCOPE_PATTERNS = (
        r"\b(?:kubernetes|docker|ubuntu|terraform|javascript|web\s+development)\b",
        r"\b(?:weather forecast|stock price|football score|travel itinerary)\b",
        r"\b(?:capital of|recipe for|cooking instructions|who won)\b",
        r"\b(?:write|debug|compile)\s+(?:a\s+)?(?:program|software|script|code)\b",
    )
    _MULTI_HOP_PATTERNS = (
        r"\bcompare\b",
        r"\bcontrast\b",
        r"\brelationship between\b",
        r"\bhow does .+ affect\b",
        r"\band how\b",
        r"\band explain\b",
        r"\bmechanism(?:s)?\b",
        r"\bsequence of (?:events|steps|changes)\b",
    )

    def __init__(
        self,
        hybrid_search: Callable[..., list[RetrievedChunk]],
        iterative: IterativeRetriever | None = None,
        corrective: Callable[
            [str, list[RetrievedChunk], int], tuple[list[RetrievedChunk], int]
        ] | None = None,
        evidence_grader: Callable[[str, list[RetrievedChunk]], str] | None = None,
        call_budget: int = 4,
        hybrid_threshold: float = 0.015,
    ) -> None:
        if call_budget < 1:
            raise ValueError("call_budget must be at least 1")
        if hybrid_threshold < 0:
            raise ValueError("hybrid_threshold must be non-negative")
        self.hybrid_search = hybrid_search
        self.iterative = iterative
        self.corrective = corrective
        self.evidence_grader = evidence_grader
        self.call_budget = call_budget
        self.hybrid_threshold = hybrid_threshold

    @classmethod
    def classify(cls, question: str) -> tuple[str, str]:
        """Conservatively classify obvious non-medical or multi-hop queries."""
        if not question.strip():
            raise ValueError("question must be non-empty")
        lowered = question.lower()
        if any(re.search(pattern, lowered) for pattern in cls._OUT_OF_SCOPE_PATTERNS):
            return "out_of_scope", "query clearly targets a non-medical domain"
        if any(re.search(pattern, lowered) for pattern in cls._MULTI_HOP_PATTERNS):
            return "multi_hop", "query asks for comparison or connected reasoning"
        return "factual", "default single-fact medical retrieval"

    def answer(
        self,
        question: str,
        *,
        client: SubjectiveLLMClient,
        model: str,
        top_k: int = 5,
    ) -> ControllerResult:
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        started = time.perf_counter()
        intent, reason = self.classify(question)
        if intent == "out_of_scope":
            response = run_subjective_question(
                question,
                method="hybrid",
                retrieved=[],
                client=client,
                model=model,
                hybrid_threshold=self.hybrid_threshold,
            )
            return ControllerResult(response, "abstain", reason, 0)

        if intent == "multi_hop" and self.iterative is not None:
            result = self.iterative.retrieve(
                question,
                rounds=min(3, self.call_budget),
                top_k=top_k,
            )
            chunks = result.final_chunks
            calls = sum(len(item["queries"]) for item in result.round_history)
            route = "iterative"
            if calls > self.call_budget:
                raise RuntimeError("iterative retrieval exceeded the call budget")
        else:
            chunks = self.hybrid_search(question, top_k=top_k)
            calls = 1
            route = "hybrid"

        def grade_evidence(
            evidence: list[RetrievedChunk],
        ) -> tuple[str, str]:
            if self.evidence_grader is not None:
                status = self.evidence_grader(question, evidence).upper()
                if status not in {"CORRECT", "AMBIGUOUS", "INCORRECT"}:
                    raise ValueError(f"Unknown evidence grade: {status}")
                return status, f"evidence grade: {status}"
            insufficient, abstention_reason = evaluate_abstention(
                evidence,
                method="hybrid",
                hybrid_threshold=self.hybrid_threshold,
            )
            status = "INCORRECT" if insufficient else "CORRECT"
            return status, abstention_reason or "retrieved evidence was adequate"

        grade, grade_reason = grade_evidence(chunks)

        if grade != "CORRECT" and self.corrective is not None:
            remaining_calls = self.call_budget - calls
            if remaining_calls > 0:
                corrected_chunks, correction_calls = self.corrective(
                    question, chunks, remaining_calls
                )
                if correction_calls < 0 or correction_calls > remaining_calls:
                    raise RuntimeError(
                        "corrective retrieval exceeded the remaining call budget"
                    )
                chunks = corrected_chunks
                calls += correction_calls
                if correction_calls:
                    route = "corrective"
                grade, grade_reason = grade_evidence(chunks)

        if grade == "INCORRECT":
            response = SubjectiveResponse(
                question=question,
                method="hybrid",
                answer="I cannot provide a reliable answer from the retrieved evidence.",
                evidence_status="abstained",
                citations=[],
                limitations="The evidence evaluator did not find adequate textbook support.",
                abstention_reason=grade_reason,
                retrieved_chunk_ids=[chunk.chunk_id for chunk in chunks],
                retrieval_results=[chunk.as_dict() for chunk in chunks],
                latency_ms=round((time.perf_counter() - started) * 1000, 3),
                model=model,
                raw_response=None,
                error=None,
            )
            route = "abstain"
            return ControllerResult(response, route, grade_reason, calls)

        response = run_subjective_question(
            question,
            method="hybrid",
            retrieved=chunks,
            client=client,
            model=model,
            hybrid_threshold=self.hybrid_threshold,
        )
        if response.evidence_status == "abstained":
            route = "abstain"
            reason = response.abstention_reason or "insufficient evidence"
        return ControllerResult(response, route, reason, calls)
