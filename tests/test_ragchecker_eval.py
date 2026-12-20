import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluations"))

import ragchecker_eval as rc


class SentenceExtractor:
    def __call__(self, text: str) -> list[str]:
        return rc.sentences(text)


class SubstringChecker:
    def request(self, claim, premises, top) -> None:
        pass

    def run_pending(self) -> None:
        pass

    def entailed(self, claim, premises, top) -> bool:
        return claim.lower() in " ".join(premises[0]).lower()


class RagCheckerFormulaTests(unittest.TestCase):
    def test_appendix_b_formulas(self) -> None:
        row = {
            "question_id": "q1",
            "evidence_status": "supported",
            "answer": "Insulin lowers blood glucose. Glucagon causes weight gain.",
            "reference_answer": "Insulin lowers blood glucose. Metformin treats type two diabetes.",
            "retrieval_results": [
                {"text": "Insulin lowers blood glucose."},
                {"text": "Glucagon causes weight gain."},
            ],
        }
        out = rc.score_row(row, SubstringChecker(), SentenceExtractor())
        expected = {
            "precision": 0.5, "recall": 0.5, "f1": 0.5, "claim_recall": 0.5, "context_precision": 0.5,
            "context_utilization": 1.0, "faithfulness": 1.0, "noise_sensitivity_relevant": 0.0,
            "noise_sensitivity_irrelevant": 0.5, "hallucination": 0.0, "self_knowledge": 0.0,
        }
        for metric, value in expected.items():
            self.assertAlmostEqual(out[metric], value, msg=metric)

    def test_abstention_scores_zero_recall_and_no_precision(self) -> None:
        row = {
            "question_id": "q2",
            "evidence_status": "abstained",
            "answer": "The textbooks do not contain sufficient evidence.",
            "reference_answer": "Insulin lowers blood glucose.",
            "retrieval_results": [{"text": "Insulin lowers blood glucose."}],
        }
        out = rc.score_row(row, SubstringChecker(), SentenceExtractor())
        self.assertIsNone(out["precision"])
        self.assertEqual(out["recall"], 0.0)
        self.assertEqual(out["f1"], 0.0)
        self.assertEqual(out["claim_recall"], 1.0)
        self.assertIsNone(out["faithfulness"])


if __name__ == "__main__":
    unittest.main()
