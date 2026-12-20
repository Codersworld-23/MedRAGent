"""Re-ranking keeps the RRF score (used by abstention thresholds) and only changes the order."""

from unittest.mock import patch

from src.bm25 import RetrievedChunk
from src.iterative import IterativeResult
from src.systems import AdvancedSystems, RerankedIterative


class FakeCrossEncoder:
    def predict(self, pairs, **_):
        return [1.0 if "gold" in text else 0.0 for _, text in pairs]


def _chunk(cid, text, score):
    return RetrievedChunk(cid, cid, text, 1, score, "", "", "hybrid_rrf_0.3_0.7")


def _systems():
    obj = object.__new__(AdvancedSystems)
    obj.reranker = FakeCrossEncoder()
    return obj


def test_rerank_moves_relevant_chunk_up_and_keeps_rrf_score():
    pool = [_chunk("a", "noise", 0.016), _chunk("b", "noise", 0.015), _chunk("c", "gold passage", 0.010)]
    out = _systems().rerank("q", pool, top_k=2)
    assert [c.chunk_id for c in out] == ["c", "a"]
    assert out[0].score == 0.010 and out[0].rank == 1
    assert out[0].retrieval_method.endswith("+rerank")


def test_rerank_without_model_is_identity():
    obj = object.__new__(AdvancedSystems)
    obj.reranker = None
    pool = [_chunk("a", "x", 0.2), _chunk("b", "y", 0.1)]
    assert _systems.__name__ and obj.rerank("q", pool, top_k=1) == pool[:1]


def test_reranked_iterative_reranks_final_pool_once():
    class Base:
        def retrieve(self, question, rounds=3, top_k=5):
            self.top_k = top_k
            chunks = [_chunk(str(i), "gold" if i == 7 else "noise", 0.01) for i in range(top_k)]
            return IterativeResult(question, chunks, 2, [], [question])

    base = Base()
    result = RerankedIterative(base, _systems().rerank).retrieve("q", top_k=5)
    assert base.top_k == 20
    assert len(result.final_chunks) == 5 and result.final_chunks[0].chunk_id == "7"


def test_hierarchical_reranks_within_the_two_selected_textbooks():
    obj = object.__new__(AdvancedSystems)
    obj.reranker = FakeCrossEncoder()
    obj.reranker_model = "test-reranker"
    obj.generator = object()
    obj.generator_model = "test-model"
    obj.top_k = 2
    pool = [
        RetrievedChunk("a1", "a1", "noise", 1, 0.02, "", "book-a", "hybrid"),
        RetrievedChunk("b1", "b1", "noise", 2, 0.02, "", "book-b", "hybrid"),
        RetrievedChunk("b2", "b2", "gold", 3, 0.02, "", "book-b", "hybrid"),
        RetrievedChunk("a2", "a2", "noise", 4, 0.02, "", "book-a", "hybrid"),
        RetrievedChunk("c1", "c1", "gold", 5, 0.02, "", "book-c", "hybrid"),
    ]
    obj.pool_search = lambda question, top_k: pool[:top_k]
    obj.rerank = lambda question, candidates, top_k: [
        c for c in sorted(candidates, key=lambda chunk: chunk.text != "gold")[:top_k]
    ]
    expected_ids = {chunk.chunk_id for chunk in pool[:4]}

    with patch("src.systems.run_subjective_question") as generate:
        generate.return_value = object()
        result = obj.run("hierarchical", "question")

    assert {chunk.chunk_id for chunk in result.retrieved} == {"b2", "a1"}
    assert {chunk.chunk_id for chunk in result.retrieved} <= expected_ids
    assert all(chunk.textbook_name in {"book-a", "book-b"} for chunk in result.retrieved)
