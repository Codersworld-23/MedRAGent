from src.verify import AnswerVerifier, split_sentences


class FakeNLI:
    """Entails a hypothesis when every content word of it appears in the premise."""

    def entailment_probs(self, pairs):
        out = []
        for premise, hypothesis in pairs:
            words = {w.strip(".,").lower() for w in hypothesis.split() if len(w) > 3}
            out.append(1.0 if words <= {w.strip(".,").lower() for w in premise.split()} else 0.0)
        return out


def test_split_sentences_strips_citations_and_bullets():
    text = "- Metformin lowers glucose [Pharm_Katzung_12]. It is first line.\n2) Causes acidosis."
    assert split_sentences(text) == ["Metformin lowers glucose .", "It is first line.", "Causes acidosis."]


def test_verifier_keeps_supported_and_drops_unsupported():
    passages = ["Metformin lowers hepatic glucose output. Metformin can cause lactic acidosis."]
    answer = "Metformin lowers hepatic glucose output. Metformin cures cancer quickly."
    result = AnswerVerifier(FakeNLI(), threshold=0.5).verify(answer, passages)
    assert result.kept == ["Metformin lowers hepatic glucose output."]
    assert result.dropped == ["Metformin cures cancer quickly."]
    assert result.answer == "Metformin lowers hepatic glucose output."
    assert result.supported_fraction == 0.5


def test_verifier_drops_everything_without_overlap():
    result = AnswerVerifier(FakeNLI(), threshold=0.5).verify("Quantum chromodynamics explains gluons.", ["The heart pumps blood."])
    assert result.kept == []
    assert result.supported_fraction == 0.0


def test_threshold_validation():
    try:
        AnswerVerifier(FakeNLI(), threshold=1.5)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
