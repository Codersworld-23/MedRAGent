"""Post-generation answer verification: keep only answer sentences the retrieved passages support.

Each answer sentence is checked with a natural-language-inference (NLI) cross-encoder against the
passage sentences (and two-sentence windows) that share the most content words with it. A sentence
is kept when the entailment probability of its best premise reaches ``threshold``. If no sentence
survives, the caller should decline to answer.

The verifier deliberately uses a different NLI model (nli-deberta-v3-small) from the one used by the
RAGChecker evaluation (nli-deberta-v3-base), so that evaluation scores are not produced by the same
model that filtered the answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Protocol

VERIFIER_MODEL = "cross-encoder/nli-deberta-v3-small"
_STOP = set(
    "a an and are as at be been by can for from has have in into is it its may of on or that the their "
    "these this those to was were which with also such than other most more often due".split()
)


def _words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9]+", text.lower())) - _STOP


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\[[A-Za-z0-9\-]+_[A-Za-z0-9_\-]+\]", " ", text or "")
    out: list[str] = []
    for line in re.split(r"\n+", text):
        line = re.sub(r"^\s*(?:[-•*]|\d+[.)])\s*", "", line).strip()
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", line):
            part = re.sub(r"\s+", " ", part).strip()
            if part:
                out.append(part)
    return out


class NLIScorer(Protocol):
    def entailment_probs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Return P(entailment) for each (premise, hypothesis) pair."""


class CrossEncoderNLI:
    def __init__(self, model_name: str = VERIFIER_MODEL, device: str = "cpu") -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device)
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail_index = labels["entailment"]

    def entailment_probs(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        import numpy as np

        logits = np.asarray(self.model.predict(pairs, batch_size=32, show_progress_bar=False))
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        return [float(p) for p in probs[:, self.entail_index]]


@dataclass
class VerificationResult:
    kept: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)

    @property
    def answer(self) -> str:
        return " ".join(self.kept)

    @property
    def supported_fraction(self) -> float:
        total = len(self.kept) + len(self.dropped)
        return len(self.kept) / total if total else 0.0


class AnswerVerifier:
    def __init__(self, nli: NLIScorer | None = None, threshold: float = 0.5, top_premises: int = 4) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self._nli = nli
        self.threshold = threshold
        self.top_premises = top_premises

    @property
    def nli(self) -> NLIScorer:
        if self._nli is None:
            self._nli = CrossEncoderNLI()
        return self._nli

    def _premises(self, sentence: str, passages: Iterable[str]) -> list[str]:
        units: list[str] = []
        for passage in passages:
            sents = split_sentences(passage)
            units += sents + [f"{sents[i]} {sents[i + 1]}" for i in range(len(sents) - 1)]
        words = _words(sentence)
        if not words:
            return []
        scored = sorted(((len(words & _words(u)) / len(words), u) for u in units), key=lambda x: -x[0])
        return [u for overlap, u in scored[: self.top_premises] if overlap > 0]

    def verify(self, answer: str, passages: list[str]) -> VerificationResult:
        result = VerificationResult()
        sentences = split_sentences(answer)
        pairs: list[tuple[str, str]] = []
        owners: list[int] = []
        for index, sentence in enumerate(sentences):
            for premise in self._premises(sentence, passages):
                pairs.append((premise, sentence))
                owners.append(index)
        best = [0.0] * len(sentences)
        for owner, prob in zip(owners, self.nli.entailment_probs(pairs)):
            best[owner] = max(best[owner], prob)
        for sentence, score in zip(sentences, best):
            (result.kept if score >= self.threshold else result.dropped).append(sentence)
            result.scores.append(round(score, 4))
        return result
