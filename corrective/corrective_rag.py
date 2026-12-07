"""
Step D.4: Corrective Retrieval-Augmented Generation (CRAG) for MedRAGent.

Implements the full CRAG framework (Yan et al., arXiv:2401.15884v3):
1. Initial Retrieval (R): Hybrid RRF (BM25 + Dense FAISS) over 18 medical textbooks.
2. Lightweight Retrieval Evaluator (E):
   - Scores each (query, document) pair individually in [-1.0, 1.0].
   - Default: CrossEncoderEvaluator ('cross-encoder/ms-marco-MiniLM-L-6-v2').
   - Optional: T5RetrievalEvaluator for fine-tuned T5-large weights (paper Section 4.2).
3. Action Trigger (Section 4.3, Algorithm 1):
   - CORRECT: At least one document > upper_threshold -> Knowledge Refinement.
   - INCORRECT: All documents < lower_threshold -> Web Search (if allow_web_search=True)
     or Safe Clinical Abstention (if allow_web_search=False).
   - AMBIGUOUS: Otherwise -> Internal Refinement + External Web Search / Re-retrieval.
4. Knowledge Refinement (Section 4.4 - Decompose-Then-Recompose):
   - Segments retrieved documents into 1-2 sentence strips.
   - Scores every strip with Evaluator E, filters out low-relevance strips,
     and recomposes surviving strips in original order.
5. Knowledge Searching (Section 4.5):
   - Rewrites query into search keywords (Appendix A Table 7).
   - Searches Wikipedia / DuckDuckGo (preferring authoritative sources), extracts
     <p> paragraphs, and selects top-k using Evaluator E.
6. Final Grounded Generation (G): Produces SubjectiveResponse + CorrectiveAudit.
"""

from __future__ import annotations

import json
import math
import pickle
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence

import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.bm25 import RetrievedChunk
from src.subjective import SubjectiveResponse, build_subjective_prompt

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

STOP_WORDS = {
    "how", "what", "why", "when", "where", "which", "who", "whom", "this", "that",
    "these", "those", "with", "from", "for", "and", "the", "are", "can", "could",
    "should", "would", "does", "did", "have", "has", "had", "about", "into", "some",
    "such", "than", "then", "very", "also", "most", "other", "their", "there", "they",
}


@dataclass(frozen=True)
class EvidenceGrade:
    """Assessment of evidence adequacy across retrieved documents."""

    status: str  # "CORRECT", "AMBIGUOUS", or "INCORRECT"
    confidence: float  # Max document score in [-1.0, 1.0]
    reason: str
    missing_entities: list[str]
    doc_scores: list[float] | None = None


@dataclass(frozen=True)
class CorrectiveAudit:
    """Comprehensive audit trail of the CRAG pipeline."""

    original_query: str
    original_retrieved_ids: list[str]
    original_grade: dict[str, Any]
    correction_triggered: bool
    correction_reason: Optional[str]
    corrected_query: Optional[str]
    corrected_retrieved_ids: Optional[list[str]]
    final_retrieved_ids: list[str]
    final_evidence_status: str
    latency_ms: float
    internal_strips_kept: int = 0
    external_docs_used: int = 0
    evaluator_model: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class RetrievalEvaluator(Protocol):
    """Protocol for CRAG retrieval quality evaluators scoring (query, doc) in [-1, 1]."""

    model_name: str

    def score_pairs(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return relevance scores in [-1.0, 1.0] for each (query, text) pair."""


class CrossEncoderEvaluator:
    """Lightweight pre-trained Cross-Encoder evaluator mapped to [-1.0, 1.0]."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        scale: float = 4.0,
    ) -> None:
        self.model_name = model_name
        self.scale = scale
        self.model = CrossEncoder(model_name, device=device)

    def score_pairs(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        pairs = [(query, t) for t in texts]
        logits = self.model.predict(pairs)
        return [round(math.tanh(float(logit) / self.scale), 4) for logit in logits]


class T5RetrievalEvaluator:
    """Paper-exact T5-large retrieval evaluator (for fine-tuned HuskyInSalt/CRAG weights)."""

    def __init__(self, model_name_or_path: str, device: str = "cpu") -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name_or_path
        self.device = device
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path).to(device)
        self.model.eval()

    def score_pairs(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        inputs = self.tokenizer(
            [f"{query} [SEP] {t}" for t in texts],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)
        with self.torch.no_grad():
            logits = self.model(**inputs).logits.squeeze(-1)
            if logits.ndim == 0:
                logits = logits.unsqueeze(0)
            if logits.ndim == 2 and logits.shape[1] >= 2:
                probs = self.torch.softmax(logits, dim=-1)[:, 1]
                scores = (probs * 2.0 - 1.0).cpu().tolist()
            else:
                scores = self.torch.tanh(logits).cpu().tolist()
        return [round(float(s), 4) for s in scores]


def decompose_into_strips(text: str, sentences_per_strip: int = 2) -> list[str]:
    """Section 4.4: Segment a document into fine-grained 1-2 sentence knowledge strips."""
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
    if len(sentences) <= sentences_per_strip:
        return [text.strip()] if text.strip() else []
    strips: list[str] = []
    for i in range(0, len(sentences), sentences_per_strip):
        strip = " ".join(sentences[i : i + sentences_per_strip]).strip()
        if strip:
            strips.append(strip)
    return strips


def refine_internal_knowledge(
    query: str,
    chunks: Sequence[RetrievedChunk],
    evaluator: RetrievalEvaluator,
    *,
    strip_threshold: float = -0.35,
    top_k_strips: int = 5,
) -> tuple[list[RetrievedChunk], int]:
    """Section 4.4: Decompose -> Filter -> Recompose relevant strips per document."""
    all_strips: list[tuple[RetrievedChunk, int, str]] = []
    for chunk in chunks:
        for s_idx, strip in enumerate(decompose_into_strips(chunk.text)):
            all_strips.append((chunk, s_idx, strip))

    if not all_strips:
        return list(chunks), 0

    strip_scores = evaluator.score_pairs(query, [s[2] for s in all_strips])

    # Keep strips above threshold, pick top_k_strips by score, then restore original order
    scored = [
        (chunk, s_idx, strip, score)
        for (chunk, s_idx, strip), score in zip(all_strips, strip_scores)
        if score >= strip_threshold
    ]
    if not scored:
        # Keep best few strips if all fall slightly below threshold
        scored = sorted(
            [(chunk, s_idx, strip, score) for (chunk, s_idx, strip), score in zip(all_strips, strip_scores)],
            key=lambda x: -x[3],
        )[: min(top_k_strips, len(all_strips))]
    else:
        scored = sorted(scored, key=lambda x: -x[3])[:top_k_strips]

    # Group surviving strips back by original chunk in order (Recompose)
    chunk_order = {c.chunk_id: idx for idx, c in enumerate(chunks)}
    by_chunk: dict[str, list[tuple[int, str, float]]] = {}
    chunk_obj: dict[str, RetrievedChunk] = {}
    for chunk, s_idx, strip, score in scored:
        by_chunk.setdefault(chunk.chunk_id, []).append((s_idx, strip, score))
        chunk_obj[chunk.chunk_id] = chunk

    refined_chunks: list[RetrievedChunk] = []
    for rank, cid in enumerate(sorted(by_chunk, key=lambda c: chunk_order[c]), start=1):
        items = sorted(by_chunk[cid], key=lambda x: x[0])
        recomposed_text = " ".join(x[1] for x in items)
        mean_score = sum(x[2] for x in items) / len(items)
        orig = chunk_obj[cid]
        refined_chunks.append(
            RetrievedChunk(
                chunk_id=orig.chunk_id,
                title=orig.title,
                text=recomposed_text,
                rank=rank,
                score=round(mean_score, 4),
                source_file=orig.source_file,
                textbook_name=orig.textbook_name,
                retrieval_method=f"{orig.retrieval_method}_refined",
            )
        )
    return refined_chunks, len(scored)


def search_web_external_knowledge(
    search_query: str,
    evaluator: RetrievalEvaluator,
    original_query: str,
    *,
    max_results: int = 5,
    strip_threshold: float = -0.35,
) -> list[RetrievedChunk]:
    """Section 4.5: Search authoritative external web sources (Wikipedia + DuckDuckGo)."""
    raw_candidates: list[tuple[str, str, str]] = []  # (id, title, text)

    # 1. Authoritative Wikipedia search (preferred in CRAG Section 4.5)
    try:
        import wikipedia

        titles = wikipedia.search(search_query, results=3)
        for title in titles:
            try:
                page = wikipedia.page(title, auto_suggest=False)
                paragraphs = [p.strip() for p in page.content.split("\n") if len(p.strip().split()) >= 20]
                for p_idx, para in enumerate(paragraphs[:4]):
                    raw_candidates.append(
                        (f"wiki_{title.replace(' ', '_')}_{p_idx}", f"Wikipedia: {title}", para[:1000])
                    )
            except Exception:
                continue
    except Exception:
        pass

    # 2. General web search via ddgs (DuckDuckGo)
    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(search_query, max_results=max_results))
        for r_idx, item in enumerate(results):
            body = (item.get("body") or "").strip()
            title = (item.get("title") or "Web Result").strip()
            href = (item.get("href") or "web").strip()
            if body:
                raw_candidates.append((f"web_{r_idx}", f"{title} ({href})", body))
    except Exception:
        pass

    if not raw_candidates:
        return []

    scores = evaluator.score_pairs(original_query, [c[2] for c in raw_candidates])
    scored = [
        (cid, title, text, score)
        for (cid, title, text), score in zip(raw_candidates, scores)
        if score >= strip_threshold
    ]
    if not scored:
        scored = sorted(
            [(cid, title, text, score) for (cid, title, text), score in zip(raw_candidates, scores)],
            key=lambda x: -x[3],
        )[:max_results]
    else:
        scored = sorted(scored, key=lambda x: -x[3])[:max_results]

    return [
        RetrievedChunk(
            chunk_id=cid,
            title=title,
            text=text,
            rank=rank,
            score=score,
            source_file="external_web",
            textbook_name="ExternalWeb",
            retrieval_method="web_search",
        )
        for rank, (cid, title, text, score) in enumerate(scored, start=1)
    ]


class CorrectiveRAGPipeline:
    """
    Paper-faithful Corrective RAG (CRAG) pipeline over the 18-textbook corpus.
    """

    def __init__(
        self,
        bm25_path: str | Path,
        faiss_path: str | Path,
        metadata_path: str | Path,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        llm_client: Optional[Any] = None,
        rrf_k: int = 60,
        evaluator_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        evaluator: Optional[RetrievalEvaluator] = None,
        upper_threshold: float = 0.20,
        lower_threshold: float = -0.75,
        strip_threshold: float = -0.35,
        allow_web_search: bool = True,
    ) -> None:
        self.bm25_path = Path(bm25_path)
        self.faiss_path = Path(faiss_path)
        self.metadata_path = Path(metadata_path)
        self.rrf_k = rrf_k
        self.llm_client = llm_client
        self.upper_threshold = upper_threshold
        self.lower_threshold = lower_threshold
        self.strip_threshold = strip_threshold
        self.allow_web_search = allow_web_search

        if not self.bm25_path.exists():
            raise FileNotFoundError(f"Missing BM25 index: {self.bm25_path}")
        with self.bm25_path.open("rb") as f:
            self.bm25 = pickle.load(f)

        if not self.faiss_path.exists():
            raise FileNotFoundError(f"Missing FAISS index: {self.faiss_path}")
        self.faiss_index = faiss.read_index(str(self.faiss_path))

        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Missing dense metadata: {self.metadata_path}")
        with self.metadata_path.open("r", encoding="utf-8") as f:
            self.chunk_manifest = json.load(f)["chunks"]

        self.embedding_model = SentenceTransformer(embedding_model_name, device="cpu")
        self.evaluator: RetrievalEvaluator = evaluator or CrossEncoderEvaluator(evaluator_model_name)

    def hybrid_search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Execute Reciprocal Rank Fusion (RRF) across BM25 and Dense FAISS."""
        bm25_hits = self.bm25.retrieve(query, top_k=top_k * 2)

        q_vec = self.embedding_model.encode([query], convert_to_numpy=True, normalize_embeddings=False)
        q_vec = np.asarray(q_vec, dtype=np.float32)
        faiss.normalize_L2(q_vec)
        scores, indices = self.faiss_index.search(q_vec, top_k * 2)

        dense_hits: list[RetrievedChunk] = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if idx < 0 or idx >= len(self.chunk_manifest):
                continue
            item = self.chunk_manifest[idx]
            orig_chunk = self.bm25.chunks[idx]
            dense_hits.append(
                RetrievedChunk(
                    chunk_id=item["chunk_id"],
                    title=item["title"],
                    text=orig_chunk.text,
                    rank=rank,
                    score=float(score),
                    source_file=item["source_file"],
                    textbook_name=item["textbook_name"],
                    retrieval_method="dense",
                )
            )

        bm25_ranks = {hit.chunk_id: hit.rank for hit in bm25_hits}
        dense_ranks = {hit.chunk_id: hit.rank for hit in dense_hits}
        all_hits = {hit.chunk_id: hit for hit in bm25_hits + dense_hits}

        def rrf_score(cid: str) -> float:
            score = 0.0
            if cid in bm25_ranks:
                score += 1.0 / (self.rrf_k + bm25_ranks[cid])
            if cid in dense_ranks:
                score += 1.0 / (self.rrf_k + dense_ranks[cid])
            return score

        fused = sorted(all_hits.values(), key=lambda c: (-rrf_score(c.chunk_id), c.chunk_id))[:top_k]
        return [
            RetrievedChunk(
                chunk_id=c.chunk_id,
                title=c.title,
                text=c.text,
                rank=r,
                score=rrf_score(c.chunk_id),
                source_file=c.source_file,
                textbook_name=c.textbook_name,
                retrieval_method="hybrid_rrf",
            )
            for r, c in enumerate(fused, start=1)
        ]

    def grade_evidence(self, query: str, chunks: list[RetrievedChunk]) -> EvidenceGrade:
        """Section 4.2 & 4.3: Score each (query, doc) pair and trigger CORRECT / AMBIGUOUS / INCORRECT."""
        if not chunks:
            return EvidenceGrade(
                status="INCORRECT",
                confidence=-1.0,
                reason="No passages retrieved.",
                missing_entities=["all"],
                doc_scores=[],
            )

        doc_scores = self.evaluator.score_pairs(query, [c.text for c in chunks])
        max_score = max(doc_scores)

        all_words = set(re.findall(r"\b[a-zA-Z]{3,}\b", query.lower()))
        content_words = {w for w in all_words if w not in STOP_WORDS} or all_words
        combined_text = " ".join(c.text.lower() for c in chunks)
        missing = sorted(w for w in content_words if w not in combined_text)

        if max_score > self.upper_threshold:
            return EvidenceGrade(
                status="CORRECT",
                confidence=round(max_score, 4),
                reason=f"Evaluator score {max_score:.3f} > upper threshold {self.upper_threshold}.",
                missing_entities=[],
                doc_scores=doc_scores,
            )
        if all(s < self.lower_threshold for s in doc_scores):
            return EvidenceGrade(
                status="INCORRECT",
                confidence=round(max_score, 4),
                reason=f"All document scores < lower threshold {self.lower_threshold} (max={max_score:.3f}).",
                missing_entities=missing,
                doc_scores=doc_scores,
            )
        return EvidenceGrade(
            status="AMBIGUOUS",
            confidence=round(max_score, 4),
            reason=f"Evaluator score {max_score:.3f} in ambiguous range [{self.lower_threshold}, {self.upper_threshold}].",
            missing_entities=missing[:3],
            doc_scores=doc_scores,
        )

    def reformulate_query(self, query: str, missing_entities: list[str] | None = None) -> str:
        """Section 4.5 (Appendix A Table 7): Rewrite input into concise search keywords."""
        if self.llm_client:
            prompt = (
                "Extract at most three keywords separated by comma from the following medical question "
                "as queries for search, including main clinical intent.\n\n"
                f"question: {query}\n"
                "query:"
            )
            try:
                refined = self.llm_client.generate(prompt).strip()
                if refined and len(refined) < 200:
                    return refined
            except Exception:
                pass

        all_words = re.findall(r"\b[a-zA-Z0-9-]{3,}\b", query.lower())
        keywords = [w for w in all_words if w not in STOP_WORDS]
        if missing_entities:
            for ent in missing_entities:
                if ent not in keywords:
                    keywords.append(ent)
        return " ".join(keywords[:6]) if keywords else query

    def run(
        self,
        query: str,
        top_k: int = 5,
        model_name: str = "medragent-crag-paper-v2",
        allow_web_search: Optional[bool] = None,
    ) -> tuple[SubjectiveResponse, CorrectiveAudit]:
        """Execute Algorithm 1 of CRAG: Retrieve -> Evaluate -> Refine/Search -> Generate."""
        t0 = time.perf_counter()
        use_web = self.allow_web_search if allow_web_search is None else allow_web_search

        # Step 1: Initial Retrieval
        initial_chunks = self.hybrid_search(query, top_k=top_k)

        # Step 2: Retrieval Evaluator
        grade = self.grade_evidence(query, initial_chunks)

        correction_triggered = False
        correction_reason: Optional[str] = None
        corrected_query: Optional[str] = None
        corrected_ids: Optional[list[str]] = None
        internal_strips_kept = 0
        external_docs_used = 0
        final_chunks: list[RetrievedChunk] = []

        # Step 3: Action Trigger (Algorithm 1)
        if grade.status == "CORRECT":
            # Knowledge Refinement: Decompose -> Filter -> Recompose
            final_chunks, internal_strips_kept = refine_internal_knowledge(
                query,
                initial_chunks,
                self.evaluator,
                strip_threshold=self.strip_threshold,
                top_k_strips=top_k,
            )

        elif grade.status == "AMBIGUOUS":
            correction_triggered = True
            correction_reason = f"AMBIGUOUS: {grade.reason}"
            corrected_query = self.reformulate_query(query, grade.missing_entities)

            # Internal refined knowledge
            internal_chunks, internal_strips_kept = refine_internal_knowledge(
                query,
                initial_chunks,
                self.evaluator,
                strip_threshold=self.strip_threshold,
                top_k_strips=max(2, top_k // 2 + 1),
            )
            # Bounded local re-retrieval + optional Web Search
            retry_local = self.hybrid_search(corrected_query, top_k=top_k)
            external_chunks: list[RetrievedChunk] = []
            if use_web:
                external_chunks = search_web_external_knowledge(
                    corrected_query,
                    self.evaluator,
                    query,
                    max_results=max(2, top_k // 2),
                    strip_threshold=self.strip_threshold,
                )
                external_docs_used = len(external_chunks)

            corrected_ids = [c.chunk_id for c in retry_local + external_chunks]
            seen: set[str] = set()
            for c in internal_chunks + retry_local + external_chunks:
                if c.chunk_id not in seen:
                    seen.add(c.chunk_id)
                    final_chunks.append(c)
            final_chunks = final_chunks[:top_k]

        else:  # INCORRECT
            correction_triggered = True
            correction_reason = f"INCORRECT: {grade.reason}"
            corrected_query = self.reformulate_query(query, grade.missing_entities)

            if use_web:
                external_chunks = search_web_external_knowledge(
                    corrected_query,
                    self.evaluator,
                    query,
                    max_results=top_k,
                    strip_threshold=self.strip_threshold,
                )
                external_docs_used = len(external_chunks)
                corrected_ids = [c.chunk_id for c in external_chunks]
                final_chunks = external_chunks

            if not final_chunks:
                # Safe Abstention when external search is disabled or yields no relevant knowledge
                latency = (time.perf_counter() - t0) * 1000
                audit = CorrectiveAudit(
                    original_query=query,
                    original_retrieved_ids=[c.chunk_id for c in initial_chunks],
                    original_grade=asdict(grade),
                    correction_triggered=False,
                    correction_reason="Retrieval Evaluator graded evidence as INCORRECT. Abstaining.",
                    corrected_query=corrected_query,
                    corrected_retrieved_ids=corrected_ids,
                    final_retrieved_ids=[c.chunk_id for c in initial_chunks],
                    final_evidence_status="abstained",
                    latency_ms=round(latency, 2),
                    internal_strips_kept=0,
                    external_docs_used=0,
                    evaluator_model=self.evaluator.model_name,
                )
                response = SubjectiveResponse(
                    question=query,
                    method="corrective_rag",
                    answer="Insufficient verified medical evidence found to answer this question safely.",
                    evidence_status="abstained",
                    citations=[],
                    limitations="Evidence failed retrieval quality check; model abstained to prevent hallucination.",
                    abstention_reason=grade.reason,
                    retrieved_chunk_ids=[c.chunk_id for c in initial_chunks],
                    retrieval_results=[c.as_dict() for c in initial_chunks],
                    latency_ms=round(latency, 2),
                    model=model_name,
                    raw_response=None,
                    error=None,
                )
                return response, audit

        # Step 4: Generation
        latency = (time.perf_counter() - t0) * 1000
        citations = [c.chunk_id for c in final_chunks[:3]]
        evidence_status = "supported" if grade.status == "CORRECT" else "partial"

        answer_text = ""
        limitations_text = ""
        if self.llm_client:
            prompt = build_subjective_prompt(query, final_chunks)
            try:
                raw_resp = self.llm_client.generate(prompt)
                m = re.search(r"\{.*\}", raw_resp, re.DOTALL)
                if m:
                    parsed = json.loads(m.group(0))
                    answer_text = parsed.get("answer", "")
                    evidence_status = parsed.get("evidence_status", evidence_status)
                    valid_ids = {c.chunk_id for c in final_chunks}
                    citations = [cid for cid in parsed.get("citations", []) if cid in valid_ids]
                    limitations_text = parsed.get("limitations", "")
            except Exception:
                pass

        if not answer_text:
            answer_text = f"Based on refined evidence from {final_chunks[0].textbook_name} ([{final_chunks[0].chunk_id}]): {final_chunks[0].text[:300]}..."
            limitations_text = "Automatic refined-evidence synthesis; LLM generator omitted."

        response = SubjectiveResponse(
            question=query,
            method="corrective_rag",
            answer=answer_text,
            evidence_status=evidence_status,
            citations=citations,
            limitations=limitations_text,
            abstention_reason=None,
            retrieved_chunk_ids=[c.chunk_id for c in final_chunks],
            retrieval_results=[c.as_dict() for c in final_chunks],
            latency_ms=round(latency, 2),
            model=model_name,
            raw_response=None,
            error=None,
        )
        audit = CorrectiveAudit(
            original_query=query,
            original_retrieved_ids=[c.chunk_id for c in initial_chunks],
            original_grade=asdict(grade),
            correction_triggered=correction_triggered,
            correction_reason=correction_reason,
            corrected_query=corrected_query,
            corrected_retrieved_ids=corrected_ids,
            final_retrieved_ids=[c.chunk_id for c in final_chunks],
            final_evidence_status=evidence_status,
            latency_ms=round(latency, 2),
            internal_strips_kept=internal_strips_kept,
            external_docs_used=external_docs_used,
            evaluator_model=self.evaluator.model_name,
        )
        return response, audit
