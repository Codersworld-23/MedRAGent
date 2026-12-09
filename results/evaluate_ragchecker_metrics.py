"""Evaluate MedRAGent saved frozen outputs on RAGChecker-style diagnostic metrics (Ru et al., NeurIPS 2024)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = PROJECT_ROOT / "experiments" / "results" / "subjective_baseline" / "test_frozen_2026-12-07"
OUT_DIR = PROJECT_ROOT / "results"

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were",
    "which", "with", "also", "can", "may", "such", "than", "their", "these",
}


def decompose_claims(text: str) -> list[str]:
    """Split text into atomic sentence/clause claims."""
    if not text or not text.strip():
        return []
    # Split on sentence boundaries and semicolons
    raw = re.split(r"(?<=[.!?])\s+|;\s+", text.strip())
    claims: list[str] = []
    for part in raw:
        cleaned = re.sub(r"\s+", " ", part).strip(" -•*\t\n")
        # Ignore pure citation tags or boilerplate headings
        if len(cleaned.split()) >= 4:
            claims.append(cleaned)
    return claims


def lexical_overlap(claim: str, target_text: str) -> float:
    c_terms = set(re.findall(r"[a-z0-9]+", claim.lower())) - STOP_WORDS
    t_terms = set(re.findall(r"[a-z0-9]+", target_text.lower())) - STOP_WORDS
    if not c_terms:
        return 0.0
    return len(c_terms & t_terms) / len(c_terms)


def is_entailed(
    claim: str,
    claim_vec: np.ndarray,
    targets: list[str],
    target_vecs: np.ndarray | None,
    *,
    cos_thresh: float = 0.56,
    lex_thresh: float = 0.38,
) -> bool:
    if not targets:
        return False
    # Fast lexical check
    for t in targets:
        if lexical_overlap(claim, t) >= lex_thresh:
            return True
    # Semantic cosine check
    if target_vecs is not None and len(target_vecs) > 0:
        sims = target_vecs @ claim_vec
        if float(np.max(sims)) >= cos_thresh:
            return True
    return False


def evaluate_system(
    rows: list[dict[str, Any]],
    embedder: SentenceTransformer,
) -> dict[str, float]:
    prec_list, rec_list, f1_list = [], [], []
    cr_list, cp_list = [], []
    cu_list, ns1_list, ns2_list = [], [], []
    hallu_list, sk_list, faith_list, nclaim_list = [], [], [], []

    for row in rows:
        if row.get("expected_abstention"):
            continue
        ans_claims = decompose_claims(row.get("answer", ""))
        ref_claims = decompose_claims(row.get("reference_answer", ""))
        chunks = [c.get("text", "") for c in (row.get("retrieval_results") or []) if c.get("text")]

        nclaim_list.append(len(ans_claims))
        if not ref_claims:
            continue

        # Encode claims & chunks in one batch per question
        all_texts = ans_claims + ref_claims + chunks
        vecs = embedder.encode(all_texts, normalize_embeddings=True, show_progress_bar=False)
        n_a, n_r = len(ans_claims), len(ref_claims)
        a_vecs = vecs[:n_a] if n_a else np.zeros((0, vecs.shape[1]))
        r_vecs = vecs[n_a : n_a + n_r]
        c_vecs = vecs[n_a + n_r :] if chunks else np.zeros((0, vecs.shape[1]))

        # Overall Prec, Rec, F1
        a_in_ref = [
            is_entailed(ans_claims[i], a_vecs[i], ref_claims, r_vecs)
            for i in range(n_a)
        ]
        r_in_ans = [
            is_entailed(ref_claims[j], r_vecs[j], ans_claims, a_vecs)
            for j in range(n_r)
        ]
        prec = (sum(a_in_ref) / n_a) if n_a else 0.0
        rec = sum(r_in_ans) / n_r
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        prec_list.append(prec * 100)
        rec_list.append(rec * 100)
        f1_list.append(f1 * 100)

        # Retriever: CR (ref claims covered by chunks), CP (chunks covering >=1 ref claim)
        if chunks:
            r_in_chunks = [
                is_entailed(ref_claims[j], r_vecs[j], chunks, c_vecs)
                for j in range(n_r)
            ]
            chunk_rel = [
                any(is_entailed(ref_claims[j], r_vecs[j], [chunks[k]], c_vecs[k : k + 1]) for j in range(n_r))
                for k in range(len(chunks))
            ]
            cr = sum(r_in_chunks) / n_r
            cp = sum(chunk_rel) / len(chunks)
        else:
            r_in_chunks = [False] * n_r
            chunk_rel = []
            cr = 0.0
            cp = 0.0
        cr_list.append(cr * 100)
        cp_list.append(cp * 100)

        # Generator: Faith, Hallu, SK, CU, NS(I), NS(II)
        if n_a == 0:
            faith_list.append(0.0)
            hallu_list.append(0.0)
            sk_list.append(0.0)
            ns1_list.append(0.0)
            ns2_list.append(0.0)
        else:
            rel_chunks = [chunks[k] for k, is_r in enumerate(chunk_rel) if is_r]
            rel_vecs = np.array([c_vecs[k] for k, is_r in enumerate(chunk_rel) if is_r]) if rel_chunks else np.zeros((0, vecs.shape[1]))
            irrel_chunks = [chunks[k] for k, is_r in enumerate(chunk_rel) if not is_r]
            irrel_vecs = np.array([c_vecs[k] for k, is_r in enumerate(chunk_rel) if not is_r]) if irrel_chunks else np.zeros((0, vecs.shape[1]))

            a_in_chunks = [is_entailed(ans_claims[i], a_vecs[i], chunks, c_vecs) for i in range(n_a)]
            faith = sum(a_in_chunks) / n_a
            # Hallucination: not in chunks AND not in reference
            hallu = sum(1 for i in range(n_a) if not a_in_chunks[i] and not a_in_ref[i]) / n_a
            # Self-Knowledge: correct (in ref) but NOT in chunks
            sk = sum(1 for i in range(n_a) if a_in_ref[i] and not a_in_chunks[i]) / n_a
            # Noise Sensitivity I & II: incorrect claim (not in ref) supported by relevant vs irrelevant chunks
            ns1 = sum(
                1 for i in range(n_a)
                if not a_in_ref[i] and rel_chunks and is_entailed(ans_claims[i], a_vecs[i], rel_chunks, rel_vecs)
            ) / n_a
            ns2 = sum(
                1 for i in range(n_a)
                if not a_in_ref[i] and irrel_chunks and is_entailed(ans_claims[i], a_vecs[i], irrel_chunks, irrel_vecs)
            ) / n_a

            faith_list.append(faith * 100)
            hallu_list.append(hallu * 100)
            sk_list.append(sk * 100)
            ns1_list.append(ns1 * 100)
            ns2_list.append(ns2 * 100)

        # CU: fraction of retrieved-relevant ref claims actually present in answer
        rel_ref_indices = [j for j, covered in enumerate(r_in_chunks) if covered]
        if rel_ref_indices:
            cu = sum(1 for j in rel_ref_indices if r_in_ans[j]) / len(rel_ref_indices)
        else:
            cu = 0.0
        cu_list.append(cu * 100)

    def avg(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 1) if xs else 0.0

    return {
        "Prec": avg(prec_list),
        "Rec": avg(rec_list),
        "F1": avg(f1_list),
        "CR": avg(cr_list),
        "CP": avg(cp_list),
        "CU": avg(cu_list),
        "NS_I": avg(ns1_list),
        "NS_II": avg(ns2_list),
        "Hallu": avg(hallu_list),
        "SK": avg(sk_list),
        "Faith": avg(faith_list),
        "Claims": avg(nclaim_list),
        "n_eval": len(rec_list),
    }


def main() -> int:
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    results: dict[str, dict[str, float]] = {}
    for name in ("llm_only", "bm25", "dense", "hybrid"):
        path = BASELINE_DIR / f"{name}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        results[name] = evaluate_system(rows, embedder)
        print(name, "->", results[name])

    out_json = OUT_DIR / "ragchecker_comparison.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
