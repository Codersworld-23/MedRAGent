# Corrective RAG (CRAG) — Paper-Faithful Implementation

This folder contains the standalone, paper-faithful implementation of **Corrective Retrieval Augmented Generation (Yan et al., arXiv:2401.15884v3)** adapted for the 18-textbook **MedRAGent** corpus.

## Architecture & Models Used

1. **Initial Retriever ($R$):** Hybrid Reciprocal Rank Fusion (`BM25Okapi` + `all-MiniLM-L6-v2` FAISS over 125,847 chunks).
2. **Lightweight Retrieval Evaluator ($E$):**
   - `CrossEncoderEvaluator` (`cross-encoder/ms-marco-MiniLM-L-6-v2`), scoring each `(query, document)` pair in `[-1.0, 1.0]`.
   - `T5RetrievalEvaluator` interface for fine-tuned `T5-large` evaluator checkpoints (`HuskyInSalt/CRAG`).
3. **Action Triggers:**
   - **`CORRECT`** (`max_score > 0.20`): Executes **Decompose–Then–Recompose** (`refine_internal_knowledge`) to segment passages into 1–2 sentence strips, filter noisy strips, and recompose surviving strips in order.
   - **`AMBIGUOUS`** (`-0.75 <= max_score <= 0.20`): Combines refined internal strips with rewritten-query local re-retrieval and optional external search.
   - **`INCORRECT`** (`max_score < -0.75`):
     - `allow_web_search=False` (Closed-Corpus Medical Mode): Triggers **Safe Clinical Abstention** with zero fabricated citations.
     - `allow_web_search=True` (Paper-Exact Mode): Rewrites query and searches authoritative external sources (Wikipedia API / DuckDuckGo) filtered by Evaluator $E$.
4. **Generator ($G$):** Plug-and-play LLM client producing structured `SubjectiveResponse` + `CorrectiveAudit`.

## Files

* `corrective_rag.py` — Complete CRAG pipeline (`CorrectiveRAGPipeline`, `CrossEncoderEvaluator`, `T5RetrievalEvaluator`, `refine_internal_knowledge`, `search_web_external_knowledge`).
* `test_corrective_paper.py` — End-to-end verification tests for `CORRECT` refinement, closed-corpus `INCORRECT` abstention, and `INCORRECT` web search fallback.

## Run Tests

```bash
python corrective/test_corrective_paper.py
```
