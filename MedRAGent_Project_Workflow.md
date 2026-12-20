# MedRAGent: Master Project Workflow & Repository Guide

**Project Goal:** Build and evaluate an **evidence-grounded, subjective medical Question-Answering (RAG) system** over **18 medical textbooks** (125,847 chunks) that:
1. Proves RAG outperforms LLM-only baselines on both objective (MCQ) and subjective (free-form) medical QA.
2. Explores **iterative** and **hierarchical** retrieval.
3. Optimizes **chunking, storage, and indexing**.
4. Implements **corrective** and **agentic/controller-routed** workflows with safe abstention.
5. Tunes **retrieval fusion** and delivers an **interactive UI dashboard** for source inspection.

> [!NOTE]
> **Current status (20 December 2026): core project phases are complete.**
> - Phases 0, A, B, C and D are done.
> - The latest evaluation is v4 on the frozen 100-question test split using RAGChecker. Iterative retrieval plus reranking reached claim F1 31.4 and Hit@5 0.811; details and caveats are in [results/RAGCHECKER_RESULTS_v4.md](results/RAGCHECKER_RESULTS_v4.md).
> - Phase E is done except the optional PubMedQA `--mode frozen` LLM run.
> - The repository-root deck `Major_Project_Group52_final.pptx.pptx` contains the v4 results; its table values were checked against the final evaluation reports.

---

## 1. Project Direction (Big Picture)

```text
[Phase 0: MCQ Baseline] ✅ DONE
   Prove RAG > LLM-only on MedQA-US (1,273 Qs, DSM-5)
        │
        ▼
[Phase A: 18-Textbook Corpus & Subjective Benchmark] ✅ DONE
   18 textbooks (125,847 chunks) + 500-Q subjective benchmark (400 dev / 100 test)
        │
        ▼
[Phase B: Full-Corpus Subjective Baseline] ✅ DONE
   Dense FAISS index + frozen 100-Q test run (LLM-only, BM25, Dense, Hybrid)
        │
        ▼
[Phase C: Chunking, Storage & Indexing Optimization] ✅ DONE
   5 chunking variants + FAISS vs BM25 storage/latency benchmarks
        │
        ▼
[Phase D: Advanced Retrieval Workflows] ✅ DONE
   Fusion + Reranking │ Iterative │ Hierarchical │ Corrective │ Agentic Router
        │
        ▼
[Phase E: External Validation, Dashboard UI & Final Package] ✅ DONE
   PubMedQA (`phase_e/`) │ Web UI (`ui/`) │ Literature Table │ Final Repro
        │
        ▼
[Final evaluation (v4): RAGChecker + reranking] ✅ DONE
   `experiments/results/v4/` │ `results/RAGCHECKER_RESULTS_v4.md`
```

---

## 2. Completed Work (Verified Results)

### ✅ Phase 0 — Objective MCQ Baseline (MedQA-US / DSM-5)
- **Frozen Test Results (`experiments/results/test_frozen_2026-11-23/`):** 1,273 MedQA-US questions.
  - LLM-only: **45.64%** | BM25: **48.15%** | Dense: **47.92%** | Hybrid RRF: **48.63%**
  - All RAG gains over LLM-only are statistically significant after Holm-Bonferroni correction (`paired_statistics.json`).

### ✅ Phase A — 18-Textbook Corpus & Subjective Benchmark
- **18-Textbook Corpus (`datasets/MedRAG/chunk/`):** 125,847 chunks across Gray's Anatomy, Harrison's Internal Medicine, Robbins Pathology, Katzung Pharmacology, DSM-5, etc. Manifest in `experiments/manifests/full_textbook_corpus_manifest.json`.
- **Subjective Benchmark (`datasets/subjective/textbook_subjective_benchmark_v1.jsonl`):** 500 questions total (450 generated directly from the 18 textbooks with gold `expected_doc_ids` + 50 BioASQ out-of-corpus abstention controls).
  - Split into **400 dev** (`textbook_subjective_benchmark_v1_dev.jsonl`) and **100 frozen test** (`textbook_subjective_benchmark_v1_test.jsonl`: 90 textbook + 10 abstention).
- **BioASQ Model-Reviewed Set (`bioasq13b_summary_model_reviewed_v1.jsonl`):** 250 questions (72 partial-support, 178 expected-abstention) retained for abstention stress-testing.

### ✅ Phase B — Full-Corpus Subjective Baseline
- **Persisted Indexes:**
  - BM25: `indexes/full_textbooks/bm25_full_textbooks.pkl` (214.66 MB)
  - Dense FAISS: `indexes/full_textbooks_dense/dense_full_textbooks.faiss` (368.69 MB, 125,847 vectors, 768-dim `nomic-embed-text:latest`)
- **Frozen Subjective Test (`experiments/results/subjective_baseline/test_frozen_2026-12-07/`):** 100 test questions, generator `llama3.2:latest`, top-k=5:
  - **Retrieval Hit@5:** BM25 `0.6556`, Dense `0.6444`, Hybrid RRF with equal weights `0.7556`.
  - **The LLM-judge correctness scores from this run are withdrawn.** 27 of the 100 BM25 answers were only a status word such as "supported", yet the judge still gave BM25 a mean of 4.47/5. The answer-format bug was fixed in `src/subjective.py` and all systems were re-run. See *Final evaluation (v4)* below.

### ✅ Phase C — Chunking, Storage & Indexing Optimization
- **5 Chunking Variants (`datasets/chunk_variants/` & `indexes/chunk_variants_bm25/`):**
  - `medrag_existing` (125,847 chunks): Hit@5 `0.780`, p50 `1821 ms`
  - `fixed_512_64` (28,693 chunks): Hit@5 `0.805`, p50 `495 ms`
  - `sentence_300_500` (27,572 chunks): **Hit@5 `0.825`**, p50 `478 ms` (best accuracy & 3.8x faster)
  - `parent_900` (15,324 chunks): Hit@5 `0.810`, p50 `278 ms`
  - `child_180` (95,460 chunks): Hit@5 `0.810`, p50 `1455 ms`
- **Storage Benchmark (`experiments/analysis/storage_backend_ablation.json`):**
  - Dense FAISS load: `0.185s`, query p50 `78.5 ms`. Persisted BM25 load: `2.942s`, query p50 `2267 ms`.

### ✅ Phase D — Advanced Retrieval
- **D.1 Fusion/reranking ablation:** 360 dev questions; weighted RRF achieved Hit@5 `0.7167` and Recall@5 `0.6639`.
- **D.2 Frozen subjective evaluation:** The initial 100-question run compared iterative, corrective, textbook-hierarchical, and controller systems. Its retrieval metrics and lexical diagnostics are preserved in `experiments/results/phase_d/`; the later v3/v4 claim-level runs are summarized below.
- **D.3 Controller:** Deterministic intent routing with evidence grading and a tested maximum of four retrieval calls.
- **D.4 Unified comparison:** The initial eight-system comparison is in `experiments/results/phase_d/subjective_phase_d_comparison.json`. It is an earlier retrieval/lexical-metric report, not the final v4 RAGChecker comparison.

---

## 3. Phase D–E Completion Record

### Phase D — Advanced Retrieval & Unified Evaluation ✅ DONE
- **Step D.1 — Run Fusion & Reranking Ablation:** ✅ **DONE** (`experiments/analysis/step_d1_fusion_ablation.json`, 360 `dev` Qs). `rrf_weighted_0.3_0.7` achieved highest Hit@5 (`0.717`) and Recall@5 (`0.664`), while `rrf_equal_1.0_1.0` achieved highest MRR (`0.584`). Cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`) did not beat RRF (`0.697` Hit@5, `5695.5 ms`).
- **Step D.2 — Advanced retrieval evaluation:** ✅ **DONE** on the frozen 100-question set (90 retrieval-labeled). The initial iterative, corrective, textbook-hierarchical, and controller run is preserved in `experiments/results/phase_d/`; its lexical metrics are not the final claim-level results. The textbook hierarchy groups retrieved passages by textbook parent and is distinct from the archived single-DSM-5 RAPTOR prototype.
- **Step D.3 — Implement Agent / Controller Routing (`src/controller.py`):** ✅ **DONE.** Deterministically classify factual, multi-hop, and clearly out-of-scope questions; route to hybrid, iterative, corrective, or abstain using evidence grading and a maximum of four retrieval calls per question (observed maximum: 4).
- **Step D.4 — Unified Phase D Comparison Report:** ✅ **DONE** (`experiments/results/phase_d/subjective_phase_d_comparison.json`). This earlier eight-system report pairs systems on the same frozen questions. Its lexical/citation metrics should not be mixed with the later v4 RAGChecker scores.

### Phase E — External Validation, Dashboard UI & Final Package ✅ DONE
- **Step E.1 — External Validation:** ✅ **DONE** (`phase_e/evaluate_pubmedqa.py`, `phase_e/pubmedqa_bm25_summary.json`). Evaluated 100 `qiaojin/PubMedQA (pqa_labeled)` questions on the 18-textbook BM25 index in no-LLM mode (`0.37` decision accuracy, `0.2948` macro-F1, `0.9967` lexical faithfulness, `941.9 ms` latency). The optional Ollama `--mode frozen` run has not been completed.
- **Step E.2 — Build Interactive Dashboard UI (`ui/`):** ✅ **DONE** (`ui/server.py`, `ui/static/`).
  - FastAPI and server-sent events, using the same pipelines as the evaluation (`src/systems.py`).
  - Five selectable strategies: Agentic Controller (the default), CRAG, Iterative, Textbook-Hierarchical and Hybrid RRF.
  - A live log of the real retrieval steps.
  - An optional High-safety switch that fact-checks every answer sentence (`src/verify.py`).
  - Each answer shows its evidence status, citations, the books used and the latency, and offers a JSON audit download.
  - The server loads in the background and checks that Ollama is available.
- **Step E.3 — Literature Comparison Table:** ✅ **DONE** (`phase_e/comparison_table.jsonl`, `phase_e/comparison_summary.md`).
  - Compares the MedRAGent results with published MedRAG/MIRAGE, i-MedRAG, Self-BioRAG and CRAG.
  - Also compares them with the RAGChecker paper's BioASQ numbers.
- **Step E.4 — Reproducibility:** ✅ **DONE.** Dependencies are pinned in `requirements.txt`; reproduction commands are in `README.md`. The verified test suite reports **78 passed**.

### Final evaluation (v4): RAGChecker with reranking ✅ DONE
- The final claim-level comparison used the frozen test set: 100 questions (90 answerable from the textbooks and 10 out-of-corpus controls). The main v4 run used `qwen2.5:7b` with `BAAI/bge-reranker-base`; BM25 with `llama3.1:8b` reproduces the RAGChecker paper's setup on the same questions.
- Outputs and per-question scores are in `experiments/results/v4/`; aggregate tables and paired statistics are in `results/RAGCHECKER_RESULTS_v4.md` and `results/ragchecker_v4_summary.json`.
- A separate matched-config textbook-hierarchical add-on uses the same frozen test questions, `qwen2.5:7b`, `BAAI/bge-reranker-base`, and `top_k=5`. It is stored in `experiments/results/v4/test_hierarchical_reranked/` and appears as its own split in the v4 report; it is not included in the original v4 paired statistical comparison.
- Claims are extracted locally with `llama3.2` and checked by a DeBERTa-v3 NLI model. The same checker is used for project systems and the BM25 paper-setup reproduction. Published-paper rows, where included for context, use a different dataset/checker and are not directly comparable.
- Claim F1 / faithfulness / hallucination (percent; RAGChecker metrics):

  | System | F1 | Faithfulness | Hallucination | Correctly declined controls |
  |---|---:|---:|---:|---:|
  | LLM-only | 17.8 | 0.0 | 82.3 | 0/10 |
  | BM25 + Llama 3.1 8B (paper setup) | 25.6 | 63.6 | 27.9 | 1/10 |
  | Hybrid RRF | 29.4 | 61.5 | 29.3 | 3/10 |
  | **Iterative + reranker** | **31.4** | 65.6 | 24.9 | 1/10 |
  | Corrective RAG + reranker | 25.9 | **69.1** | **23.4** | **8/10** |
  | Agentic controller + reranker | 28.3 | 67.3 | 24.7 | 7/10 |
  | *Iterative + fact-check* | 16.1 | 80.1 | 14.6 | 6/10 |
  | *Corrective + fact-check* | 11.7 | 84.8 | 11.9 | 8/10 |
- Iterative RAG achieved the highest claim F1 among the final local systems. All four retrieval systems in the v4 primary comparison significantly beat LLM-only on F1 (Holm-corrected p ≤ 0.011).
- Corrective RAG and the controller declined 8/10 and 7/10 out-of-corpus controls, respectively; each abstained on 6.7% of answerable questions. The optional fact-check substantially reduces hallucination but also lowers recall.
- The reranker increased dev Hit@5 from `0.717` to `0.792`; the final advanced systems reached test Hit@5 up to `0.811`. Calibration used the 400-question dev split; it was not pooled into the frozen-test results.
- Historical BM25, dense, and textbook-hierarchical results from v3 use an earlier generator/configuration and are not mixed into the original v4 comparison. A matched hierarchical v4-config add-on is reported separately in `results/RAGCHECKER_RESULTS_v4.md`. See `results/RAGCHECKER_RESULTS.md` for the v3 historical report.
- Limitation: this is a small research evaluation, not clinical validation; lexical faithfulness is a diagnostic rather than clinician review.

---

## 4. Repository File Map (What Each File Is Used For)

### Core Package (`src/`)
| File | Purpose |
|---|---|
| `src/data.py` | Loaders & validators for MedQA-US and the 18-textbook chunk corpus. |
| `src/bm25.py` | BM25 lexical index builder, persistence, and search. |
| `src/dense.py` | Dense FAISS index builder, persistence, and cosine search. |
| `src/embeddings.py` | Embedding model wrappers (`nomic-embed-text`, etc.). |
| `src/hybrid.py` | Reciprocal Rank Fusion (RRF) combining BM25 + Dense (equal weights in the baseline; 0.3/0.7 inside the advanced pipelines). |
| `src/reranker.py` | Cross-encoder reranking for retrieved candidates. |
| `src/iterative.py` | Multi-round iterative retrieval with query refinement & RRF. |
| `src/corrective.py` | Corrective RAG: declines below dense similarity 0.74, accepts at coverage ≥ 0.60, otherwise one re-retrieval. |
| `src/verify.py` | High-safety fact-check: keeps only answer sentences an NLI model finds supported by the passages. |
| `src/chunking.py` | Chunking strategies (fixed, sentence-aware, parent-child). |
| `src/scope.py` | Scope detection and out-of-corpus filtering. |
| `src/subjective.py` | Structured subjective response contract (answer, citations, evidence_status, abstention). |
| `src/subjective_benchmark.py` | Subjective benchmark schema & validation. |
| `src/llm_only.py` | Baseline LLM-only generator (no retrieval). |
| `src/controller.py` | Agentic controller: classifies the question, routes it, grades the evidence; at most 4 retrieval calls. |
| `src/systems.py` | Builds the advanced pipelines; shared by the evaluation script and the web UI. |

### Archived prototypes
The mid-semester standalone prototypes (`iterative_retrival/`, `hierarchical/`, `corrective/`) were removed. The current implementations in `src/` supersede them. Their result summaries are kept in `experiments/archive/midsem_prototypes/`.

### Key Scripts (`scripts/`)
| Script | Purpose |
|---|---|
| `generate_textbook_subjective_questions.py` | Generates subjective QA benchmark directly from the 18 textbooks + BioASQ abstention controls. |
| `split_subjective_benchmark.py` | Splits benchmark into stratified dev (400) and frozen test (100). |
| `build_full_corpus_indexes.py` / `build_full_corpus_dense_index.py` | Builds persisted BM25 and FAISS dense indexes for all 125,847 chunks. |
| `run_subjective_baselines.py` / `judge_subjective_baselines.py` | Runs and judges LLM-only, BM25, Dense, and Hybrid on the subjective benchmark. |
| `build_chunk_variants.py` / `evaluate_chunking_variants.py` | Builds and evaluates the 5 chunking strategies. |
| `benchmark_retrieval_storage.py` / `benchmark_textbook_filter.py` | Benchmarks FAISS vs BM25 latency/memory and textbook metadata filtering. |
| `run_step_d1_fusion.py` | Runs fusion & reranking ablations (Phase D.1). |
| `evaluate_all_systems_subjective.py` | Unified evaluation of all retrieval systems on the subjective benchmark. |
| `evaluate_advanced_subjective.py` | Runs iterative, corrective, hierarchical and controller on a benchmark split. |
| `apply_answer_verification.py` | Applies the high-safety fact-check to finished answers. |
| `collect_dev_grading_features.py` | Collects dev-split evidence features used to calibrate the CRAG decline rule. |

### Evaluation & Data Folders
| Folder | Purpose |
|---|---|
| `evaluations/` | `ragchecker_eval.py` (RAGChecker metrics), `common_evaluation.py` (retrieval metrics), `statistical_tests.py`, `compare_reports.py`. |
| `results/` | Final v4 RAGChecker results, paired comparison, and archived v3/v2 summaries. |
| `phase_e/` | PubMedQA check, figure and deck generators, and literature comparison. |
| `ui/` | Web app (`server.py`, `static/`). |
| `datasets/` | Raw textbooks, MedQA, BioASQ, `chunk_variants/`, and `subjective/` benchmarks. |
| `indexes/` | Persisted BM25 (`full_textbooks/`, `chunk_variants_bm25/`) and FAISS (`full_textbooks_dense/`) indexes. |
| `experiments/` | Frozen results and analysis (`results/`, `analysis/`), manifests (`manifests/`), versioned v2–v4 outputs, and archived prototype summaries (`archive/`). |
| `tests/` | Unit tests for retrieval, chunking, corrective RAG, scope, and benchmark validation. |
