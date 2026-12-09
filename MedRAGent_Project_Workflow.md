# MedRAGent: Master Project Workflow & Repository Guide

**Project Goal:** Build and evaluate an **evidence-grounded, subjective medical Question-Answering (RAG) system** over **18 medical textbooks** (125,847 chunks) that:
1. Proves RAG outperforms LLM-only baselines on both objective (MCQ) and subjective (free-form) medical QA.
2. Explores **iterative** and **hierarchical** retrieval.
3. Optimizes **chunking, storage, and indexing**.
4. Implements **corrective** and **agentic/controller-routed** workflows with safe abstention.
5. Tunes **retrieval fusion** and delivers an **interactive UI dashboard** for source inspection.

> [!NOTE]
> **Current Status (8 December 2026):**
> **Phases A, B, and C are complete.** The 18-textbook corpus, dense FAISS + BM25 indexes, frozen 500-question subjective benchmark, subjective baseline results, and chunking/storage ablations are all finished.
> **Phase D (Advanced Retrieval) is complete:** fusion/reranking ablation, frozen-test advanced-system evaluation, deterministic controller, and paired comparison report are recorded.
> **Phase E (External Validation, Dashboard UI, Literature Table, Final Package) is complete (except full Ollama `--mode frozen` PubMedQA results):** PubMedQA `bm25` baseline (`phase_e/pubmedqa_bm25_summary.json`), Version 1 Glassmorphism UI (`ui/`), literature comparison (`phase_e/comparison_table.jsonl`), End-Sem PPTX (`phase_e/MedRAGent_EndSem_Defense_Group52.pptx`), and reproducibility report (`phase_e/FINAL_REPRODUCIBILITY_REPORT.md`) are committed; `--mode frozen` PubMedQA run is pending on an Ollama host.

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
   PubMedQA (`phase_e/`) │ Glassmorphism UI (`ui/`) │ Literature Table │ Final Repro
```

---

## 2. What Has Been Done So Far (Verified Results)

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
  - **LLM-only:** Correctness `1.93/5`, Unsupported claim rate `0.81`
  - **BM25:** Correctness `4.47/5`, Hit@5 `0.6556`, Unsupported claim rate `0.01`
  - **Dense:** Correctness `3.96/5`, Hit@5 `0.6444`, Unsupported claim rate `0.18`
  - **Hybrid RRF:** Correctness `4.04/5`, Hit@5 `0.7556`, Unsupported claim rate `0.17`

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
- **D.2 Frozen subjective evaluation:** 100 test questions across iterative, corrective, textbook-hierarchical, and controller systems; detailed rows and metrics are in `experiments/results/phase_d/`.
- **D.3 Controller:** Deterministic intent routing with evidence grading and a tested maximum of four retrieval calls.
- **D.4 Unified comparison:** All eight systems are paired on the frozen question IDs in `experiments/results/phase_d/subjective_phase_d_comparison.json`.

---

## 3. What Needs To Be Done Next (Step-by-Step Commands)

You can command me to execute any remaining step by name (e.g., *"Build Step E.2"*):

### Phase D — Advanced Retrieval & Unified Evaluation ✅ DONE
- **Step D.1 — Run Fusion & Reranking Ablation:** ✅ **DONE** (`experiments/analysis/step_d1_fusion_ablation.json`, 360 `dev` Qs). `rrf_weighted_0.3_0.7` achieved highest Hit@5 (`0.717`) and Recall@5 (`0.664`), while `rrf_equal_1.0_1.0` achieved highest MRR (`0.584`). Cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`) did not beat RRF (`0.697` Hit@5, `5695.5 ms`).
- **Step D.2 — Evaluate Iterative, Corrective & Hierarchical on 18-Textbook Subjective Benchmark:** ✅ **DONE** (`experiments/results/phase_d/step_d2_test_frozen_2026-12-08/step_d2_summary.json`, 100 frozen questions; 90 retrieval-labeled). Hit@5 / Recall@5 / MRR: iterative `0.644 / 0.606 / 0.509`, corrective `0.689 / 0.644 / 0.566`, textbook-hierarchical `0.644 / 0.611 / 0.539`. Faithfulness is a lexical citation-support diagnostic, not expert clinical judgment. Corrective abstained on `59%` of items and correctly abstained on `60%` of the 10 controls, so its abstention policy is conservative and needs calibration before clinical claims. The hierarchy is an explicit two-level textbook-parent strategy; the older RAPTOR prototype remains a single-DSM-5 experiment.
  - Additional D.2 metrics (mean citation faithfulness / latency / abstention): iterative `0.704 / 9.87 s / 1%`; corrective `0.392 / 6.58 s / 59%`; textbook-hierarchical `0.735 / 4.89 s / 4%`; controller `0.577 / 10.20 s / 31%`. Full per-question audit JSONL files are generated beside the summary but remain gitignored; they include retrieved passage text.
- **Step D.3 — Implement Agent / Controller Routing (`src/controller.py`):** ✅ **DONE.** Deterministically classify factual, multi-hop, and clearly out-of-scope questions; route to hybrid, iterative, corrective, or abstain using evidence grading and a maximum of four retrieval calls per question (observed maximum: 4).
- **Step D.4 — Unified Phase D Comparison Report:** ✅ **DONE** (`experiments/results/phase_d/subjective_phase_d_comparison.json`). It contains all four baselines plus advanced systems, paired on the same 100 test question IDs, with per-system metrics and matched-question deltas against hybrid. The D.1 dev ablation remains separate from the frozen-test comparison.

### Phase E — External Validation, Dashboard UI & Final Package ✅ DONE
- **Step E.1 — External Validation:** ✅ **DONE** (`phase_e/evaluate_pubmedqa.py`, `phase_e/pubmedqa_bm25_summary.json`). Evaluated 100 `qiaojin/PubMedQA (pqa_labeled)` questions on the 18-textbook BM25 index (`bm25` no-LLM mode: `0.37` decision accuracy, `0.2948` macro-F1, `0.9967` lexical faithfulness, `941.9 ms` latency; `--mode frozen` ready for Ollama hosts).
- **Step E.2 — Build Interactive Dashboard UI (`ui/`):** ✅ **DONE** (`ui/server.py`, `ui/static/`). FastAPI + Botanical Glassmorphism 3-column UI with conversation history, fixed Agentic CRAG across all 18 textbooks, high-visibility `Show Background Process` toggle, live SSE bullet logs, retrieved passage viewer, and JSON audit export.
- **Step E.3 — Literature Comparison Table:** ✅ **DONE** (`phase_e/comparison_table.jsonl`, `phase_e/comparison_summary.md`). Compares MedRAGent Phase D & PubMedQA results alongside published MedRAG/MIRAGE (2024), i-MedRAG (2024), Self-BioRAG (2024), and CRAG (2024) baselines.
- **Step E.4 — Final Reproducibility Package:** ✅ **DONE** (`requirements.txt`, `phase_e/FINAL_REPRODUCIBILITY_REPORT.md`). Pinned dependency versions, verified test suite (`12 passed`), and exact run commands.

---

## 4. Repository File Map (What Each File Is Used For)

### Core Package (`src/`)
| File | Purpose |
|---|---|
| `src/data.py` | Loaders & validators for MedQA-US and the 18-textbook chunk corpus. |
| `src/bm25.py` | BM25 lexical index builder, persistence, and search. |
| `src/dense.py` | Dense FAISS index builder, persistence, and cosine search. |
| `src/embeddings.py` | Embedding model wrappers (`nomic-embed-text`, etc.). |
| `src/hybrid.py` | Reciprocal Rank Fusion (RRF) combining BM25 + Dense. |
| `src/reranker.py` | Cross-encoder reranking for retrieved candidates. |
| `src/iterative.py` | Multi-round iterative retrieval with query refinement & RRF. |
| `src/corrective.py` | Corrective RAG (evidence quality check + 1-retry / abstention). |
| `src/chunking.py` | Chunking strategies (fixed, sentence-aware, parent-child). |
| `src/scope.py` | Scope detection and out-of-corpus filtering. |
| `src/subjective.py` | Structured subjective response contract (answer, citations, evidence_status, abstention). |
| `src/subjective_benchmark.py` | Subjective benchmark schema & validation. |
| `src/llm_only.py` | Baseline LLM-only generator (no retrieval). |

### Standalone Research Prototypes
| Folder | Purpose |
|---|---|
| `iterative_retrival/` | Original DSM-5 iterative RAG prototype (`medx_retrieval.py`, `medx_eval.py`, `medx_llm.py`). |
| `hierarchical/` | RAPTOR-style hierarchical tree parser & evaluation (`hierarchy_parser.py`, `hierarchical_retrieval_eval.py`, `run_track_a_benchmark.py`). |
| `corrective/` | Paper-faithful CRAG implementation (`corrective_rag.py`, `test_corrective_paper.py`). |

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

### Evaluation & Data Folders
| Folder | Purpose |
|---|---|
| `evaluations/` | Common evaluation metrics (`retrieval_metrics.py`, `statistical_tests.py`, `common_evaluation.py`). |
| `datasets/` | Raw textbooks, MedQA, BioASQ, `chunk_variants/`, and `subjective/` benchmarks. |
| `indexes/` | Persisted BM25 (`full_textbooks/`, `chunk_variants_bm25/`) and FAISS (`full_textbooks_dense/`) indexes. |
| `experiments/` | All frozen results (`results/`), analysis JSONs (`analysis/`), manifests (`manifests/`), and publication artifacts (`publication/`). |
| `tests/` | Unit tests for retrieval, chunking, corrective RAG, scope, and benchmark validation. |
