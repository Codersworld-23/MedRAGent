# MedX.ai (MedRAGent): RAG-based expert medical tool

MedRAGent answers free-form medical questions using only evidence retrieved from 18 MBBS textbooks (125,847 chunks). It cites the passages it used, and it declines questions the textbooks cannot answer. Everything runs locally on a laptop: qwen2.5:7b and nomic-embed-text through Ollama, plus a bge-reranker-base cross-encoder on the CPU, with no paid API.

Major project, B.Tech CSE (7th semester), Punjab Engineering College, Group 52: Princy Garg, Ishita Garg, Kiranjot Kaur, Rohan Rathour. Supervisor: Dr. Padmavati.

## Quick links

- [Final evaluation results](results/RAGCHECKER_RESULTS_v4.md) · [Paper-setup comparison](results/paper_setup_comparison_v4.json)
- [End-semester presentation](Major_Project_Group52_final.pptx.pptx) · [Interactive web app](ui/)
- [Project workflow and repository guide](MedRAGent_Project_Workflow.md) · [Reproduction commands](#reproduce-the-evaluation)

## Headline results

These results come from the frozen test split: 100 questions, 90 answerable from the textbooks plus 10 out-of-corpus controls. The v4 project RAG runs use `qwen2.5:7b`; the advanced systems rerank the top 20 fused candidates with `bge-reranker-base`. The separately labeled LLM-only and BM25 paper-setup rows use their listed generators. All project rows use the same local claim extractor (`llama3.2`) and NLI checker for the 11 RAGChecker metrics (Ru et al., NeurIPS 2024).

| System | Hit@5 | Prec. | Rec. | F1 | CR | CP | CU | NS-R ↓ | NS-I ↓ | Hallu. ↓ | SK ↓ | Faith. | OOS declined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 + llama3.1:8b (RAGChecker paper's setup, reproduced) | 0.656 | 27.1 | 43.0 | 25.6 | 42.4 | 34.6 | 66.4 | 28.5 | 20.6 | 27.9 | 8.5 | 63.6 | 1/10 |
| LLM-only (qwen2.5:7b) | – | 17.7 | 31.4 | 17.8 | – | – | – | 0.0 | 0.0 | 82.3 | 17.7 | 0.0 | 0/10 |
| Hybrid RRF | 0.756 | 32.6 | 46.2 | 29.4 | 47.6 | 38.9 | 65.3 | 28.6 | 13.9 | 29.3 | 9.2 | 61.5 | 3/10 |
| **Iterative + re-ranker** | **0.811** | **36.8** | 45.3 | **31.4** | **49.3** | 40.9 | 64.2 | **28.2** | 15.3 | 24.9 | 9.5 | 65.6 | 1/10 |
| **Corrective RAG + re-ranker** | 0.800 | 30.8 | 42.1 | 25.9 | 48.6 | **41.1** | 62.5 | 32.5 | 17.8 | **23.4** | **7.5** | **69.1** | **8/10** |
| Agentic controller + re-ranker | **0.811** | 32.9 | 43.8 | 28.3 | **49.3** | **41.1** | 65.0 | 29.4 | 17.6 | 24.7 | 8.0 | 67.3 | 7/10 |
| *Iterative + fact-check (high-safety mode)* | 0.811 | 37.1 | 21.9 | 16.1 | 49.3 | 40.9 | 32.8 | 35.2 | 19.0 | 14.6 | 5.3 | 80.1 | 6/10 |
| *Corrective RAG + fact-check* | 0.800 | 31.8 | 19.4 | 11.7 | 48.6 | 41.1 | 26.9 | 42.8 | 21.5 | 11.9 | 3.3 | 84.8 | 8/10 |

- **Against the RAGChecker paper's setup on the same questions**, iterative RAG is better on 9 of 11 metrics, with significant gains in precision (+9.7, p = 0.002), F1 (+5.8, p = 0.032), claim recall (+6.9, p = 0.022) and context precision (+6.3, p = 0.027) (paired Wilcoxon, Holm-corrected; `scripts/compare_paper_setup.py`). It is slightly worse on context utilisation and self-knowledge.
- **Every final system significantly beats LLM-only on F1** (p ≤ 0.011). Retrieval cuts hallucinated claims from 82.3% to 23–29%, and the optional fact-check cuts them to 12–15% at a cost in recall.
- **The re-ranker raised dev Hit@5 from 0.717 to 0.792** and test Hit@5 of the advanced systems to 0.811.
- **Corrective RAG and the controller decline 8 and 7 of 10 out-of-corpus questions** while declining only 6.7% of answerable ones.
- The original BM25-only, dense and textbook-hierarchical rows are from v3 and are not mixed into the v4 table. The v4 BM25 row is the separately reproduced RAGChecker paper setup.

Full tables: [results/RAGCHECKER_RESULTS_v4.md](results/RAGCHECKER_RESULTS_v4.md) and [results/paper_setup_comparison_v4.json](results/paper_setup_comparison_v4.json). The v3 (llama3.2) results remain in [results/RAGCHECKER_RESULTS.md](results/RAGCHECKER_RESULTS.md).

## Deliverables

| File | What it is |
|---|---|
| [Major_Project_Group52_final.pptx.pptx](Major_Project_Group52_final.pptx.pptx) | End-semester defence deck with v4 evaluation results |
| [results/RAGCHECKER_RESULTS_v4.md](results/RAGCHECKER_RESULTS_v4.md) | Final RAGChecker metrics, confidence intervals, and paired tests |
| [results/paper_setup_comparison_v4.json](results/paper_setup_comparison_v4.json) | Paired comparison with the RAGChecker paper's setup |
| [phase_e/comparison_summary.md](phase_e/comparison_summary.md) | Literature comparison and interpretation |
| [ui/](ui/) | Web app (FastAPI and server-sent events) |
| [MedRAGent_Project_Workflow.md](MedRAGent_Project_Workflow.md) | Phase-by-phase project history and file map |
| [requirements.txt](requirements.txt) | Pinned Python dependencies |

## Setup

You need Python 3.14 and [Ollama](https://ollama.com), with both models pulled:

```bash
ollama pull qwen2.5:7b          # generator
ollama pull llama3.2            # claim extractor for the RAGChecker evaluation
ollama pull nomic-embed-text
python -m venv .venv
.venv/Scripts/activate          # Windows; use source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

The prebuilt indexes are expected in `indexes/full_textbooks/` (BM25) and `indexes/full_textbooks_dense/` (FAISS). If they are missing, rebuild them with `scripts/build_full_corpus_indexes.py` and `scripts/build_full_corpus_dense_index.py`.

## Run the web app

```bash
python -m uvicorn ui.server:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ and pick a strategy: Agentic Controller (the default), Corrective RAG, Iterative RAG, Textbook-Hierarchical RAG or Hybrid RRF. Tick **High-safety** to fact-check every answer sentence against the retrieved passages. The page shows when the indexes have finished loading. Each answer shows:

- the evidence status and the cited passages
- the books used and the latency
- a live log of the retrieval steps
- a JSON audit trail you can download

## Run the tests

```bash
python -m pytest -q        # 78 tests
```

## Reproduce the evaluation

Ollama must be running for every step below.

```bash
TEST=datasets/subjective/textbook_subjective_benchmark_v1_test.jsonl
OUT=experiments/results/v4

# 1. Generate answers (final v4 configuration) and the RAGChecker paper's setup on the same questions
python scripts/run_subjective_baselines.py --input $TEST --output-dir $OUT/test --methods llm_only hybrid --generator-model qwen2.5:7b
python scripts/evaluate_advanced_subjective.py --input $TEST --output-dir $OUT/test --systems iterative corrective controller --generator-model qwen2.5:7b --reranker-model BAAI/bge-reranker-base
python scripts/run_subjective_baselines.py --input $TEST --output-dir $OUT/paper_setup --methods bm25 --generator-model llama3.1:8b

# 2. Optional: apply the high-safety fact-check to the finished answers
python scripts/apply_answer_verification.py --run-dir $OUT/test --out-dir $OUT/test_verified

# 3. Score with the RAGChecker metrics and write the reports
python evaluations/ragchecker_eval.py score --run-dir $OUT/test --systems llm_only hybrid iterative corrective controller
python evaluations/ragchecker_eval.py score --run-dir $OUT/paper_setup --systems bm25
python evaluations/ragchecker_eval.py score --run-dir $OUT/test_verified --systems iterative corrective
python evaluations/ragchecker_eval.py report --root $OUT --splits test test_verified paper_setup --out-json results/ragchecker_v4_summary.json --out-md results/RAGCHECKER_RESULTS_v4.md
python scripts/compare_paper_setup.py --root $OUT     # paired tests against the paper's setup
```

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Retrieval and generation code. `bm25.py`, `dense.py`, `hybrid.py`, `iterative.py`, `corrective.py`, `controller.py`, `subjective.py` (answer format), `verify.py` (high-safety fact-check). `systems.py` builds the advanced pipelines for both the evaluation and the web app. |
| `evaluations/` | `ragchecker_eval.py` (RAGChecker metrics), `common_evaluation.py` (retrieval metrics), `statistical_tests.py` |
| `scripts/` | Index builders, benchmark generation and splitting, and the evaluation runners |
| `datasets/subjective/` | The 500-question benchmark and its 400 dev / 100 test split |
| `experiments/results/v4/` | Final answers (qwen2.5:7b + re-ranker) in `test/`, fact-checked versions in `test_verified/`, and the RAGChecker paper's setup in `paper_setup/`, each with RAGChecker scores |
| `experiments/results/v3/` | Final answers from the 8 systems (`test/`) and the fact-checked versions (`test_verified/`), with their RAGChecker scores |
| `experiments/analysis/v3_dev_calibration/` | Dev-split evidence for the CRAG decline threshold and the rejected alternatives |
| `experiments/results/` | Earlier frozen runs: MedQA MCQ baseline and Phase D (retrieval metrics) |
| `experiments/archive/` | Summaries of the mid-semester prototypes, kept for the record |
| `phase_e/` | Figure and deck generators (`report_figures_v4.py` for the report figures), literature comparison |
| `results/` | Final RAGChecker results and the comparative-advantage write-up (earlier v2 results in `results/v2/`) |
| `ui/` | Web app server and static front end |
| `tests/` | Unit tests |

## Limitations

- The test set is small: 90 answerable questions and 10 controls.
- The decline threshold was calibrated against BioASQ out-of-corpus controls; other off-topic questions may behave differently.
- The RAGChecker paper's setup was reproduced with llama3.1:8b, because the original Llama3-8B is not served locally.
- Claims are checked by a local 3B model and an NLI model, not a GPT-4-class judge. Absolute scores are therefore not directly comparable with the RAGChecker paper's.
- PubMedQA was evaluated in BM25 no-LLM mode; the optional Ollama `--mode frozen` run remains pending.
- This is a research prototype. It is not validated for clinical use.
