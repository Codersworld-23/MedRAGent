# MedRAGent

**Evidence-grounded medical question answering over 18 medical textbooks.**

MedRAGent is a local research prototype that retrieves textbook passages, generates cited answers, and can abstain when its evidence is weak or outside the corpus. It includes BM25, dense-vector, hybrid, iterative, hierarchical, corrective, and agentic retrieval approaches, plus a web interface for inspecting answers and sources.

> **Research and education only.** MedRAGent is not clinically validated and must not be used to diagnose, treat, or make patient-care decisions.

**[Evaluation results](results/RAGCHECKER_RESULTS_v4.md) | [Project workflow](MedRAGent_Project_Workflow.md) | [Presentation](Major_Project_Group52_final.pptx.pptx)**

## What it does

- Searches an 18-textbook medical corpus (125,847 chunks) using BM25 and FAISS dense retrieval.
- Combines retrieval methods with reciprocal rank fusion (RRF); supports iterative, textbook-hierarchical, corrective RAG, and a bounded agentic controller.
- Produces structured answers with citations and evidence status; offers an optional NLI-based answer verification mode.
- Provides a FastAPI web app with a live retrieval trace, selectable strategies, cited passages, and downloadable JSON audit.
- Evaluates on a frozen 100-question subjective test split and on MedQA-US; includes reproducible evaluation scripts and unit tests.

## Demo

The web app is served locally. The screenshot below is a project capture; follow [Run the web app](#run-the-web-app) to launch the current interface.

![MedRAGent web application](phase_e/assets/ui_screenshot.png)

## Evaluation snapshot

The latest claim-level evaluation uses the **frozen subjective test set**: 100 questions (90 answerable from the textbooks and 10 out-of-corpus controls). Claim metrics are percentages; Hit@5 is a proportion and control declines are shown as counts. All rows use the project's local claim extractor and NLI checker; the separately labeled BM25 paper-setup row uses a different answer-generation model.

| System                                        |           Hit@5 |       Claim F1 |   Faithfulness |  Hallucination | Controls declined |
| --------------------------------------------- | --------------: | -------------: | -------------: | -------------: | ----------------: |
| LLM-only (`qwen2.5:7b`)                     |             N/A |           17.8 |            0.0 |           82.3 |              0/10 |
| Hybrid RRF                                    |           0.756 |           29.4 |           61.5 |           29.3 |              3/10 |
| **Iterative RAG + reranker**            | **0.811** | **31.4** |           65.6 |           24.9 |              1/10 |
| Corrective RAG + reranker                     |           0.800 |           25.9 | **69.1** | **23.4** |    **8/10** |
| Agentic controller + reranker                 | **0.811** |           28.3 |           67.3 |           24.7 |              7/10 |
| BM25 + Llama 3.1 8B (paper setup, reproduced) |           0.656 |           25.6 |           63.6 |           27.9 |              1/10 |

Iterative RAG had the highest claim F1 among the evaluated local systems. The RAGChecker paper's published scores use different data and checker configurations; they are not directly comparable. The optional fact-check mode reduces hallucination further but also reduces recall.

The complete tables, confidence intervals, paired statistical tests, metric definitions, and evaluation caveats are in [the v4 results report](results/RAGCHECKER_RESULTS_v4.md). Historical BM25, dense, and textbook-hierarchical runs are retained in the versioned results folders and are not pooled with v4. A matched v4-configuration textbook-hierarchical rerun is included as a separately labeled add-on split, not as part of the original v4 comparison.

### Textbook-hierarchical RAG

Hierarchical retrieval was implemented and evaluated. It groups retrieved passages by their parent textbook and selects passages from the leading books. The historical results below are from separate Phase D retrieval and v3 RAGChecker runs on the same frozen test split; they use an earlier configuration and are not part of the v4 comparison above.

| System | Hit@5 | Recall@5 | MRR | Claim F1 | Faithfulness | Hallucination | Controls declined |
|---|---:|---:|---:|---:|---:|---:|---:|
| Textbook-hierarchical RAG (Phase D retrieval / v3 RAGChecker) | 0.644 | 0.611 | 0.539 | 24.6% | 61.7% | 29.8% | 0/10 |
| Textbook-hierarchical + BGE reranker (matched v4 add-on) | 0.744 | 0.706 | 0.669 | 30.2% | 63.8% | 26.2% | 3/10 |

The historical row combines Phase D retrieval metrics with v3 claim-level metrics and uses an earlier configuration. The matched add-on uses the v4 generator, dense index, BGE reranker, and top-k, with equal-weight RRF over 20 candidates, textbook-parent selection, then reranking within the two selected books. It was run on the same frozen 100 questions (90 answerable); one generation-schema failure was retried and preserved in the run folder, leaving 100 rows and zero final errors. The add-on is reported separately in the [v4 RAGChecker report](results/RAGCHECKER_RESULTS_v4.md); it is not included in the original v4 paired statistical comparison. See the [v3 RAGChecker report](results/RAGCHECKER_RESULTS.md) for historical metric details.

## Architecture

```text
Question
   |
   +-- Intent and scope checks
   |
   +-- BM25 + dense FAISS retrieval --> Reciprocal Rank Fusion
   |                                      |
   |        +-----------------------------+-----------------------+
   |        |                 |                      |
   |    Iterative       Corrective RAG       Textbook hierarchy
   |        +-----------------------------+-----------------------+
   |                                      |
   +-- Agentic controller ----------------+
                                          |
                           Optional cross-encoder reranker
                                          |
                    Cited answer, evidence status, or abstention
                                          |
                          Optional NLI answer verification
```

The app and evaluation pipelines are implemented in `src/`; the app is in `ui/`. See the [workflow guide](MedRAGent_Project_Workflow.md) for phase history and design details.

## Quick start

### Requirements

- Python 3.14 (the version used for the current project environment) and Git.
- [Ollama](https://ollama.com) running locally.
- Ollama models for the web app: `qwen2.5:7b` and `nomic-embed-text`.
- The 18-textbook chunk corpus and the generated BM25 and dense indexes (see [Data and index availability](#data-and-index-availability)).
- For full evaluation: `llama3.2`; the cross-encoder and NLI models are downloaded through the configured Python dependencies/model tooling.

### Install

```bash
git clone https://github.com/Codersworld-23/MedRAGent.git
cd MedRAGent
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies and download the Ollama models:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
ollama pull llama3.2
```

Start Ollama if it is not already running:

```bash
ollama serve
```

### Run the web app

In another terminal, with the virtual environment activated:

```bash
python -m uvicorn ui.server:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Choose a retrieval strategy, ask a question, and inspect its answer, citations, retrieved passages, and trace. The app requires the local textbook chunks and indexes to be available.

## Data and index availability

The subjective benchmark is included in `datasets/subjective/` (500 questions: 450 textbook-grounded questions and 50 out-of-corpus controls, split into 400 development and 100 frozen-test questions). The MedQA-US benchmark is used for the separate objective evaluation.

The full textbook corpus and generated indexes are **not included in this repository**. The books have their own licensing and distribution terms; obtain any source material lawfully. To build indexes, place the normalized textbook chunk JSONL files in `datasets/MedRAG/chunk/`, then run:

```bash
python scripts/build_full_corpus_indexes.py --method both
```

The build requires the local corpus and a running Ollama server with `nomic-embed-text` available. Evaluation commands assume the standard index paths under `indexes/full_textbooks/` and `indexes/full_textbooks_dense/`.

## Run tests

```bash
python -m pytest -q
```

## Reproduce the v4 evaluation

Evaluation runs use the frozen test split and write per-question outputs under `experiments/results/v4/`. These commands can take a long time and require Ollama, the dataset/index files, and the specified local models.

```bash
TEST=datasets/subjective/textbook_subjective_benchmark_v1_test.jsonl
OUT=experiments/results/v4

# Generate the LLM-only and hybrid runs, then the advanced systems.
python scripts/run_subjective_baselines.py \
  --input "$TEST" --output-dir "$OUT/test" \
  --methods llm_only hybrid --generator-model qwen2.5:7b

python scripts/evaluate_advanced_subjective.py \
  --input "$TEST" --output-dir "$OUT/test" \
  --systems iterative corrective controller \
  --generator-model qwen2.5:7b \
  --reranker-model BAAI/bge-reranker-base

# Reproduce the RAGChecker paper's BM25 setup on the same questions.
python scripts/run_subjective_baselines.py \
  --input "$TEST" --output-dir "$OUT/paper_setup" \
  --methods bm25 --generator-model llama3.1:8b

# Score generated runs. Claim extraction uses llama3.2 via Ollama.
python evaluations/ragchecker_eval.py score \
  --run-dir "$OUT/test" \
  --systems llm_only hybrid iterative corrective controller
python evaluations/ragchecker_eval.py score \
  --run-dir "$OUT/paper_setup" --systems bm25

# Optional: generate high-safety, NLI-verified answers and score them.
python scripts/apply_answer_verification.py \
  --run-dir "$OUT/test" --out-dir "$OUT/test_verified"
python evaluations/ragchecker_eval.py score \
  --run-dir "$OUT/test_verified" --systems iterative corrective

# Build aggregate reports and paired comparison with the paper setup.
python evaluations/ragchecker_eval.py report \
  --root "$OUT" --splits test test_verified paper_setup \
  --out-json results/ragchecker_v4_summary.json \
  --out-md results/RAGCHECKER_RESULTS_v4.md
python scripts/compare_paper_setup.py --root "$OUT"
```

The latest generated aggregate results are in `results/RAGCHECKER_RESULTS_v4.md` and `results/ragchecker_v4_summary.json`. Reproducing the full evaluation will download/load large models and may require substantial disk space and runtime.

## Repository map

| Path                      | Purpose                                                                         |
| ------------------------- | ------------------------------------------------------------------------------- |
| `src/`                  | Retrieval, generation, evidence handling, and system/controller implementations |
| `ui/`                   | FastAPI web app and static frontend                                             |
| `scripts/`              | Benchmark, index, evaluation, and verification commands                         |
| `evaluations/`          | Retrieval metrics, statistical tests, and RAGChecker scorer                     |
| `datasets/subjective/`  | Subjective benchmark and frozen splits                                          |
| `experiments/results/`  | Versioned per-question evaluation outputs                                       |
| `experiments/analysis/` | Development-set calibration and ablation outputs                                |
| `results/`              | Final aggregate reports and paired comparisons                                  |
| `phase_e/`              | External evaluation, presentation assets, and literature comparison             |
| `tests/`                | Unit and evaluation-metric tests                                                |

## Limitations

- The final subjective test contains 90 answerable questions and 10 out-of-corpus controls; results may not generalize to other populations or question distributions.
- The abstention threshold was calibrated using the development split and a limited set of controls.
- RAGChecker claim extraction and entailment use local models; scores are diagnostics and depend on those model choices.
- The optional sentence-level fact-check increases faithfulness while reducing answer recall.
- The PubMedQA result is a BM25 no-LLM evaluation; the optional Ollama `--mode frozen` evaluation has not been run.
- This project is an academic research prototype, not a medical device or clinical decision-support system.

## Team

Major project, B.Tech CSE - DS, Punjab Engineering College (Deemed to be University) :

- Princy Garg
- Ishita Garg
- Kiranjot Kaur



Supervisor: Dr. Padmavati.

## License

The project code is provided under the [MIT License](LICENSE). The medical textbooks and other third-party datasets retain their respective licenses and terms.
