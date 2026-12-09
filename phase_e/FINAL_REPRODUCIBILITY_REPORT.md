# MedRAGent — Final Reproducibility & Status Report

- **Repository:** `Codersworld-23/MedRAGent` (`main`)
- **Workflow Guides:** [MedRAGent_Project_Workflow.md](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/MedRAGent_Project_Workflow.md) · [MedRAGent_System_Workflow.md](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/MedRAGent_System_Workflow.md)
- **Python Runtime:** `Python 3.13`
- **Pinned Dependencies:** [requirements.txt](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/requirements.txt)

---

## 1. Overall Project Completion Status

| Phase / Step | Status | Summary & Artifacts |
|---|---|---|
| **Phases 0–C** (MCQ, 18-Book Corpus, Indexing) | ✅ **DONE** | 18 MBBS textbooks (`125,847` chunks), BM25Okapi + FAISS `IndexFlatIP`, 500-Q subjective split (`400 dev / 100 test`). |
| **Phase D** (Fusion, CRAG, Hierarchical, Controller) | ✅ **DONE** | Paired evaluation on frozen 100-Q test set ([subjective_phase_d_comparison.json](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/experiments/results/phase_d/subjective_phase_d_comparison.json)), `src/controller.py`, `src/corrective.py`. |
| **Step E.1** (External Validation — PubMedQA) | ⏳ **PARTIAL (Frozen Results Pending)** | Script & tests done ([evaluate_pubmedqa.py](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/phase_e/evaluate_pubmedqa.py)); `bm25` no-LLM baseline complete ([pubmedqa_bm25_summary.json](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/phase_e/pubmedqa_bm25_summary.json)); full Ollama `--mode frozen` results pending on Ollama host. |
| **Step E.2** (Interactive Glassmorphism UI) | ✅ **DONE** | FastAPI SSE + Botanical Glassmorphism 3-column UI ([ui/server.py](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/ui/server.py), [ui/static/](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/ui/static/index.html)) with `Show Background Process` toggle. |
| **Step E.3** (Literature Comparison Table) | ✅ **DONE** | [comparison_table.jsonl](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/phase_e/comparison_table.jsonl) & [comparison_summary.md](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/phase_e/comparison_summary.md) (`MedRAG/MIRAGE`, `i-MedRAG`, `Self-BioRAG`, `CRAG`). |
| **Step E.4** (Reproducibility & End-Sem PPTX) | ✅ **DONE** | Pinned `requirements.txt`, `12/12` passing unit tests, 18-slide Times New Roman PPTX ([MedRAGent_EndSem_Defense_Group52.pptx](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/phase_e/MedRAGent_EndSem_Defense_Group52.pptx)). |

---

## 2. Reproducible Commands

### A. Install Dependencies
```bash
pip install -r requirements.txt
```

### B. Run Unit Tests (Controller, Phase D Metrics, PubMedQA)
```bash
python -m pytest tests/test_controller.py tests/test_phase_d_metrics.py phase_e/test_pubmedqa_eval.py -q
```
- **Verified Output:** `12 passed`

### C. Launch Interactive Glassmorphism UI (`http://127.0.0.1:8000/`)
```bash
python -m uvicorn ui.server:app --host 127.0.0.1 --port 8000
```

### D. Run Phase D Frozen 18-Textbook Subjective Evaluation (Requires Local Ollama)
```bash
python scripts/evaluate_advanced_subjective.py --top-k 5
```

### E. Run Step E.1 External Validation on PubMedQA (`pqa_labeled`)
```bash
# Completed (no-LLM BM25 baseline):
python phase_e/evaluate_pubmedqa.py --limit 100 --mode bm25

# Pending (requires Ollama running with nomic-embed-text:latest & llama3.2:latest):
python phase_e/evaluate_pubmedqa.py --limit 100 --mode frozen
```

---

## 3. Verified Quantitative Results Summary
- **Phase D Frozen 18-Textbook Test (`n = 100`, 90 retrieval-labeled):**
  - `Hybrid (BM25 + Dense RRF 0.3:0.7)`: `Hit@5 = 0.7556`, `Recall@5 = 0.7167`, `MRR = 0.5993`, `Faithfulness = 0.6758`, `Latency = 4,974.1 ms`
  - `Corrective (CRAG)`: `Hit@5 = 0.6889`, `Recall@5 = 0.6444`, `MRR = 0.5661`, `Abstention = 0.59` (`60%` on out-of-scope controls)
  - `Hierarchical (2-Level Textbook)`: `Hit@5 = 0.6444`, `Recall@5 = 0.6111`, `MRR = 0.5389`, `Faithfulness = 0.7350`, `Latency = 4,886.7 ms`
  - `Iterative`: `Hit@5 = 0.6444`, `Recall@5 = 0.6056`, `MRR = 0.5085`, `Faithfulness = 0.7042`
  - `Agentic Controller`: `Hit@5 = 0.6444`, `Recall@5 = 0.6056`, `MRR = 0.5356`, `Abstention = 0.31`
- **Phase E.1 External Validation (`PubMedQA pqa_labeled`, `n = 100`, `bm25` mode):**
  - `Decision Accuracy = 0.3700`, `Macro-F1 = 0.2948`, `Lexical Faithfulness = 0.9967`, `Mean Latency = 941.9 ms` *(full `--mode frozen` results pending Ollama run)*.
