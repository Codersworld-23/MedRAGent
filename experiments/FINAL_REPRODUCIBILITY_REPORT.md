# MedRAGent — Final Reproducibility Package (Step E.4)

- **Repository:** `Codersworld-23/MedRAGent` (`main`)
- **Pinned Base Commit:** `9e3f552` (prior to Phase E package commit)
- **Python Runtime:** `Python 3.13`
- **Dependencies:** Pinned in [requirements.txt](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/requirements.txt)

---

## 1. Reproducible Commands

### A. Install Dependencies
```bash
pip install -r requirements.txt
```

### B. Verify Core Controller, Phase D Metrics & PubMedQA Unit Tests
```bash
python -m pytest tests/test_controller.py tests/test_phase_d_metrics.py tests/test_pubmedqa_eval.py -q
```
- **Verified Output:** `12 passed in 0.42s`

### C. Launch Interactive Glassmorphism UI (Version 1)
```bash
python -m uvicorn ui.server:app --host 127.0.0.1 --port 8000
```
- Open `http://127.0.0.1:8000/` (includes live SSE Background Trace toggle, 18-textbook index health check, and JSON audit export).

### D. Run Phase D Frozen 18-Textbook Subjective Evaluation (Requires Local Ollama)
> Requires `ollama` running on `http://127.0.0.1:11434` with `nomic-embed-text:latest` and `llama3.2:latest`.
```bash
python scripts/evaluate_advanced_subjective.py --top-k 5
```
- **Frozen Results:** [subjective_phase_d_comparison.json](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/experiments/results/phase_d/subjective_phase_d_comparison.json)

### E. Run Step E.1 External Validation on PubMedQA (`pqa_labeled`)
```bash
# No-LLM BM25 baseline (runs without Ollama):
python scripts/evaluate_pubmedqa.py --limit 100 --mode bm25

# Full frozen Hybrid + Agentic Controller run (requires Ollama):
python scripts/evaluate_pubmedqa.py --limit 100 --mode frozen
```
- **Saved BM25 Baseline:** [pubmedqa_bm25_summary.json](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/experiments/results/phase_e/pubmedqa_bm25_summary.json)

---

## 2. Summary of Verified Artifacts
- **Phase D Frozen Benchmark (`n=100`, 90 retrieval-labeled):**
  - `Hybrid (BM25 + Dense RRF 0.3:0.7)`: `Hit@5 = 0.7556`, `Recall@5 = 0.7167`, `MRR = 0.5993`
  - `Corrective (CRAG)`: `Hit@5 = 0.6889`, `Recall@5 = 0.6444`, `MRR = 0.5661`, `Abstention Rate = 0.59`
  - `Hierarchical (2-Level Textbook)`: `Hit@5 = 0.6444`, `Lexical Faithfulness = 0.7350`
  - `Agentic Controller`: `Hit@5 = 0.6444`, `Abstention Rate = 0.31`
- **Phase E.1 External Validation (`PubMedQA pqa_labeled`, `n=100`, `bm25` mode):**
  - `Decision Accuracy = 0.3700`, `Macro-F1 = 0.2948`, `Lexical Faithfulness = 0.9967`, `Mean Latency = 941.9 ms`
- **Phase E.3 Literature Comparison:**
  - [comparison_table.jsonl](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/experiments/literature/comparison_table.jsonl) (`10` entries)
  - [comparison_summary.md](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/experiments/literature/comparison_summary.md)
