# MedRAGent vs. RAGChecker (NeurIPS 2024) — 12-Metric Diagnostic Comparison

- **Script:** [evaluate_ragchecker_metrics.py](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/results/evaluate_ragchecker_metrics.py)
- **Saved JSON:** [ragchecker_comparison.json](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/results/ragchecker_comparison.json)
- **Method:** Atomic sentence/clause claim decomposition + `all-MiniLM-L6-v2` cosine (`>=0.56`) & lexical (`>=0.38`) entailment on `n=87` non-abstention frozen 18-textbook test questions.

| System | Prec.↑ | Rec.↑ | F1↑ | CR↑ | CP↑ | CU↑ | NS(I)↓ | NS(II)↓ | Hallu.↓ | SK↓ | Faith.↑ | #Claim |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **RAGChecker `BM25_Llama3-8b` (Baseline)** | 52.1 | 43.9 | 42.1 | 74.0 | 52.3 | 54.9 | 31.3 | 6.1 | 9.8 | 1.8 | 88.4 | 11 |
| **RAGChecker `BM25_GPT-4`** | 61.0 | 49.7 | 50.3 | 74.0 | 52.3 | 61.4 | 26.2 | 4.1 | 8.7 | 3.4 | 87.9 | 12 |
| **RAGChecker `E5-Mistral_Llama3-8b`** | 53.8 | 48.3 | 45.0 | 83.5 | 61.8 | 55.0 | 33.5 | 5.5 | 6.6 | 0.8 | 92.7 | 11 |
| **MedRAGent `LLM-Only` (`llama3.2`)** | 74.3 | 84.4 | 75.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 25.7 | 74.3 | 0.0 | 4.2 |
| **MedRAGent `BM25` (`llama3.2`)** | 55.9 | 46.3 | 48.5 | 73.4 | 53.1 | 51.4 | 2.9 | 3.9 | 2.1 | 2.1 | 60.2 | 1.2 |
| **MedRAGent `Dense` (`llama3.2`)** | **64.4** | **53.7** | **55.7** | **80.8** | **65.1** | **58.4** | 4.8 | 3.5 | 0.3 | 1.6 | **69.4** | 1.4 |
| **MedRAGent `Hybrid RRF` (`llama3.2`)** | 59.1 | 47.8 | 51.1 | 79.5 | 61.4 | 52.1 | **2.6** | **3.1** | **0.0** | 1.8 | 62.5 | 1.2 |
