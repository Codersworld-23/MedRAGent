# MedRAGent: system and literature comparison (step E.3)

The main comparison, using the RAGChecker metrics and significance tests, is in [results/COMPARATIVE_ADVANTAGE.md](../results/COMPARATIVE_ADVANTAGE.md). This page adds retrieval metrics and the published medical-RAG baselines.

## 1. Frozen 18-textbook test split (n = 100, 90 answerable)

Sources: [subjective_phase_d_comparison.json](../experiments/results/phase_d/subjective_phase_d_comparison.json) for the retrieval metrics. `experiments/results/v3/test/` for faithfulness, abstention and latency.

| System | Hit@5 | Recall@5 | MRR | Lexical faithfulness | RAGChecker faithfulness | Abstention | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.6556 | 0.6222 | 0.5717 | 0.9325 | 59.2 | 0.01 | 8,826 |
| Dense | 0.6444 | 0.6056 | 0.5124 | 0.9188 | 64.2 | 0.01 | 10,024 |
| **Hybrid RRF (equal weights)** | **0.7556** | **0.7167** | **0.5993** | 0.9324 | 62.9 | 0.01 | 16,368 |
| Iterative | 0.6444 | 0.6056 | 0.5085 | 0.9241 | 66.1 | 0.02 | 18,818 |
| Corrective (CRAG) | 0.6889 | 0.6444 | 0.5661 | 0.8256 | **68.5** | 0.14 | 6,833* |
| Textbook-hierarchical | 0.6444 | 0.6111 | 0.5389 | **0.9432** | 61.7 | 0.02 | 21,623 |
| Agentic controller | 0.6444 | 0.6056 | 0.5356 | 0.8303 | 61.8 | 0.15 | 9,724* |

The latencies were measured while other jobs shared the GPU, so they are upper bounds. *CRAG and the controller were re-run in v3 with the GPU to themselves, so their latencies are not comparable with the other rows.

With the optional fact-check (high-safety mode), iterative RAG reaches RAGChecker faithfulness 85.7 and hallucination 9.8, close to the published BioASQ BM25 + Llama3-8B row (88.4 and 9.8 over 10 domains).

## 2. External check: PubMedQA `pqa_labeled` (n = 100)

Source: [pubmedqa_bm25_summary.json](pubmedqa_bm25_summary.json)

| System | Mode | Decision accuracy | Macro-F1 | Lexical faithfulness | Mean latency (ms) |
|---|---|---:|---:|---:|---:|
| MedRAGent BM25 (18-textbook index) | No-LLM heuristic | 0.3700 | 0.2948 | 0.9967 | 941.9 |

## 3. Published medical-RAG baselines

> The published systems use different corpora, question formats (MCQ or yes/no) and backbone models from ours. MedRAGent runs a local 3B model on subjective questions. These rows give context; they are not a head-to-head ranking.

| Method | Venue / year | Corpus and backbone | Benchmark | Reported result |
|---|---|---|---|---|
| MedRAG / MIRAGE (Xiong et al.) | ACL Findings 2024 | MedCorp + RRF-4 / GPT-3.5 | 5 MIRAGE tasks (avg) | 71.6% accuracy (60.7% with CoT alone) |
| i-MedRAG (Xiong et al.) | 2024 | MedCorp + iterative / GPT-3.5 | MedQA (USMLE) | 69.68% accuracy (zero-shot) |
| Self-BioRAG (Jeong et al.) | Bioinformatics 2024 | Biomedical corpora / 7B–13B | PubMedQA | 54.6% accuracy (46.2% with standard RAG) |
| CRAG (Yan et al.) | 2024 | Wikipedia + T5 evaluator | PopQA / PubHealth | Corrective three-way evidence grading |
| RAGChecker (Ru et al.) | NeurIPS 2024 | BioASQ, BM25 + Llama3-8B | BioASQ subset | F1 38.5, faithfulness 93.8, hallucination 5.7 |
