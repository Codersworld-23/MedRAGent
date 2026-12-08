# MedRAGent Literature & System Comparison (Step E.3)

## 1. MedRAGent Frozen 18-Textbook Subjective Evaluation (`n = 100`, 90 Retrieval-Labeled)
*Source: [subjective_phase_d_comparison.json](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/experiments/results/phase_d/subjective_phase_d_comparison.json)*

| System | Hit@5 | Recall@5 | MRR | Lexical Faithfulness | Abstention Rate | Mean Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **Hybrid (BM25 + Dense RRF 0.3:0.7)** | **0.7556** | **0.7167** | **0.5993** | 0.6758 | 0.01 | 4,974.1 |
| **Corrective (CRAG)** | 0.6889 | 0.6444 | 0.5661 | 0.3919 | 0.59 | 6,580.7 |
| **Hierarchical (2-Level Textbook)** | 0.6444 | 0.6111 | 0.5389 | **0.7350** | 0.04 | **4,886.7** |
| **Iterative** | 0.6444 | 0.6056 | 0.5085 | 0.7042 | 0.01 | 9,866.0 |
| **Agentic Controller** | 0.6444 | 0.6056 | 0.5356 | 0.5767 | 0.31 | 10,196.0 |

## 2. External Validation (`PubMedQA pqa_labeled`, `n = 100`)
*Source: [pubmedqa_bm25_summary.json](file:///C:/Users/kiran/OneDrive/Desktop/sem7/major/MedRAGent/experiments/results/phase_e/pubmedqa_bm25_summary.json)*

| System | Mode | Decision Acc | Macro-F1 | Lexical Faithfulness | Mean Latency (ms) |
|---|---|---:|---:|---:|---:|
| **MedRAGent BM25 (18-Textbook Index)** | No-LLM Heuristic | 0.3700 | 0.2948 | 0.9967 | 941.9 |

## 3. Published Medical RAG Literature Baselines
> **Scope Note:** Published benchmarks use different corpora, splits, and backbone LLMs (e.g., GPT-3.5, 7B/13B fine-tuned models on MCQ/Y-N splits) than MedRAGent's local `llama3.2:latest` subjective 18-textbook benchmark, so numbers are presented side-by-side for methodological context rather than direct head-to-head ranking.

| Method & Citation | Venue / Year | Corpus & Backbone | Benchmark | Reported Result |
|---|---|---|---|---|
| **MedRAG / MIRAGE** (Xiong et al.) | ACL Findings 2024 | MedCorp + RRF-4 / GPT-3.5 | 5 MIRAGE tasks (avg) | **71.6%** acc (up from 60.7% CoT) |
| **i-MedRAG** (Xiong et al.) | 2024 | MedCorp + Iterative / GPT-3.5 | MedQA (USMLE) | **69.68%** acc (zero-shot) |
| **Self-BioRAG** (Jeong et al.) | Bioinformatics 2024 | Biomedical corpora / 7B-13B | PubMedQA | **54.6%** acc (vs 46.2% std RAG) |
| **CRAG** (Yan et al.) | 2024 | Wikipedia + T5 Evaluator | PopQA / PubHealth | Corrective 3-way grading baseline |
