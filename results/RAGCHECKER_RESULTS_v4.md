# RAGChecker evaluation of MedRAGent (v4 outputs)

- **Framework:** RAGChecker (Ru et al., NeurIPS 2024), metric formulas from Appendix B
- **Claim Extraction:** atomic claims by llama3.2:latest (temperature 0, cached per text); sentence split if extraction fails
- **Entailment Checker:** cross-encoder/nli-deberta-v3-base (argmax = entailment) over single premise sentences plus the best two-sentence window; per claim, the top-3 sentences (top-2 per chunk) with >= 25% content-word overlap are checked
- **Abstentions:** Abstained answers have zero claims: recall = F1 = 0 on answerable questions; precision and generator metrics exclude them.
- **Statistics:** Wilcoxon signed-rank on per-question F1, Holm-Bonferroni corrected; bootstrap 95% CI (2000 resamples).

## Split: test (90 answerable questions)

| System | Prec.↑ | Rec.↑ | F1↑ | CR↑ | CP↑ | CU↑ | NS(I)↓ | NS(II)↓ | Hallu.↓ | SK↓ | Faith.↑ | #Claim | F1 95% CI | Abstain (answerable) % | Correct abstain (controls) % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LLM-only (no retrieval) | 17.7 | 31.4 | 17.8 | – | – | – | 0.0 | 0.0 | 82.3 | 17.7 | 0.0 | 10.5 | 13.9–21.5 | 0.0 | 0.0 |
| Hybrid RRF RAG | 32.6 | 46.2 | 29.4 | 47.6 | 38.9 | 65.3 | 28.6 | 13.9 | 29.3 | 9.2 | 61.5 | 6.1 | 23.5–35.2 | 1.1 | 30.0 |
| Iterative RAG | 36.8 | 45.3 | 31.4 | 49.3 | 40.9 | 64.2 | 28.2 | 15.3 | 24.9 | 9.5 | 65.6 | 6.0 | 25.8–37.2 | 1.1 | 10.0 |
| Corrective RAG (CRAG) | 30.8 | 42.1 | 25.9 | 48.6 | 41.1 | 62.5 | 32.5 | 17.8 | 23.4 | 7.5 | 69.1 | 5.9 | 20.4–31.4 | 6.7 | 80.0 |
| Agentic controller | 32.9 | 43.8 | 28.3 | 49.3 | 41.1 | 65.0 | 29.4 | 17.6 | 24.7 | 8.0 | 67.3 | 6.0 | 22.7–33.7 | 6.7 | 70.0 |

Paired F1 test, f1 vs llm only (Wilcoxon, Holm-corrected):

| System | n | Mean ΔF1 (points) | p (Holm) |
|---|---:|---:|---:|
| Hybrid RRF RAG | 89 | +11.6 | 0.0002 |
| Iterative RAG | 89 | +13.6 | 0.0000 |
| Corrective RAG (CRAG) | 89 | +8.1 | 0.0103 |
| Agentic controller | 89 | +10.5 | 0.0003 |

## Split: test_verified (90 answerable questions)

| System | Prec.↑ | Rec.↑ | F1↑ | CR↑ | CP↑ | CU↑ | NS(I)↓ | NS(II)↓ | Hallu.↓ | SK↓ | Faith.↑ | #Claim | F1 95% CI | Abstain (answerable) % | Correct abstain (controls) % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Iterative RAG | 37.1 | 21.9 | 16.1 | 49.3 | 40.9 | 32.8 | 35.2 | 19.0 | 14.6 | 5.3 | 80.1 | 3.3 | 11.5–21.2 | 27.8 | 60.0 |
| Corrective RAG (CRAG) | 31.8 | 19.4 | 11.7 | 48.6 | 41.1 | 26.9 | 42.8 | 21.5 | 11.9 | 3.3 | 84.8 | 2.6 | 7.8–16.0 | 38.9 | 80.0 |

## Split: paper_setup (90 answerable questions)

| System | Prec.↑ | Rec.↑ | F1↑ | CR↑ | CP↑ | CU↑ | NS(I)↓ | NS(II)↓ | Hallu.↓ | SK↓ | Faith.↑ | #Claim | F1 95% CI | Abstain (answerable) % | Correct abstain (controls) % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 RAG | 27.1 | 43.0 | 25.6 | 42.4 | 34.6 | 66.4 | 28.5 | 20.6 | 27.9 | 8.5 | 63.6 | 7.9 | 20.5–30.9 | 3.3 | 10.0 |

Paired F1 test, f1 vs bm25 (Wilcoxon, Holm-corrected):

| System | n | Mean ΔF1 (points) | p (Holm) |
|---|---:|---:|---:|

## Split: test_hierarchical_reranked (90 answerable questions)

| System | Prec.↑ | Rec.↑ | F1↑ | CR↑ | CP↑ | CU↑ | NS(I)↓ | NS(II)↓ | Hallu.↓ | SK↓ | Faith.↑ | #Claim | F1 95% CI | Abstain (answerable) % | Correct abstain (controls) % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Textbook-hierarchical RAG | 33.0 | 47.7 | 30.2 | 47.6 | 39.1 | 67.1 | 24.9 | 18.6 | 26.2 | 10.0 | 63.8 | 6.2 | 24.3–35.7 | 1.1 | 30.0 |

## Published RAGChecker numbers (context only, different corpus and checker)

| Table | System | Prec.↑ | Rec.↑ | F1↑ | CR↑ | CP↑ | CU↑ | NS(I)↓ | NS(II)↓ | Hallu.↓ | SK↓ | Faith.↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Table 9 (BioASQ) | BM25 + Llama3-8B | 64.1 | 34.5 | 38.5 | 82.1 | 39.4 | 41.0 | 21.6 | 5.8 | 5.7 | 0.5 | 93.8 |
| Table 9 (BioASQ) | BM25 + GPT-4 | 66.1 | 43.2 | 46.5 | 82.1 | 39.4 | 51.0 | 25.0 | 5.4 | 3.4 | 0.7 | 95.9 |
| Table 9 (BioASQ) | E5-Mistral + Llama3-70B | 69.9 | 37.3 | 43.5 | 84.4 | 45.2 | 43.0 | 22.2 | 5.7 | 2.2 | 0.4 | 97.3 |
| Table 9 (BioASQ) | E5-Mistral + GPT-4 | 65.7 | 44.0 | 46.7 | 84.4 | 45.2 | 50.5 | 26.2 | 5.9 | 2.2 | 0.3 | 97.5 |
| Table 3 (10-domain avg) | BM25 + Llama3-8B | 52.1 | 43.9 | 42.1 | 74.0 | 52.3 | 54.9 | 31.3 | 6.1 | 9.8 | 1.8 | 88.4 |
| Table 3 (10-domain avg) | E5-Mistral + GPT-4 | 62.0 | 53.0 | 52.7 | 83.5 | 61.8 | 60.4 | 28.9 | 3.5 | 5.7 | 1.4 | 92.9 |
