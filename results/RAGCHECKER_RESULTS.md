# RAGChecker evaluation of MedRAGent (v3 outputs)

- **Framework:** RAGChecker (Ru et al., NeurIPS 2024), metric formulas from Appendix B
- **Claim Extraction:** atomic claims by llama3.2:latest (temperature 0, cached per text); sentence split if extraction fails
- **Entailment Checker:** cross-encoder/nli-deberta-v3-base (argmax = entailment) over single premise sentences plus the best two-sentence window; per claim, the top-3 sentences (top-2 per chunk) with >= 25% content-word overlap are checked
- **Abstentions:** Abstained answers have zero claims: recall = F1 = 0 on answerable questions; precision and generator metrics exclude them.
- **Statistics:** Wilcoxon signed-rank on per-question F1, Holm-Bonferroni corrected; bootstrap 95% CI (2000 resamples).

## Split: test (90 answerable questions)

| System | Prec.↑ | Rec.↑ | F1↑ | CR↑ | CP↑ | CU↑ | NS(I)↓ | NS(II)↓ | Hallu.↓ | SK↓ | Faith.↑ | #Claim | F1 95% CI | Abstain (answerable) % | Correct abstain (controls) % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LLM-only (no retrieval) | 19.1 | 26.6 | 17.8 | – | – | – | 0.0 | 0.0 | 80.9 | 19.1 | 0.0 | 7.8 | 14.0–21.8 | 0.0 | 0.0 |
| BM25 RAG | 28.5 | 41.8 | 26.6 | 42.4 | 34.6 | 66.2 | 26.9 | 18.4 | 29.3 | 11.5 | 59.2 | 8.6 | 21.8–31.7 | 0.0 | 10.0 |
| Dense RAG | 28.2 | 44.1 | 26.3 | 44.3 | 37.8 | 61.9 | 28.8 | 22.8 | 25.5 | 10.3 | 64.2 | 8.6 | 21.4–31.4 | 1.1 | 0.0 |
| Hybrid RRF RAG | 28.1 | 44.6 | 27.7 | 47.6 | 38.9 | 64.4 | 28.4 | 18.2 | 28.3 | 8.8 | 62.9 | 8.8 | 23.1–32.3 | 1.1 | 0.0 |
| Iterative RAG | 28.0 | 47.2 | 28.5 | 44.3 | 38.9 | 67.5 | 28.3 | 24.5 | 24.4 | 9.5 | 66.1 | 9.1 | 23.5–33.6 | 2.2 | 0.0 |
| Corrective RAG (CRAG) | 29.2 | 43.1 | 27.2 | 45.5 | 38.7 | 59.2 | 28.0 | 23.1 | 23.6 | 7.9 | 68.5 | 8.0 | 22.5–31.9 | 7.8 | 70.0 |
| Textbook-hierarchical RAG | 24.6 | 42.0 | 24.6 | 42.6 | 36.0 | 62.8 | 25.5 | 25.9 | 29.8 | 8.5 | 61.7 | 8.6 | 20.4–29.2 | 2.2 | 0.0 |
| Agentic controller | 25.6 | 40.6 | 22.7 | 44.6 | 38.0 | 62.5 | 28.3 | 21.2 | 28.8 | 9.4 | 61.8 | 8.3 | 18.6–26.9 | 8.9 | 70.0 |

Paired F1 test, f1 vs llm only (Wilcoxon, Holm-corrected):

| System | n | Mean ΔF1 (points) | p (Holm) |
|---|---:|---:|---:|
| BM25 RAG | 89 | +8.8 | 0.0089 |
| Dense RAG | 89 | +8.5 | 0.0171 |
| Hybrid RRF RAG | 89 | +9.9 | 0.0043 |
| Iterative RAG | 89 | +10.7 | 0.0013 |
| Corrective RAG (CRAG) | 89 | +9.4 | 0.0076 |
| Textbook-hierarchical RAG | 89 | +6.8 | 0.0171 |
| Agentic controller | 89 | +5.0 | 0.0352 |

Paired F1 test, f1 vs bm25 (Wilcoxon, Holm-corrected):

| System | n | Mean ΔF1 (points) | p (Holm) |
|---|---:|---:|---:|
| LLM-only (no retrieval) | 89 | -8.8 | 0.0155 |
| Dense RAG | 89 | -0.3 | 1.0000 |
| Hybrid RRF RAG | 89 | +1.1 | 1.0000 |
| Iterative RAG | 89 | +1.9 | 1.0000 |
| Corrective RAG (CRAG) | 89 | +0.6 | 1.0000 |
| Textbook-hierarchical RAG | 89 | -2.0 | 1.0000 |
| Agentic controller | 89 | -3.9 | 1.0000 |

## Split: test_verified (90 answerable questions)

| System | Prec.↑ | Rec.↑ | F1↑ | CR↑ | CP↑ | CU↑ | NS(I)↓ | NS(II)↓ | Hallu.↓ | SK↓ | Faith.↑ | #Claim | F1 95% CI | Abstain (answerable) % | Correct abstain (controls) % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LLM-only (no retrieval) | 19.1 | 26.6 | 17.8 | – | – | – | 0.0 | 0.0 | 80.9 | 19.1 | 0.0 | 7.8 | 14.0–21.8 | 0.0 | 0.0 |
| Hybrid RRF RAG | 28.9 | 27.4 | 18.2 | 47.6 | 38.9 | 43.0 | 38.6 | 26.6 | 11.5 | 5.0 | 83.5 | 5.0 | 13.3–23.7 | 16.7 | 60.0 |
| Iterative RAG | 25.7 | 27.3 | 17.6 | 44.3 | 38.9 | 46.3 | 37.7 | 34.7 | 9.8 | 4.5 | 85.7 | 5.1 | 13.2–22.5 | 11.1 | 50.0 |
| Agentic controller | 22.2 | 23.6 | 13.9 | 44.6 | 38.0 | 38.7 | 38.9 | 32.0 | 14.4 | 2.6 | 82.9 | 4.7 | 9.5–19.0 | 24.4 | 70.0 |

Paired F1 test, f1 vs llm only (Wilcoxon, Holm-corrected):

| System | n | Mean ΔF1 (points) | p (Holm) |
|---|---:|---:|---:|
| Hybrid RRF RAG | 89 | +0.4 | 1.0000 |
| Iterative RAG | 89 | -0.2 | 1.0000 |
| Agentic controller | 89 | -3.9 | 0.2113 |

## Published RAGChecker numbers (context only, different corpus and checker)

| Table | System | Prec.↑ | Rec.↑ | F1↑ | CR↑ | CP↑ | CU↑ | NS(I)↓ | NS(II)↓ | Hallu.↓ | SK↓ | Faith.↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Table 9 (BioASQ) | BM25 + Llama3-8B | 64.1 | 34.5 | 38.5 | 82.1 | 39.4 | 41.0 | 21.6 | 5.8 | 5.7 | 0.5 | 93.8 |
| Table 9 (BioASQ) | BM25 + GPT-4 | 66.1 | 43.2 | 46.5 | 82.1 | 39.4 | 51.0 | 25.0 | 5.4 | 3.4 | 0.7 | 95.9 |
| Table 9 (BioASQ) | E5-Mistral + Llama3-70B | 69.9 | 37.3 | 43.5 | 84.4 | 45.2 | 43.0 | 22.2 | 5.7 | 2.2 | 0.4 | 97.3 |
| Table 9 (BioASQ) | E5-Mistral + GPT-4 | 65.7 | 44.0 | 46.7 | 84.4 | 45.2 | 50.5 | 26.2 | 5.9 | 2.2 | 0.3 | 97.5 |
| Table 3 (10-domain avg) | BM25 + Llama3-8B | 52.1 | 43.9 | 42.1 | 74.0 | 52.3 | 54.9 | 31.3 | 6.1 | 9.8 | 1.8 | 88.4 |
| Table 3 (10-domain avg) | E5-Mistral + GPT-4 | 62.0 | 53.0 | 52.7 | 83.5 | 61.8 | 60.4 | 28.9 | 3.5 | 5.7 | 1.4 | 92.9 |
