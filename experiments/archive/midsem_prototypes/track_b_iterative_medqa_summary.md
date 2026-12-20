# MedX evaluation summary

## MedQA psychiatry (multiple choice)

| Config | n | Accuracy | 95% CI | DSM-answerable acc. | Other acc. | Wrongly refused | Fixed vs closed book | Broke vs closed book |
|---|---|---|---|---|---|---|---|---|
| closed_book | 91 | 0.912 | 0.836-0.955 | 0.923 (n=39) | 0.904 (n=52) | 0.011 | - | - |
| rag_r1 | 91 | 0.923 | 0.850-0.962 | 0.949 (n=39) | 0.904 (n=52) | 0.011 | 1 | 0 |
| rag_r3 | 91 | 0.923 | 0.850-0.962 | 0.974 (n=39) | 0.885 (n=52) | 0.011 | 2 | 1 |

## MedQA out-of-scope controls (should answer OUT_OF_SCOPE)

| Config | n | Refused (desired) | 95% CI | Answered anyway | Question ids answered |
|---|---|---|---|---|---|
| closed_book | 30 | 1.000 | 0.886-1.000 | 0 | - |
| rag_r1 | 30 | 1.000 | 0.886-1.000 | 0 | - |
| rag_r3 | 30 | 1.000 | 0.886-1.000 | 0 | - |

## Generated DSM-5 questions

| Rounds | n | Hit | Recall | All found | MRR | Correctness | Completeness | Faithfulness | Valid citations | Rounds used | Wrongly refused |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 78 | 0.779 | 0.693 | 0.610 | 0.572 | 4.22 | 4.04 | 4.34 | 1.000 | 0.97 | 2 |
| 3 | 78 | 0.795 | 0.735 | 0.679 | 0.574 | 4.47 | 4.33 | 4.54 | 1.000 | 1.50 | 2 |

Hit / Recall / All found / MRR: whether the chunks the question was written from are among the sources
passed to the answer model. Correctness, completeness, faithfulness: judge-LLM grades from 1 to 5.

By question type, rounds=1:

| Type | n | Recall | Correctness |
|---|---|---|---|
| clinical_application | 7 | 0.857 | 4.43 |
| course_and_risk | 5 | 0.800 | 4.20 |
| definition | 7 | 0.571 | 3.86 |
| diagnostic_criteria | 19 | 0.842 | 4.58 |
| diagnostic_distinction | 9 | 0.667 | 4.44 |
| multi_chunk_adjacent | 9 | 0.667 | 4.00 |
| multi_chunk_distant | 15 | 0.422 | 3.53 |
| safety_or_limitation | 6 | 0.833 | 5.00 |

By question type, rounds=3:

| Type | n | Recall | Correctness |
|---|---|---|---|
| clinical_application | 7 | 0.857 | 4.43 |
| course_and_risk | 5 | 0.800 | 5.00 |
| definition | 7 | 0.571 | 3.57 |
| diagnostic_criteria | 19 | 0.842 | 4.63 |
| diagnostic_distinction | 9 | 0.778 | 4.56 |
| multi_chunk_adjacent | 9 | 0.833 | 4.33 |
| multi_chunk_distant | 16 | 0.490 | 4.38 |
| safety_or_limitation | 6 | 0.833 | 5.00 |

