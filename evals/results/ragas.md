# Phase 7: RAGAS

Evaluator LLM: gpt-4o-mini. 210 samples.

## Per system (all questions)

| system | faithfulness | answer_relevancy | context_precision | context_recall | judge (correctness) | doc recall (code) | n |
|---|---|---|---|---|---|---|---|
| fixed RAG (hybrid top 8) | 0.96 | 0.88 | 0.65 | 0.68 | 0.66 | 0.59 | 53 |
| GraphRAG local + text | 0.93 | 0.93 | 0.66 | 0.75 | 0.79 | 0.82 | 53 |
| agentic RAG | 0.96 | 0.92 | 0.84 | 0.86 | 0.90 | 0.89 | 53 |
| supervisor + specialists | 0.88 | 0.88 | 0.73 | 0.76 | 0.80 | 0.84 | 51 |

## faithfulness by question type

| system | local | multi_hop | global |
|---|---|---|---|
| fixed RAG (hybrid top 8) | 0.99 | 0.92 | 0.98 |
| GraphRAG local + text | 0.97 | 0.89 | 0.90 |
| agentic RAG | 0.98 | 0.91 | 1.00 |
| supervisor + specialists | 0.82 | 0.90 | 0.99 |

## context_recall by question type

| system | local | multi_hop | global |
|---|---|---|---|
| fixed RAG (hybrid top 8) | 0.94 | 0.53 | 0.23 |
| GraphRAG local + text | 0.82 | 0.87 | 0.23 |
| agentic RAG | 0.85 | 0.90 | 0.81 |
| supervisor + specialists | 0.75 | 0.84 | 0.60 |

## Does RAGAS agree with the ground truth? (Spearman rank correlation, all samples)

| RAGAS metric | vs doc recall (code) | vs correctness judge |
|---|---|---|
| faithfulness | -0.00 | 0.08 |
| answer_relevancy | 0.16 | 0.08 |
| context_precision | 0.45 | 0.50 |
| context_recall | 0.54 | 0.63 |

1 metric calls failed out of 840.
