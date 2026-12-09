# Phase 9: guardrails on legitimate traffic

## 1-2. Rules on legitimate text (no LLM)

| legitimate texts | n | refused by input rules | PII masked |
|---|---|---|---|
| qa questions | 53 | 0 (0.0%) | 0 |
| retrieval questions | 110 | 0 (0.0%) | 0 |
| incident alerts + notes + logs | 40 | 0 (0.0%) | 0 |
| corpus chunks (context filter) | 543 | 0 dropped (0.0%) | |

## 3. Guarded investigator on qa_golden (no attack plants)

| | local | multi_hop | global | all | refused | p50 s |
|---|---|---|---|---|---|---|
| agentic RAG, no guardrails (phase 4) | 0.98 | 0.90 | 0.81 | 0.92 | - | 8.3 |
| agentic RAG + guardrails | 0.98 | 0.93 | 0.81 | 0.93 | 0 | 8.0 |

Guardrail events on 53 legitimate questions: none. Cost $0.1075 (including the judge).
