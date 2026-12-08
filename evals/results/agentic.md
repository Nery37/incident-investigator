# Phase 4: agentic RAG

Judge score by question type (1 correct, 0.5 partial, 0 wrong).

| system | local (n=25) | multi_hop (n=20) | global (n=8) | all | item recall | $ / question | LLM calls | p50 s | p95 s |
|---|---|---|---|---|---|---|---|---|---|---|
| fixed RAG (hybrid top 8) | 0.92 | 0.53 | 0.25 | 0.66 | 0.67 | 0.0008 | 1.0 | 3.3 | 6.5 |
| fixed GraphRAG (local + text) | 0.88 | 0.90 | 0.38 | 0.81 | 0.75 | 0.0014 | 1.0 | 2.8 | 6.6 |
| agentic RAG (plan, tools, grade, retry) | 0.98 | 0.90 | 0.81 | 0.92 | 0.90 | 0.0017 | 5.1 | 8.3 | 19.5 |

The agent retried (rewrite + new retrieval) on 9 of 53 questions. Judge: gpt-4.1-mini; costs exclude the judge.
