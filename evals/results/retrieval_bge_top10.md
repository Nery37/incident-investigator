# Retrieval ablation

110 questions from `data/golden/retrieval_golden.jsonl`, metrics at document level, latency on CPU (embedded Qdrant).

| strategy | recall@1 | recall@5 | MRR@10 | nDCG@10 | p50 ms | p95 ms | recall@5 keyword | recall@5 natural | recall@5 pt | recall@5 symptom |
|---|---|---|---|---|---|---|---|---|---|---|
| hybrid + bge-reranker-base, top 10 | 0.800 | 0.973 | 0.882 | 0.910 | 1137.3 | 1445.5 | 0.917 | 1.000 | 1.000 | 0.967 |
