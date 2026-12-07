# Retrieval ablation

110 questions from `data/golden/retrieval_golden.jsonl`, metrics at document level, latency on CPU (embedded Qdrant).

| strategy | recall@1 | recall@5 | MRR@10 | nDCG@10 | p50 ms | p95 ms | recall@5 keyword | recall@5 natural | recall@5 pt | recall@5 symptom |
|---|---|---|---|---|---|---|---|---|---|---|
| hybrid + bge-reranker-base | 0.818 | 0.982 | 0.893 | 0.918 | 4343.7 | 5842.5 | 0.917 | 1.000 | 1.000 | 1.000 |
| hybrid + bge-reranker-base as a vote (RRF) | 0.818 | 0.982 | 0.880 | 0.910 | 4170.7 | 5392.9 | 0.958 | 1.000 | 1.000 | 0.967 |
