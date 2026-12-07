# Retrieval ablation (all runs)

110 questions, document-level metrics, CPU, embedded Qdrant. MS MARCO = `Xenova/ms-marco-MiniLM-L-6-v2`; bge = `BAAI/bge-reranker-base`; rerankers see the top 30 hybrid chunks unless noted.

| strategy | recall@1 | recall@5 | MRR@10 | nDCG@10 | p50 ms | p95 ms | recall@5 keyword | recall@5 natural | recall@5 pt | recall@5 symptom |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 only | 0.745 | 0.955 | 0.835 | 0.873 | 16.2 | 20.9 | 0.958 | 0.925 | 1.000 | 0.967 |
| dense only | 0.609 | 0.955 | 0.757 | 0.815 | 8.6 | 11.5 | 0.958 | 0.950 | 1.000 | 0.933 |
| ColBERT only (full scan) | 0.682 | 0.936 | 0.789 | 0.834 | 93.9 | 122.7 | 0.917 | 1.000 | 0.875 | 0.900 |
| hybrid (RRF) | 0.773 | 0.964 | 0.851 | 0.885 | 31.7 | 36.9 | 0.958 | 0.950 | 1.000 | 0.967 |
| hybrid + cross-encoder | 0.636 | 0.945 | 0.777 | 0.832 | 853.1 | 1162.3 | 0.958 | 0.950 | 0.938 | 0.933 |
| hybrid + ColBERT rerank | 0.682 | 0.945 | 0.795 | 0.841 | 150.3 | 185.3 | 0.917 | 1.000 | 0.938 | 0.900 |
| hybrid + cross-encoder as a vote (RRF) | 0.718 | 0.964 | 0.820 | 0.862 | 891.5 | 1244.3 | 0.958 | 0.975 | 1.000 | 0.933 |
| hybrid + ColBERT as a vote (RRF) | 0.755 | 0.955 | 0.834 | 0.872 | 143.0 | 189.1 | 0.917 | 0.975 | 1.000 | 0.933 |
| hybrid + bge-reranker-base | 0.818 | 0.982 | 0.893 | 0.918 | 4343.7 | 5842.5 | 0.917 | 1.000 | 1.000 | 1.000 |
| hybrid + bge-reranker-base as a vote (RRF) | 0.818 | 0.982 | 0.880 | 0.910 | 4170.7 | 5392.9 | 0.958 | 1.000 | 1.000 | 0.967 |
| hybrid + bge-reranker-base, top 10 | 0.800 | 0.973 | 0.882 | 0.910 | 1137.3 | 1445.5 | 0.917 | 1.000 | 1.000 | 0.967 |
