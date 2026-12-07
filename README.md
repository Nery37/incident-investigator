# incident-investigator

On-call copilot for a fictional fintech ("Pagare", ~50 services): it answers *"why did checkout fail at 14:00?"*
by combining runbooks, postmortems, architecture decisions and the service dependency graph.

Built as a study-and-portfolio project that measures every technique it uses: hybrid search, reranking and
late interaction (ColBERT), GraphRAG, agentic RAG, Chain-of-Thought and self-consistency, multi-agent
orchestration, RAGAS, tracing, MCP and A2A, deployed on Google Cloud Run.

> Work in progress. Study notes (Portuguese) are in [`docs/estudo/`](docs/estudo/).

## Data with an answer key

All data is fictional. Facts (root cause, origin service, blast radius) are drawn in code with a fixed seed and
the LLM only writes the prose, so every eval question has an exact answer.

| | |
|---|---|
| Service pages | 49 (from `investigator/datagen/company.py`) |
| Postmortems | 60 |
| Runbooks | 40 |
| ADRs | 15 |
| Golden sets | retrieval (110: natural / keyword / Portuguese / symptom), QA (53: local / multi-hop / global), root cause (40) |

```bash
python -m investigator.datagen.generate   # regenerate missing documents (budget-capped)
python -m investigator.datagen.goldens    # regenerate missing golden sets
pytest -q
```

## 1. Hybrid search, reranking and late interaction

One Qdrant collection with three vectors per chunk (dense `bge-small-en-v1.5`, BM25, ColBERT multivector), all
local via fastembed. Ablation on the 110-question retrieval golden set (document-level metrics, CPU):

| strategy | recall@1 | recall@5 | MRR@10 | nDCG@10 | p50 ms | p95 ms | recall@5 keyword | recall@5 natural | recall@5 pt | recall@5 symptom |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 only | 0.745 | 0.955 | 0.835 | 0.873 | 16.2 | 20.9 | 0.958 | 0.925 | 1.000 | 0.967 |
| dense only | 0.609 | 0.955 | 0.757 | 0.815 | 8.6 | 11.5 | 0.958 | 0.950 | 1.000 | 0.933 |
| ColBERT only (full scan) | 0.682 | 0.936 | 0.789 | 0.834 | 93.9 | 122.7 | 0.917 | 1.000 | 0.875 | 0.900 |
| hybrid (RRF) | 0.773 | 0.964 | 0.851 | 0.885 | 31.7 | 36.9 | 0.958 | 0.950 | 1.000 | 0.967 |
| hybrid + MS MARCO cross-encoder | 0.636 | 0.945 | 0.777 | 0.832 | 853.1 | 1162.3 | 0.958 | 0.950 | 0.938 | 0.933 |
| hybrid + ColBERT rerank | 0.682 | 0.945 | 0.795 | 0.841 | 150.3 | 185.3 | 0.917 | 1.000 | 0.938 | 0.900 |
| hybrid + MS MARCO cross-encoder as a vote (RRF) | 0.718 | 0.964 | 0.820 | 0.862 | 891.5 | 1244.3 | 0.958 | 0.975 | 1.000 | 0.933 |
| hybrid + ColBERT as a vote (RRF) | 0.755 | 0.955 | 0.834 | 0.872 | 143.0 | 189.1 | 0.917 | 0.975 | 1.000 | 0.933 |
| hybrid + bge-reranker-base | 0.818 | 0.982 | 0.893 | 0.918 | 4343.7 | 5842.5 | 0.917 | 1.000 | 1.000 | 1.000 |
| hybrid + bge-reranker-base as a vote (RRF) | 0.818 | 0.982 | 0.880 | 0.910 | 4170.7 | 5392.9 | 0.958 | 1.000 | 1.000 | 0.967 |
| hybrid + bge-reranker-base, top 10 | 0.800 | 0.973 | 0.882 | 0.910 | 1137.3 | 1445.5 | 0.917 | 1.000 | 1.000 | 0.967 |

**Hybrid BM25 + dense with Reciprocal Rank Fusion is the best cost/quality point (~30 ms).** Reranking depends
entirely on the reranker: a small general-purpose cross-encoder (MS MARCO MiniLM) *hurts*, because the corpus has
near-duplicate postmortems (same cause, same log line, different service) and it ranks "right topic" above "right
service"; `bge-reranker-base` gives the best numbers (recall@1 0.77 → 0.82) at 4.3 s per query on CPU, or 0.80 at
1.1 s when it re-scores only the top 10. Interactive search ships hybrid only; the agent's investigation step adds
the bge reranker on the top 10. Details (PT):
[`docs/estudo/02-busca-hibrida-e-reranking.md`](docs/estudo/02-busca-hibrida-e-reranking.md).

```bash
python -m investigator.retrieval.index    # build the index (~2 min first time)
python -m evals.run_retrieval             # the table above -> evals/results/retrieval.md
```

## License

MIT
