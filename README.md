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
| Golden sets | retrieval (80), QA (53: local / multi-hop / global), root cause (40) |

```bash
python -m investigator.datagen.generate   # regenerate missing documents (budget-capped)
python -m investigator.datagen.goldens    # regenerate missing golden sets
pytest -q
```

## License

MIT
