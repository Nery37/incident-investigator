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

## 2. GraphRAG

An LLM extracts edges from every document into a NetworkX graph, guided by a small ontology (8 relation types,
names checked against the catalog), then Louvain communities get LLM-written reports. The model reads only the
document body: the front matter is the answer key, so **the extraction itself is scored** (440 true edges):

| | precision | recall | reversed `DEPENDS_ON` edges |
|---|---|---|---|
| gpt-4o-mini, raw | 0.86 | 0.94 | 32 |
| gpt-4.1-mini, raw | 0.84 | 0.94 | 3 |
| **gpt-4o-mini + catalog provenance** | **0.99** | **0.94** | 0 |

Postmortems mention dependencies loosely and the extractor turned a third of them into edges, many reversed.
Accepting catalog facts (who calls whom, who owns what) only from the service's own page fixed it: provenance beat
a 3x more expensive model. Then five ways to answer the 53 QA questions (judge score, gpt-4.1-mini as judge):

| mode | local fact (25) | multi-hop (20) | global (8) | all | p50 |
|---|---|---|---|---|---|
| vector (hybrid search, section 1) | 0.86 | 0.53 | 0.25 | 0.64 | 3.0 s |
| graph local search | 0.32 | **0.95** | 0.00 | 0.50 | 1.9 s |
| **graph local + text chunks** | **0.90** | 0.90 | 0.19 | **0.79** | 2.8 s |
| global search (community reports, map-reduce) | 0.16 | 0.25 | 0.19 | 0.20 | 5.6 s |
| graph flattened to an incident table | 0.24 | 0.42 | **0.62** | 0.37 | 1.5 s |

The graph wins multi-hop by a wide margin (lists of up to 15 incidents that no top-k retrieval can hold), but it
stores facts, not prose, so alone it loses on "why" questions; graph facts plus a few text chunks is the best
overall. Community-report global search was the worst and slowest: these global questions are counts, and LLM
summaries lose numbers. Counting needs structured data and code, which is the agent's job in the next phase.
Details (PT): [`docs/estudo/03-graphrag.md`](docs/estudo/03-graphrag.md).

```bash
python -m investigator.graph.extract      # extraction ($0.04) -> data/graph/extractions.jsonl
python -m investigator.graph.build        # communities + reports ($0.005)
python -m evals.run_graph                 # both tables (~$0.40) -> evals/results/graph.md
```

## 2b. Document processing: PDFs and scans

20 postmortems rendered as PDFs (timeline as a table) and 8 as scans (no text layer). Per page: text layer via
PyMuPDF (NFKC fixes ligatures like "certiﬁcate", tables re-read as rows) or OCR via RapidOCR. Then structured
extraction into a validated `IncidentRecord` (catalog names, cause taxonomy, one repair retry). Field-level grades:

| source | schema | correct | **fabricated** | left for review |
|---|---|---|---|---|
| PDF text layer | nullable | 0.99 | 0.01 | 0.00 |
| scan (OCR) | all fields required | 0.88 | **0.12** | 0.00 |
| scan (OCR) | nullable | 0.88 | **0.11** | 0.02 |
| scan (OCR) | nullable + quote verified in code | 0.77 | **0.02** | 0.22 |

OCR drops whole lines; with required fields the model fills them anyway (a lost "SEV3" became "SEV2"), and making
fields nullable barely helped. Asking for the supporting quote of each value and checking it against the text in
code cut fabricated values from 12% to 2%, so the pipeline applies quote checks only to OCR pages. Details (PT):
[`docs/estudo/03b-processamento-de-documentos.md`](docs/estudo/03b-processamento-de-documentos.md).

```bash
pip install ".[ocr]"
python -m investigator.ingest.render      # the PDFs (deterministic, no LLM)
python -m evals.run_extraction            # the table above (~$0.06)
```

## License

MIT
