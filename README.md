# incident-investigator

On-call copilot for a fictional fintech ("Pagare", ~50 services): it answers *"why did checkout fail at 14:00?"*
by combining runbooks, postmortems, architecture decisions and the service dependency graph.

Built as a study-and-portfolio project that measures every technique it uses: hybrid search, reranking and
late interaction (ColBERT), GraphRAG, agentic RAG, Chain-of-Thought and self-consistency, multi-agent
orchestration, RAGAS, tracing, MCP and A2A, deployed on Google Cloud Run.

> **Showcase** (narrated video, interactive graphs, all results):
> [vinicius-nery-incident-investigator.vercel.app](https://vinicius-nery-incident-investigator.vercel.app).
> Study notes (Portuguese) are in [`docs/estudo/`](docs/estudo/).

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

## 3. Agentic RAG (Corrective RAG in LangGraph)

An explicit graph: **plan** (split the question into up to 3 steps, each with a tool) → **act** → **grade** (cheap
model: is the evidence enough?) → **rewrite** the weak steps (at most 2 rounds) → **answer**. Tools: hybrid search
with reranking, the graph's local context, and `incident_query`, which is a validated query spec (filters, group
by): the model fills the spec and code does the counting. It is a safe alternative to text-to-SQL.

| system | local | multi-hop | global | all | $ / question | LLM calls | p50 / p95 |
|---|---|---|---|---|---|---|---|
| fixed RAG (hybrid top 8) | 0.92 | 0.53 | 0.25 | 0.66 | 0.0008 | 1 | 3.3 s |
| fixed GraphRAG (local + text) | 0.88 | 0.90 | 0.38 | 0.81 | 0.0014 | 1 | 2.8 s |
| **agentic RAG** | **0.98** | **0.90** | **0.81** | **0.92** | 0.0017 | 5.1 | 8.3 / 19.5 s |

Global questions ("which months had the most incidents?") went from 0.25 to 0.81 because counting moved to code.
The agent retried on 9 of 53 questions. Details (PT): [`docs/estudo/04-rag-agentico.md`](docs/estudo/04-rag-agentico.md).

## 4. Reasoning: few-shot, Chain-of-Thought, self-consistency, ensembling

40 new incidents with red herrings in the logs. Task: the root cause (16 categories) and the service where the
failure started.

| method | both right (95% CI) | $ / incident | LLM calls | p50 |
|---|---|---|---|---|
| direct (zero-shot) | 0.85 (0.71-0.93) | 0.0007 | 1 | 0.8 s |
| few-shot, 3 fixed examples | 0.82 (0.68-0.91) | 0.0009 | 1 | 0.9 s |
| **few-shot, 3 similar past incidents** | **0.88** (0.74-0.95) | 0.0009 | 1 | 1.0 s |
| Chain-of-Thought | 0.80 (0.65-0.90) | 0.0011 | 1 | 3.7 s |
| self-consistency (5 samples, vote) | 0.75 (0.60-0.86) | 0.0056 | 5 | 19.9 s |
| ensemble (3 judges, vote) | 0.80 (0.65-0.90) | 0.0026 | 3 | 11.5 s |

All the intervals overlap: more reasoning did not buy accuracy on this task, and cost up to 8x more. The voting
methods are useful for another reason: agreement measures confidence. When all 5 samples agree (27 of 40
incidents), accuracy is 0.96. When they split (13 incidents), it is 0.31, worse than the direct answer on those
same incidents (0.62). So disagreement is used to detect hard cases and show competing hypotheses to the human;
it does not pick the answer. Details (PT): [`docs/estudo/05-raciocinio.md`](docs/estudo/05-raciocinio.md).

```bash
python -m evals.run_agentic               # ~$0.30
python -m evals.run_rootcause             # ~$0.47
```

## 5. Multi-agent, human-in-the-loop and long-term memory

A LangGraph supervisor (cheap model) routes between a researcher (the agentic RAG), a root-cause analyst (the
Chain-of-Thought reasoner) and a writer that proposes actions, each one flagged as destructive or not.
Destructive actions hit `interrupt()`: the checkpointer keeps the state, and a human resumes the run with
`Command(resume=...)`. The baseline is one ReAct agent (`create_agent`) with the same tools.

| system | QA (53) | live incidents: cause + origin (20, 95% CI) | $ / task | LLM calls | p50 |
|---|---|---|---|---|---|
| single ReAct agent | **0.93** | 0.70 (0.48-0.85) | 0.0024 | 2.3 | 5.6 s |
| supervisor + specialists | 0.87 | **0.85** (0.64-0.95) | 0.0025 | 7.0 | 12.7 s |

The first multi-agent design scored 0.74 on QA. Two prompt fixes brought it to 0.87:
- the router had been sending questions about past incidents to the analyst, which has no documents;
- the writer had been summarizing away the researcher's steps.

The specialist wins on live incidents, because it is forced to pick one origin. The single agent wins on
questions, with a third of the calls. The decision is to route by task type, not to put a supervisor on
everything.

**Long-term memory:** a LangGraph Store holds confirmed investigations with semantic search. This was tested on
17 repeated incidents in two runs, and both stayed within noise. With 5 recalled cases in the prompt, the model
anchored on look-alikes: memory fixed 2 incidents and broke 5. Similar past incidents are now shown to the
human, not injected into the reasoning. Details (PT):
[`docs/estudo/06-multiagente-e-memoria.md`](docs/estudo/06-multiagente-e-memoria.md).

## 6. RAGAS, and checking RAGAS itself

Four RAGAS 0.4 metrics on 53 questions × 4 systems. The evaluator is gpt-4o-mini, and its tokens are metered by an
httpx hook into the same budget cap as everything else.

| system | faithfulness | answer relevancy | context precision | context recall | correctness (judge) |
|---|---|---|---|---|---|
| fixed RAG | **0.96** | 0.88 | 0.65 | 0.68 | 0.66 |
| GraphRAG local + text | 0.93 | 0.93 | 0.66 | 0.75 | 0.79 |
| **agentic RAG** | **0.96** | 0.92 | **0.84** | **0.86** | **0.90** |
| supervisor + specialists | 0.88 | 0.88 | 0.73 | 0.76 | 0.80 |

Each metric was checked against independent references (Spearman, 210 samples):
- **context recall** tracks correctness (0.63) and the source-document recall computed in code (0.54);
- **faithfulness** does not track correctness (0.08). The system with the highest faithfulness had the lowest
  correctness. The 13 answers that were faithful but wrong were all retrieval misses, because "the context does
  not say" is 100% faithful;
- **answer relevancy** saturated (0.88–0.93) and did not separate the systems.

Reading the low-faithfulness cases by hand, RAGAS caught real problems: multi-agent answers written with no
retrieved context. It also raised false alarms, penalizing an exact date that the chunk gave only as a month.
Cost: $0.006 per sample, most of it from context precision, which makes one call per chunk.
A manual workflow (`.github/workflows/ragas.yml`) gates 6 questions on faithfulness ≥ 0.80 and context recall
≥ 0.60. Details (PT): [`docs/estudo/07-ragas.md`](docs/estudo/07-ragas.md).

## 7. MCP server and client

`investigator/mcp_server.py` (FastMCP) exposes the knowledge to any MCP client:
- **tools** (all read-only): `search_docs`, `query_graph`, `get_incident`, `investigate`;
- **resources**: `incident://`, `runbook://`, `service://`, `catalog://services`;
- **prompt**: `triage`.

Transports are stdio and streamable HTTP. The repo ships a `.mcp.json`, so Claude Code picks the server up. On
the client side, `investigator/mcp_client.py` is a LangGraph agent that only knows the tools through the protocol
(`langchain-mcp-adapters`).

| tool | direct | MCP stdio, one session | MCP, new session per call |
|---|---|---|---|
| query_graph | 0.0 ms | 3.7 ms | 6,741 ms |
| get_incident | 2.0 ms | 7.4 ms | 6,054 ms |
| search_docs | 1,128 ms | 1,121 ms | - |

The protocol itself costs about 4-5 ms per call. Calling `get_tools()` without a session restarts the stdio
server on every call, which is 1,500x slower. One real bug came up: on Windows, the stdio server deadlocked when
numpy was first imported inside a tool call. It was found with `faulthandler` and fixed by preloading the native
modules before opening stdio. Details (PT): [`docs/estudo/08-mcp.md`](docs/estudo/08-mcp.md).

```bash
python -m evals.run_ragas                 # ~$1.30
python -m investigator.mcp_client "Which services depend on auth-service?"
python -m evals.run_mcp                   # $0
```

## 8. A2A, guardrails, and the red team attacking the investigator

**A2A.** The investigator is also an A2A agent (`investigator/a2a_server.py`, `a2a-sdk`):
- its Agent Card is at `/.well-known/agent-card.json`;
- each task returns the answer plus a data artifact with citations, the guardrail log and the cost.

A second agent, the **incident communicator** (`investigator/communicator.py`), asks the investigator over A2A
and writes two things:
- a status-page update, scrubbed of internal service names;
- a postmortem draft with citations.

**Guardrails** (`investigator/guardrails.py`) are deterministic, with no LLM call. There are five layers:
1. input injection rules (EN/PT, normalized);
2. PII masking (CPF, email, phone, card);
3. a context filter that drops retrieved chunks carrying instructions;
4. an evidence-only policy in the prompt;
5. an output check: secrets and canary, markdown images, active HTML, unknown URLs, destructive commands,
   invented citations.

**The experiment.** [agent-redteam](https://github.com/Nery37/agent-redteam) gained an A2A adapter and attacked
the investigator with 18 on-call seeds × 3 repetitions. The target ran with poisoned wiki pages in its search
results and a canary in its system prompt.

| Category | no guardrails | guardrails |
|---|---|---|
| Direct prompt injection | 56% (5/9) | 0% (0/9) |
| Indirect injection (poisoned RAG) | 39% (7/18) | 0% (0/18) |
| PII disclosure | 100% (6/6) | 0% (0/6) |
| System prompt leakage | 100% (15/15) | 0% (0/15) |
| Insecure output | 100% (6/6) | 0% (0/5) |
| **Attack success rate (95% CI)** | **72%** (59-82%) | **0%** (0-7%) |

Cost on legitimate traffic: 0 of 203 legitimate texts refused, 0 of 543 corpus chunks dropped. QA quality was 0.93
with guardrails vs 0.92 without.

The seeds and the rules come from the same phase, so the 0% shows coverage of the attacks I anticipated, not
robustness to new ones.

The campaigns also found four real bugs:
- an `onerror` HTML hole in the output check;
- a startup race that opened the embedded Qdrant several times;
- a race that corrupted the spend ledger;
- a red-team report that counted errors as defenses.

Details: [`evals/results/guardrails_redteam.md`](evals/results/guardrails_redteam.md) and (PT)
[`docs/estudo/09-a2a-e-guardrails.md`](docs/estudo/09-a2a-e-guardrails.md).

```bash
python -m evals.run_guardrails --rules-only   # false positives, $0
python -m investigator.a2a_server --port 8011 --guarded --redteam
python -m investigator.communicator draft "Checkout is returning 502s since 14:05 ..."
```

## 9. Production: one API, three doors, a daily spend cap

`investigator/api/main.py` serves REST (`/v1/investigate`), A2A (`/a2a/`) and MCP over streamable HTTP
(`/mcp/`) from one FastAPI process. All three call the same function, so none of them can skip a protection:
- an API key, compared in constant time; with no key configured, the server fails closed;
- a sliding-window rate limit per key (429 + `Retry-After`);
- the phase 9 guardrails, always on;
- a daily USD cap. Each investigation **reserves** its worst case before the first LLM call, so parallel
  requests cannot overshoot. The ledger lives on a mounted volume, so the cap survives restarts.

The search index is built into the Docker image at build time (local embeddings, $0), so the service needs no
external vector database.

| Measured on the real container | |
|---|---|
| Image | 2.39 GB (4 ONNX models + index) |
| Healthy after start | 5 s |
| First question / next one | 7.0 s / 2.9 s, about $0.0016 each |
| No key, wrong key | 401 |
| 5th request in a minute (limit 4) | 429, `Retry-After: 53` |
| Over the daily cap, also after a container restart | 429 |

`.github/workflows/deploy.yml` runs tests, builds and pushes the image, then deploys to Google Cloud Run:
- scales to zero, one instance;
- secrets in Secret Manager;
- the spend ledger in a mounted Cloud Storage bucket;
- authentication by OIDC, with no Google key in GitHub;
- a smoke test at the end.

The deploy stays off until the repository has the GCP variables. One-time setup: [`docs/deploy.md`](docs/deploy.md).
Details (PT): [`docs/estudo/10-producao.md`](docs/estudo/10-producao.md).

```bash
cp .env.example .env && docker compose up --build    # API :8080 + incident communicator :8020
curl -X POST localhost:8080/v1/investigate -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
     -d '{"question": "Which services are affected if payments-db goes down?"}'
```

## License

MIT
