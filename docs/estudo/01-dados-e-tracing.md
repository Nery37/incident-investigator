# 01 · Dados com gabarito e tracing

## Parte 1: por que os dados são gerados "com gabarito"

Para medir um RAG ou um agente, você precisa saber a resposta certa. Por isso o projeto não pede a um LLM para "inventar documentos": ele **sorteia os fatos em código** e só depois pede ao LLM para escrever o texto em volta.

| O que | Onde é decidido | Para que serve |
|---|---|---|
| Serviços, times e quem chama quem | `investigator/datagen/company.py` (escrito à mão) | gabarito do GraphRAG e das perguntas multi-hop |
| Causa raiz, serviço de origem, data e severidade de cada incidente | `incidents.py` (sorteio com semente fixa) | gabarito do RAG e da análise de causa raiz |
| Serviços afetados | calculado pelo grafo (`dependents()`): quem chama o serviço que caiu, até 2 saltos | perguntas "quem sofre se X cair?" |
| Texto dos postmortems, runbooks e ADRs | LLM (`generate.py`), recebendo os fatos | o que o RAG vai ler |

Cada documento começa com um cabeçalho YAML (front matter) que guarda os fatos. **O buscador indexa só o corpo**; os avaliadores leem o cabeçalho.

**Detalhes que tornam o teste honesto:**
- **Nomes parecidos de propósito:** `payments-service`, `payment-gateway`, `payouts-service`, `payments-db`; `notification-service` × `notifications-worker`. É aqui que a busca por palavra-chave (BM25) e o reranking fazem diferença.
- **Distribuição realista:** deploys ruins e quedas de fornecedor são as causas mais comuns (pesos em `WEIGHTS`). Uma distribuição uniforme deixaria a pergunta "quais os padrões mais comuns?" sem resposta. Esse erro aconteceu na primeira versão e foi corrigido.
- **Golden de causa raiz com pistas falsas:** os logs vêm principalmente dos serviços afetados (timeouts, retries), e só 1 ou 2 linhas vêm da origem.

**Os três golden sets (`data/golden/`):**

| Arquivo | Tamanho | Mede |
|---|---|---|
| `retrieval_golden.jsonl` | 80 perguntas (natural, palavra-chave, em português) | se a busca traz o documento certo (recall@k, MRR, nDCG) |
| `qa_golden.jsonl` | 53 perguntas: 25 locais, 20 multi-hop, 8 globais | a qualidade da resposta final (RAGAS) |
| `rootcause_golden.jsonl` | 40 incidentes novos | se o agente acerta causa e origem (acurácia exata) |

**Pergunta de entrevista:** *"Como você avalia um RAG se não tem dados rotulados?"*

> Gero um corpus sintético em que os fatos são sorteados em código e o LLM só escreve o texto. Assim, cada pergunta tem gabarito exato, sem depender da opinião de um LLM. As perguntas multi-hop e globais têm a resposta calculada a partir dos fatos. Em produção, eu complementaria com perguntas reais rotuladas.

## Parte 2: tracing (LangSmith)

**O que é:** registrar cada passo de uma execução de LLM em forma de árvore. Na pergunta "por que o checkout caiu?" você vê, por exemplo:

```
investigate (4,8 s, US$ 0,004)
├── rewrite_query (gpt-4.1-nano, 0,4 s)
├── hybrid_search (0,09 s, 20 chunks)
├── rerank_colbert (0,21 s)
├── grade_documents (gpt-4.1-nano, 0,6 s) → 2 irrelevantes, busca de novo
└── answer (gpt-4.1-mini, 2,9 s, 1.840 tokens)
```

**Vocabulário:**
- **Trace:** a execução inteira de um pedido.
- **Run (ou span):** cada passo dentro dele (chamada de LLM, busca, ferramenta), com entrada, saída, tempo, tokens e erro.
- **Metadados e tags:** rótulos para filtrar depois (versão do prompt, tipo de pergunta, usuário).

**Para que serve na prática:**
1. **Achar o passo lento ou caro.** A árvore mostra onde está a latência.
2. **Depurar uma resposta errada.** Você vê se o erro veio da busca (chunks ruins) ou da geração (o modelo ignorou o contexto).
3. **Montar datasets.** Traces reais com 👎 viram casos novos do golden set.

**Como está ligado neste projeto:**
- `investigator/config.py` liga o tracing **só se existir `LANGSMITH_API_KEY`** no `.env`. Testes e CI nunca mandam dados para fora.
- Cada chamada recebe um `run_name` (ex.: `datagen.postmortem.PM-2025-014`), o que deixa a árvore legível.
- O LangChain e o LangGraph mandam os traces sozinhos quando a variável `LANGSMITH_TRACING=true` está definida. Não precisa mudar o código dos agentes.

**Pergunta de entrevista:** *"Como você monitora um agente em produção?"*

> Tracing de cada execução (LangSmith ou Langfuse) com custo e latência por passo, metadados como versão do prompt e tipo de pergunta, e feedback do usuário ligado ao trace. Os traces ruins viram casos novos no golden set, e o golden set roda no CI a cada mudança.

## Custo desta fase

Gerar 115 documentos e os 3 golden sets custou **US$ 0,39** (somando uma regeneração). O teto do projeto fica em `runs/spend.json` e é checado antes de cada chamada.
