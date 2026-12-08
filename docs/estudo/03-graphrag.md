# 03 · GraphRAG: grafo de conhecimento, comunidades, busca local e global

O RAG vetorial da fase 2 acha **o trecho certo**. Mas há perguntas que nenhum trecho sozinho responde:

- **multi-hop:** "quais incidentes degradaram o merchant-dashboard, e qual a causa de cada um?" (15 postmortems
  diferentes, ligados pelo serviço);
- **globais:** "quais as causas de incidente mais comuns em 2025?" (a resposta está no corpus inteiro).

O GraphRAG transforma os documentos num **grafo** (entidades e relações) e busca nele.

## As peças

1. **Extração:** um LLM lê cada documento e devolve arestas `(origem, RELAÇÃO, destino)`.
2. **Grafo:** NetworkX `MultiDiGraph`. Cada aresta guarda **de quais documentos veio** (para citar a fonte depois).
3. **Comunidades:** o algoritmo de **Louvain** agrupa nós muito ligados entre si (ex.: "pagamentos e ledger").
4. **Resumo por comunidade:** um LLM escreve um relatório de cada grupo (o que é, que incidentes teve, contagens).
5. **Busca local:** acha as entidades citadas na pergunta e pega a vizinhança delas (2 saltos).
6. **Busca global:** map-reduce nos resumos: cada resumo dá uma resposta parcial com nota; as melhores são juntadas.

## Decisão 1: extração com ontologia (tipos fixos), não livre

O GraphRAG da Microsoft extrai entidades **livres** ("qualquer coisa que parecer importante"). Aqui a extração é
**guiada por uma ontologia**: 8 tipos de relação fixos (`DEPENDS_ON`, `OWNED_BY`, `ORIGINATED_IN`, `DEGRADED`,
`CAUSED_BY`, `COVERS_SERVICE`, `COVERS_CAUSE`, `DECIDES_ON`) e nomes que precisam existir no catálogo (serviços,
times, categorias de causa). Nome fora do catálogo é descartado; nome parecido é corrigido (`difflib`).

- **A favor:** o grafo fica consultável (sei o que cada aresta significa) e **mensurável**: comparo cada aresta com
  o gabarito. Sem duplicatas como "payments DB" / "payments-db".
- **Contra:** só acha o que a ontologia prevê. Uma empresa real precisa manter o catálogo (mas quase toda empresa
  já tem: catálogo de serviços, times, taxonomia de causas de incidente).

O modelo lê **só o corpo** do documento. O cabeçalho (causa, origem, afetados, severidade) é o gabarito e fica
escondido.

## O resultado da extração

Precisão / recall contra o gabarito (440 arestas verdadeiras). Custo: US$ 0,04 (gpt-4o-mini) e US$ 0,12
(gpt-4.1-mini) para os 164 documentos.

| relação | gpt-4o-mini | gpt-4o-mini + proveniência | gpt-4.1-mini | gpt-4.1-mini + proveniência |
|---|---|---|---|---|
| DEPENDS_ON | 0,53 / 1,00 | **1,00 / 1,00** | 0,61 / 1,00 | 1,00 / 1,00 |
| ORIGINATED_IN | 1,00 / 1,00 | 1,00 / 1,00 | 1,00 / 1,00 | 1,00 / 1,00 |
| CAUSED_BY | 0,95 / 0,95 | 0,95 / 0,95 | 1,00 / 1,00 | 1,00 / 1,00 |
| DECIDES_ON | 1,00 / 0,81 | 1,00 / 0,81 | 0,40 / 0,56 | 0,40 / 0,56 |
| **todas** | 0,86 / 0,94 | **0,99 / 0,94** | 0,84 / 0,94 | 0,93 / 0,94 |
| arestas DEPENDS_ON invertidas | 32 | 0 | 3 | 0 |

**O que aconteceu com `DEPENDS_ON`:** os postmortems falam de dependência de forma solta ("o settlement-service,
que depende do payouts-service") e o modelo transformou isso em arestas, **um terço delas com a direção
invertida**. O modelo maior errou menos (3 invertidas), mas também inventou dependências.

**A correção foi proveniência, não modelo maior:** fato de catálogo (quem chama quem, quem é dono de quê) só é
aceito quando vem da **página do próprio serviço**, a fonte autoritativa. Precisão de `DEPENDS_ON` foi de 0,53
para 1,00, sem perder recall. Com isso, o **modelo barato ficou melhor que o caro** (F1 0,96 contra 0,93) por
um terço do custo. O modelo maior também exagerou em `DECIDES_ON` (ligou ADRs a todo serviço citado de passagem).

Lição: **na extração, a pergunta "de onde veio esse fato e essa fonte é confiável para esse tipo de fato?" vale
mais que um modelo maior.**

## O resultado das respostas

53 perguntas do `qa_golden`, de 3 tipos. Nota do juiz (gpt-4.1-mini: 1 certo, 0,5 parcial, 0 errado) / cobertura
dos itens do gabarito (IDs, nomes, números presentes na resposta). Custo da avaliação inteira: US$ 0,37.

| modo | fato pontual (25) | multi-hop (20) | global (8) | geral | p50 |
|---|---|---|---|---|---|
| vetorial (fase 2) | 0,86 | 0,53 | 0,25 | 0,64 | 3,0 s |
| grafo local | 0,32 | **0,95** | 0,00 | 0,50 | 1,9 s |
| **grafo local + texto** | **0,90** | 0,90 | 0,19 | **0,79** | 2,8 s |
| global (resumos de comunidade) | 0,16 | 0,25 | 0,19 | 0,20 | 5,6 s |
| grafo como tabela | 0,24 | 0,42 | **0,62** | 0,37 | 1,5 s |

Dentro das multi-hop:

| subtipo | vetorial | grafo local | local + texto | global |
|---|---|---|---|---|
| "quais incidentes degradaram X?" (listas de 4 a 15) | 0,50 | **1,00** | 0,67 | 0,42 |
| "qual time é dono de onde o PM-X começou, e qual runbook cobre?" | 0,36 | 0,93 | **1,00** | 0,07 |
| "se o X cair, quais serviços críticos sofrem?" | 0,71 | 0,93 | **1,00** | 0,29 |

## O que os números dizem

1. **Grafo ganha de longe em multi-hop (0,53 → 0,95).** O vetorial traz os 8 trechos mais parecidos, mas a lista
   certa tem até 15 postmortems: não cabe, e ele não sabe que faltou. O grafo segue as arestas e acha todos.
2. **Grafo puro perde em fato pontual (0,32).** O grafo guarda **fatos**, não o **texto**. "Por que o consumer lag
   do dia 26/07 aconteceu?" O grafo sabe que foi `kafka_consumer_lag`, mas o detalhe ("handler lento na partição
   7") só está na prosa.
3. **Local + texto é o melhor geral (0,79):** fatos do grafo + 4 trechos da busca híbrida. É o que a Microsoft faz
   na busca local (anexa "text units" às entidades). Perde um pouco nas listas longas (0,67): os trechos de texto
   competem com os fatos pela atenção do modelo.
4. **A busca global por comunidades foi a pior (0,20) e a mais lenta (5,6 s, ~11 chamadas por pergunta).** As
   perguntas globais deste golden são de **contagem** ("quantos SEV1?", "qual mês teve mais?"). Os resumos de
   comunidade **perdem e erram contagens** (um resumo dizia "5 ocorrências" listando 4 IDs), e o reduce soma erro em
   cima de erro. A busca global da Microsoft foi feita para **temas** ("quais os padrões de falha?"), não números.
5. **Contagem pede dado estruturado:** o grafo achatado numa **tabela** (uma linha por incidente) foi a 0,62 nas
   globais. As que ainda falham ("qual mês teve mais incidentes?") pedem que o **código conte**, não o LLM: isso é
   uma ferramenta do agente na fase 4.
6. **Erro de extração se propaga:** a tabela mostra o PM-2025-001 com causa "lock contention", mas o gabarito diz
   "cron overlap" (`CAUSED_BY` 0,95). E o PM-2025-029 sumiu da lista do merchant-dashboard: o extrator escreveu
   "merchant-service `DEPENDS_ON` merchant-dashboard" (tipo de relação errado) em vez de "PM-2025-029 `DEGRADED`
   merchant-dashboard", e o filtro de proveniência descartou a aresta. O grafo é tão bom quanto a extração: por
   isso ela é medida.

**A decisão para o sistema:** roteamento por tipo de pergunta. Entidade citada → **local + texto**. Pergunta de
contagem ou ranking → **ferramenta que consulta o grafo em código** (fase 4). Sem entidade e sem agregação →
vetorial. A busca global por comunidades fica fora do caminho principal.

## Perguntas de entrevista

**O que é GraphRAG e quando vale a pena?** RAG sobre um grafo de conhecimento extraído dos documentos por um LLM.
Vale quando a resposta exige ligar vários documentos (multi-hop) ou olhar o corpus inteiro. No meu projeto, subiu
as perguntas multi-hop de 0,53 para 0,95, mas sozinho piorou as de fato pontual. O melhor foi combinar grafo e
texto (0,79 geral contra 0,64 do vetorial).

**Busca local vs. global?** Local: entidades da pergunta e a vizinhança no grafo. Global: map-reduce nos resumos
das comunidades, feita para perguntas de tema. Medi a global em perguntas de contagem e ela foi a pior: resumo de
LLM perde números. Para contar, uso dado estruturado e código.

**Como você avaliou a extração do grafo?** Os dados têm gabarito (gerados em código). Comparei cada aresta:
precisão e recall por tipo de relação. Achei 32 dependências com direção invertida. Resolvi com proveniência
(fato de catálogo só da fonte autoritativa), e o modelo barato passou o caro.

**Extração livre ou com ontologia?** Com ontologia quando o domínio tem catálogo: grafo consultável, sem
duplicatas, mensurável. Livre quando o objetivo é descobrir o que nem se sabe que existe, pagando com resolução de
entidades (juntar "payments DB" e "payments-db").

## Para rodar

```bash
python -m investigator.graph.extract                 # extração (US$ 0,04) -> data/graph/extractions.jsonl
python -m investigator.graph.build                   # comunidades + resumos (US$ 0,005)
python -m evals.run_graph --extraction-only          # tabela da extração, sem custo
python -m evals.run_graph                            # tudo (~US$ 0,40) -> evals/results/graph.md
```
