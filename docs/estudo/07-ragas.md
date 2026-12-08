# 07 · RAGAS: avaliar RAG sem gabarito, e avaliar o avaliador

**As perguntas:**
- O que as quatro métricas do RAGAS dizem sobre os sistemas das fases 2 a 6?
- Dá para confiar nelas?

## As métricas (RAGAS 0.4, `ragas.metrics.collections`)

| Métrica | O que mede | Precisa de referência? | Como calcula |
|---|---|---|---|
| **faithfulness** | A resposta está **apoiada** nos trechos recuperados? É a métrica de alucinação. | Não | Um LLM quebra a resposta em afirmações; outro verifica cada uma contra os trechos. Nota = fração apoiada. |
| **answer_relevancy** | A resposta **trata da pergunta**? | Não | Gera 3 perguntas a partir da resposta e mede a similaridade (embedding) com a pergunta real. |
| **context_precision** | Os trechos **úteis vieram no topo**? | Sim | Um LLM julga cada trecho (útil ou não), e a nota é uma precisão média por posição. |
| **context_recall** | Os trechos **contêm** o que a resposta certa precisa? | Sim | Quebra a resposta de referência em afirmações e verifica cada uma contra os trechos. |

Faithfulness e answer relevancy funcionam **sem gabarito**, então dá para rodar em produção sobre tráfego
real. Precision e recall precisam da resposta de referência, o que limita o uso ao golden set.

## Como está montado (`evals/run_ragas.py`)

- **Duas etapas.** A primeira gera respostas e trechos de cada sistema e guarda tudo num cache. A segunda pontua.
  Assim dá para repontuar sem pagar as respostas de novo, e foi o que salvou a rodada quando a pontuação estourou o
  teto.
- **Mesma granularidade para todos.** Cada trecho de documento conta como um contexto. Fatos do grafo e linhas de
  contagem vão em blocos de 30. O teto é de 16 contextos. Sem isso, o GraphRAG mandaria 250 fatos soltos, e o
  `context_precision`, que faz **uma chamada por contexto**, custaria 30 vezes mais.
- **Avaliador:** gpt-4o-mini com um cliente `AsyncOpenAI` cujo gancho `httpx` lê o `usage` de cada resposta. Assim o
  RAGAS entra no mesmo `BudgetTracker` e no mesmo teto do resto do projeto. Os embeddings do answer relevancy são o
  bge-small local, sem custo.
- **Teto que para sem perder nada:** ao bater o limite, as amostras restantes são puladas e o que já foi pontuado
  é salvo. A primeira versão perdeu US$ 0,81 porque a exceção derrubava tudo.

**Custo medido:** US$ 0,006 por amostra, mais ou menos o dobro do que eu estimei. O `context_precision` faz de 7 a
16 chamadas por amostra, e cada uma leva ~1,5 mil tokens de prompt do próprio RAGAS. A rodada completa (210
amostras) custou US$ 0,89 em 2.833 chamadas e levou 26 minutos.

## O resultado (`evals/results/ragas.md`)

| Sistema | faithfulness | answer relevancy | context precision | context recall | Juiz (correção) | Recall de docs (código) |
|---|---|---|---|---|---|---|
| RAG fixo (híbrida top 8) | **0,96** | 0,88 | 0,65 | 0,68 | 0,66 | 0,59 |
| GraphRAG local + texto | 0,93 | 0,93 | 0,66 | 0,75 | 0,79 | 0,82 |
| **RAG agêntico** | **0,96** | 0,92 | **0,84** | **0,86** | **0,90** | **0,89** |
| Supervisor + especialistas | 0,88 | 0,88 | 0,73 | 0,76 | 0,80 | 0,84 |

**Context recall por tipo de pergunta:**

| Sistema | Fato local | Multi-hop | Global |
|---|---|---|---|
| RAG fixo | 0,94 | 0,53 | 0,23 |
| GraphRAG local + texto | 0,82 | 0,87 | 0,23 |
| RAG agêntico | 0,85 | **0,90** | **0,81** |

O **context recall** conta a mesma história das fases 3 e 4. O RAG fixo acha o fato local e perde o multi-hop e
o global. O grafo resolve o multi-hop. O agente resolve os três, porque a pergunta global vira uma contagem em
código.

## O avaliador foi avaliado

Correlação de Spearman entre cada métrica do RAGAS e duas referências independentes, nas 210 amostras:

| Métrica do RAGAS | × recall de docs (calculado em código) | × juiz de correção |
|---|---|---|
| faithfulness | 0,00 | 0,08 |
| answer relevancy | 0,16 | 0,08 |
| context precision | 0,45 | 0,50 |
| **context recall** | **0,54** | **0,63** |

**O faithfulness não tem relação com a resposta estar certa.** O RAG fixo tem o faithfulness mais alto (0,96) e
a pior correção (0,66). Li as 13 respostas com faithfulness ≥ 0,95 e juiz = 0. Todas são **falhas de busca**
(context recall médio de 0,19): o sistema não achou o documento e respondeu, com toda a fidelidade, "o contexto
não tem essa informação". **"Não sei" é 100% fiel.** O faithfulness mede o ancoramento da resposta no que foi
recuperado, não se a resposta está certa.

**Lendo as respostas que o RAGAS marcou como infiéis** (faithfulness < 0,7; são 16, 8 delas do multi-agente):
- **Acertos do RAGAS.**
  - Q007 e Q019: o supervisor mandou a pergunta ao analista de causa raiz, que não tem documentos. A resposta
    veio da cabeça do modelo, com contexto vazio. O RAGAS deu 0,0, corretamente.
  - Q014: havia dois incidentes no contexto e a resposta escolheu o errado.
- **Alarmes falsos.**
  - Q008 e Q023: a resposta está certa e apoiada, mas cita a data exata ("14/10"), e o trecho só tinha o mês.
    O RAGAS é literal.

O padrão do multi-agente (0,82 de faithfulness em perguntas de fato) é real. Parte do que ele escreve vem das
notas dos especialistas, não de trechos recuperados. O RAGAS achou isso, e o juiz de correção não achava.

**O answer relevancy saturou:** a média ficou entre 0,88 e 0,93 para todos, com correlação de 0,08. Quase toda
resposta "trata da pergunta", mesmo quando erra, então essa métrica não separou os sistemas neste conjunto.

## O que usar e quando

| Situação | Métrica |
|---|---|
| Produção, sem gabarito: o modelo está inventando? | **faithfulness** (com consciência de que não mede correção) |
| Golden set: a busca está trazendo o que precisa? | **context recall**, que foi a métrica mais alinhada com a correção |
| Ordenação e reranker | **context precision** |
| Correção da resposta | Juiz com a resposta de referência, ou métrica determinística quando há gabarito (recall de itens, ids) |
| Answer relevancy | Útil só para pegar respostas fora do assunto; aqui não discriminou |

## Regressão no CI

`.github/workflows/ragas.yml` é um workflow **manual**, porque gasta dinheiro (~US$ 0,05) e precisa da chave
como segredo do repositório. Ele roda 6 perguntas no agente e falha se o faithfulness ficar abaixo de 0,80 ou o
context recall abaixo de 0,60.

Os pisos estão bem abaixo da rodada completa (0,96 e 0,86) porque 6 perguntas têm muito ruído. O portão pega
**quebra** (busca devolvendo nada, resposta ignorando o contexto), não variações de 2 pontos.

## Perguntas de entrevista

**O que é RAGAS e quais as métricas?** É um framework de avaliação de RAG com LLM como juiz. As métricas são
faithfulness (ancoramento), answer relevancy, context precision (ordem) e context recall (cobertura). As duas
primeiras não precisam de gabarito.

**Faithfulness alto quer dizer resposta certa?** Não. No meu projeto, a correlação foi 0,08. O sistema com mais
faithfulness era o que mais errava, porque quando a busca falha ele responde "não sei", e isso é 100% fiel.
Faithfulness pega alucinação; correção precisa de recall e de juiz com referência.

**Você confia no RAGAS?** Confio depois de medir. Comparei cada métrica com uma referência independente. O
context recall teve correlação de 0,63 com o juiz e 0,54 com o recall de documentos calculado em código, então
eu uso. O answer relevancy saturou, então não uso para comparar sistemas. E li os casos extremos à mão: o RAGAS
acertou ao marcar respostas sem contexto, e errou ao cobrar data literal.

**Quanto custa?** US$ 0,006 por amostra com gpt-4o-mini, sendo a maior parte do context precision (uma chamada
por trecho). 210 amostras custaram US$ 0,89 e levaram 26 minutos. Para o CI, uso um subconjunto de 6 perguntas
num workflow manual.

**Como usar em produção?** Faithfulness numa amostra do tráfego, sem gabarito, como alarme de alucinação. Somado
a feedback do usuário e a um golden set que cresce com os casos reais que falharam.

## Para rodar

```bash
pip install ".[evals]"
python -m evals.run_ragas --limit 6 --systems fixed_rag      # fumaça (~US$ 0,03)
python -m evals.run_ragas                                    # 4 sistemas × 53 perguntas (~US$ 1,30)
python -m evals.run_ragas --rescore                          # repontua o cache (~US$ 0,90)
```
