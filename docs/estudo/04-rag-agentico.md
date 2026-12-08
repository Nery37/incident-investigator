# 04 · RAG agêntico (Corrective RAG) com LangGraph

A fase 3 mostrou que **cada tipo de pergunta tem um vencedor diferente**: texto para o "porquê", grafo para
multi-hop, dado estruturado para contagem. Um RAG fixo escolhe um caminho só. O RAG agêntico deixa um LLM
**escolher o caminho por pergunta** e **conferir se a evidência basta** antes de responder.

## Como está montado (`investigator/agentic/graph.py`)

Um grafo do LangGraph com passos fixos; o LLM decide **dentro** deles:

```
START -> plan -> act -> grade --(tudo ok, ou 2 tentativas)--> answer -> END
                  ^        |
                  |        +--(faltou algo)--> rewrite --+
                  +--------------------------------------+
```

- **plan** (gpt-4o-mini): classifica a pergunta (consulta pontual, multi-hop, agregação) e quebra em 1 a 3
  passos, cada um com uma ferramenta.
- **act**: roda as ferramentas. São três:
  - `search_docs`: busca híbrida + reranker bge nos 10 primeiros (a decisão da fase 2);
  - `graph`: fatos em volta das entidades citadas (a busca local da fase 3);
  - `incident_query`: o LLM preenche um **spec validado** (filtros e agrupamento, com nomes de campo fechados) e o
    **código** filtra e conta. É uma alternativa segura ao text-to-SQL: o modelo nunca escreve código.
- **grade** (gpt-4o-mini): a evidência responde o passo? É a checagem do **Corrective RAG**. Instrução: "lista ou
  contagem parcial não basta".
- **rewrite**: para o passo que falhou, outra consulta e/ou outra ferramenta. A evidência antiga é **mantida**
  (a nova soma, não substitui).
- **answer** (gpt-4.1-mini): resposta final com citações.

**Por que não um ReAct livre?** Passos fixos dão custo e latência previsíveis (no máximo 2 rodadas de correção) e
cada decisão aparece no trace. O agente ReAct livre é a comparação da fase 6.

## O resultado

53 perguntas do `qa_golden`, mesmo juiz da fase 3 (gpt-4.1-mini). Custo da avaliação inteira: US$ 0,25.

| sistema | fato (25) | multi-hop (20) | global (8) | geral | cobertura de itens | US$ / pergunta | chamadas | p50 | p95 |
|---|---|---|---|---|---|---|---|---|---|
| RAG fixo (híbrida top 8) | 0,92 | 0,53 | 0,25 | 0,66 | 0,67 | 0,0008 | 1 | 3,3 s | 6,5 s |
| GraphRAG fixo (local + texto) | 0,88 | 0,90 | 0,38 | 0,81 | 0,75 | 0,0014 | 1 | 2,8 s | 6,6 s |
| **RAG agêntico** | **0,98** | **0,90** | **0,81** | **0,92** | **0,90** | 0,0017 | 5,1 | 8,3 s | 19,5 s |

O agente refez a busca (rewrite) em 9 das 53 perguntas.

## O que os números dizem

1. **O maior ganho veio de dar a ferramenta certa, não de "pensar mais":** as globais foram de 0,25 para 0,81
   porque o planejador manda "quantos/qual mais" para a consulta que conta em código. Na fase 3, nem o LLM lendo
   a tabela de 60 linhas acertava "qual mês teve mais incidentes"; o código acerta sempre.
2. **Custo por pergunta quase igual** (US$ 0,0017 contra 0,0014): as 4 chamadas extras são do modelo barato e
   curtas. O que dobra é a **latência** (8 s contra 3 s; 20 s no p95, quando há correção).
3. **O grader + rewrite pegou 9 perguntas** em que a primeira busca não bastou. Sem ele, essas iam com resposta
   incompleta.

**A decisão:** o agente é o caminho padrão para investigação (o engenheiro aceita 8 s por uma resposta certa).
Para autocomplete e busca interativa, fica a híbrida pura (30 ms).

## Perguntas de entrevista

**O que é RAG agêntico?** Um agente decide como buscar: se precisa, com qual ferramenta, como reescrever a
pergunta e se a evidência basta (Corrective RAG). No meu projeto subiu de 0,66 (RAG fixo) para 0,92 no geral, com
custo por pergunta quase igual e latência 2,5 vezes maior.

**Como o seu agente responde "quantos incidentes SEV1 tivemos"?** O LLM não conta. Ele preenche um spec validado
(filtro severity = SEV1) e o código conta. LLM lendo tabela erra contagem; código não.

**Como você evita que o agente entre em loop?** Passos fixos no grafo, no máximo 2 rodadas de correção e
`recursion_limit`. O laço só existe entre grade e rewrite, e tem limite.

**Por que não deixar o agente livre (ReAct)?** Dá para comparar: é a fase 6. Fluxo fixo com decisões dentro dele
é mais previsível em custo e latência, e mais fácil de depurar pelo trace.

## Para rodar

```bash
python -m investigator.agentic.graph "Which months had the most incidents?"
python -m evals.run_agentic                # a tabela acima (~US$ 0,25)
```
