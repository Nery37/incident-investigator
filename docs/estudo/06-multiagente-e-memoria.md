# 06 · Multi-agente, human-in-the-loop e memória de longo prazo

**As perguntas:** um supervisor com especialistas responde melhor que **um** agente com todas as ferramentas?
Quanto custa a mais? E a memória entre sessões ("já vimos esse incidente antes?") melhora o diagnóstico?

## O sistema multi-agente (`investigator/agents/supervisor.py`)

```
            ┌──────────── supervisor (modelo barato, saída Route) ◄───────────┐
            │                  │                     │                       │
            ▼                  ▼                     ▼                       │
       researcher          rootcause              writer                     │
   (RAG agêntico da     (CoT da fase 5 +      (resposta final +              │
    fase 4: docs,        incidentes parecidos   ações propostas,             │
    grafo, contagens)    da Store p/ o humano)  cada uma "destrutiva?")      │
            │                  │                     │                       │
            └──────────────────┴─────► notas ────────┘                       │
                                                     ▼                       │
                                                 approval ── interrupt() ────┘ (pausa até o humano)
```

- **O supervisor** lê as notas acumuladas e escolhe quem trabalha em seguida, com uma tarefa (`Route`:
  `next` + `task`). Tem limite de **3 turnos**; depois disso vai direto ao redator.
- **Os especialistas** são as fases anteriores reaproveitadas: o pesquisador é o agente da fase 4 e o analista
  de causa raiz é o CoT da fase 5.
- **As notas** usam um reducer `operator.add` no estado, então cada especialista **acrescenta** e não
  sobrescreve.
- **O redator** devolve `Final`, com a resposta e uma lista de ações. Cada ação tem `destructive: bool`.

## Human-in-the-loop: `interrupt()` + checkpointer

Se alguma ação proposta é destrutiva (reiniciar banco, fazer rollback), o nó `approval` chama `interrupt()`:

1. O grafo **para** e devolve `__interrupt__` com as ações a aprovar.
2. O **checkpointer** (`InMemorySaver`; em produção, Postgres) guarda o estado inteiro sob o `thread_id`.
3. O humano responde com `Command(resume={"approve": [0, 2]})` no mesmo `thread_id`.
4. O grafo continua **do ponto onde parou**, sem refazer as chamadas anteriores.

Nada é executado de verdade. A ação aprovada fica só marcada como aprovada, porque isto é um copiloto, não um
operador. O teste `test_agents.py` confirma que o grafo pausa e que a decisão do humano chega ao estado final.

## Checkpointer × Store (memória de curto × longo prazo)

| | Checkpointer | Store |
|---|---|---|
| O que guarda | O estado de **uma** conversa, passo a passo | Documentos chave-valor compartilhados por **todas** as conversas |
| Chave | `thread_id` | namespace + chave, ex.: `("investigations",)`, `"PM-2025-010"` |
| Duração | A thread; uma thread nova começa vazia | Entre sessões, para sempre |
| Para quê | Continuar a conversa, `interrupt`, voltar no tempo | "Já vimos isso antes?", preferências do usuário |
| Busca | Por thread | Por chave ou **semântica** (`index={"embed": ..., "fields": [...]}`) |

Aqui a Store guarda **memória episódica**: uma investigação confirmada por item (sintomas, causa, origem,
correção). Ela é gravada **só depois que um humano confirma**, para o agente não aprender com o próprio
chute. A busca usa embeddings locais (bge-small) sobre o campo `symptoms`. Em produção seria `PostgresStore`
com a mesma configuração de índice.

## Resultado 1: a memória ajudou o diagnóstico? (`evals/results/memory.md`)

São 40 incidentes em ordem de data. A Store começa com as 60 investigações de 2025 e recebe cada caso novo
confirmado. 17 dos 40 são **repetidos** (mesma causa e origem de um caso anterior).

| Rodada | Repetidos: CoT → CoT + memória | Todos: CoT → CoT + memória |
|---|---|---|
| 1 (busca por alerta + notas, top 3) | 0,76 → 0,76 | 0,80 → 0,85 |
| 2 (busca com os logs, top 5) | 0,82 → 0,76 | 0,82 → 0,75 |

- **Na rodada 1, a busca não achava o caso certo:** só 5 de 17. O alerta e as notas descrevem os sintomas do
  serviço de baixo (as pistas falsas), e os resumos guardados falam do ponto de vista da origem.
- **Na rodada 2, a busca melhorou e a resposta não.** Com os logs na consulta, a busca offline achou o caso
  certo em 11 de 13 repetidos. Mas, com 5 casos parecidos no prompt, o modelo **ancorou** em incidentes
  parecidos e diferentes: a memória consertou 2 casos e quebrou 5.
- Nenhuma diferença passa do ruído; o CoT sozinho variou 0,02 entre duas rodadas idênticas.

**A decisão:** a Store fica, mas os incidentes parecidos aparecem **para o humano**, ao lado da hipótese, e
não entram no prompt do raciocínio. A memória serve para o engenheiro comparar, não para o modelo copiar.

## Resultado 2: um agente × multi-agente (`evals/results/multiagent.md`)

O **agente único** é um ReAct (`langchain.agents.create_agent`) com as mesmas três ferramentas, em que o modelo
decide sozinho o que chamar e quando parar. Cada sistema roda duas famílias de tarefas:

- as **53 perguntas** do `qa_golden`, avaliadas pelo mesmo juiz das fases 3–4;
- **20 incidentes ao vivo**, com alerta, notas e logs. O acerto exige causa **e** origem certas. Um modelo barato
  lê a **conclusão** da resposta e a mapeia para a taxonomia, com o mesmo leitor para os dois sistemas.

**Primeiro, dois bugs de medição** apareceram na rodada de teste:
- o casamento de texto não reconhecia "third-party outage" e dava ponto a quem só **mencionava** o serviço certo;
- a contagem de chamadas do ReAct vinha sempre 1, porque o callback de uso soma por modelo.

Sem consertar isso, a tabela diria o contrário da verdade.

**Rodada 1:**

| Sistema | Perguntas | Incidentes | US$/tarefa | Chamadas | p50 |
|---|---|---|---|---|---|
| Agente único ReAct | **0,92** | 0,75 | 0,0023 | 2,3 | 6,1 s |
| Supervisor + especialistas | 0,74 | **0,90** | 0,0022 | 6,6 | 11,9 s |

Lendo os 16 erros do multi-agente nas perguntas, havia dois defeitos de desenho, 8 casos cada:
1. **Roteamento errado:** perguntas sobre incidentes **passados** ("o que causou o lag em 21/09?") iam para o
   analista de causa raiz, que não tem acesso a documentos e chutava pelo texto da pergunta.
2. **Telefone sem fio:** o redator **resumia** a resposta do pesquisador e perdia passos e comandos.

As correções foram duas frases de prompt. O roteador agora sabe que o analista não lê documentos, e o redator
passou a "partir da resposta do pesquisador e manter todo passo, item, número e id".

**Rodada 2** (`evals/results/multiagent.md`):

| Sistema | Fato local | Multi-hop | Global | Perguntas | Incidentes (IC 95%) | US$/tarefa | Chamadas | p50 |
|---|---|---|---|---|---|---|---|---|
| RAG agêntico da fase 4 (referência) | 0,98 | 0,90 | 0,81 | 0,92 | — | 0,0017 | 5,1 | 8,3 s |
| Agente único ReAct | **1,00** | **0,93** | **0,75** | **0,93** | 0,70 (0,48–0,85) | 0,0024 | 2,3 | 5,6 s |
| Supervisor + especialistas | 0,90 | 0,89 | 0,69 | 0,87 | **0,85** (0,64–0,95) | 0,0025 | 7,0 | 12,7 s |

Uma pergunta do multi-agente estourou o limite de tokens do redator e ficou fora da conta (n=52). O agente
único rodou duas vezes sem mudança nenhuma e variou 0,01 nas perguntas e 0,05 nos incidentes: esse é o ruído.

## O que os números dizem

- **Nas perguntas, um agente só ganha.** Ele empata com o RAG agêntico da fase 4 (0,93 contra 0,92) com
  **metade das chamadas** e menos latência. O multi-agente põe dois saltos a mais no caminho (supervisor e
  redator), e cada salto é uma chance de perder informação. Custa 3× as chamadas e 2,3× a latência.
- **Nos incidentes ao vivo, o especialista ganha:** 0,85 contra 0,70, com 0,90 contra 0,80 na causa e 0,95
  contra 0,85 na origem. O analista de causa raiz tem um prompt próprio, com a taxonomia e o grafo de
  dependências, e uma saída estruturada que força a escolha de **uma** origem. O ReAct tende a apontar o serviço
  que mais grita. Com 20 casos, porém, os intervalos ainda se sobrepõem.
- **O primeiro desenho multi-agente foi pior que o agente único**, e só a leitura dos erros mostrou o porquê.
  Multi-agente tem modos de falha próprios: roteamento e repasse.

**A decisão:** em vez de um supervisor LLM em todas as perguntas, um **roteamento por tipo de tarefa**.
Incidente em andamento (com logs) vai para o especialista de causa raiz, e o resto vai para o agente único. A
especialização fica onde ela ganha, sem pagar o repasse onde ela perde.

## Perguntas de entrevista

**Quando usar multi-agente?** Quando as tarefas são de natureza diferente: ferramentas, prompts ou modelos
diferentes, ou permissões diferentes. Também quando um contexto único fica grande demais. Não é para "parecer
mais inteligente": cada repasse custa chamadas e latência, e eu medi isso contra um agente só.

**Supervisor × rede × hierarquia?** No **supervisor**, um nó central decide quem trabalha; é previsível e fácil
de depurar. Na **rede**, cada agente passa a vez a outro (handoff); é flexível, mas o caminho fica difícil de
prever. A **hierarquia** são supervisores de supervisores, para sistemas grandes. Escolhi o supervisor com
limite de turnos.

**Como funciona human-in-the-loop no LangGraph?** `interrupt(payload)` dentro de um nó pausa o grafo, e o
checkpointer guarda o estado no `thread_id`. Depois, `invoke(Command(resume=valor), config)` continua do mesmo
ponto e o `interrupt()` devolve o valor. Sem checkpointer não há como pausar.

**Checkpointer × Store?** O checkpointer é a memória de curto prazo de uma thread, a conversa. A Store é a
memória de longo prazo entre threads, com namespaces e busca semântica.

**A memória de longo prazo melhorou o seu agente?** Medi e não melhorou: ficou dentro do ruído, e com mais
casos no prompt o modelo ancorou em incidentes parecidos e diferentes. Mudei o uso: os casos parecidos vão para
o humano comparar, e o raciocínio fica limpo. Memória não é grátis; ela também pode piorar.

**O que guardar na memória e quando esquecer?** Só o que um humano confirmou (causa e correção), nunca o
chute do agente. Guardar resumos curtos, não a conversa inteira. Esquecer por idade ou quando a arquitetura
muda, por exemplo quando o serviço deixa de existir. Isso cabe nos metadados do item.

## Para rodar

```bash
python -m investigator.agents.supervisor "checkout is timing out and payments-db logs show 'too many connections'"
python -m evals.run_memory                 # memória (~US$ 0,10)
python -m evals.run_multiagent             # um agente × multi-agente (~US$ 0,60)
```
