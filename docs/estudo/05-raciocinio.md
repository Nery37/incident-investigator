# 05 · Raciocínio: few-shot, Chain-of-Thought, self-consistency e ensembling

**A pergunta:** pensar mais (CoT), votar (self-consistency) ou ouvir vários juízes (ensemble) acerta mais a
causa raiz do que uma resposta direta? E quanto custa?

## O problema de teste

`data/golden/rootcause_golden.jsonl` tem 40 incidentes novos. Cada um traz um alerta, notas do plantonista e
logs. Tudo é fictício e foi gerado a partir de uma causa raiz e de um serviço de origem sorteados em código,
então o gabarito é exato. Os logs têm **pistas falsas**: quem mais grita (timeouts e 5xx) costuma ser o serviço
de baixo, que só sofre o efeito. A origem quase sempre é mais discreta.

A tarefa é devolver duas coisas: a **causa** (uma de 16 categorias, `CauseKey`) e o **serviço de origem**
(`ServiceName`). Os dois campos são `Literal` no Pydantic, então o modelo não consegue inventar uma categoria.

## Os métodos (`investigator/reasoning.py`)

| Método | O que faz | Chamadas |
|---|---|---|
| `direct` | Prompt do sistema (taxonomia + grafo de dependências) e saída `Hypothesis` | 1 |
| `fewshot` | Mais 3 postmortems resolvidos, sempre os mesmos | 1 |
| `fewshot_sim` | Mais os 3 postmortems **mais parecidos** (busca híbrida pelos sintomas) | 1 |
| `cot` | Saída `Reasoned`: um campo `reasoning` **antes** de `cause`/`origin` | 1 |
| `self_consist` | 5 amostras CoT com temperatura 0,8 e voto da maioria por campo | 5 |
| `ensemble` | 3 juízes diferentes: CoT no gpt-4.1-mini, CoT no gpt-4o-mini e um prompt "leia os logs primeiro" | 3 |

**Detalhe do CoT com saída estruturada:** os campos do schema são gerados na ordem em que aparecem. Por isso
`reasoning` vem primeiro: o modelo raciocina e só depois escolhe a resposta. Com `reasoning` no fim, ele
decidiria primeiro e justificaria depois.

**O voto** é feito campo a campo (`vote()`). O empate fica com o primeiro voto. A **concordância** (fração de
votos no vencedor) é guardada como sinal de confiança.

## O resultado (`evals/results/rootcause.md`)

| Método | Causa | Origem | Os dois (IC 95%) | US$/incidente | Chamadas | p50 |
|---|---|---|---|---|---|---|
| direct | 0,95 | 0,88 | **0,85** (0,71–0,93) | 0,0007 | 1 | 0,8 s |
| few-shot fixo | 0,93 | 0,88 | 0,82 (0,68–0,91) | 0,0009 | 1 | 0,9 s |
| few-shot por similaridade | 0,93 | 0,93 | **0,88** (0,74–0,95) | 0,0009 | 1 | 1,0 s |
| CoT | 0,90 | 0,85 | 0,80 (0,65–0,90) | 0,0011 | 1 | 3,7 s |
| self-consistency (5) | 0,93 | 0,80 | 0,75 (0,60–0,86) | 0,0056 | 5 | 19,9 s |
| ensemble (3) | 0,93 | 0,82 | 0,80 (0,65–0,90) | 0,0026 | 3 | 11,5 s |

Os intervalos de Wilson se sobrepõem todos. **Com 40 casos, nenhum método é melhor que outro com
significância.** O que dá para dizer é que pensar mais não comprou acurácia, e custou de 1,5× a 8× mais.

## O que os números dizem

**1. O raciocínio extra não ajudou neste problema.** O gpt-4.1-mini já é forte em seguir dependências e a tarefa
tem resposta curta e fechada. O CoT erra mais na origem (6 erros contra 5 do direct). Lendo os erros, o padrão é
o modelo "contar uma história" a partir do primeiro log barulhento e se convencer dela (INC-2026-026: o CoT
seguiu os timeouts do api-gateway e concluiu esgotamento de pool, quando era uma feature flag). A literatura
mostra ganho de CoT em problemas de vários passos (matemática, lógica). Num mapeamento curto como este, o ganho
some.

**2. O exemplo certo vale mais que o raciocínio.** O few-shot por similaridade teve a melhor origem (0,93) com
custo de chamada única. Os exemplos fixos não ajudaram: um incidente parecido mostra o padrão "a origem é a
dependência discreta", e um exemplo aleatório não mostra.

**3. O achado útil é a concordância, não o voto.**

| | Casos | Acerto do self-consistency | Acerto do direct nos mesmos casos |
|---|---|---|---|
| Os 5 votos concordam | 27 | **0,96** | 0,96 |
| Os votos se dividem | 13 | **0,31** | 0,62 |

Quando os votos concordam, o caso é fácil e qualquer método acerta. Quando se dividem, o caso é difícil, e a
maioria de amostras quentes (temperatura 0,8) erra **mais** que a resposta direta com temperatura 0. Então o
voto não serve para decidir a resposta. A divergência serve para **detectar o caso difícil** e escalar para um
humano. No ensemble acontece o mesmo: 0,92 com concordância (24 casos) contra 0,62 dividido (16).

**4. Dois casos ninguém acertou.** Um é clock skew em que os erros de JWT aparecem no chamador. O outro é uma
feature flag mascarada por timeouts. Os dois exigem saber **onde** o sintoma nasce, e não só ler a mensagem.

**A decisão:**
- **Na produção**, a primeira resposta é few-shot por similaridade, com uma chamada.
- **Como medidor de confiança**, um ensemble barato de 3 juízes. Se os juízes divergem, o agente mostra as
  hipóteses concorrentes ao humano em vez de afirmar uma.
- **Self-consistency com 5 amostras** não se paga aqui: é o mais caro, o mais lento e o pior.

## Perguntas de entrevista

**O que é Chain-of-Thought e quando vale a pena?** Pedir ao modelo que escreva os passos antes da resposta. Vale
em problemas de vários passos. No meu projeto, num diagnóstico com 16 categorias, não ajudou: 0,80 contra 0,85
da resposta direta, dentro do ruído, com 4,6× a latência. Medir antes de adotar.

**O que é self-consistency?** Várias amostras do mesmo prompt com temperatura alta e voto da maioria. Ajuda
quando os erros são aleatórios. Quando o caso é ambíguo, as amostras erram juntas. No meu teste, a maioria errou
69% dos casos em que os votos divergiram. Mas a divergência é um ótimo sinal de incerteza: 0,96 de acerto quando
todos concordam.

**Self-consistency × ensembling?** Self-consistency usa o mesmo modelo e o mesmo prompt, e a diversidade vem
da temperatura. Ensemble usa modelos ou prompts diferentes, e a diversidade vem da construção. O ensemble custou
metade (3 chamadas contra 5) e acertou um pouco mais (0,80 contra 0,75).

**Few-shot fixo × dinâmico?** Os exemplos dinâmicos são escolhidos por similaridade com a entrada; é um RAG de
exemplos. Os fixos não ajudaram (0,82). Os parecidos deram a melhor origem (0,93), pelo mesmo custo.

**Como CoT funciona com saída estruturada?** Um campo `reasoning` no schema, **antes** dos campos de resposta,
porque a geração segue a ordem dos campos.

**Como você compara métodos com 40 casos?** Com intervalo de confiança (Wilson), não com a média sozinha. Aqui
todos os intervalos se sobrepõem, então eu digo "não há diferença detectável" e decido pelo custo.

## Para rodar

```bash
python -m evals.run_rootcause --limit 4     # fumaça
python -m evals.run_rootcause               # 40 incidentes × 6 métodos (~US$ 0,47)
```
