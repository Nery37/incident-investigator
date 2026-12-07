# 02 · Busca híbrida, reranking e late interaction

**Código:** `investigator/retrieval/` (chunking, encoders, index, search) · **Avaliação:** `evals/run_retrieval.py` · **Resultado:** `evals/results/retrieval.md`

## Os quatro jeitos de comparar uma pergunta com um texto

| Técnica | O que gera | Como compara | Bom em | Ruim em |
|---|---|---|---|---|
| **BM25 (esparso)** | um peso por **palavra** (frequência × raridade/IDF) | soma dos pesos das palavras em comum | identificadores exatos: `payments-db`, `HikariPool-1`, `x509` | sinônimos e paráfrase ("banco lotado" × "pool exhaustion") |
| **Denso (bi-encoder)** | **um** vetor de 384 números por texto | cosseno entre os dois vetores | significado, paráfrase | strings raras: `payments-db` e `payouts-db` ficam quase iguais |
| **ColBERT (late interaction)** | **um vetor por token** (128 números cada) | para cada token da pergunta, o melhor token do texto; soma tudo (MaxSim) | meio-termo: casa palavra a palavra, mas por significado | índice grande (centenas de vetores por chunk) |
| **Cross-encoder** | nada guardado: lê pergunta + texto **juntos** | o modelo dá uma nota de 0 a 1 | a comparação mais fina | lento: roda o modelo para cada par, então só serve para reordenar poucos candidatos |

**Late interaction** é o nome do jeito do ColBERT: pergunta e documento são codificados **separados** (como no denso, e por isso dá para indexar antes), mas a comparação acontece **tarde**, token a token (como num cross-encoder, só que bem mais barato).

```
bi-encoder:     [pergunta] → 1 vetor     [doc] → 1 vetor        → cosseno
ColBERT:        [pergunta] → N vetores   [doc] → M vetores      → Σ max(sim)   ← "interação tardia"
cross-encoder:  [pergunta + doc juntos] → modelo → nota                        ← "interação total"
```

## Como está montado

- **Chunking** (`chunking.py`): um chunk por seção `##`. Seções pequenas (< 60 palavras) são juntadas com a seguinte. **Cada chunk começa com o título do documento** ("PM-2025-014: Expired TLS certificate in payment-gateway / Resolution"). Sem isso, um chunk "Resolution" não diz de qual incidente é. Resultado: 543 chunks, mediana de 95 palavras.
- **Um índice, três vetores por chunk** (`index.py`): a coleção do Qdrant tem os vetores com nome `dense`, `bm25` e `colbert`.
  - O BM25 usa `Modifier.IDF`: o fastembed calcula a frequência das palavras e o **Qdrant calcula o IDF** sobre a coleção.
  - O ColBERT está com `hnsw m=0` (sem índice de vizinhança), porque só é usado para **reordenar** candidatos, nunca para varrer tudo.
- **Fusão RRF** (`search.py`): `score = Σ 1/(60 + posição)`. Ela usa só a **posição** em cada lista, então não precisa colocar a nota do BM25 (sem limite) e a do cosseno (-1 a 1) na mesma escala. O k=60 suaviza: ser o 1º ou o 3º pesa parecido.
- **Reranking:** os 30 primeiros da híbrida passam pelo cross-encoder ou pelo ColBERT. São duas variantes:
  - o reranker **substitui** a ordem;
  - o reranker é **mais um voto**: RRF entre a ordem da híbrida e a do reranker.
- Tudo roda **local** (fastembed, ONNX na CPU): custo zero.

## O resultado medido

110 perguntas e 1 documento certo por pergunta. As métricas são no nível de documento: o documento fica na posição do seu melhor chunk.

- **recall@k:** o documento certo está entre os k primeiros?
- **MRR:** média de 1/posição do certo.
- **nDCG:** como o MRR, mas com desconto logarítmico.

As perguntas vêm em quatro estilos:
- **natural:** paráfrase em inglês;
- **keyword:** pergunta com um identificador exato;
- **pt:** em português;
- **symptom:** como o plantonista pergunta de verdade, descrevendo o que vê, sem o erro exato.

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

## O que os números dizem

1. **A híbrida (RRF) é a melhor relação custo × qualidade.** Ela ganhou de BM25, denso e ColBERT sozinhos, em ~32 ms:
   - **recall@1:** 0,773, contra 0,745 do BM25 e 0,609 do denso;
   - **MRR:** 0,851.

   Cada busca erra perguntas diferentes, e a fusão aproveita as duas.
2. **O BM25 sozinho bateu o denso.** Neste corpus, o que diferencia um documento do outro é o **nome do serviço**. Há postmortems quase iguais: mesma causa, mesma linha de log, serviço diferente. O BM25 dá peso alto a palavras raras como `reporting-service`. O denso "entende o assunto", mas confunde quem é quem.
3. **Um reranker fraco piora; um forte melhora.** É a lição principal.
   - **O cross-encoder pequeno (MS MARCO MiniLM, 22M de parâmetros, treinado em buscas genéricas da web)** derrubou o recall@1 de 0,773 para 0,636. Exemplo real: na pergunta *"o que o erro HikariPool indica no reporting-service?"*, ele pôs em 1º o postmortem do `merchant-service`, que tem o mesmo erro. Ele julga se o trecho fala do assunto, não se é a entidade certa.
   - **O `bge-reranker-base` (278M)** fez o contrário:
     - recall@1 de **0,818** e MRR de **0,893**, os melhores da tabela;
     - acertou todas as perguntas "sintoma" entre os 5 primeiros.

     O preço: **4,3 s por busca** na CPU, 137 vezes a híbrida.
   - **O ColBERT** (reordenando ou sozinho) ficou abaixo da híbrida. Ele é muito mais barato que um cross-encoder, mas aqui não compensou.
4. **Dá para escolher o ponto da curva.** Com o bge reordenando **só os 10 primeiros**, e não 30, o resultado foi recall@1 de 0,800 e MRR de 0,882 em 1,1 s. Ficou com ~60% do ganho e um quarto da latência. O custo do cross-encoder cresce linearmente com o número de candidatos.
5. **Reranker como voto (RRF)** protege contra um reranker ruim (o MS MARCO estragou bem menos), mas tira um pouco do ganho de um reranker bom.
6. **Português:** as perguntas em PT acertaram tanto quanto as em inglês, mesmo com o modelo denso sendo só de inglês. É que elas mantêm os nomes técnicos (serviços, erros), e são esses nomes que decidem.

**Decisão do projeto:**
- **Busca interativa** (MCP, API): `hybrid`, que é rápida.
- **Etapa de investigação do agente**, que já gasta segundos com o LLM: `hybrid` + `bge-reranker-base` no top 10.
- Ambos ficam configuráveis, e o golden set decide de novo se o corpus mudar.

**A lição geral:** "colocar um reranker" não é ganho automático. **Qual** reranker e **quantos** candidatos ele reordena importam mais que a técnica, e só um golden set do próprio domínio mostra isso.

## Perguntas de entrevista

**"Busca densa ou BM25?"**
> As duas, com fusão RRF. A densa pega paráfrase e a BM25 pega identificadores exatos (nomes de serviço, códigos de erro), que embeddings borram. No meu projeto, a híbrida subiu o recall@1 de 0,61 (só densa) para 0,77, com 30 ms de latência.

**"O que é RRF e por que não somar as notas?"**
> Reciprocal Rank Fusion soma 1/(k + posição) de cada lista. As notas de BM25 e de cosseno estão em escalas diferentes; normalizar é frágil. A posição é comparável entre os dois.

**"Cross-encoder × ColBERT?"**
> O cross-encoder lê pergunta e documento juntos: é o mais preciso, mas roda o modelo para cada par e não dá para indexar. O ColBERT guarda um vetor por token e compara token a token (MaxSim): é quase tão fino, muito mais rápido e indexável, mas o índice fica grande. Ambos são usados para reordenar o top-N da primeira etapa.

**"Reranking sempre ajuda?"**
> Não, depende do reranker. Eu medi no meu domínio. Um cross-encoder pequeno e genérico (MS MARCO) **piorou** o recall@1 de 0,77 para 0,64, porque o corpus tem documentos quase iguais que só diferem no nome do serviço, e ele julga o assunto, não a entidade. Um reranker maior (bge-reranker-base) **melhorou** para 0,82, mas custou 4 s por busca na CPU. Reordenando só o top 10, ficou em 0,80 com 1,1 s. Então uso a híbrida pura na busca interativa e o reranker só na etapa do agente, onde a latência do LLM já domina.

**"Como você escolhe o tamanho do chunk?"**
> Pela estrutura do documento (seções), juntando seções pequenas, e com o título do documento no começo de cada chunk, para ele não perder o contexto. Depois, mede no golden set.

## Para rodar

```bash
python -m investigator.retrieval.index          # monta o índice (~2 min na 1ª vez, baixa os modelos)
python -m evals.run_retrieval                   # a tabela acima
python -m evals.run_retrieval --modes hybrid_cross --cross-model Xenova/ms-marco-MiniLM-L-6-v2 --candidates 30
```
