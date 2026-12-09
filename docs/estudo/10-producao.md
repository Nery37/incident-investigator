# 10 · Produção: API, contêiner e deploy com teto de gasto

**A pergunta:** como pôr um agente na internet sem que ele vire um cartão de crédito aberto? E como servir as
três "portas" (REST, A2A e MCP) com as mesmas proteções?

## Um serviço, três portas, um caminho

`investigator/api/main.py` (FastAPI) junta tudo num processo só:

| Porta | Rota | Quem usa |
|---|---|---|
| REST | `POST /v1/investigate`, `GET /v1/usage` | Front-end, `curl`, scripts |
| A2A | `GET /a2a/.well-known/agent-card.json`, `POST /a2a/` | O Comunicador, o red team, qualquer agente |
| MCP | `POST /mcp/` (streamable HTTP) | Claude Code, Claude Desktop, qualquer cliente MCP |

**A decisão central:** as três portas chamam a **mesma função** (`capped`). Ela:
1. reserva o pior caso da investigação contra o teto do dia;
2. roda o investigador **sempre com guardrails**;
3. passa um orçamento por requisição que grava o gasto no ledger, com o rótulo do dia.

Se cada porta tivesse o próprio caminho, bastaria esquecer o teto numa delas, por exemplo na tool `investigate`
do MCP, para a demo pública gastar sem limite.

## As proteções, na ordem em que a requisição passa

| Camada | Como | Resposta |
|---|---|---|
| Rotas públicas | `/healthz` e o Agent Card passam direto | 200 |
| Sem chave configurada | O servidor **falha fechado** | 503 |
| Chave de API | `Authorization: Bearer` ou `X-API-Key`, comparada com `hmac.compare_digest` (tempo constante) | 401 |
| Limite de taxa | Janela deslizante de 60 s por chave (padrão 6/min) | 429 + `Retry-After` |
| Validação | Pydantic: pergunta de 3 a 2.000 caracteres | 422 |
| Teto diário | Reserva antes de rodar (padrão US$ 1/dia, US$ 0,05 por pergunta) | 429 + `Retry-After` até 00:00 UTC |
| Teto por requisição | O `BudgetTracker` para no meio se passar de US$ 0,05 | 200 com aviso, não 500 |
| Guardrails | As 5 camadas da fase 9 | Recusa ou trecho removido |

**Detalhes que importam:**
- **Middleware ASGI puro, não `BaseHTTPMiddleware`.** O `BaseHTTPMiddleware` do Starlette acumula a resposta e
  atrapalha o streaming do MCP e do A2A.
- **Reservar, não só conferir.** Se o teto só conferisse o gasto, 4 requisições simultâneas com US$ 0,04 de
  saldo passariam todas e estourariam. Com reserva, cada uma separa o próprio pior caso antes de começar, e só
  entra a que cabe. O teste `test_reservation_blocks_parallel_overshoot` cobre isso.
- **A chave nunca vai para o log.** Aparece só um hash curto de 8 caracteres, que também identifica o balde do
  limite de taxa.
- **O Agent Card é público, as tasks não.** O cartão é a descoberta do A2A: precisa ser lido sem credencial.
- **MCP sem estado (`stateless`).** Cada requisição é independente, então qualquer instância atende. A proteção
  contra DNS rebinding do SDK é para servidor local sem autenticação; aqui toda requisição traz chave.

## O contêiner

O índice do Qdrant (denso + BM25 + ColBERT) é montado **dentro da imagem, no build**:
- os embeddings são locais (fastembed/ONNX), então custa US$ 0 e não precisa de chave;
- o serviço não depende de banco vetorial externo, o que dispensou o Qdrant Cloud do plano original.

| Medida | Valor |
|---|---|
| Tamanho da imagem | 2,39 GB (4 modelos ONNX + índice de 543 trechos) |
| Montar o índice no build | 128 s |
| Contêiner respondendo `/healthz` | 5 s |
| 1ª pergunta real (com o aquecimento em paralelo) | 7,0 s, US$ 0,0017 |
| Pergunta seguinte | 2,9 s, US$ 0,0016 |

**Outras escolhas da imagem:**
- usuário sem privilégio (`uid 10001`);
- nenhum segredo dentro: `.dockerignore` barra `.env` e `config.yaml`;
- dependências numa camada separada do código;
- aquecimento no `lifespan`: o Qdrant e os modelos carregam numa thread logo que o processo sobe, não na
  primeira pergunta do usuário.

## O deploy (Google Cloud Run)

`.github/workflows/deploy.yml` roda a sequência:
1. testes;
2. build;
3. push para o Artifact Registry;
4. `gcloud run deploy`;
5. publica a URL no Agent Card;
6. smoke test: `/healthz` responde 200, `/v1/investigate` sem chave responde 401, e o Agent Card está no ar.

**As configurações e o porquê:**
- **`--max-instances 1`.** O limite de taxa e a reserva do teto ficam em memória, então uma instância os mantém
  exatos. Com várias instâncias, precisaria de Redis ou similar.
- **`--min-instances 0`.** Escala a zero: sem uso, sem custo. O preço é um arranque a frio de uns 30 s.
- **O ledger num bucket montado em `/state`.** O disco do contêiner é apagado a cada reinício. Sem o bucket, o
  teto diário zeraria em todo arranque a frio, e alguém com a chave gastaria o teto a cada reinício.
- **Segredos no Secret Manager.** A chave da OpenAI e as chaves da API não ficam no GitHub nem na imagem.
- **OIDC (Workload Identity Federation).** O GitHub prova a identidade ao Google a cada execução. Nenhuma chave
  JSON de conta de serviço fica guardada.
- **Segunda linha de defesa.** O teto no código é a primeira. Atrás dele ficam o limite mensal no projeto da
  OpenAI e um alerta de orçamento no GCP.

## Bugs que o teste no contêiner real pegou

1. **Volume sem permissão.** Um volume novo em `/state` nasce com dono `root`, e o processo roda como `app`:
   gravar o ledger dava `PermissionError`. Correção:
   - o Dockerfile cria `/state` com dono `app` (o Docker copia o dono para o volume novo);
   - no Cloud Run, a montagem do bucket leva `uid=10001;gid=10001`.
2. **O teste mentindo.** No primeiro teste de reinício, o gasto "zerou". A causa não estava na aplicação: o Git
   Bash no Windows converteu `-e INVESTIGATOR_STATE_DIR=/state` em `C:/Program Files/Git/state`, e o ledger
   gravou dentro do contêiner. Com `MSYS_NO_PATHCONV=1`, o teste mostrou o gasto sobrevivendo ao reinício e o
   teto valendo depois dele.

## Perguntas de entrevista

**Como você protege a chave da OpenAI numa demo pública?** Em camadas:
1. A chave fica no Secret Manager, nunca no código nem na imagem.
2. A API exige uma chave própria, com limite de taxa por chave.
3. Toda investigação reserva o pior caso contra um teto diário persistido, e cada requisição tem o próprio teto.
4. Fora do código, ficam o limite mensal no projeto da OpenAI e o alerta de orçamento na cloud.

**Por que reservar o gasto antes, em vez de só conferir?** Por concorrência. Se o teto só conferisse o total já
gasto, quatro requisições simultâneas veriam saldo e passariam todas. Com reserva, cada uma separa o próprio
pior caso antes de começar.

**Por que uma instância só?** O estado do limite de taxa e da reserva está em memória. Com uma instância ele é
exato, e para uma demo basta. Para escalar, o estado iria para Redis e o teto para uma operação atômica no banco.

**Cloud Run × Kubernetes × VM?** O Cloud Run roda um contêiner que escala a zero e cobra por requisição: ideal
para demo e tráfego irregular. O Kubernetes vale quando há muitos serviços, GPU ou estado. A VM fica ligada e
cobra 24 h.

**Por que o índice dentro da imagem?** Os embeddings são locais e o corpus é pequeno (543 trechos). Montar no
build custa US$ 0 e elimina uma dependência externa. Com corpus grande ou que muda todo dia, eu usaria um
Qdrant gerenciado, com o índice atualizado por um job.

**O que você mediria em produção?** Latência p50/p95 por porta, custo por pergunta e por dia, taxa de 401, 429
e recusas dos guardrails, e trace por amostragem no LangSmith (`tracing.sample_rate`, porque o plano grátis tem
5 mil traces por mês).

## Para rodar

```bash
pip install ".[serve]"
uvicorn investigator.api.main:create_app --factory --port 8080     # precisa de INVESTIGATOR_API_KEYS no .env
docker compose up --build                                            # API :8080 + Comunicador :8020
pytest tests/test_api.py                                             # 401, 429, teto, A2A e MCP atrás da chave
```

O deploy de verdade precisa de um projeto no Google Cloud. O passo a passo está em
[`docs/deploy.md`](../deploy.md).
