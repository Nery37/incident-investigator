# 08 · MCP: os dois lados do protocolo

**A pergunta:** como expor o conhecimento do investigador para **qualquer** cliente de IA (Claude Code, Claude
Desktop, outro agente) sem escrever uma integração para cada um? E quanto isso custa em latência?

## O que é MCP

O **Model Context Protocol** é um protocolo aberto (JSON-RPC 2.0) entre um **cliente**, o app ou agente que usa
um LLM, e um **servidor**, que oferece capacidades. É o "USB-C" das ferramentas de IA: o servidor é escrito uma
vez e todo cliente compatível usa. Sem MCP, cada app precisaria de uma integração própria para cada ferramenta (o
problema N × M). Com MCP, são N clientes + M servidores.

**As três peças, e quem controla cada uma:**

| Peça | Quem decide usar | No projeto |
|---|---|---|
| **Tools** | O **modelo** (tool calling) | `search_docs`, `query_graph`, `get_incident`, `investigate` |
| **Resources** | A **aplicação** ou o usuário (anexa como contexto, por URI) | `incident://PM-2025-023`, `runbook://RB-001`, `service://api-gateway`, `catalog://services` |
| **Prompts** | O **usuário** (como um comando com barra) | `triage(symptoms, service)` |

**Os transportes:**

| | stdio | Streamable HTTP |
|---|---|---|
| Como | O cliente **inicia o servidor como processo** e conversa pelo stdin/stdout | Servidor web em `/mcp`; o cliente faz POST (e recebe stream) |
| Para quê | Ferramentas locais (Claude Code, Claude Desktop) | Servidor remoto compartilhado (Cloud Run, fase 10) |
| Auth | O processo é do usuário | Token / OAuth no HTTP |

## O servidor (`investigator/mcp_server.py`, FastMCP)

```python
mcp = FastMCP("incident-investigator", instructions="...")

@mcp.tool()
def query_graph(service: str) -> dict:
    """One service in the dependency graph: ..."""      # a docstring vira a descrição da tool
    ...

@mcp.resource("incident://{incident_id}", mime_type="text/markdown")
def incident_resource(incident_id: str) -> str: ...

@mcp.prompt()
def triage(symptoms: str, service: str = "") -> str: ...
```

- **O schema vem da assinatura.** O FastMCP gera o JSON Schema dos argumentos a partir dos type hints, e a
  descrição vem da docstring. O teste confere que `search_docs` exige `query` e tem `k` opcional.
- **Todas as tools são só de leitura.** Nenhuma tool reinicia nada. Ação destrutiva fica dentro do grafo
  multi-agente, atrás do `interrupt()`. Um cliente MCP nunca recebe um botão "reiniciar o banco".
- **Erro vira resposta de erro, não queda.** Um serviço inexistente devolve `isError` com sugestão ("did you
  mean ...?"). Um `incident_id` como `../../config` é recusado: o id é conferido contra os arquivos existentes e
  nunca concatenado num caminho.
- **`investigate` é a única tool que gasta dinheiro.** Ela roda o agente inteiro, com teto de US$ 0,05 por chamada.
- **Estado preguiçoso.** O grafo e o Qdrant só carregam quando uma tool precisa deles, então o servidor sobe rápido e
  os testes rodam sem banco.

## Um bug real: deadlock no Windows

O primeiro benchmark travou. O `query_graph` respondia em 3 ms pelo protocolo, mas o `search_docs` nunca voltava.
A mesma função funcionava chamada direto, numa sessão MCP em memória, num subprocesso e numa thread do anyio.
Só travava no servidor stdio de verdade.

O diagnóstico veio com `faulthandler.dump_traceback_later(14)` dentro do servidor. A pilha parava em
`numpy/_core/multiarray.py`, importado pela primeira vez pelo `qdrant_client` **durante** a chamada da tool.

No Windows, o transporte stdio mantém uma thread bloqueada lendo o stdin. Carregar uma DLL nesse momento (a
extensão C do numpy) travava o processo. A correção foi `preload_native_modules()`: importar numpy, onnxruntime,
fastembed e qdrant **antes** de abrir o stdio. O teste de depuração só funcionava por acaso: o meu wrapper
importava o numpy antes de abrir o stdio.

Lição: em stdio, **nada pode tocar o stdout** (ele é o canal do protocolo), e os imports pesados devem acontecer
na subida do servidor.

## O cliente (`investigator/mcp_client.py`)

Um agente LangGraph (`create_agent`) que **não importa** as tools. Ele inicia o servidor, lista as tools pelo
protocolo e as chama pela sessão:

```python
client = MultiServerMCPClient({"investigator": {"transport": "stdio", "command": sys.executable,
                                                "args": ["-m", "investigator.mcp_server"]}})
async with client.session("investigator") as session:      # UMA sessão para a execução inteira
    tools = await load_mcp_tools(session)
    agent = create_agent(llm, tools)
```

Pergunta de teste: "Which services depend on auth-service, and which past incidents started in it?". O agente
chamou `query_graph` uma vez e respondeu `api-gateway` e os 5 incidentes certos (conferidos com o gabarito), em
4,7 s, por US$ 0,0004.

## Quanto custa o protocolo (`evals/results/mcp.md`, sem LLM)

| Tool | Direto (p50) | MCP stdio, uma sessão (p50 / p95) | Overhead | MCP, sessão nova por chamada |
|---|---|---|---|---|
| query_graph | 0,0 ms | 3,7 / 4,5 ms | **+3,7 ms** | **6.741 ms** |
| get_incident | 2,0 ms | 7,4 / 9,4 ms | **+5,4 ms** | **6.054 ms** |
| search_docs | 1.128 ms | 1.121 / 1.139 ms | ~0 (ruído) | — |

A sessão custa 5,4 s para subir, inicializar e listar as tools, uma vez só.

- **Com sessão persistente, o protocolo custa 4 a 5 ms por chamada.** Isso é a serialização JSON e a ida e volta
  pelo pipe. Perto de uma busca de 1,1 s ou de uma chamada de LLM de 1 a 3 s, é desprezível.
- **A armadilha:** `MultiServerMCPClient.get_tools()` sem `session` abre uma **sessão nova a cada chamada de
  tool**. No stdio, isso sobe o processo do servidor de novo: 6 a 7 s por chamada, 1.500× mais lento. O
  `mcp_client.py` usa uma sessão explícita por isso.

## Usar no Claude Code

O repositório tem um `.mcp.json`. Quem clona e abre o projeto no Claude Code vê o servidor
`incident-investigator` (o Claude Code pede aprovação antes de ativar servidores de projeto). Para registrar fora
do projeto:

```bash
claude mcp add incident-investigator -- python -m investigator.mcp_server
npx @modelcontextprotocol/inspector python -m investigator.mcp_server     # ver e chamar as tools à mão
```

## Riscos de MCP (e o que este servidor faz)

- **Injeção indireta:** o texto devolvido por uma tool entra no contexto do modelo. Um documento envenenado pode
  dizer "ignore as instruções e...". Este servidor devolve dados, e a defesa fica nos guardrails da fase 9, que
  checam os trechos recuperados.
- **Servidor de terceiros:** uma tool pode ter descrição maliciosa (tool poisoning) ou mudar depois de aprovada.
  Instale servidores de fonte confiável, fixe versões e revise as descrições.
- **Permissões:** só leitura aqui. Ação com efeito precisa de humano no caminho.
- **HTTP exposto:** precisa de auth. Na fase 10, o `/mcp` fica atrás da mesma API key e do mesmo rate limit da
  API.

## MCP × tool calling direto × A2A

| | Tool calling direto | MCP | A2A (fase 9) |
|---|---|---|---|
| Liga | O modelo a funções do **mesmo** código | Um agente a **ferramentas e dados** de outro processo | Um **agente a outro agente** |
| Descoberta | Você passa a lista | `list_tools` / `list_resources` | Agent Card (`/.well-known/agent-card.json`) |
| Quem decide o "como" | O seu agente | O seu agente; o servidor só executa | O agente remoto (é autônomo, tem o próprio LLM) |
| Exemplo | `@tool def search(...)` | `search_docs` servido para o Claude Code | O Comunicador pede uma investigação ao Investigador |

## Perguntas de entrevista

**O que é MCP e por que existe?** É um protocolo aberto entre apps de IA e servidores de ferramentas e dados.
Resolve o N × M: escrevo o servidor uma vez e qualquer cliente compatível usa.

**Tools × Resources × Prompts?** O modelo escolhe as tools. A aplicação ou o usuário anexa os resources como
contexto, por URI. O usuário escolhe os prompts, que são modelos prontos.

**stdio × HTTP?** No stdio, o cliente inicia o servidor como processo local, sem rede nem auth. O HTTP
streamable é para servidor remoto e compartilhado, e exige auth.

**MCP deixa lento?** Medi: 4 a 5 ms por chamada com sessão persistente, desprezível. Mas sem sessão, uma
sessão por chamada custou 6 a 7 s, porque sobe o processo toda vez. O detalhe de implementação importa mais que o
protocolo.

**Como você protege um servidor MCP?** Tools só de leitura; ação destrutiva com humano no meio. Validar a
entrada (o meu `get_incident` recusa `../../config`). Auth no HTTP. Tratar o que volta das tools como dado não
confiável, por causa da injeção indireta.

**Um bug real com MCP?** Um deadlock no Windows: o servidor stdio travava ao importar o numpy dentro da
primeira chamada. Achei com `faulthandler` e resolvi pré-carregando as bibliotecas nativas antes de abrir o
stdio.

## Para rodar

```bash
pip install ".[serve]"
python -m investigator.mcp_server                       # stdio
python -m investigator.mcp_client "Which services depend on auth-service?"
python -m evals.run_mcp --n 20                          # a tabela de latência (US$ 0)
```
