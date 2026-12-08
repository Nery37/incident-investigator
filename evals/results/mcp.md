# Phase 8: MCP latency vs direct calls

| tool | direct p50 | MCP stdio, one session p50 / p95 | overhead p50 | MCP, new session per call p50 |
|---|---|---|---|---|
| query_graph | 0.0 ms | 3.7 / 4.5 ms | +3.7 ms | 6741 ms |
| get_incident | 2.0 ms | 7.4 / 9.4 ms | +5.4 ms | 6054 ms |
| search_docs | 1128.5 ms | 1121.2 / 1139.1 ms | +-7.3 ms | - |

Server start + initialize + list_tools (once per session): 5373 ms. n=20 calls per tool (per-call sessions: n=3).
