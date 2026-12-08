"""Phase 8: what MCP costs in latency, compared with calling the same Python function directly. No LLM, $0.

    python -m evals.run_mcp --n 20

Three ways to call the same tool:
- direct:              the Python function in this process
- MCP, one session:    stdio server started once; every call is a JSON-RPC round trip over the pipe
- MCP, session per call: what `MultiServerMCPClient.get_tools()` does without an explicit session: every call
                       starts a new server process, initializes, calls, and shuts it down

search_docs needs the embedded Qdrant, which allows one process at a time, so its direct timings run first and
the local client is closed before the server starts.
"""
from __future__ import annotations

import asyncio
import json
import statistics
import time

import typer

from evals.run_graph import RESULTS

CALLS = [("query_graph", {"service": "auth-service"}), ("get_incident", {"incident_id": "PM-2025-023"}),
         ("search_docs", {"query": "HikariPool connection timeout payments-db", "k": 6})]


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def direct(n: int) -> dict[str, list[float]]:
    from investigator import mcp_server as srv
    out = {}
    for name, args in CALLS:
        fn = getattr(srv, name)
        fn(**args)                                    # warm up: graph, models, Qdrant
        times = []
        for _ in range(n):
            t = time.perf_counter()
            fn(**args)
            times.append((time.perf_counter() - t) * 1000)
        out[name] = times
    srv._retriever().client.close()                   # free the Qdrant lock for the server process
    srv._retriever.cache_clear()
    return out


async def over_mcp(n: int, per_call_n: int) -> tuple[dict, dict, float]:
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langchain_mcp_adapters.tools import load_mcp_tools

    from investigator.mcp_client import SERVER, stdio_connection
    client = MultiServerMCPClient({SERVER: stdio_connection()})
    session_times, startup = {}, 0.0
    t0 = time.perf_counter()
    async with client.session(SERVER) as session:
        tools = {t.name: t for t in await load_mcp_tools(session)}
        startup = (time.perf_counter() - t0) * 1000
        for name, args in CALLS:
            await tools[name].ainvoke(args)           # warm up inside the server
            times = []
            for _ in range(n):
                t = time.perf_counter()
                await tools[name].ainvoke(args)
                times.append((time.perf_counter() - t) * 1000)
            session_times[name] = times
    per_call = {}
    tools = {t.name: t for t in await client.get_tools()}       # no session: one per call
    for name, args in CALLS[:2]:                      # search_docs would reload the models every time: skip
        times = []
        for _ in range(per_call_n):
            t = time.perf_counter()
            await tools[name].ainvoke(args)
            times.append((time.perf_counter() - t) * 1000)
        per_call[name] = times
    return session_times, per_call, startup


def main(n: int = 20, per_call_n: int = 3) -> None:
    d = direct(n)
    s, pc, startup = asyncio.run(over_mcp(n, per_call_n))
    lines = ["| tool | direct p50 | MCP stdio, one session p50 / p95 | overhead p50 | MCP, new session per call p50 |",
             "|---|---|---|---|---|"]
    for name, _ in CALLS:
        dp, sp = statistics.median(d[name]), statistics.median(s[name])
        per = f"{statistics.median(pc[name]):.0f} ms" if name in pc else "-"
        lines.append(f"| {name} | {dp:.1f} ms | {sp:.1f} / {pct(s[name], 0.95):.1f} ms | +{sp - dp:.1f} ms | {per} |")
    table = "\n".join(lines)
    note = (f"Server start + initialize + list_tools (once per session): {startup:.0f} ms. n={n} calls per tool "
            f"(per-call sessions: n={per_call_n}).")
    print(table + "\n\n" + note)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "mcp.md").write_text("# Phase 8: MCP latency vs direct calls\n\n" + table + "\n\n" + note + "\n",
                                    encoding="utf-8")
    (RESULTS / "mcp.json").write_text(json.dumps({"direct": d, "session": s, "per_call": pc,
                                                  "startup_ms": startup}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    typer.run(main)
