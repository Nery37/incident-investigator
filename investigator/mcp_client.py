"""The other side of MCP: a LangGraph agent whose tools come from the MCP server, over the protocol.

    python -m investigator.mcp_client "Which services depend on auth-service, and what incidents started there?"

The agent does not import the tools: it starts the server (stdio), lists its tools and calls them through the
session. Swap the connection for {"transport": "streamable_http", "url": ".../mcp", "headers": {...}} and the
same agent uses the deployed server.

One session for the whole run (`client.session(...)` + `load_mcp_tools`). `client.get_tools()` alone opens a NEW
session for every tool call, which over stdio means starting the server process again each time (measured in
evals/run_mcp.py).
"""
from __future__ import annotations

import asyncio
import sys
import time

import typer

from investigator.config import ROOT

SERVER = "investigator"


def stdio_connection() -> dict:
    return {"transport": "stdio", "command": sys.executable, "args": ["-m", "investigator.mcp_server"],
            "cwd": str(ROOT)}


async def ask(question: str, connection: dict | None = None) -> dict:
    from langchain.agents import create_agent
    from langchain_core.callbacks import UsageMetadataCallbackHandler
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langchain_mcp_adapters.tools import load_mcp_tools

    from investigator.budget import BudgetTracker, Usage
    from investigator.llm import chat_model

    client = MultiServerMCPClient({SERVER: connection or stdio_connection()})
    budget = BudgetTracker.from_config("mcp-client", 0.05)
    async with client.session(SERVER) as session:
        tools = [t for t in await load_mcp_tools(session) if t.name != "investigate"]  # no agent inside the agent
        agent = create_agent(chat_model("main", max_tokens=900), tools, name="mcp-agent", system_prompt=(
            "You are Pagare's on-call copilot. Use the tools, then answer citing document ids in brackets."))
        usage = UsageMetadataCallbackHandler()
        t = time.perf_counter()
        out = await agent.ainvoke({"messages": [{"role": "user", "content": question}]},
                                  config={"callbacks": [usage], "recursion_limit": 12})
    for model, u in usage.usage_metadata.items():
        budget.add(Usage(u.get("input_tokens", 0), u.get("output_tokens", 0), model))
    msgs = out["messages"]
    return {"answer": msgs[-1].content, "seconds": round(time.perf_counter() - t, 2), "usd": round(budget.spent, 5),
            "tools": [tc["name"] for m in msgs if m.type == "ai" for tc in (m.tool_calls or [])],
            "available": [t.name for t in tools]}


def main(question: str) -> None:
    out = asyncio.run(ask(question))
    print(f"tools from the server: {out['available']}\ncalled: {out['tools']}\n\n{out['answer']}\n\n"
          f"{out['seconds']} s, ${out['usd']}")


if __name__ == "__main__":
    typer.run(main)
