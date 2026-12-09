"""MCP server: the investigator's knowledge as tools, resources and prompts for any MCP client.

    python -m investigator.mcp_server                       # stdio (Claude Code / Claude Desktop start it)
    python -m investigator.mcp_server --transport http      # streamable HTTP on :8765/mcp (local testing)
    npx @modelcontextprotocol/inspector python -m investigator.mcp_server     # browse and call it by hand

The three MCP primitives, and who controls each one:
- tools      (the MODEL decides to call them): search_docs, query_graph, get_incident, investigate
- resources  (the APPLICATION/user attaches them as context): incident://{id}, service://{name}, runbook://{id}
- prompts    (the USER picks them, like a slash command): triage

Every tool is read-only. Actions that change production stay inside the multi-agent graph, behind interrupt():
an MCP client never gets a "restart the database" button. `investigate` is the only tool that spends LLM money,
so it has its own per-call budget.

In production the HTTP transport is mounted inside the FastAPI app (investigator/api/main.py), behind the same
API key, rate limit and daily spend cap as the REST routes.
"""
from __future__ import annotations

from functools import lru_cache

import typer
from mcp.server.fastmcp import FastMCP

from investigator.config import DATA

mcp = FastMCP(
    "incident-investigator",
    instructions="Pagare's on-call knowledge: runbooks, postmortems, ADRs and the service dependency graph. "
                 "Use search_docs for text, query_graph for dependencies and incident history of one service, "
                 "get_incident for one postmortem, and investigate for a full answer (costs LLM calls).",
    streamable_http_path="/mcp",
)

DOC_DIRS = {"PM": "postmortems", "RB": "runbooks", "ADR": "adrs"}

# Set by the API (phase 10): routes `investigate` through the guarded, capped service instead of a bare agent.
INVESTIGATE_HOOK = None


# ---------- lazy state (tests and stdio start fast; Qdrant opens only when a search needs it) ----------

@lru_cache(maxsize=1)
def _index():
    from investigator.graph.search import GraphIndex
    return GraphIndex()


@lru_cache(maxsize=1)
def _retriever():
    from investigator.retrieval.search import Retriever
    return Retriever.default()


@lru_cache(maxsize=1)
def _services() -> dict[str, dict]:
    import yaml
    return {s["name"]: s for s in yaml.safe_load((DATA / "services.yaml").read_text(encoding="utf-8"))}


def _doc(doc_id: str) -> str:
    """The raw markdown of PM-/RB-/ADR- documents. The id is checked against the files on disk, never joined
    into a path from user input as is (no ../ tricks)."""
    prefix = doc_id.split("-", 1)[0].upper()
    folder = DATA / DOC_DIRS.get(prefix, "")
    if prefix not in DOC_DIRS:
        raise ValueError(f"unknown document id {doc_id!r}: expected PM-, RB- or ADR-")
    known = {p.stem: p for p in folder.glob("*.md")}
    path = known.get(doc_id.upper()) or next((p for s, p in known.items() if s.upper() == doc_id.upper()), None)
    if path is None:
        raise ValueError(f"document {doc_id!r} not found")
    return path.read_text(encoding="utf-8")


# ---------- tools ----------

@mcp.tool()
def search_docs(query: str, k: int = 6) -> list[dict]:
    """Hybrid search (BM25 + dense, cross-encoder rerank) over postmortems, runbooks, ADRs and service pages.
    Returns the best chunks with their document id. Use for 'why', 'how to fix', runbook steps, decisions."""
    k = max(1, min(k, 15))
    return [{"doc_id": h.doc_id, "score": round(h.score, 4), "text": h.text}
            for h in _retriever().search(query, "hybrid_cross", limit=k)]


@mcp.tool()
def query_graph(service: str) -> dict:
    """One service in the dependency graph: what it depends on, who depends on it, its owner and tier, and the
    incidents that started in it or degraded it. Service names are like 'payments-db', 'checkout-service'."""
    services = _services()
    if service not in services:
        close = [s for s in services if service.lower() in s]
        raise ValueError(f"unknown service {service!r}" + (f"; did you mean {close[:5]}?" if close else ""))
    s, g = services[service], _index().g
    started = sorted(u for u, v, d in g.in_edges(service, data=True) if d["relation"] == "ORIGINATED_IN")
    degraded = sorted(u for u, v, d in g.in_edges(service, data=True) if d["relation"] == "DEGRADED")
    return {"service": service, "team": s["team"], "tier": s["tier"], "kind": s["kind"],
            "description": s["description"], "depends_on": s.get("depends_on", []),
            "depended_on_by": sorted(n for n, x in services.items() if service in x.get("depends_on", [])),
            "incidents_started_here": started, "incidents_that_degraded_it": degraded}


@mcp.tool()
def get_incident(incident_id: str) -> str:
    """The full postmortem of one past incident, e.g. 'PM-2025-023' (summary, timeline, root cause, fix)."""
    if not incident_id.upper().startswith("PM-"):
        raise ValueError("incident ids look like PM-2025-023")
    return _doc(incident_id)


@mcp.tool()
def investigate(question: str) -> dict:
    """Runs the whole agentic investigator (plan, search docs/graph/incident stats, check evidence, answer with
    citations). Slower (5-20 s) and costs LLM calls; prefer the other tools for simple lookups."""
    if INVESTIGATE_HOOK is not None:      # inside the API: guardrails + the daily spend cap
        return INVESTIGATE_HOOK(question)
    from investigator.agentic.graph import default_agent
    from investigator.budget import BudgetTracker
    budget = BudgetTracker.from_config("mcp-investigate", 0.05)
    out = default_agent(budget).run(question)
    return {"answer": out["answer"], "steps": out.get("trace", []), "usd": round(budget.spent, 5)}


# ---------- resources ----------

@mcp.resource("incident://{incident_id}", mime_type="text/markdown")
def incident_resource(incident_id: str) -> str:
    """A past incident's postmortem, attachable as context."""
    return _doc(incident_id)


@mcp.resource("runbook://{runbook_id}", mime_type="text/markdown")
def runbook_resource(runbook_id: str) -> str:
    """A runbook (RB-001 ...), attachable as context."""
    return _doc(runbook_id)


@mcp.resource("service://{name}", mime_type="text/markdown")
def service_resource(name: str) -> str:
    """The service catalog page: owner, tier, dependencies."""
    path = DATA / "services" / f"{name}.md"
    if name not in _services() or not path.exists():
        raise ValueError(f"unknown service {name!r}")
    return path.read_text(encoding="utf-8")


@mcp.resource("catalog://services", mime_type="application/json")
def services_catalog() -> dict:
    """Every service with team, tier and dependencies (static, small)."""
    return {n: {k: s[k] for k in ("team", "tier", "kind")} | {"depends_on": s.get("depends_on", [])}
            for n, s in _services().items()}


# ---------- prompts ----------

@mcp.prompt()
def triage(symptoms: str, service: str = "") -> str:
    """Incident triage template: turns the on-call engineer's symptoms into a structured investigation."""
    focus = f" The alert fired on {service}." if service else ""
    return (f"An incident is in progress at Pagare.{focus} Symptoms:\n{symptoms}\n\n"
            "Investigate with the incident-investigator tools:\n"
            "1. query_graph on the alerting service: what does it depend on? Alarms usually fire DOWNSTREAM of the "
            "real problem.\n"
            "2. search_docs for the exact error strings and for similar past incidents; open the closest ones "
            "with get_incident.\n"
            "3. Answer with: the most likely root cause and the service where it started, the evidence (document "
            "ids), competing hypotheses if the evidence is split, and the runbook steps. Do not propose "
            "destructive actions without saying they need human approval.")


def preload_native_modules() -> None:
    """Import the C-extension libraries BEFORE the stdio loop starts. On Windows, the stdio transport keeps a
    thread blocked reading stdin; importing numpy/onnxruntime (DLL loading) inside a tool call then deadlocks
    the server: the call never returns and the client waits forever. Found with faulthandler: the stack stopped
    in numpy/_core/multiarray.py, imported lazily by qdrant_client on the first search_docs."""
    import fastembed  # noqa: F401
    import langchain_openai  # noqa: F401
    import numpy  # noqa: F401
    import onnxruntime  # noqa: F401
    import qdrant_client  # noqa: F401


def main(transport: str = "stdio", port: int = 8765) -> None:
    preload_native_modules()
    if transport == "stdio":
        mcp.run("stdio")
    else:
        mcp.settings.port = port
        mcp.run("streamable-http")


if __name__ == "__main__":
    typer.run(main)
