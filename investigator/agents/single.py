"""The baseline for the multi-agent comparison: ONE ReAct agent (LangChain create_agent) with every tool.

The model decides freely which tool to call, how often, and when to stop (bounded by a recursion limit). The
incident query is a tool whose arguments ARE the validated query spec: the model fills filters and group_by
through tool calling, and the code counts.
"""
from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.tools import tool

from investigator.agentic.incidents import FIELD_HELP, FieldName, Filter, IncidentQuery, incident_rows, run_query
from investigator.budget import BudgetTracker, Usage

SYSTEM = ("You are Pagare's on-call copilot. Use the tools to gather evidence before answering; call several if the "
          "question has several parts. Answer only from tool results, be complete (every item of a list, exact "
          "counts), and cite document ids in brackets.")


def make_tools(retriever, index, search_mode: str = "hybrid_cross"):
    rows: list[dict] = []

    @tool
    def search_docs(query: str) -> str:
        """Full-text search over postmortems, runbooks, ADRs and service pages: the 'why', steps, details."""
        return "\n".join(f"[{h.doc_id}] {h.text}" for h in retriever.search(query, search_mode, limit=6))

    @tool
    def graph_facts(query: str) -> str:
        """Facts around the services, teams, incident ids or causes NAMED in the query: dependencies, who is
        affected, ownership, which incidents hit a service, which runbook covers a failure."""
        facts, seeds = index.local_context(query, limit=150)
        return "\n".join(facts) if seeds else "No service, team, cause or document id named in the query."

    @tool(description="Counts and rankings over all incidents, computed in code. Fields: " + FIELD_HELP)
    def incident_stats(filters: list[Filter] | None = None, group_by: FieldName | None = None, top: int = 10) -> str:
        if not rows:
            rows.extend(incident_rows(index.g))
        return run_query(IncidentQuery(filters=filters or [], group_by=group_by, top=top), rows)

    return [search_docs, graph_facts, incident_stats]


class SingleAgent:
    def __init__(self, main, retriever, index, budget: BudgetTracker | None = None, max_steps: int = 12):
        self.budget, self.max_steps = budget, max_steps
        self.agent = create_agent(main, make_tools(retriever, index), system_prompt=SYSTEM, name="single-react")

    def run(self, question: str) -> dict:
        if self.budget:
            self.budget.check()
        usage = UsageMetadataCallbackHandler()
        out = self.agent.invoke({"messages": [{"role": "user", "content": question}]},
                                config={"callbacks": [usage], "recursion_limit": self.max_steps,
                                        "run_name": "single-react"})
        calls = 0
        for model, u in usage.usage_metadata.items():
            if self.budget:
                self.budget.add(Usage(u.get("input_tokens", 0), u.get("output_tokens", 0), model))
        msgs = out["messages"]
        calls = sum(1 for m in msgs if m.type == "ai")
        tools_used = [tc["name"] for m in msgs if m.type == "ai" for tc in (m.tool_calls or [])]
        return {"answer": msgs[-1].content, "llm_calls": calls, "tools": tools_used}
