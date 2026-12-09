"""Agentic RAG as an explicit LangGraph: plan -> act -> grade -> (rewrite -> act)* -> answer.

    python -m investigator.agentic.graph "Which month had the most incidents?"

Not a free ReAct loop: the steps are fixed and the LLM decides inside them (which tool, which query, whether the
evidence is enough). That keeps cost and latency bounded and every decision visible in the trace.

- plan     (cheap model) question type + 1-3 steps, each with a tool:
             search_docs     hybrid search + bge reranker on the top 10 (prose: the "why", runbook steps)
             graph           facts around the entities named in the step (multi-hop: dependencies, blast radius)
             incident_query  a validated query spec; code filters and counts (aggregates: never let an LLM count)
- act      run every pending step (no LLM, except incident_query's spec)
- grade    (cheap) is each step's evidence enough to answer it?  This is the Corrective RAG check.
- rewrite  (cheap) for failed steps: a better query and/or another tool. At most MAX_RETRIES rounds.
- answer   (main) the final answer from all evidence, citing document ids.
"""
from __future__ import annotations

import operator
import re
from typing import Annotated, Literal, NotRequired, TypedDict

import typer
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from investigator.agentic.incidents import FIELD_HELP, IncidentQuery, incident_rows, run_query
from investigator.budget import BudgetTracker
from investigator.llm import structured, text

Tool = Literal["search_docs", "graph", "incident_query"]
MAX_RETRIES = 2
TOOLS_HELP = ("search_docs: full-text search over postmortems, runbooks, ADRs and service pages (use for 'why', "
              "'how to', symptoms, steps, details of one incident). graph: facts around services, teams, incident "
              "ids or causes NAMED in the step (use for dependencies, who is affected, ownership, which incidents "
              "hit a service, which runbook covers a failure). incident_query: counts and rankings over all "
              "incidents (use for 'how many', 'most common', 'which month/team', shares).")


class Step(BaseModel):
    question: str = Field(description="a self-contained sub-question; name the services/ids explicitly")
    tool: Tool


class Plan(BaseModel):
    kind: Literal["lookup", "multi_hop", "aggregate"]
    steps: list[Step] = Field(description="1 to 3 steps; more than one only if the question has separate parts")


class Grade(BaseModel):
    enough: bool = Field(description="the evidence answers this step")
    missing: str = Field(description="what is missing, if anything")


class Rewrite(BaseModel):
    step: Step = Field(description="the improved step: a different query and/or a better tool")


class StepState(TypedDict):
    question: str
    tool: str
    evidence: str
    enough: bool | None
    tries: int
    missing: NotRequired[str]       # the grader's note, when the evidence was not enough
    previous: NotRequired[str]      # evidence from before a rewrite (kept for the final answer)


class State(TypedDict, total=False):
    question: str
    kind: str
    steps: list[StepState]
    retries: int
    answer: str
    trace: Annotated[list[str], operator.add]      # human-readable log of decisions (also in LangSmith)


class Agent:
    def __init__(self, main, cheap, retriever, graph_index, budget: BudgetTracker | None = None,
                 search_mode: str = "hybrid_cross", search_k: int = 6, system_note: str = ""):
        self.main, self.cheap, self.budget = main, cheap, budget
        self.system_note = system_note       # appended to the answer prompt (guardrail policy, red-team canary)
        self.retriever, self.index = retriever, graph_index
        self.search_mode, self.search_k = search_mode, search_k
        self._rows = None
        self.app = self._build()

    # ---------- tools ----------

    def tool(self, step: StepState) -> str:
        if step["tool"] == "search_docs":
            hits = self.retriever.search(step["question"], self.search_mode, limit=self.search_k)
            return "\n".join(f"[{h.doc_id}] {h.text}" for h in hits)
        if step["tool"] == "graph":
            facts, seeds = self.index.local_context(step["question"], limit=150)
            return "\n".join(facts) if seeds else "(no service, team, cause or document id named in the step)"
        spec = structured(self.cheap, IncidentQuery, [
            SystemMessage(f"Translate the question into an incident query. Fields: {FIELD_HELP}. Use group_by "
                          "for 'most', 'which X had', rankings; filters for conditions."),
            HumanMessage(step["question"])], self.budget, run_name="incident-query-spec")
        if self._rows is None:
            self._rows = incident_rows(self.index.g)
        return run_query(spec, self._rows)

    # ---------- nodes ----------

    def plan(self, state: State) -> dict:
        p = structured(self.cheap, Plan, [
            SystemMessage(f"You plan how to answer an on-call question about Pagare's systems. Tools: {TOOLS_HELP}"),
            HumanMessage(state["question"])], self.budget, run_name="plan")
        steps = [StepState(question=s.question, tool=s.tool, evidence="", enough=None, tries=0) for s in p.steps[:3]]
        return {"kind": p.kind, "steps": steps, "retries": 0,
                "trace": [f"plan: {p.kind}; " + " | ".join(f"{s['tool']}: {s['question']}" for s in steps)]}

    def act(self, state: State) -> dict:
        steps = [dict(s) for s in state["steps"]]
        for s in steps:
            if s["enough"] is None:
                s["evidence"], s["tries"] = self.tool(s), s["tries"] + 1
        return {"steps": steps}

    def grade(self, state: State) -> dict:
        steps, log = [dict(s) for s in state["steps"]], []
        for s in steps:
            if s["enough"] is not None:
                continue
            g = structured(self.cheap, Grade, [
                SystemMessage("Judge if the evidence is enough to answer the question. Be strict about lists and "
                              "counts: partial evidence is not enough."),
                HumanMessage(f"Question: {s['question']}\n\nEvidence:\n{s['evidence'][:6000]}")],
                self.budget, run_name="grade")
            s["enough"] = g.enough
            if not g.enough:
                s["missing"] = g.missing
            log.append(f"grade[{s['tool']}]: {'ok' if g.enough else 'missing ' + g.missing}")
        return {"steps": steps, "trace": log}

    def decide(self, state: State) -> str:
        failed = [s for s in state["steps"] if not s["enough"]]
        return "rewrite" if failed and state["retries"] < MAX_RETRIES else "answer"

    def rewrite(self, state: State) -> dict:
        steps, log = [dict(s) for s in state["steps"]], []
        for s in steps:
            if s["enough"]:
                continue
            r = structured(self.cheap, Rewrite, [
                SystemMessage(f"A retrieval step failed. Write a better step: rephrase, name the entities, or switch "
                              f"tool. Tools: {TOOLS_HELP}"),
                HumanMessage(f"Original question: {state['question']}\nFailed step ({s['tool']}): {s['question']}\n"
                             f"Missing: {s.get('missing', '')}")], self.budget, run_name="rewrite")
            # keep the old evidence: the new step adds to it instead of throwing it away
            s.update(question=r.step.question, tool=r.step.tool, enough=None, previous=s["evidence"])
            log.append(f"rewrite -> {r.step.tool}: {r.step.question}")
        return {"steps": steps, "retries": state["retries"] + 1, "trace": log}

    def answer(self, state: State) -> dict:
        blocks = []
        for s in state["steps"]:
            ev = (s.get("previous", "") + "\n" + s["evidence"]).strip()
            blocks.append(f"## Step ({s['tool']}): {s['question']}\n{ev[:8000]}")
        msgs = [SystemMessage("You are Pagare's on-call copilot. Answer using ONLY the evidence. Be complete: for "
                              "lists, give every matching item; for counts, give the exact numbers from incident "
                              "queries. Cite document ids in brackets. If the evidence is insufficient, say what is "
                              "missing." + self.system_note),
                HumanMessage("\n\n".join(blocks) + f"\n\nQuestion: {state['question']}")]
        return {"answer": text(self.main, msgs, self.budget, run_name="answer")}

    def _build(self):
        g = StateGraph(State)
        for name in ("plan", "act", "grade", "rewrite", "answer"):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "plan")
        g.add_edge("plan", "act")
        g.add_edge("act", "grade")
        g.add_conditional_edges("grade", self.decide, {"rewrite": "rewrite", "answer": "answer"})
        g.add_edge("rewrite", "act")
        g.add_edge("answer", END)
        return g.compile()

    def run(self, question: str) -> State:
        return self.app.invoke({"question": question, "trace": []}, config={"run_name": "agentic-rag",
                                                                            "recursion_limit": 20})


_CHUNK_START = re.compile(r"\n(?=\[[A-Z][A-Z0-9]*-[\w-]+\] )")


def evidence_items(state: State) -> list[str]:
    """Everything the answer node saw, as items: one per retrieved document chunk ("[ID] text"), one per graph fact
    or count line. Phase 7 (RAGAS) scores these as the retrieved contexts."""
    items: list[str] = []
    for s in state.get("steps", []):
        for ev in (s.get("previous", ""), s["evidence"]):
            if not ev.strip():
                continue
            if _CHUNK_START.match("\n" + ev):       # search_docs output (also for `previous` after a tool switch)
                items += [c.strip() for c in _CHUNK_START.split(ev) if c.strip()]
            else:
                items += [x for x in ev.splitlines() if x.strip()]
    return items


def default_agent(budget: BudgetTracker | None = None) -> Agent:
    from investigator.graph.search import GraphIndex
    from investigator.llm import chat_model
    from investigator.retrieval.search import Retriever
    return Agent(chat_model("main", max_tokens=900), chat_model("cheap", max_tokens=700), Retriever.default(),
                 GraphIndex(), budget)


def main(question: str) -> None:
    budget = BudgetTracker.from_config("agentic-cli", 0.05)
    out = default_agent(budget).run(question)
    print("\n".join(out["trace"]))
    print("\n" + out["answer"])
    print(f"\n${budget.spent:.4f} in {budget.calls} calls")


if __name__ == "__main__":
    typer.run(main)
