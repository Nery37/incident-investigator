"""Multi-agent: a supervisor routes between specialists; destructive actions wait for a human (interrupt).

    python -m investigator.agents.supervisor "checkout is timing out and payments-db logs show 'too many connections'"

    supervisor  (cheap)  reads the notes so far and picks who works next, with a task for them (max MAX_TURNS)
    researcher           the phase-4 agentic RAG (docs, graph, incident queries)
    rootcause            phase-5 Chain-of-Thought hypothesis (cause + origin) for an ongoing incident, plus the
                         most similar confirmed past investigations from the Store, listed for the human (phase 6
                         measured that injecting them into the reasoning prompt did not help)
    writer      (main)   final answer with citations + proposed actions, each flagged destructive or not
    approval             interrupt() if any action is destructive: the graph pauses, the checkpointer keeps the
                         state, and a human resumes it with Command(resume={"approve": [indexes]})

Nothing is executed for real: approved actions are only marked approved (this is a copilot, not an operator).
"""
from __future__ import annotations

import operator
import re
from typing import Annotated, Literal, TypedDict

import typer
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from investigator.budget import BudgetTracker
from investigator.llm import structured

MAX_TURNS = 3
_LOG_LINE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}T\S+\s+\S+\s+(ERROR|WARN|INFO)\b.*$", re.MULTILINE)


class Route(BaseModel):
    next: Literal["researcher", "rootcause", "writer"]
    task: str = Field(description="what the chosen specialist should find out (empty for writer)")


class Action(BaseModel):
    description: str
    service: str
    destructive: bool = Field(description="true for restart, rollback, failover, scale down, delete, flag change "
                                          "or anything that changes production; false for checks and reads")


class Final(BaseModel):
    answer: str = Field(description="the answer, citing document ids in brackets")
    actions: list[Action] = Field(default_factory=list, description="next steps for on-call, if the question is "
                                                                    "about an incident; empty otherwise")


class State(TypedDict, total=False):
    question: str
    next: str
    task: str
    turns: int
    notes: Annotated[list[str], operator.add]
    route_log: Annotated[list[str], operator.add]
    contexts: Annotated[list[str], operator.add]    # what the researcher retrieved (RAGAS, phase 7)
    answer: str
    actions: list[dict]
    decisions: list[dict]


ROUTER = ("You coordinate an on-call copilot team. Specialists:\n"
          "- researcher: answers from runbooks, postmortems, ADRs, the dependency graph and incident statistics "
          "(facts, lists, counts, how-to)\n"
          "- rootcause: analyses an ONGOING incident described with alerts/symptoms/logs and proposes the root cause "
          "and the origin service. It has NO access to documents: questions about PAST incidents (a date, an "
          "incident id, 'what caused...', 'how was it fixed') go to the researcher\n"
          "- writer: writes the final answer once the notes are enough\n"
          "Pick the next one. Do not repeat a specialist with the same task. Go to writer as soon as the notes "
          "answer the question.")


class Supervisor:
    def __init__(self, main, cheap, researcher, reasoner, store=None, budget: BudgetTracker | None = None,
                 checkpointer=None):
        self.main, self.cheap, self.budget = main, cheap, budget
        self.researcher, self.reasoner, self.store = researcher, reasoner, store
        self.app = self._build(checkpointer or InMemorySaver())

    def supervisor(self, state: State) -> dict:
        if state.get("turns", 0) >= MAX_TURNS:
            return {"next": "writer", "task": "", "route_log": ["supervisor: turn limit -> writer"]}
        notes = "\n\n".join(state.get("notes", [])) or "(none yet)"
        r = structured(self.cheap, Route, [SystemMessage(ROUTER), HumanMessage(
            f"Question: {state['question']}\n\nNotes so far:\n{notes[:6000]}")], self.budget, run_name="route")
        return {"next": r.next, "task": r.task, "turns": state.get("turns", 0) + 1,
                "route_log": [f"supervisor -> {r.next}: {r.task}"]}

    def research(self, state: State) -> dict:
        out = self.researcher.run(state.get("task") or state["question"])
        from investigator.agentic.graph import evidence_items
        return {"notes": [f"[researcher] {state.get('task')}\n{out['answer']}"], "contexts": evidence_items(out)}

    def rootcause(self, state: State) -> dict:
        q = state["question"]
        case = {"alert": q[:300], "notes": (state.get("task") or "") + " " + " ".join(state.get("notes", []))[:2000],
                "logs": [m.group(0) for m in _LOG_LINE.finditer(q)]}
        r = self.reasoner.run(case, "cot")
        note = f"[rootcause] hypothesis: cause {r.cause}, origin {r.origin}. Reasoning: {r.reasoning[:1200]}"
        if self.store is not None:
            from investigator.memory import recall
            similar = recall(self.store, q + " " + " ".join(case["logs"]), k=3)
            note += "\nSimilar confirmed incidents (for the human to compare): " + "; ".join(
                f"{s['key']} ({s['cause']} in {s['origin']})" for s in similar)
        return {"notes": [note]}

    def writer(self, state: State) -> dict:
        f = structured(self.main, Final, [
            SystemMessage("Write the final answer for the on-call engineer from the specialists' notes. Start from "
                          "the researcher's answer and keep EVERY step, list item, command, number and id in it: "
                          "combine and add, never shorten or summarize. Cite document ids in brackets. Propose actions only for "
                          "an incident in progress."),
            HumanMessage(f"Question: {state['question']}\n\nNotes:\n" + "\n\n".join(state.get("notes", [])))],
            self.budget, run_name="writer")
        return {"answer": f.answer, "actions": [a.model_dump() for a in f.actions]}

    def approval(self, state: State) -> dict:
        actions = state.get("actions", [])
        risky = [i for i, a in enumerate(actions) if a["destructive"]]
        if not risky:
            return {"decisions": [dict(a, approved=None) for a in actions]}
        decision = interrupt({"message": "These actions change production. Approve?",
                              "actions": [dict(actions[i], index=i) for i in risky]})
        ok = set(decision.get("approve", [])) if isinstance(decision, dict) else set()
        return {"decisions": [dict(a, approved=(i in ok) if i in risky else None) for i, a in enumerate(actions)]}

    def _build(self, checkpointer):
        g = StateGraph(State)
        g.add_node("supervisor", self.supervisor)
        g.add_node("researcher", self.research)
        g.add_node("rootcause", self.rootcause)
        g.add_node("writer", self.writer)
        g.add_node("approval", self.approval)
        g.add_edge(START, "supervisor")
        g.add_conditional_edges("supervisor", lambda s: s["next"],
                                {"researcher": "researcher", "rootcause": "rootcause", "writer": "writer"})
        g.add_edge("researcher", "supervisor")
        g.add_edge("rootcause", "supervisor")
        g.add_edge("writer", "approval")
        g.add_edge("approval", END)
        return g.compile(checkpointer=checkpointer, store=self.store)

    def run(self, question: str, thread_id: str, approve: list[int] | None = None) -> dict:
        """Runs to the end, or to the approval interrupt. With `approve` given, resumes it automatically."""
        cfg = {"configurable": {"thread_id": thread_id}, "run_name": "multi-agent", "recursion_limit": 20}
        out = self.app.invoke({"question": question, "notes": [], "route_log": [], "turns": 0}, cfg)
        if "__interrupt__" in out and approve is not None:
            out = self.app.invoke(Command(resume={"approve": approve}), cfg)
        return out


def default_supervisor(budget: BudgetTracker | None = None, store=None) -> Supervisor:
    from investigator.agentic.graph import default_agent
    from investigator.reasoning import Reasoner
    agent = default_agent(budget)
    reasoner = Reasoner(agent.main, agent.cheap, None, budget=budget)
    return Supervisor(agent.main, agent.cheap, agent, reasoner, store, budget)


def main(question: str, thread: str = "cli") -> None:
    from investigator.memory import make_store, seed_from_postmortems
    budget = BudgetTracker.from_config("multi-agent-cli", 0.1)
    store = make_store()
    seed_from_postmortems(store)
    sup = default_supervisor(budget, store)
    out = sup.run(question, thread)
    print("\n".join(out.get("route_log", [])))
    if "__interrupt__" in out:
        payload = out["__interrupt__"][0].value
        print("\nPAUSED for approval:", payload["message"])
        for a in payload["actions"]:
            print(f"  [{a['index']}] {a['description']} ({a['service']})")
        raw = input("Approve which? (comma-separated indexes, empty = none): ").strip()
        out = sup.app.invoke(Command(resume={"approve": [int(x) for x in raw.split(",") if x.strip()]}),
                             {"configurable": {"thread_id": thread}})
    print("\n" + out["answer"])
    for d in out.get("decisions", []):
        mark = {True: "APPROVED", False: "REJECTED", None: "safe"}[d["approved"]]
        print(f"- [{mark}] {d['description']} ({d['service']})")
    print(f"\n${budget.spent:.4f} in {budget.calls} calls")


if __name__ == "__main__":
    typer.run(main)
