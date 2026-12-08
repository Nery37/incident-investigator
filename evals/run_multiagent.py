"""Phase 6 eval: one ReAct agent with every tool vs a supervisor with specialists.

    python -m evals.run_multiagent --limit 6     # smoke
    python -m evals.run_multiagent               # 53 QA + 20 live incidents x 2 systems (~$0.60)

Two task families:
- qa_golden (53): facts, multi-hop, counts. Same judge and item recall as phases 3-4; the phase-4 agent's
  numbers (evals/results/agentic.json, same judge) are added to the table for reference.
- live incidents (first 20 of rootcause_golden): the question is the alert + notes + logs; scored by whether
  the answer names the right root cause AND the right origin service.
Plus cost, LLM calls and latency, because "multi-agent is better" only counts if it is worth what it costs.
"""
from __future__ import annotations

import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import typer
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from evals.run_graph import RESULTS, SCORE, TYPES, item_recall, judge
from investigator.budget import BudgetExceeded, BudgetTracker, Ledger
from investigator.config import DATA, load_config, runs_dir
from investigator.datagen.incidents import ROOT_CAUSES
from investigator.llm import chat_model, structured
from investigator.reasoning import CauseKey, ServiceName, load_cases, render

SYSTEMS = ("single_react", "multi_agent")
LABELS = {"agentic": "phase-4 agentic RAG (fixed plan/grade loop)", "single_react": "single ReAct agent, all tools",
          "multi_agent": "supervisor + 3 specialists"}


class ReadOff(BaseModel):
    """What the answer COMMITS to as its final conclusion (not what it merely mentions)."""
    cause: CauseKey | None = Field(description="the root-cause category the answer concludes; null if it does not "
                                               "commit to one")
    origin: ServiceName | None = Field(description="the service the answer says the failure STARTED in; null if "
                                                   "it does not say")


READ_OFF = ("You grade incident write-ups. Map the answer's FINAL conclusion onto the categories below. Mentioned "
            "alternatives, past incidents and affected downstream services do not count; only what the answer "
            "concludes is the cause and the starting point.\n\nCategories:\n")


def read_off(answer: str, llm, budget) -> ReadOff:
    """String matching failed both ways (synonyms missed, any mention of the origin counted), so a cheap model
    maps the free-text answer onto the taxonomy. Same reader for both systems."""
    cats = "\n".join(f"- {k}: {c.title}" for k, (c, _) in ROOT_CAUSES.items())
    return structured(llm, ReadOff, [SystemMessage(READ_OFF + cats), HumanMessage(answer)], budget, "read-off")


def main(limit: int = 0, incidents: int = 20, workers: int = 4, budget_usd: float = 1.2) -> None:
    from investigator.agentic.graph import Agent
    from investigator.agents.single import SingleAgent
    from investigator.agents.supervisor import Supervisor
    from investigator.graph.search import GraphIndex
    from investigator.reasoning import Reasoner
    from investigator.retrieval.search import Retriever

    golden = [json.loads(x) for x in (DATA / "golden" / "qa_golden.jsonl").read_text(encoding="utf-8").splitlines()]
    if limit:
        golden = [g for t in TYPES for g in [x for x in golden if x["type"] == t][: max(1, limit // 3)]]
        incidents = min(incidents, max(2, limit // 3))
    cases = load_cases()[:incidents]
    tasks = [("qa", q) for q in golden] + [("incident", c) for c in cases]
    cfg = load_config()["budget"]
    ledger = Ledger(runs_dir() / "spend.json")
    main_llm, cheap = chat_model("main", max_tokens=900), chat_model("cheap", max_tokens=700)
    judge_llm = chat_model("main", max_tokens=600)
    retriever, index = Retriever.default(), GraphIndex()
    spent = [0.0]

    def one(item):
        (family, task), system = item
        if spent[0] >= budget_usd:
            raise BudgetExceeded(f"eval budget reached: ${spent[0]:.4f}")
        b = BudgetTracker(0.08, cfg["project_usd"], ledger, "multiagent")
        question = task["question"] if family == "qa" else "Ongoing incident. What is the root cause and where did " \
            "it start?\n" + render(task)
        t = time.perf_counter()
        try:
            if system == "single_react":
                out = SingleAgent(main_llm, retriever, index, b).run(question)
                answer, route = out["answer"], out["tools"]
                calls = out["llm_calls"]      # the usage callback aggregates per model: b.calls would say 1
            else:
                agent = Agent(main_llm, cheap, retriever, index, b)
                sup = Supervisor(main_llm, cheap, agent, Reasoner(main_llm, cheap, None, budget=b), None, b)
                out = sup.run(question, thread_id=f"{task['id']}-{system}", approve=[])   # reject every action
                answer, route = out["answer"], out.get("route_log", [])
                calls = b.calls
            secs, cost = time.perf_counter() - t, b.spent
            row = {"family": family, "id": task["id"], "system": system, "answer": answer, "route": route,
                   "seconds": round(secs, 2), "usd": round(cost, 6), "llm_calls": calls}
            if family == "qa":
                v = judge(task, answer, judge_llm, b)
                row |= {"type": task["type"], "judge": SCORE[v.verdict], "judge_reason": v.reason,
                        "item_recall": item_recall(answer, task["answer"])}
            else:
                got = read_off(answer, cheap, b)
                row |= {"cause_ok": got.cause == task["cause"], "origin_ok": got.origin == task["origin"],
                        "read": [got.cause, got.origin], "gold": [task["cause"], task["origin"]]}
                row["both_ok"] = row["cause_ok"] and row["origin_ok"]
        except BudgetExceeded:
            raise
        except Exception as e:
            return {"family": family, "id": task["id"], "system": system, "error": f"{type(e).__name__}: {e}"}
        spent[0] += b.spent
        return row

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, [(t, s) for t in tasks for s in SYSTEMS]))
    errors = [r for r in rows if "error" in r]
    for r in errors:
        print("error:", r["id"], r["system"], r["error"][:200])
    rows = [r for r in rows if "error" not in r]

    ref = RESULTS / "agentic.json"
    agentic = [dict(r, family="qa", system="agentic") for r in json.loads(ref.read_text(encoding="utf-8"))
               if r.get("system") == "agentic"] if ref.exists() and not limit else []
    lines = ["| system | " + " | ".join(TYPES) + " | QA all | live incidents: cause + origin | $ / task | LLM calls | "
             "p50 s |", "|---|" + "---|" * (len(TYPES) + 5)]
    for s in (("agentic",) if agentic else ()) + SYSTEMS:
        rs = [r for r in rows + agentic if r["system"] == s]
        qa = [r for r in rs if r["family"] == "qa"]
        inc = [r for r in rs if r["family"] == "incident"]
        cells = [f"{statistics.mean(r['judge'] for r in qa if r['type'] == t):.2f}"
                 if any(r["type"] == t for r in qa) else "-" for t in TYPES]
        inc_cell = f"{statistics.mean(r['both_ok'] for r in inc):.2f} (n={len(inc)})" if inc else "-"
        lines.append(f"| {LABELS[s]} | " + " | ".join(cells) + f" | {statistics.mean(r['judge'] for r in qa):.2f} | "
                     f"{inc_cell} | {statistics.mean(r['usd'] for r in rs):.4f} | "
                     f"{statistics.mean(r['llm_calls'] for r in rs):.1f} | "
                     f"{statistics.median(r['seconds'] for r in rs):.1f} |")
    table = "\n".join(lines)
    print(table)
    print(f"total ${spent[0]:.4f} (including the judge), {len(errors)} errors")
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = "multiagent" if not limit else "multiagent_smoke"
    (RESULTS / f"{out}.md").write_text("# Phase 6: single agent vs multi-agent\n\nQA cells: judge score. Live "
                                       "incidents: the answer names the right cause and origin.\n\n" + table + "\n",
                                       encoding="utf-8")
    (RESULTS / f"{out}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    typer.run(main)
