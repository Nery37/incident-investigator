"""Root-cause hypotheses for a NEW incident (alert + notes + logs): six ways to ask, same model, measured.

    direct        one call, answer only (zero-shot)
    fewshot       + 3 fixed solved incidents as examples (in-context learning)
    fewshot_sim   + the 3 most similar PAST incidents, found by hybrid search over the postmortems (dynamic
                  examples: a small RAG of solved cases)
    cot           Chain-of-Thought: reasoning field first, then the answer (structured output keeps them apart)
    self_consist  5 CoT samples at temperature 0.8, majority vote; the agreement is a confidence signal
    ensemble      3 different "judges" vote: CoT on the main model, CoT on the cheap model, and a log-first prompt

The answer is a cause from the taxonomy and the origin service, so voting and scoring are exact.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from investigator.budget import BudgetTracker
from investigator.config import DATA
from investigator.datagen.company import SERVICES
from investigator.datagen.incidents import ROOT_CAUSES
from investigator.llm import structured

CauseKey = Literal[tuple(ROOT_CAUSES)]
ServiceName = Literal[tuple(s.name for s in SERVICES)]
METHODS = ("direct", "fewshot", "fewshot_sim", "cot", "self_consist", "ensemble")


class Hypothesis(BaseModel):
    cause: CauseKey
    origin: ServiceName = Field(description="the service where the failure STARTED (often not the loudest one)")


class Reasoned(BaseModel):
    reasoning: str = Field(description="step by step: which log lines point where, follow dependencies downstream "
                                       "-> upstream, rule out red herrings")
    cause: CauseKey
    origin: ServiceName


@lru_cache(maxsize=1)
def system_prompt() -> str:
    causes = "\n".join(f"- {k}: {c.title}. Symptoms: {c.symptoms}" for k, (c, _) in ROOT_CAUSES.items())
    deps = "\n".join(f"- {s.name} ({s.kind}) -> {', '.join(s.depends_on) or 'none'}" for s in SERVICES)
    return ("You are a senior SRE at Pagare doing incident triage. Most alarms fire on services DOWNSTREAM of the "
            "real problem: timeouts and 5xx in callers are symptoms. Find where the failure started and why.\n\n"
            f"Root-cause categories:\n{causes}\n\nServices (A -> what A depends on):\n{deps}")


def render(case: dict) -> str:
    return f"Alert: {case['alert']}\nNotes: {case['notes']}\nLogs:\n" + "\n".join(case["logs"])


# ---------- examples for few-shot ----------

@lru_cache(maxsize=1)
def past_incidents() -> dict[str, dict]:
    """Solved past incidents: id -> {summary, cause, origin}. Summary = the postmortem's Summary section."""
    from investigator.datagen.generate import read_doc
    out = {}
    for p in sorted((DATA / "postmortems").glob("*.md")):
        meta, body = read_doc(p)
        summary = body.split("## Summary", 1)[-1].split("##", 1)[0].strip()[:700]
        out[meta["id"]] = {"summary": summary, "cause": meta["cause"], "origin": meta["origin"]}
    return out


FIXED_EXAMPLES = ("PM-2025-010", "PM-2025-020", "PM-2025-003")   # pool exhaustion, consumer lag, provider outage


def examples_block(ids: list[str]) -> str:
    past = past_incidents()
    return "Solved past incidents (examples):\n" + "\n\n".join(
        f"Example {i}: {past[x]['summary']}\n=> cause: {past[x]['cause']}; origin: {past[x]['origin']}"
        for i, x in enumerate(ids, 1))


def similar_ids(case: dict, retriever, k: int = 3) -> list[str]:
    hits = retriever.search(case["alert"] + " " + case["notes"] + " " + " ".join(case["logs"][:4]), "hybrid", 30)
    ids = [h.doc_id for h in hits if h.doc_id.startswith("PM-")]
    return list(dict.fromkeys(ids))[:k]


# ---------- methods ----------

@dataclass
class Result:
    cause: str
    origin: str
    calls: int
    votes: list[tuple[str, str]] = field(default_factory=list)
    agreement: float = 1.0                     # share of votes for the winner (self-consistency / ensemble)
    reasoning: str = ""


def _ask(llm, schema, user: str, budget, name: str, extra_system: str = ""):
    msgs = [SystemMessage(system_prompt() + extra_system), HumanMessage(user)]
    return structured(llm, schema, msgs, budget, run_name=name)


def vote(pairs: list[tuple[str, str]]) -> tuple[str, str, float]:
    """Majority per field. Ties go to the earliest vote (the first sample / the strongest judge)."""
    def top(xs):
        c = Counter(xs)
        best = max(c.values())
        return next(x for x in xs if c[x] == best), best / len(xs)
    cause, a1 = top([c for c, _ in pairs])
    origin, a2 = top([o for _, o in pairs])
    return cause, origin, min(a1, a2)


class Reasoner:
    def __init__(self, main, cheap, hot, retriever=None, budget: BudgetTracker | None = None, samples: int = 5,
                 store=None):
        self.main, self.cheap, self.hot = main, cheap, hot           # hot: main model at temperature 0.8
        self.retriever, self.budget, self.samples, self.store = retriever, budget, samples, store

    def run(self, case: dict, method: str) -> Result:
        user = render(case)
        if method == "direct":
            h = _ask(self.main, Hypothesis, user, self.budget, "rc:direct")
            return Result(h.cause, h.origin, 1)
        if method in ("fewshot", "fewshot_sim"):
            ids = list(FIXED_EXAMPLES) if method == "fewshot" else similar_ids(case, self.retriever)
            h = _ask(self.main, Hypothesis, f"{examples_block(ids)}\n\nNew incident:\n{user}", self.budget,
                     f"rc:{method}")
            return Result(h.cause, h.origin, 1, reasoning="examples: " + ", ".join(ids))
        if method == "cot":
            r = _ask(self.main, Reasoned, user, self.budget, "rc:cot")
            return Result(r.cause, r.origin, 1, reasoning=r.reasoning)
        if method == "cot_memory":            # phase 6: CoT + "have we seen this before?" from the Store
            from investigator.memory import memory_block, recall
            # query with the LOGS too: alert and notes describe the downstream symptoms (red herrings), the logs
            # carry the origin's hint. Measured offline: the matching past case is found 11/13 times (k=5) vs 7/13.
            items = recall(self.store, case["alert"] + " " + case["notes"] + " " + " ".join(case["logs"]), k=5)
            prompt = (f"{memory_block(items)}\n\nNew incident:\n{user}\n\nA past case is a hint, not the answer: "
                      "use it only if this incident's evidence matches.")
            r = _ask(self.main, Reasoned, prompt, self.budget, "rc:cot_memory")
            return Result(r.cause, r.origin, 1, reasoning="memory: " + ", ".join(i["key"] for i in items))
        if method == "self_consist":
            outs = [_ask(self.hot, Reasoned, user, self.budget, "rc:sample") for _ in range(self.samples)]
            pairs = [(o.cause, o.origin) for o in outs]
            cause, origin, agree = vote(pairs)
            return Result(cause, origin, len(outs), pairs, agree)
        if method == "ensemble":
            judges = [(self.main, ""), (self.cheap, ""),
                      (self.main, "\n\nMethod: read the logs first. Find the earliest line in time and the line that "
                                  "is NOT a timeout or retry; that service is usually the origin.")]
            outs = [_ask(llm, Reasoned, user, self.budget, f"rc:ensemble{i}", extra)
                    for i, (llm, extra) in enumerate(judges)]
            pairs = [(o.cause, o.origin) for o in outs]
            cause, origin, agree = vote(pairs)
            return Result(cause, origin, len(outs), pairs, agree)
        raise ValueError(method)


def load_cases() -> list[dict]:
    path = DATA / "golden" / "rootcause_golden.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
