"""Three ways to answer a question, over the same corpus, for the phase-3 comparison.

    vector      hybrid search (phase 2), top chunks in the prompt                   (classic RAG)
    local       entities named in the question -> their neighbourhood in the graph  (GraphRAG local search)
    local_text  local + the top hybrid chunks, so the "why" in the prose is there too (Microsoft's local search
                also attaches text units to entities)
    global      map-reduce over the community reports                               (GraphRAG global search)
    table       the graph flattened into one row per incident: counting and ranking questions need exact
                data, which community summaries lose (measured in evals/results/graph.md)

Every answer cites document ids, so the same judge and the same RAGAS run (phase 7) can score all three.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import networkx as nx
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from investigator.budget import BudgetTracker
from investigator.datagen.company import TEAMS
from investigator.graph.build import CAUSE_TITLE, COMMUNITIES, facts, label, load_graph
from investigator.llm import text

ANSWER_SYSTEM = ("You are Pagare's on-call copilot. Answer the question using ONLY the context. Be complete: when "
                 "the question asks for a list, list every matching item from the context. Cite document ids in "
                 "brackets, e.g. [PM-2025-023]. If the context does not contain the answer, say so.")
HOP_BLOCKERS = ("team", "cause")   # hubs: walking through them would pull in half the graph


@dataclass
class Answer:
    question: str
    mode: str
    answer: str
    context: list[str] = field(default_factory=list)   # what the model saw (RAGAS needs it in phase 7)
    entities: list[str] = field(default_factory=list)


def answer_from(question: str, context: list[str], llm, budget: BudgetTracker | None, mode: str) -> str:
    msgs = [SystemMessage(ANSWER_SYSTEM),
            HumanMessage("Context:\n" + "\n".join(context) + f"\n\nQuestion: {question}")]
    return text(llm, msgs, budget, run_name=f"answer:{mode}")


# ---------- local search ----------

class GraphIndex:
    def __init__(self, g: nx.MultiDiGraph | None = None):
        self.g = g if g is not None else load_graph()
        names = {n: n for n in self.g}
        names |= {TEAMS[n].lower(): n for n in self.g if n in TEAMS}
        names |= {CAUSE_TITLE[n].lower(): n for n in self.g if n in CAUSE_TITLE}
        self.names = names
        # longest names first, so "payments-db" wins over "payments"; ids and dashed names match whole tokens
        alts = "|".join(re.escape(k) for k in sorted(names, key=len, reverse=True))
        self._re = re.compile(rf"(?<![\w-])({alts})(?![\w-])", re.IGNORECASE)

    def link(self, question: str) -> list[str]:
        """Entity linking by exact catalog names (services, teams, causes, document ids). Cheap and precise here,
        because the catalog names are distinctive; a fuzzy or embedding-based linker is the fallback in phase 4."""
        found = []
        for m in self._re.finditer(question):
            node = self.names.get(m.group(1)) or self.names.get(m.group(1).lower())
            if node and node not in found:
                found.append(node)
        return found

    def neighbourhood(self, seeds: list[str], hops: int = 2) -> set[str]:
        und = self.g.to_undirected(as_view=True)
        seen, frontier = set(seeds), set(seeds)
        for _ in range(hops):
            nxt = set()
            for n in frontier:
                if n not in seeds and self.g.nodes[n]["kind"] in HOP_BLOCKERS:
                    continue
                nxt |= set(und.neighbors(n))
            frontier = nxt - seen
            seen |= frontier
        return seen

    def incident_table(self) -> list[str]:
        """One line per incident, read from the graph: id | date | severity | cause | origin (team) | degraded."""
        g, rows = self.g, ["id | date | severity | root cause | origin service (owner team) | degraded services"]
        for n, d in sorted(g.nodes(data=True)):
            if d["kind"] != "incident":
                continue
            out = {}
            for _, v, e in g.out_edges(n, data=True):
                out.setdefault(e["relation"], []).append(v)
            origin = (out.get("ORIGINATED_IN") or ["?"])[0]
            team = next((TEAMS.get(v, v) for _, v, e in g.out_edges(origin, data=True)
                         if e["relation"] == "OWNED_BY"), "?") if origin in g else "?"
            cause = ", ".join(CAUSE_TITLE.get(c, c) for c in out.get("CAUSED_BY", [])) or "?"
            rows.append(f"{n} | {d.get('date', '?')} | {d.get('severity', '?')} | {cause} | {origin} ({team}) | "
                        + (", ".join(sorted(out.get("DEGRADED", []))) or "none"))
        return rows

    def local_context(self, question: str, hops: int = 2, limit: int = 250) -> tuple[list[str], list[str]]:
        seeds = self.link(question)
        if not seeds:
            return [], []
        nodes = self.neighbourhood(seeds, hops)
        lines = facts(self.g, nodes, limit=10_000, inside=True)
        # facts that touch a seed first: they are the most relevant when the context has to be cut
        first = [x for x in lines if any(s in x for s in seeds)]
        rest = [x for x in lines if x not in first]
        attrs = [f"{label(n, self.g.nodes[n])}" for n in nodes if self.g.nodes[n]["kind"] == "service"]
        return (first + rest)[:limit] + ["Services and tiers: " + "; ".join(sorted(attrs))], seeds


# ---------- global search ----------

class Partial(BaseModel):
    points: list[str] = Field(description="facts from this report that help answer, with ids and counts")
    score: int = Field(description="0-100: how useful this report is for the question (0 = not at all)")


def global_answer(question: str, reports: list[dict], cheap, main, budget: BudgetTracker | None,
                  workers: int = 6, top: int = 6) -> tuple[str, list[str]]:
    """Map: each community report answers partially, with a usefulness score (cheap model, in parallel).
    Reduce: the best partial answers are merged into the final answer (main model)."""
    from investigator.llm import structured

    def one(rep: dict) -> tuple[int, list[str]]:
        body = f"{rep['title']}\n{rep['summary']}\n- " + "\n- ".join(rep["findings"])
        msgs = [SystemMessage("Extract what this community report says that helps answer the question."),
                HumanMessage(f"Report:\n{body}\n\nQuestion: {question}")]
        p = structured(cheap, Partial, msgs, budget, run_name="global:map")
        return p.score, p.points

    with ThreadPoolExecutor(workers) as pool:
        partials = sorted(pool.map(one, reports), key=lambda x: -x[0])
    context = [pt for score, pts in partials[:top] if score > 0 for pt in pts]
    return answer_from(question, context, main, budget, "global"), context


class Searcher:
    """Holds the three strategies; built once per eval run."""

    def __init__(self, main, cheap, budget: BudgetTracker | None = None, retriever=None,
                 index: GraphIndex | None = None, reports: list[dict] | None = None, vector_k: int = 8):
        self.main, self.cheap, self.budget = main, cheap, budget
        self.retriever, self.vector_k = retriever, vector_k
        self.index = index or GraphIndex()
        self.reports = reports if reports is not None else json.loads(COMMUNITIES.read_text(encoding="utf-8"))

    def vector(self, q: str) -> Answer:
        hits = self.retriever.search(q, "hybrid", limit=self.vector_k)
        ctx = [f"[{h.doc_id}] {h.text}" for h in hits]
        return Answer(q, "vector", answer_from(q, ctx, self.main, self.budget, "vector"), ctx)

    def local(self, q: str) -> Answer:
        ctx, seeds = self.index.local_context(q)
        if not ctx:
            return Answer(q, "local", "No entity from the question was found in the graph.", [], [])
        return Answer(q, "local", answer_from(q, ctx, self.main, self.budget, "local"), ctx, seeds)

    def local_text(self, q: str, k: int = 4) -> Answer:
        ctx, seeds = self.index.local_context(q)
        hits = self.retriever.search(q, "hybrid", limit=k)
        ctx = [f"[{h.doc_id}] {h.text}" for h in hits] + ["Graph facts:"] + ctx
        return Answer(q, "local_text", answer_from(q, ctx, self.main, self.budget, "local_text"), ctx, seeds)

    def table(self, q: str) -> Answer:
        ctx = self.index.incident_table()
        return Answer(q, "table", answer_from(q, ctx, self.main, self.budget, "table"), ctx)

    def global_(self, q: str) -> Answer:
        ans, ctx = global_answer(q, self.reports, self.cheap, self.main, self.budget)
        return Answer(q, "global", ans, ctx)

    def run(self, q: str, mode: str) -> Answer:
        return {"vector": self.vector, "local": self.local, "local_text": self.local_text, "global": self.global_,
                "table": self.table}[mode](q)
