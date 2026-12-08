"""Knowledge graph from the extractions, the answer-key graph, communities (Louvain) and community reports.

    python -m investigator.graph.build          # writes data/graph/communities.json (LLM reports, ~$0.02)

Edges are (source, RELATION, target). Every edge keeps the documents it was extracted from (`docs`), so an
answer built from the graph can still cite its sources.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import networkx as nx
import typer
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from investigator.budget import BudgetTracker
from investigator.datagen.company import SERVICES, TEAMS
from investigator.datagen.incidents import ROOT_CAUSES
from investigator.graph.extract import EXTRACTIONS, GRAPH_DIR, SIGNATURE, documents, load_extractions
from investigator.llm import chat_model, structured

COMMUNITIES = GRAPH_DIR / "communities.json"
CAUSE_TITLE = {k: c.title for k, (c, _) in ROOT_CAUSES.items()}


def label(node: str, data: dict) -> str:
    kind = data.get("kind")
    if kind == "cause":
        return f"{CAUSE_TITLE.get(node, node)} (cause)"
    if kind == "team":
        return f"{TEAMS.get(node, node)} (team {node})"
    attrs = ", ".join(f"{k} {v}" for k, v in data.items() if k not in ("kind",) and v)
    return f"{node} ({attrs})" if attrs else node


CATALOG_RELATIONS = ("DEPENDS_ON", "OWNED_BY")


def authoritative(rows: list[dict]) -> list[dict]:
    """Catalog facts (who calls whom, who owns what) are kept only when they come from the service's own page.

    Measured (evals/results/graph.md): postmortems and runbooks mention dependencies loosely ("payouts-service
    and settlement-service"), and the extractor turned a third of those into DEPENDS_ON edges, many reversed.
    DEPENDS_ON precision went from 0.53 to 1.00 with this filter, with the same recall. The fix is provenance,
    not a bigger model: gpt-4.1-mini made the same mistake, less often."""
    return [dict(r, edges=[e for e in r["edges"] if e[1] not in CATALOG_RELATIONS or r["doc_type"] == "service"])
            for r in rows]


def build_graph(rows: list[dict], trust_catalog_pages: bool = True) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for r in authoritative(rows) if trust_catalog_pages else rows:
        for src, rel, dst in r["edges"]:
            s_kind, d_kind = SIGNATURE[rel]
            g.add_node(src, kind=s_kind)
            g.add_node(dst, kind=d_kind)
            key = rel
            if g.has_edge(src, dst, key):
                g.edges[src, dst, key]["docs"].append(r["doc_id"])
            else:
                g.add_edge(src, dst, key=key, relation=rel, docs=[r["doc_id"]])
        own = {"postmortem": r["doc_id"], "runbook": r["doc_id"], "adr": r["doc_id"]}.get(r["doc_type"])
        if r["doc_type"] == "service":
            own = r["doc_id"].removeprefix("SVC-")
        if own and own in g:
            g.nodes[own].update({k: v for k, v in r["attrs"].items() if v})
    return g


def load_graph(path: Path = EXTRACTIONS) -> nx.MultiDiGraph:
    return build_graph(load_extractions(path))


# ---------- answer key ----------

def truth_rows() -> list[dict]:
    """The same row format as the extractor, built from code and front matter (never from an LLM)."""
    rows = []
    for s in SERVICES:
        edges = [[s.name, "DEPENDS_ON", d] for d in s.depends_on] + [[s.name, "OWNED_BY", s.team]]
        rows.append({"doc_id": f"SVC-{s.name}", "doc_type": "service", "attrs": {"tier": s.tier}, "edges": edges})
    for meta, _ in documents():
        t, i = meta["type"], meta["id"]
        if t == "postmortem":
            edges = [[i, "ORIGINATED_IN", meta["origin"]], [i, "CAUSED_BY", meta["cause"]]]
            edges += [[i, "DEGRADED", a] for a in meta.get("affected") or []]
            attrs = {"severity": meta["severity"], "date": str(meta["date"])[:10]}
        elif t == "runbook":
            edges = [[i, "COVERS_SERVICE", meta["service"]], [i, "COVERS_CAUSE", meta["cause"]]]
            attrs = {}
        elif t == "adr":
            edges, attrs = [[i, "DECIDES_ON", s] for s in meta.get("services") or []], {}
        else:
            continue
        rows.append({"doc_id": i, "doc_type": t, "attrs": attrs, "edges": edges})
    return rows


def edge_set(rows: list[dict]) -> set[tuple[str, str, str]]:
    return {tuple(e) for r in rows for e in r["edges"]}


def extraction_scores(pred_rows: list[dict], truth: list[dict] | None = None) -> dict:
    """Precision / recall / F1 per relation type, plus attribute accuracy (severity, date, tier)."""
    truth = truth or truth_rows()
    pred, gold = edge_set(pred_rows), edge_set(truth)
    out = {}
    for rel in SIGNATURE:
        p = {e for e in pred if e[1] == rel}
        t = {e for e in gold if e[1] == rel}
        tp = len(p & t)
        prec = tp / len(p) if p else 0.0
        rec = tp / len(t) if t else 0.0
        out[rel] = {"precision": round(prec, 3), "recall": round(rec, 3),
                    "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0, "pred": len(p), "gold": len(t)}
    tp = len(pred & gold)
    out["ALL"] = {"precision": round(tp / len(pred), 3), "recall": round(tp / len(gold), 3), "pred": len(pred),
                  "gold": len(gold)}
    out["ALL"]["f1"] = round(2 * out["ALL"]["precision"] * out["ALL"]["recall"]
                             / (out["ALL"]["precision"] + out["ALL"]["recall"]), 3)
    gold_attrs = {r["doc_id"]: r["attrs"] for r in truth}
    for attr in ("severity", "date", "tier"):
        pairs = [(r["attrs"].get(attr), gold_attrs[r["doc_id"]].get(attr)) for r in pred_rows
                 if gold_attrs.get(r["doc_id"], {}).get(attr)]
        out[f"attr:{attr}"] = round(sum(a == b for a, b in pairs) / len(pairs), 3) if pairs else None
    # reversed DEPENDS_ON edges: the typical direction mistake ("A calls B" read as "B depends on A")
    dep_wrong = {e for e in pred - gold if e[1] == "DEPENDS_ON"}
    out["DEPENDS_ON_reversed"] = sum((d, r, s) in gold for s, r, d in dep_wrong)
    return out


# ---------- communities ----------

def communities(g: nx.MultiDiGraph, seed: int = 42, resolution: float = 1.0) -> list[list[str]]:
    """Louvain on the undirected projection. Team and cause nodes are hubs that would glue everything into a
    few giant groups, so they are left out of the partition and attached afterwards to the group where most of
    their edges land."""
    core = nx.Graph()
    for u, v in g.to_undirected().edges():
        if g.nodes[u]["kind"] not in ("team", "cause") and g.nodes[v]["kind"] not in ("team", "cause"):
            core.add_edge(u, v)
    parts = nx.community.louvain_communities(core, seed=seed, resolution=resolution)
    groups = [set(p) for p in sorted(parts, key=lambda p: (-len(p), min(p)))]
    where = {n: i for i, p in enumerate(groups) for n in p}
    for n in g.nodes:
        if n in where:
            continue
        votes = Counter(where[m] for m in nx.all_neighbors(g, n) if m in where)
        if votes:
            groups[votes.most_common(1)[0][0]].add(n)
        else:
            groups.append({n})
    return [sorted(p) for p in groups]


def facts(g: nx.MultiDiGraph, nodes: set[str] | list[str], limit: int = 400, inside: bool = False) -> list[str]:
    """Edges touching `nodes` (or, with inside=True, with both ends in `nodes`), as text lines:
    "PM-2025-023 (severity SEV3, date 2025-05-15) CAUSED_BY Rate limited by a provider (cause) [PM-2025-023]"."""
    nodes = set(nodes)
    lines = []
    for u, v, d in g.edges(data=True):
        if (u in nodes and v in nodes) if inside else (u in nodes or v in nodes):
            lines.append(f"{label(u, g.nodes[u])} {d['relation']} {label(v, g.nodes[v])} [{', '.join(d['docs'][:3])}]")
    return sorted(set(lines))[:limit]


class CommunityReport(BaseModel):
    title: str = Field(description="short name for this part of the system")
    summary: str = Field(description="what these services do, how they connect, which incidents hit them")
    findings: list[str] = Field(description="3-8 specific findings with counts and ids: most frequent causes, "
                                            "most hit services, severities, runbooks that exist")


def report_community(nodes: list[str], g: nx.MultiDiGraph, llm, budget: BudgetTracker) -> dict:
    sub = facts(g, nodes)
    kinds = Counter(g.nodes[n]["kind"] for n in nodes)
    msgs = [SystemMessage("You write a report about one community of a knowledge graph of Pagare's systems and "
                          "incidents. Use only the facts given; keep ids and counts exact."),
            HumanMessage(f"Members by kind: {dict(kinds)}\nMembers: {', '.join(nodes)}\n\nFacts:\n" + "\n".join(sub))]
    rep = structured(llm, CommunityReport, msgs, budget, run_name="community-report")
    return {"nodes": nodes, "n_facts": len(sub), **rep.model_dump()}


def main(extractions: Path = EXTRACTIONS, out: Path = COMMUNITIES, budget_usd: float = 0.5) -> None:
    g = load_graph(extractions)
    groups = communities(g)
    llm = chat_model("cheap", max_tokens=1200)
    budget = BudgetTracker.from_config("graph-communities", budget_usd)
    reports = [report_community(nodes, g, llm, budget) for nodes in groups if len(nodes) > 1]
    out.write_text(json.dumps(reports, indent=1), encoding="utf-8")
    sizes = [len(r["nodes"]) for r in reports]
    print(f"{g.number_of_nodes()} nodes, {g.number_of_edges()} edges, {len(reports)} communities {sizes}, "
          f"${budget.spent:.4f} -> {out}")


def by_kind(g: nx.MultiDiGraph) -> dict[str, int]:
    return dict(Counter(d["kind"] for _, d in g.nodes(data=True)))


if __name__ == "__main__":
    typer.run(main)
