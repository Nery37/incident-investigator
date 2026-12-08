"""Structured incident queries: the LLM fills a query spec, the CODE filters and counts.

Phase 3 measured why: LLM community summaries and even an LLM reading a 60-row table miscount ("which month had
the most incidents?"). Counting is a job for code. The LLM only translates the question into this spec, which
is validated (closed field names, no free-form code), so this is a safe alternative to text-to-SQL.

The rows come from the extracted knowledge graph (extraction errors included, on purpose) joined with the service
catalog (data/services.yaml) for each service's kind and owner team.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from typing import Literal

import networkx as nx
import yaml
from pydantic import BaseModel, Field

from investigator.config import DATA
from investigator.datagen.company import TEAMS
from investigator.graph.build import CAUSE_TITLE

FieldName = Literal["severity", "root_cause", "origin", "origin_team", "origin_kind", "degraded", "year", "month"]
FIELD_HELP = ("severity: SEV1|SEV2|SEV3; root_cause: a cause title; origin: the service where it started; "
              "origin_team: team name; origin_kind: api|worker|job|database|cache|queue|external (external = a "
              "third-party provider); degraded: a downstream service hit; year: YYYY; month: YYYY-MM")


class Filter(BaseModel):
    field: FieldName
    values: list[str] = Field(description="match any of these (case-insensitive substring)")


class IncidentQuery(BaseModel):
    filters: list[Filter] = Field(default_factory=list, description=FIELD_HELP)
    group_by: FieldName | None = Field(None, description="count per value of this field, most frequent first")
    top: int = Field(10, ge=1, le=60)


@lru_cache(maxsize=1)
def catalog() -> dict[str, dict]:
    rows = yaml.safe_load((DATA / "services.yaml").read_text(encoding="utf-8"))
    return {r["name"]: r for r in rows}


def incident_rows(g: nx.MultiDiGraph) -> list[dict]:
    cat, rows = catalog(), []
    for n, d in sorted(g.nodes(data=True)):
        if d["kind"] != "incident":
            continue
        out: dict[str, list[str]] = {}
        for _, v, e in g.out_edges(n, data=True):
            out.setdefault(e["relation"], []).append(v)
        origin = (out.get("ORIGINATED_IN") or [""])[0]
        svc = cat.get(origin, {})
        date = str(d.get("date") or "")
        rows.append({"id": n, "date": date, "year": date[:4], "month": date[:7], "severity": d.get("severity", ""),
                     "root_cause": ", ".join(CAUSE_TITLE.get(c, c) for c in out.get("CAUSED_BY", [])),
                     "origin": origin, "origin_team": TEAMS.get(svc.get("team", ""), ""),
                     "origin_kind": svc.get("kind", ""), "degraded": sorted(out.get("DEGRADED", []))})
    return rows


def _values(row: dict, field: str) -> list[str]:
    v = row[field]
    return v if isinstance(v, list) else [v]


def run_query(q: IncidentQuery, rows: list[dict]) -> str:
    """Executes the spec and returns evidence text with exact counts and incident ids."""
    hits = [r for r in rows if all(any(want.lower() in have.lower() for want in f.values for have in _values(r, f.field))
                                   for f in q.filters)]
    desc = " and ".join(f"{f.field} in {f.values}" for f in q.filters) or "all incidents"
    lines = [f"[incident query over {len(rows)} incidents] {len(hits)} match ({desc})."]
    if q.group_by:
        counts = Counter(v for r in hits for v in _values(r, q.group_by) if v)
        ranked = counts.most_common()
        cut = ranked[q.top - 1][1] if len(ranked) >= q.top else 0
        shown = [(k, c) for k, c in ranked if c >= cut][: max(q.top, 1) * 2]   # keep ties at the cut
        lines.append(f"Count by {q.group_by}: " + "; ".join(f"{k} ({c})" for k, c in shown))
        for k, _ in shown[:5]:
            ids = [r["id"] for r in hits if k in _values(r, q.group_by)]
            lines.append(f"  {k}: {', '.join(ids)}")
    elif len(hits) <= 25:
        lines += [f"  {r['id']} | {r['date']} | {r['severity']} | {r['root_cause']} | origin {r['origin']} "
                  f"({r['origin_team']}, {r['origin_kind']}) | degraded: {', '.join(r['degraded']) or 'none'}"
                  for r in hits]
    return "\n".join(lines)
