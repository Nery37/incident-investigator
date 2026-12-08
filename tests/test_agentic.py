"""Agentic RAG routing with fake models and a fake retriever: no network, deterministic."""
from types import SimpleNamespace

from investigator.agentic.graph import MAX_RETRIES, Agent, Grade, Plan, Rewrite, Step
from investigator.agentic.incidents import Filter, IncidentQuery, run_query
from investigator.graph.build import build_graph
from investigator.graph.search import GraphIndex
from tests.test_graph import ROWS

INCIDENTS = [
    {"id": f"PM-{i}", "date": d, "year": d[:4], "month": d[:7], "severity": sev, "root_cause": cause,
     "origin": origin, "origin_team": "Money Movement", "origin_kind": kind, "degraded": deg}
    for i, (d, sev, cause, origin, kind, deg) in enumerate([
        ("2025-01-03", "SEV1", "Disk full", "payouts-db", "database", ["payouts-service"]),
        ("2025-01-20", "SEV2", "Disk full", "payouts-db", "database", []),
        ("2025-02-11", "SEV3", "Retry storm", "webhook-dispatcher", "worker", ["notifications-worker"]),
        ("2025-03-09", "SEV2", "Third-party provider outage", "bank-api", "external", ["payouts-service"]),
    ])
]


class ScriptedLLM:
    """Returns replies by schema: each structured schema has its own queue; text() gets the 'text' queue."""
    model_name = "fake"

    def __init__(self, **queues):
        self.queues, self.calls, self._schema = {k: list(v) for k, v in queues.items()}, [], None

    def with_structured_output(self, schema, include_raw=False):
        return SimpleNamespace(invoke=lambda msgs, config=None: self._reply(schema.__name__, msgs))

    def invoke(self, messages, config=None):
        return SimpleNamespace(content=self._reply("text", messages)["parsed"], usage_metadata={})

    def _reply(self, key, msgs):
        self.calls.append((key, msgs))
        q = self.queues[key]
        return {"raw": SimpleNamespace(content="", usage_metadata={}), "parsed": q.pop(0) if len(q) > 1 else q[0]}


class FakeRetriever:
    def __init__(self):
        self.queries = []

    def search(self, q, mode="hybrid", limit=10):
        self.queries.append(q)
        return [SimpleNamespace(doc_id="PM-2025-001", text="payouts-db disk filled up: No space left on device")]


def agent(cheap, main=None):
    main = main or ScriptedLLM(text=["final answer [PM-2025-001]"])
    return Agent(main, cheap, FakeRetriever(), GraphIndex(build_graph(ROWS)))


def test_query_counts_in_code_and_keeps_ties():
    out = run_query(IncidentQuery(group_by="month", top=1), INCIDENTS)
    assert "4 match" in out and "2025-01 (2)" in out
    out = run_query(IncidentQuery(group_by="root_cause", top=2), INCIDENTS)
    assert "Disk full (2)" in out and "Retry storm (1)" in out and "Third-party provider outage (1)" in out  # tie


def test_query_filters_match_any_value_and_list_fields():
    q = IncidentQuery(filters=[Filter(field="origin_kind", values=["database", "external"])], group_by="origin")
    assert "3 match" in run_query(q, INCIDENTS) and "payouts-db (2)" in run_query(q, INCIDENTS)
    q = IncidentQuery(filters=[Filter(field="degraded", values=["payouts-service"]), Filter(field="severity",
                                                                                           values=["SEV2"])])
    out = run_query(q, INCIDENTS)
    assert "1 match" in out and "PM-3" in out and "PM-0" not in out


def test_happy_path_plans_acts_grades_and_answers_once():
    cheap = ScriptedLLM(Plan=[Plan(kind="lookup", steps=[Step(question="why did payouts-db fail?",
                                                               tool="search_docs")])],
                        Grade=[Grade(enough=True, missing="")])
    out = agent(cheap).run("why did payouts-db fail?")
    assert out["answer"] == "final answer [PM-2025-001]" and out["retries"] == 0
    assert [k for k, _ in cheap.calls] == ["Plan", "Grade"]
    assert "No space left" in out["steps"][0]["evidence"]


def test_failed_grade_rewrites_and_switches_tool():
    cheap = ScriptedLLM(
        Plan=[Plan(kind="multi_hop", steps=[Step(question="what breaks?", tool="graph")])],   # no entity named
        Grade=[Grade(enough=False, missing="no entity"), Grade(enough=True, missing="")],
        Rewrite=[Rewrite(step=Step(question="what depends on payments-db?", tool="graph"))])
    out = agent(cheap).run("if payments-db fails, what breaks?")
    assert out["retries"] == 1 and out["steps"][0]["tool"] == "graph"
    assert "no service" in out["steps"][0]["previous"]                       # old evidence kept for the answer
    assert "payments-service" in out["steps"][0]["evidence"]
    assert any(t.startswith("rewrite -> graph") for t in out["trace"])


def test_retries_are_capped():
    cheap = ScriptedLLM(Plan=[Plan(kind="lookup", steps=[Step(question="x", tool="search_docs")])],
                        Grade=[Grade(enough=False, missing="everything")],
                        Rewrite=[Rewrite(step=Step(question="y", tool="search_docs"))])
    out = agent(cheap).run("unanswerable")
    assert out["retries"] == MAX_RETRIES and out["answer"]
    assert [k for k, _ in cheap.calls].count("Grade") == MAX_RETRIES + 1


def test_incident_query_tool_uses_a_validated_spec():
    cheap = ScriptedLLM(Plan=[Plan(kind="aggregate", steps=[Step(question="how many SEV1?", tool="incident_query")])],
                        IncidentQuery=[IncidentQuery(filters=[Filter(field="severity", values=["SEV1"])])],
                        Grade=[Grade(enough=True, missing="")])
    out = agent(cheap).run("how many SEV1 incidents?")
    assert "1 match" in out["steps"][0]["evidence"] and "PM-2025-001" in out["steps"][0]["evidence"]
