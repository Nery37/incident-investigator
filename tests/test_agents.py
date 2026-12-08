"""Multi-agent routing, the approval interrupt with a checkpointer, the Store, and the single agent's tools."""
from types import SimpleNamespace

from langgraph.types import Command

from investigator.agents.single import make_tools
from investigator.agents.supervisor import MAX_TURNS, Action, Final, Route, Supervisor
from investigator.graph.build import build_graph
from investigator.graph.search import GraphIndex
from investigator.memory import NAMESPACE, memory_block, recall, remember
from tests.test_agentic import FakeRetriever, ScriptedLLM
from tests.test_graph import ROWS


class FakeResearcher:
    def __init__(self):
        self.tasks = []

    def run(self, task):
        self.tasks.append(task)
        return {"answer": "payments-db is used by payments-service [SVC-payments-service]"}


class FakeReasoner:
    def run(self, case, method):
        return SimpleNamespace(cause="connection_pool_exhaustion", origin="payments-db", reasoning="pool errors")


def supervisor(routes, final, store=None):
    cheap = ScriptedLLM(Route=routes)
    main = ScriptedLLM(Final=[final])
    return Supervisor(main, cheap, FakeResearcher(), FakeReasoner(), store), cheap


def test_routes_through_specialists_then_writes():
    sup, cheap = supervisor([Route(next="researcher", task="who uses payments-db?"),
                             Route(next="rootcause", task="why?"), Route(next="writer", task="")],
                            Final(answer="pool exhaustion in payments-db [PM-1]", actions=[]))
    out = sup.run("checkout fails, payments-db says too many connections", "t1")
    assert out["answer"].startswith("pool exhaustion") and "__interrupt__" not in out
    assert [r.split(":")[0] for r in out["route_log"]] == ["supervisor -> researcher", "supervisor -> rootcause",
                                                           "supervisor -> writer"]
    assert any(n.startswith("[rootcause] hypothesis: cause connection_pool_exhaustion") for n in out["notes"])


def test_turn_limit_forces_the_writer():
    sup, cheap = supervisor([Route(next="researcher", task="again")], Final(answer="done", actions=[]))
    out = sup.run("loop forever?", "t2")
    assert out["answer"] == "done" and out["route_log"][-1] == "supervisor: turn limit -> writer"
    assert len([k for k, _ in cheap.calls if k == "Route"]) == MAX_TURNS


def test_destructive_action_pauses_until_a_human_decides():
    final = Final(answer="restart it", actions=[
        Action(description="check pool metrics", service="payments-db", destructive=False),
        Action(description="restart payments-db", service="payments-db", destructive=True),
        Action(description="roll back checkout deploy", service="checkout-service", destructive=True)])
    sup, _ = supervisor([Route(next="writer", task="")], final)
    cfg = {"configurable": {"thread_id": "t3"}}
    paused = sup.app.invoke({"question": "fix it", "notes": [], "route_log": [], "turns": 0}, cfg)
    payload = paused["__interrupt__"][0].value
    assert [a["index"] for a in payload["actions"]] == [1, 2]                 # only the destructive ones
    assert sup.app.get_state(cfg).next == ("approval",)                       # the checkpointer holds the pause
    out = sup.app.invoke(Command(resume={"approve": [2]}), cfg)
    assert [d["approved"] for d in out["decisions"]] == [None, False, True]


def test_store_is_shared_and_searchable_across_threads():
    from langgraph.store.memory import InMemoryStore
    store = InMemoryStore()                                                   # no index: search filters, no ranking
    remember(store, "PM-1", "too many connections on payments-db", "connection_pool_exhaustion", "payments-db")
    items = recall(store, "anything", k=3)
    assert items[0]["key"] == "PM-1" and items[0]["origin"] == "payments-db"
    assert store.get(NAMESPACE, "PM-1").value["cause"] == "connection_pool_exhaustion"
    assert "=> cause: connection_pool_exhaustion; origin: payments-db" in memory_block(items)
    sup, _ = supervisor([Route(next="rootcause", task="why?"), Route(next="writer", task="")],
                        Final(answer="ok", actions=[]), store=store)
    out = sup.run("payments-db too many connections", "t4")
    assert "Similar confirmed incidents (for the human to compare): PM-1" in out["notes"][0]


def test_single_agent_tools_compute_in_code():
    tools = {t.name: t for t in make_tools(FakeRetriever(), GraphIndex(build_graph(ROWS)))}
    assert set(tools) == {"search_docs", "graph_facts", "incident_stats"}
    assert "[PM-2025-001]" in tools["search_docs"].invoke({"query": "disk"})
    assert "payments-service" in tools["graph_facts"].invoke({"query": "who depends on payments-db?"})
    out = tools["incident_stats"].invoke({"filters": [{"field": "severity", "values": ["SEV1"]}]})
    assert "1 match" in out and "PM-2025-001" in out
    assert set(tools["incident_stats"].args) == {"filters", "group_by", "top"}    # the spec is the tool schema
