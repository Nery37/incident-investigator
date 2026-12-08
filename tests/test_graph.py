"""GraphRAG logic with a fake LLM: normalization, provenance filter, scoring, communities, linking, search."""
from types import SimpleNamespace

from evals.run_graph import item_recall, key_items
from investigator.graph.build import authoritative, build_graph, communities, extraction_scores, facts
from investigator.graph.extract import DocExtraction, Edge, canon_cause, canon_service, canon_team, normalize
from investigator.graph.search import GraphIndex, Searcher, global_answer


class FakeLLM:
    """Stands in for ChatOpenAI in llm.structured / llm.text: returns queued objects, records the prompts."""
    model_name = "fake"

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def with_structured_output(self, schema, include_raw=False):
        return self

    def invoke(self, messages, config=None):
        self.prompts.append(messages)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        raw = SimpleNamespace(content=reply if isinstance(reply, str) else "", usage_metadata={})
        return raw if isinstance(reply, str) else {"raw": raw, "parsed": reply}


ROWS = [
    {"doc_id": "SVC-checkout-service", "doc_type": "service", "attrs": {"tier": "critical"},
     "edges": [["checkout-service", "DEPENDS_ON", "payments-service"], ["checkout-service", "OWNED_BY", "core-payments"]]},
    {"doc_id": "SVC-payments-service", "doc_type": "service", "attrs": {"tier": "critical"},
     "edges": [["payments-service", "DEPENDS_ON", "payments-db"]]},
    {"doc_id": "PM-2025-001", "doc_type": "postmortem", "attrs": {"severity": "SEV1", "date": "2025-01-09"},
     "edges": [["PM-2025-001", "ORIGINATED_IN", "payments-db"], ["PM-2025-001", "CAUSED_BY", "disk_full"],
               ["PM-2025-001", "DEGRADED", "payments-service"],
               ["payments-service", "DEPENDS_ON", "checkout-service"]]},   # reversed, from prose: must be dropped
    {"doc_id": "RB-001", "doc_type": "runbook", "attrs": {},
     "edges": [["RB-001", "COVERS_SERVICE", "payments-db"], ["RB-001", "COVERS_CAUSE", "disk_full"]]},
]


def test_names_are_mapped_to_the_catalog():
    assert canon_service("`Payments-DB`") == "payments-db"
    assert canon_service("payment-gateway") == "payment-gateway"      # similar names stay distinct
    assert canon_service("billing-thing") is None
    assert canon_team("Payments Core") == canon_team("core-payments") == "core-payments"
    assert canon_cause("Disk full") == canon_cause("disk_full") == "disk_full"


def test_normalize_drops_what_does_not_fit_the_ontology():
    ext = DocExtraction(edges=[
        Edge(source="PM-9", relation="ORIGINATED_IN", target="payments-db"),
        Edge(source="whatever the model wrote", relation="DEGRADED", target="payments-db"),  # = origin: dropped
        Edge(source="PM-9", relation="DEGRADED", target="checkout-service"),
        Edge(source="PM-9", relation="COVERS_CAUSE", target="Disk full"),     # runbook relation in a postmortem
        Edge(source="PM-9", relation="CAUSED_BY", target="cosmic rays"),     # not a catalog cause
    ], incident_severity="SEV2", incident_date="2025-03-01")
    row = normalize("PM-9", "postmortem", ext)
    assert row["edges"] == [["PM-9", "DEGRADED", "checkout-service"], ["PM-9", "ORIGINATED_IN", "payments-db"]]
    assert row["dropped"] == 2 and row["attrs"] == {"severity": "SEV2", "date": "2025-03-01"}


def test_catalog_facts_only_from_service_pages():
    kept = {tuple(e) for r in authoritative(ROWS) for e in r["edges"]}
    assert ("payments-service", "DEPENDS_ON", "checkout-service") not in kept
    assert ("checkout-service", "DEPENDS_ON", "payments-service") in kept
    assert ("PM-2025-001", "CAUSED_BY", "disk_full") in kept


def test_extraction_scores_count_reversed_edges():
    truth = [dict(r, edges=[e for e in r["edges"] if e != ["payments-service", "DEPENDS_ON", "checkout-service"]])
             for r in ROWS]
    s = extraction_scores(ROWS, truth)
    assert s["DEPENDS_ON"]["recall"] == 1.0 and s["DEPENDS_ON"]["precision"] == round(2 / 3, 3)
    assert s["DEPENDS_ON_reversed"] == 1 and s["attr:severity"] == 1.0
    assert extraction_scores(authoritative(ROWS), truth)["DEPENDS_ON"]["precision"] == 1.0


def test_graph_keeps_sources_and_attributes():
    g = build_graph(ROWS)
    assert g.nodes["PM-2025-001"]["severity"] == "SEV1" and g.nodes["checkout-service"]["tier"] == "critical"
    assert g.nodes["disk_full"]["kind"] == "cause"
    line = next(x for x in facts(g, ["PM-2025-001"]) if "CAUSED_BY" in x)
    assert "Disk full (cause)" in line and "[PM-2025-001]" in line


def test_communities_cover_every_node_once():
    g = build_graph(ROWS)
    groups = communities(g)
    assert sorted(n for grp in groups for n in grp) == sorted(g.nodes)
    assert communities(g) == groups                     # fixed seed: same partition every run


def test_linking_and_neighbourhood_do_not_walk_through_hubs():
    ix = GraphIndex(build_graph(ROWS))
    assert ix.link("If payments-db goes down, what breaks? See RB-001 and Payments Core") == \
        ["payments-db", "RB-001", "core-payments"]
    assert ix.link("payments-service is slow") == ["payments-service"]          # not "payments-db"
    near = ix.neighbourhood(["RB-001"], hops=2)
    assert "disk_full" in near and "PM-2025-001" in near                      # via payments-db, not via the cause


def test_incident_table_reads_the_graph():
    table = GraphIndex(build_graph(ROWS)).incident_table()
    assert table[1] == "PM-2025-001 | 2025-01-09 | SEV1 | Disk full | payments-db (?) | payments-service"


def test_global_search_keeps_the_most_useful_partials():
    from investigator.graph.search import Partial
    reports = [{"title": f"c{i}", "summary": "s", "findings": ["f"]} for i in range(3)]
    cheap = FakeLLM([Partial(points=["useless"], score=0), Partial(points=["disk full x3"], score=90),
                     Partial(points=["minor"], score=10)])
    main = FakeLLM(["Disk full is the most common cause [PM-2025-001]."])
    answer, ctx = global_answer("most common cause?", reports, cheap, main, None, workers=1, top=2)
    assert ctx == ["disk full x3", "minor"] and "Disk full" in answer


def test_local_mode_says_so_when_no_entity_is_found():
    s = Searcher(FakeLLM(["x"]), FakeLLM(["x"]), index=GraphIndex(build_graph(ROWS)), reports=[])
    assert "No entity" in s.run("why is everything slow?", "local").answer


def test_item_recall_checks_ids_names_and_numbers():
    ref = "PM-2025-002 (Clock skew in auth-service); 5 SEV1 incidents"
    assert key_items(ref) == {"pm-2025-002", "auth-service", "5"}
    assert item_recall("PM-2025-002 started in auth-service", ref) == 2 / 3
    assert item_recall("PM-2025-0021 auth-service-x 15", ref) == 0.0          # whole tokens only
    assert item_recall("anything", "prose without ids") is None
