"""The ground truth must be consistent: it is what every eval is scored against."""
import pytest

from investigator.budget import BudgetExceeded, BudgetTracker, Ledger, Pricing, Usage
from investigator.datagen.company import BY_NAME, SERVICES, dependency_graph, dependents
from investigator.datagen.incidents import ROOT_CAUSES, sample_incidents


def test_every_dependency_exists_and_graph_is_acyclic():
    import networkx as nx
    g = dependency_graph()
    assert len(g) == len(SERVICES)
    assert nx.is_directed_acyclic_graph(g)


def test_dependents_walks_callers_up_to_depth():
    # payments-db is called by payments-service and ledger-reconciler; checkout/refunds/chargeback call payments-service
    one_hop = dependents("payments-db", depth=1)
    assert set(one_hop) == {"payments-service", "ledger-reconciler"}
    two_hops = dependents("payments-db", depth=2)
    assert {"checkout-service", "refunds-service", "chargeback-service"} <= set(two_hops)
    assert "payments-db" not in two_hops


def test_every_root_cause_has_an_eligible_origin():
    for key, (_, eligible) in ROOT_CAUSES.items():
        assert any(eligible(s) for s in SERVICES), key


def test_incident_sampler_is_deterministic_and_covers_every_cause():
    a, b = sample_incidents(60, seed=7), sample_incidents(60, seed=7)
    assert a == b
    assert {f.cause for f in a} == set(ROOT_CAUSES)
    for f in a:
        assert ROOT_CAUSES[f.cause][1](BY_NAME[f.origin]), (f.id, f.cause, f.origin)
        assert f.affected == dependents(f.origin)
    assert sample_incidents(10, seed=8) != sample_incidents(10, seed=7)[:10]


def test_budget_enforces_run_and_project_caps(tmp_path):
    pricing = Pricing({"m": [1.0, 1.0], "default": [1.0, 1.0]})
    ledger = Ledger(tmp_path / "spend.json")
    run = BudgetTracker(run_limit=1.0, project_limit=10.0, ledger=ledger, label="a", pricing=pricing)
    run.add(Usage(600_000, 400_000, "m"))  # $1.00
    with pytest.raises(BudgetExceeded, match="run budget"):
        run.check()
    ledger.add("older-runs", 9.5)          # project total now 10.5
    other = BudgetTracker(run_limit=5.0, project_limit=10.0, ledger=ledger, label="b", pricing=pricing)
    with pytest.raises(BudgetExceeded, match="project budget"):
        other.check()
    assert Ledger(tmp_path / "spend.json").total == pytest.approx(10.5)


def test_ledger_survives_concurrent_reads_and_writes(tmp_path):
    """Regression: 6 eval threads crashed with JSONDecodeError reading spend.json while another rewrote it."""
    from concurrent.futures import ThreadPoolExecutor

    from investigator.budget import BudgetTracker, Ledger, Pricing, Usage
    ledger = Ledger(tmp_path / "spend.json")
    b = BudgetTracker(100.0, 100.0, ledger, "t", Pricing({"m": [1.0, 1.0], "default": [1.0, 1.0]}))

    def work(_):
        for _ in range(50):
            b.check()
            b.add(Usage(1000, 0, "m"))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, range(8)))
    assert round(ledger.total, 6) == round(8 * 50 * 0.001, 6)


def test_ledger_with_a_new_object_per_request(tmp_path):
    """Regression: the A2A server builds a BudgetTracker + Ledger per request; per-object locks let concurrent
    requests rewrite spend.json together (JSONDecodeError 'Extra data' in 29 of 54 red-team attempts)."""
    from concurrent.futures import ThreadPoolExecutor

    from investigator.budget import BudgetTracker, Ledger, Pricing, Usage
    path, price = tmp_path / "spend.json", Pricing({"m": [1.0, 1.0], "default": [1.0, 1.0]})

    def request(_):
        b = BudgetTracker(100.0, 100.0, Ledger(path), "req", price)      # fresh objects, like the server
        for _ in range(20):
            b.check()
            b.add(Usage(1000, 0, "m"))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(request, range(16)))
    assert round(Ledger(path).total, 6) == round(16 * 20 * 0.001, 6)


def test_dated_model_snapshots_use_the_base_price():
    from investigator.budget import Pricing
    p = Pricing({"gpt-4.1-mini": [0.4, 1.6], "gpt-4.1": [2.0, 8.0], "default": [9.0, 9.0]})
    assert p.price("gpt-4.1-mini-2025-04-14") == [0.4, 1.6]       # not the gpt-4.1 price, not the default
    assert p.price("gpt-4.1-2025-04-14") == [2.0, 8.0]
    assert p.price("mystery-model") == [9.0, 9.0]
