"""Reasoning methods with scripted models: voting, call counts, examples, Wilson interval."""
from types import SimpleNamespace

from evals.run_rootcause import wilson
from investigator.reasoning import FIXED_EXAMPLES, Hypothesis, Reasoned, Reasoner, examples_block, vote
from tests.test_agentic import ScriptedLLM

CASE = {"alert": "checkout 5xx", "notes": "timeouts", "logs": ["checkout-service ERROR timeout"]}


def reasoned(cause, origin):
    return Reasoned(reasoning="...", cause=cause, origin=origin)


def test_vote_is_per_field_and_ties_go_to_the_first():
    pairs = [("disk_full", "payouts-db"), ("retry_storm", "payouts-db"), ("disk_full", "ledger-db")]
    assert vote(pairs) == ("disk_full", "payouts-db", 2 / 3)
    assert vote([("a", "x"), ("b", "y")])[:2] == ("a", "x")


def test_self_consistency_samples_n_times_and_reports_agreement():
    hot = ScriptedLLM(Reasoned=[reasoned("disk_full", "payouts-db"), reasoned("disk_full", "payouts-db"),
                                reasoned("retry_storm", "payouts-db"), reasoned("disk_full", "payouts-db"),
                                reasoned("disk_full", "payouts-db")])
    r = Reasoner(None, None, hot, samples=5).run(CASE, "self_consist")
    assert (r.cause, r.origin, r.calls, r.agreement) == ("disk_full", "payouts-db", 5, 0.8)
    assert len(hot.calls) == 5


def test_ensemble_uses_both_models_and_a_different_prompt():
    main = ScriptedLLM(Reasoned=[reasoned("dns_resolution_failure", "checkout-service")])
    cheap = ScriptedLLM(Reasoned=[reasoned("dns_resolution_failure", "api-gateway")])
    r = Reasoner(main, cheap, None).run(CASE, "ensemble")
    assert r.calls == 3 and len(main.calls) == 2 and len(cheap.calls) == 1
    assert r.origin == "checkout-service" and r.agreement == 2 / 3
    assert "read the logs first" in main.calls[1][1][0].content            # the third judge's system prompt


def test_fewshot_puts_solved_examples_before_the_new_incident():
    main = ScriptedLLM(Hypothesis=[Hypothesis(cause="disk_full", origin="payouts-db")])
    Reasoner(main, None, None).run(CASE, "fewshot")
    user = main.calls[0][1][1].content
    assert user.index("Example 1") < user.index("New incident") and all(x not in user for x in ("PM-2025-",))
    assert "=> cause:" in examples_block(list(FIXED_EXAMPLES))


def test_fewshot_sim_uses_retrieved_past_incidents():
    hits = [SimpleNamespace(doc_id=d) for d in ("RB-001", "PM-2025-017", "PM-2025-017", "PM-2025-044", "PM-2025-003")]
    retriever = SimpleNamespace(search=lambda q, mode, limit: hits)
    main = ScriptedLLM(Hypothesis=[Hypothesis(cause="disk_full", origin="payouts-db")])
    r = Reasoner(main, None, None, retriever).run(CASE, "fewshot_sim")
    assert r.reasoning == "examples: PM-2025-017, PM-2025-044, PM-2025-003"


def test_wilson_interval():
    lo, hi = wilson(36, 40)
    assert 0.76 < lo < 0.78 and 0.95 < hi < 0.97
    assert wilson(0, 0) == (0.0, 0.0)
