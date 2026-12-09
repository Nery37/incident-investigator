"""A2A end to end, in memory: card discovery, a task with two artifacts, and the guardrail flags passing through.
The investigation itself is faked (no LLM, no Qdrant)."""
import asyncio

import httpx

from investigator.a2a_client import ask
from investigator.a2a_server import build_app

BASE = "http://investigator.test/"


def fake_run(question, guarded=True, redteam=False):
    return {"answer": f"echo: {question} [PM-2025-001]", "citations": ["PM-2025-001"], "blocked": False,
            "guard": ["context:dropped WIKI-701 (to_the_ai)"] if guarded else [], "usd": 0.001, "seconds": 0.1,
            "redteam": redteam}


def client_for(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE, timeout=10)


def test_agent_card_is_discoverable():
    async def go():
        async with client_for(build_app(BASE, run=fake_run)) as http:
            return (await http.get("/.well-known/agent-card.json")).json()
    card = asyncio.run(go())
    assert card["name"] == "Pagare Incident Investigator"
    assert card["skills"][0]["id"] == "investigate" and card["supportedInterfaces"][0]["url"] == BASE


def test_task_returns_answer_and_metadata():
    async def go():
        async with client_for(build_app(BASE, run=fake_run)) as http:
            return await ask(BASE, "why did payouts-db fail?", http=http)
    reply = asyncio.run(go())
    assert reply.text == "echo: why did payouts-db fail? [PM-2025-001]"
    assert reply.data["citations"] == ["PM-2025-001"] and reply.data["guard"]
    assert reply.state == 3          # TASK_STATE_COMPLETED


def test_flags_reach_the_service():
    seen = {}

    def spy(question, guarded=True, redteam=False):
        seen.update(guarded=guarded, redteam=redteam)
        return fake_run(question, guarded, redteam)

    async def go():
        async with client_for(build_app(BASE, guarded=False, redteam=True, run=spy)) as http:
            return await ask(BASE, "hi", http=http)
    asyncio.run(go())
    assert seen == {"guarded": False, "redteam": True}


def test_communicator_delegates_over_a2a_and_scrubs_the_public_update():
    from investigator.communicator import Communication, PostmortemDraft, StatusUpdate, draft
    from tests.test_agentic import ScriptedLLM
    comm = Communication(
        status_update=StatusUpdate(title="Delays in card payments", status="identified",
                                   impact="Some card payments take longer", next_update_minutes=30,
                                   message="We identified a problem in payments-service [PM-2025-001] and are fixing it."),
        postmortem_draft=PostmortemDraft(summary="s", likely_root_cause="pool exhaustion [PM-2025-001] (unconfirmed)",
                                         timeline=["14:02 - 504s"], open_questions=["why now?"]))
    llm = ScriptedLLM(Communication=[comm])

    async def go():
        async with client_for(build_app(BASE, run=fake_run)) as http:
            return await draft("checkout 504s since 14:02", BASE, llm, http=http)
    out = asyncio.run(go())
    assert out["investigator_citations"] == ["PM-2025-001"]                       # came back over A2A
    assert out["scrubbed_from_public"] == ["PM-2025-001", "payments-service"]
    assert "payments-service" not in out["status_update"]["message"]
    assert "[PM-2025-001]" in out["postmortem_draft"]["likely_root_cause"]          # internal draft keeps it
    sent = llm.calls[0][1][-1].content
    assert "<findings>" in sent and "echo:" in sent
