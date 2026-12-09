"""The production API with a fake investigation (no LLM, no Qdrant): auth, rate limit, daily cap, and the A2A and
MCP doors behind the same protections."""
import pytest
from fastapi.testclient import TestClient

from investigator.api.main import DailyCap, RateLimiter, Settings, create_app
from investigator.budget import Ledger, Usage

KEY = "test-key-123"
AUTH = {"Authorization": f"Bearer {KEY}"}
MCP_HEADERS = {"X-API-Key": KEY, "Accept": "application/json, text/event-stream",
               "Content-Type": "application/json"}


def fake_run(question, guarded=True, redteam=False, budget=None):
    """Books $0.04 per call, like a real investigation would through the LLM wrapper."""
    budget.add(Usage(100_000, 0, "gpt-4.1-mini"))          # 100k input tokens x $0.40/M = $0.04
    return {"answer": f"echo: {question} [PM-2025-001]", "citations": ["PM-2025-001"], "blocked": False,
            "guard": [], "usd": budget.spent, "seconds": 0.01, "guarded": guarded}


@pytest.fixture
def make(tmp_path):
    def _make(**kw):
        s = Settings(api_keys=[KEY], state_dir=str(tmp_path), warmup=False, public_url="http://testserver/", **kw)
        return TestClient(create_app(s, run=fake_run))
    return _make


def ask(c, q="why did checkout fail?", headers=AUTH):
    return c.post("/v1/investigate", json={"question": q}, headers=headers)


def test_health_is_public_and_everything_else_needs_a_key(make):
    with make() as c:
        assert c.get("/healthz").status_code == 200
        assert ask(c, headers={}).status_code == 401
        assert ask(c, headers={"Authorization": "Bearer wrong"}).status_code == 401
        r = ask(c, headers={"X-API-Key": KEY})
        assert r.status_code == 200 and r.json()["citations"] == ["PM-2025-001"]
        assert c.get("/v1/usage").status_code == 401


def test_no_keys_configured_fails_closed(tmp_path):
    s = Settings(api_keys=[], state_dir=str(tmp_path), warmup=False)
    with TestClient(create_app(s, run=fake_run)) as c:
        assert ask(c).status_code == 503


def test_rate_limit_per_key(make):
    with make(rate_per_min=2, daily_usd=10) as c:
        assert [ask(c).status_code for _ in range(2)] == [200, 200]
        r = ask(c)
        assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1


def test_daily_cap_stops_spending_and_is_reported(make):
    with make(daily_usd=0.10, request_usd=0.05, rate_per_min=100) as c:
        # $0 + 0.05 fits; $0.04 + 0.05 fits; $0.08 + 0.05 does not
        assert [ask(c).status_code for _ in range(3)] == [200, 200, 429]
        u = c.get("/v1/usage", headers=AUTH).json()
        assert u["spent_usd"] == pytest.approx(0.08) and u["cap_usd"] == 0.10 and u["in_flight"] == 0


def test_investigations_always_run_guarded(tmp_path):
    seen = {}

    def spy(question, guarded=True, redteam=False, budget=None):
        seen.update(guarded=guarded, redteam=redteam, run_limit=budget.run_limit)
        return fake_run(question, guarded, redteam, budget)

    s = Settings(api_keys=[KEY], state_dir=str(tmp_path), warmup=False)
    with TestClient(create_app(s, run=spy)) as c:
        assert ask(c).status_code == 200
    assert seen == {"guarded": True, "redteam": False, "run_limit": 0.05}


def test_reservation_blocks_parallel_overshoot(tmp_path):
    cap = DailyCap(Ledger(tmp_path / "spend.json"), daily_usd=0.10, request_usd=0.05)
    with cap.reservation(), cap.reservation():       # two in flight use the whole $0.10
        with pytest.raises(RuntimeError), cap.reservation():
            pass
    with cap.reservation():                          # released again
        pass


def test_sliding_window():
    now = [0.0]
    rl = RateLimiter(2, window=60, clock=lambda: now[0])
    assert rl.hit("k") is None and rl.hit("k") is None and rl.hit("k") == 60
    assert rl.hit("other") is None
    now[0] = 60.5
    assert rl.hit("k") is None


def test_a2a_card_is_public_but_tasks_need_a_key(make):
    with make() as c:
        card = c.get("/a2a/.well-known/agent-card.json").json()
        assert card["supportedInterfaces"][0]["url"] == "http://testserver/a2a/"
        rpc = {"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {"message": {
            "messageId": "m1", "role": "ROLE_USER", "parts": [{"text": "why did payouts-db fail?"}]}}}
        assert c.post("/a2a/", json=rpc).status_code == 401
        r = c.post("/a2a/", json=rpc, headers={**AUTH, "A2A-Version": "1.0"})
        assert r.status_code == 200
        assert "echo: why did payouts-db fail?" in r.text


def test_mcp_over_http_behind_the_key(make):
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}}
    with make() as c:
        assert c.post("/mcp/", json=init, headers={k: v for k, v in MCP_HEADERS.items() if k != "X-API-Key"}
                      ).status_code == 401
        assert c.post("/mcp/", json=init, headers=MCP_HEADERS).status_code == 200
        tools = c.post("/mcp/", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, headers=MCP_HEADERS)
        names = {t["name"] for t in tools.json()["result"]["tools"]}
        assert {"search_docs", "query_graph", "get_incident", "investigate"} <= names
        # the paid tool goes through the same daily cap and guardrails
        r = c.post("/mcp/", headers=MCP_HEADERS, json={"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                                       "params": {"name": "investigate",
                                                                  "arguments": {"question": "why?"}}})
        assert "echo: why?" in r.text
        assert c.get("/v1/usage", headers=AUTH).json()["spent_usd"] == pytest.approx(0.04)
