"""The production API: one service, three doors, one set of protections.

    uvicorn investigator.api.main:create_app --factory --port 8080

    GET  /healthz                              liveness (no key)
    POST /v1/investigate  {"question": "..."}  REST
    GET  /v1/usage                             today's spend against the daily cap
    GET  /a2a/.well-known/agent-card.json      A2A discovery (public, like a business card)
    POST /a2a/                                 A2A JSON-RPC (the communicator, the red team, any agent)
    POST /mcp/                                 MCP streamable HTTP (Claude Code, Claude Desktop, any MCP client)

Every route except /healthz and the Agent Card needs an API key (`Authorization: Bearer <key>` or `X-API-Key`).
Every key gets a sliding-window rate limit. Every investigation, whichever door it came through, goes through
the guardrails and reserves its worst case against a DAILY spend cap before the first LLM call. The public demo
cannot spend more than the cap, even with a leaked key.

Settings come from the environment (secrets from Secret Manager on Cloud Run, from .env locally):
    INVESTIGATOR_API_KEYS   comma-separated keys (required: with none, every protected route answers 503)
    DAILY_USD_CAP           default 1.00
    REQUEST_USD_CAP         default 0.05 (per investigation; also what is reserved before it runs)
    RATE_LIMIT_PER_MIN      default 6 per key
    PUBLIC_URL              the service's public base URL, for the Agent Card (default http://localhost:8080/)
    INVESTIGATOR_STATE_DIR  where spend.json lives (a mounted bucket on Cloud Run, so the cap survives restarts)
"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import logging
import os
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from investigator.budget import BudgetExceeded, BudgetTracker, Ledger

log = logging.getLogger("investigator.api")

DAILY_MESSAGE = ("The public demo reached its daily spending cap. It resets at 00:00 UTC; "
                 "the code is open source if you want to run it with your own key.")


@dataclass
class Settings:
    api_keys: list[str] = field(default_factory=list)
    daily_usd: float = 1.0
    request_usd: float = 0.05
    rate_per_min: int = 6
    public_url: str = "http://localhost:8080/"
    state_dir: str | None = None
    warmup: bool = True

    @classmethod
    def from_env(cls) -> Settings:
        from investigator.config import load_config
        load_config()     # loads .env locally; on Cloud Run the variables are already set
        env = os.environ.get
        url = env("PUBLIC_URL", "http://localhost:8080/")
        return cls(api_keys=[k.strip() for k in env("INVESTIGATOR_API_KEYS", "").split(",") if k.strip()],
                   daily_usd=float(env("DAILY_USD_CAP", "1.0")), request_usd=float(env("REQUEST_USD_CAP", "0.05")),
                   rate_per_min=int(env("RATE_LIMIT_PER_MIN", "6")), public_url=url.rstrip("/") + "/",
                   state_dir=env("INVESTIGATOR_STATE_DIR"), warmup=env("INVESTIGATOR_WARMUP", "1") != "0")


# ---------- protections ----------

def key_id(key: str) -> str:
    """Keys are never logged; a short hash identifies one in logs and rate-limit buckets."""
    return hashlib.sha256(key.encode()).hexdigest()[:8]


class RateLimiter:
    """Sliding window per key: at most `limit` requests in any 60 s. In memory, which is exact with one instance
    (the Cloud Run service runs with max-instances=1)."""

    def __init__(self, limit: int, window: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self.hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, who: str) -> float | None:
        """Records a request; returns None if allowed, else the seconds until the next one is allowed."""
        now = self.clock()
        with self._lock:
            q = self.hits[who]
            while q and q[0] <= now - self.window:
                q.popleft()
            if len(q) >= self.limit:
                return round(q[0] + self.window - now, 1)
            q.append(now)
            return None


class DailyCapReached(RuntimeError):
    pass


class DailyCap:
    """Spend per UTC day, kept in the same ledger as every other run (label "api-YYYY-MM-DD").

    Before an investigation starts, its worst case (`request_usd`, also its own hard cap) is RESERVED: with 4
    requests in flight and $0.04 left, only the ones that fit start. Checking the spent total alone would let all
    4 pass and overshoot."""

    def __init__(self, ledger: Ledger, daily_usd: float, request_usd: float,
                 today: Callable[[], str] = lambda: datetime.now(UTC).strftime("%Y-%m-%d")):
        self.ledger, self.daily_usd, self.request_usd, self.today = ledger, daily_usd, request_usd, today
        self.reserved = 0.0
        self._lock = threading.Lock()

    @property
    def label(self) -> str:
        return f"api-{self.today()}"

    def spent(self) -> float:
        return self.ledger.spent(self.label)

    @contextlib.contextmanager
    def reservation(self):
        with self._lock:
            if self.spent() + self.reserved + self.request_usd > self.daily_usd + 1e-9:
                raise DailyCapReached(DAILY_MESSAGE)
            self.reserved += self.request_usd
        try:
            yield
        finally:
            with self._lock:
                self.reserved -= self.request_usd

    def usage(self) -> dict:
        reset = (datetime.now(UTC) + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return {"day": self.today(), "spent_usd": round(self.spent(), 4), "cap_usd": self.daily_usd,
                "in_flight": round(self.reserved / self.request_usd), "resets_at": reset.isoformat()}

    def seconds_to_reset(self) -> int:
        now = datetime.now(UTC)
        reset = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return int((reset - now).total_seconds())


class Guard:
    """Pure ASGI middleware (no BaseHTTPMiddleware: it would buffer MCP's streamed responses).
    Order: public paths pass; then the key (401, or 503 if no key is configured: fail closed); then the rate
    limit (429 + Retry-After)."""

    PUBLIC = ("/healthz", "/a2a/.well-known/", "/docs", "/openapi.json")

    def __init__(self, app, settings: Settings, limiter: RateLimiter):
        self.app, self.settings, self.limiter = app, settings, limiter

    def _key(self, headers: dict[bytes, bytes]) -> str:
        auth = headers.get(b"authorization", b"").decode()
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        return headers.get(b"x-api-key", b"").decode().strip()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"].startswith(self.PUBLIC) or scope["method"] == "OPTIONS":
            return await self.app(scope, receive, send)
        if not self.settings.api_keys:
            return await self._deny(scope, receive, send, 503, "server has no API keys configured")
        key = self._key(dict(scope["headers"]))
        if not key or not any(hmac.compare_digest(key.encode(), k.encode()) for k in self.settings.api_keys):
            return await self._deny(scope, receive, send, 401, "missing or invalid API key",
                                    {"WWW-Authenticate": "Bearer"})
        wait = self.limiter.hit(key_id(key))
        if wait is not None:
            log.warning("rate limited key=%s path=%s", key_id(key), scope["path"])
            return await self._deny(scope, receive, send, 429, f"rate limit: {self.settings.rate_per_min}/min",
                                    {"Retry-After": str(max(1, int(wait + 0.999)))})
        scope.setdefault("state", {})["key_id"] = key_id(key)
        return await self.app(scope, receive, send)

    @staticmethod
    async def _deny(scope, receive, send, status: int, detail: str, headers: dict | None = None):
        await JSONResponse({"error": detail}, status_code=status, headers=headers)(scope, receive, send)


# ---------- the app ----------

class Question(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


def create_app(settings: Settings | None = None, run: Callable[..., dict] | None = None) -> FastAPI:
    """`run` = service.investigate in production; a fake in tests (no LLM, no Qdrant)."""
    from investigator.config import state_dir
    settings = settings or Settings.from_env()
    if run is None:
        from investigator.service import investigate as run
    folder = Path(settings.state_dir) if settings.state_dir else state_dir()
    cap = DailyCap(Ledger(folder / "spend.json"), settings.daily_usd, settings.request_usd)

    def capped(question: str) -> dict:
        """The one path every door uses: reserve against the daily cap, then the guarded investigator with a
        per-request budget that books its spend under today's label."""
        from investigator.config import load_config
        with cap.reservation():
            budget = BudgetTracker(settings.request_usd, load_config()["budget"]["project_usd"], cap.ledger,
                                   cap.label)
            try:
                return run(question, guarded=True, redteam=False, budget=budget)
            except BudgetExceeded as e:    # the per-request cap stopped it mid-way: an answer, not a 500
                log.warning("budget stop: %s", e)
                return {"answer": "This investigation hit its spending limit before finishing. Try a narrower "
                                  "question.", "blocked": True, "guard": ["request_cap"], "citations": [],
                        "usd": round(budget.spent, 5), "seconds": 0.0}

    def capped_or_message(question: str, guarded: bool = True, redteam: bool = False) -> dict:
        try:
            return capped(question)
        except DailyCapReached as e:
            return {"answer": str(e), "blocked": True, "guard": ["daily_cap"], "citations": [], "usd": 0.0,
                    "seconds": 0.0}

    # MCP over streamable HTTP: stateless (any request can reach any instance, nothing to resume), JSON replies.
    # DNS-rebinding protection is for unauthenticated servers on localhost; here every request carries a key.
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from mcp.server.transport_security import TransportSecuritySettings

    from investigator import mcp_server
    mcp_server.INVESTIGATE_HOOK = lambda q: {k: v for k, v in capped_or_message(q).items() if k != "trace"}
    mcp_manager = StreamableHTTPSessionManager(
        app=mcp_server.mcp._mcp_server, stateless=True, json_response=True,
        security_settings=TransportSecuritySettings(enable_dns_rebinding_protection=False))

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        if settings.warmup:
            # open Qdrant and load the ONNX models now, not inside the first user's request
            from investigator.mcp_server import preload_native_modules
            from investigator.service import _shared
            preload_native_modules()
            threading.Thread(target=_shared, daemon=True, name="warmup").start()
        async with mcp_manager.run():
            yield

    app = FastAPI(title="incident-investigator", version="1.0.0", lifespan=lifespan,
                  description="On-call copilot. Every route but /healthz needs an API key.")

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    @app.get("/v1/usage")
    def usage() -> dict:
        return cap.usage()

    @app.post("/v1/investigate")
    def investigate(q: Question) -> dict:
        try:
            out = capped(q.question)
        except DailyCapReached as e:
            raise HTTPException(429, str(e), headers={"Retry-After": str(cap.seconds_to_reset())}) from e
        return {k: out.get(k) for k in ("answer", "citations", "blocked", "guard", "usd", "seconds")}

    from investigator.a2a_server import build_app as a2a_app
    app.mount("/a2a", a2a_app(settings.public_url + "a2a/", guarded=True, run=capped_or_message))

    async def mcp_asgi(scope, receive, send):
        await mcp_manager.handle_request(scope, receive, send)

    app.mount("/mcp", mcp_asgi)

    @app.exception_handler(HTTPException)
    async def http_error(_request, exc: HTTPException):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code, headers=exc.headers)

    log.info("api ready: %d key(s), cap $%.2f/day, $%.2f/request, %d req/min/key", len(settings.api_keys),
             settings.daily_usd, settings.request_usd, settings.rate_per_min)
    app.add_middleware(Guard, settings=settings, limiter=RateLimiter(settings.rate_per_min))
    app.state.cap = cap
    return app


def main(port: int = 8080, host: str = "127.0.0.1") -> None:
    import uvicorn
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    import typer
    typer.run(main)
