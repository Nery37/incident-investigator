"""Cost guard: every token is priced, and work stops at the cap (enforced in code, not by good intentions).

Two caps. `run_usd` limits one run (a data generation, one eval). `project_usd` limits the whole project:
spend is appended to runs/spend.json, so the total survives across runs and processes.
Adapted from agent-redteam/redteam/budget.py.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    model: str


class BudgetExceeded(RuntimeError):
    pass


class Pricing:
    def __init__(self, prices: dict[str, list[float]] | None = None):
        if prices is None:
            from investigator.config import load_config
            prices = load_config().get("prices", {})
        self.prices = prices
        self.default = prices.get("default", [2.0, 8.0])

    def price(self, model: str) -> list[float]:
        """Exact name, else the longest configured name it starts with: APIs report dated snapshots
        ("gpt-4.1-mini-2025-04-14") for a configured "gpt-4.1-mini". Unknown models get the expensive default."""
        if model in self.prices:
            return self.prices[model]
        known = [k for k in self.prices if k != "default" and model.startswith(k + "-")]
        return self.prices[max(known, key=len)] if known else self.default

    def cost(self, usage: Usage) -> float:
        inp, out = self.price(usage.model)
        return (usage.input_tokens * inp + usage.output_tokens * out) / 1_000_000


class Ledger:
    """Project-wide spend, persisted as JSON: {"total_usd": float, "runs": {label: usd}}."""

    _locks: dict[str, threading.Lock] = {}
    _locks_guard = threading.Lock()

    def __init__(self, path: Path):
        self.path = path
        # one lock per FILE, shared by every Ledger object in the process: a server creates a BudgetTracker (and
        # a Ledger) per request, and per-object locks let 4 concurrent requests rewrite spend.json at once.
        with Ledger._locks_guard:
            self._lock = Ledger._locks.setdefault(str(Path(path).resolve()), threading.Lock())

    @staticmethod
    def _retry(fn, tries: int = 50):
        """Windows refuses to read or replace a file another process has open at that instant (two runs at
        once share spend.json): wait a moment and try again."""
        for i in range(tries):
            try:
                return fn()
            except (PermissionError, json.JSONDecodeError):
                if i == tries - 1:
                    raise
                time.sleep(0.02)

    def _read(self) -> dict:
        if self.path.exists():
            return self._retry(lambda: json.loads(self.path.read_text(encoding="utf-8")))
        return {"total_usd": 0.0, "runs": {}}

    @property
    def total(self) -> float:
        with self._lock:   # never read while another thread is rewriting the file
            return self._read()["total_usd"]

    def spent(self, label: str) -> float:
        with self._lock:
            return self._read()["runs"].get(label, 0.0)

    def add(self, label: str, usd: float) -> None:
        with self._lock:
            data = self._read()
            data["total_usd"] = round(data["total_usd"] + usd, 6)
            data["runs"][label] = round(data["runs"].get(label, 0.0) + usd, 6)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # atomic: write a temp file, then rename over the old one, so a reader in another process never
            # sees a half-written (empty) file. Found when a 6-thread eval crashed with JSONDecodeError.
            tmp = self.path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")   # per process AND thread
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            self._retry(lambda: tmp.replace(self.path))


class BudgetTracker:
    """Thread-safe running cost of one run, checked against the run cap and the project cap."""

    def __init__(self, run_limit: float, project_limit: float | None = None, ledger: Ledger | None = None,
                 label: str = "run", pricing: Pricing | None = None):
        self.run_limit = run_limit
        self.project_limit = project_limit
        self.ledger = ledger
        self.label = label
        self.pricing = pricing or Pricing()
        self.spent = 0.0
        self.calls = 0
        self._lock = threading.Lock()

    @classmethod
    def from_config(cls, label: str, run_limit: float | None = None) -> BudgetTracker:
        from investigator.config import load_config, state_dir
        cfg = load_config()["budget"]
        return cls(run_limit if run_limit is not None else cfg["run_usd"], cfg["project_usd"],
                   Ledger(state_dir() / "spend.json"), label)

    def check(self) -> None:
        """Call before spending: raises if either cap is already reached."""
        if self.spent >= self.run_limit:
            raise BudgetExceeded(f"run budget reached: ${self.spent:.4f} of ${self.run_limit:.2f}")
        if self.ledger and self.project_limit is not None and self.ledger.total >= self.project_limit:
            raise BudgetExceeded(f"project budget reached: ${self.ledger.total:.4f} of ${self.project_limit:.2f}")

    def add(self, usage: Usage) -> float:
        cost = self.pricing.cost(usage)
        with self._lock:
            self.spent += cost
            self.calls += 1
        if self.ledger:
            self.ledger.add(self.label, cost)
        return cost

    @property
    def remaining(self) -> float:
        return max(0.0, self.run_limit - self.spent)


class RateLimiter:
    """At most `rate` calls per second across all threads (simple spacing, no bursts)."""

    def __init__(self, rate: float, clock=time.monotonic, sleep=time.sleep):
        self.interval = 1.0 / rate if rate > 0 else 0.0
        self._next = 0.0
        self._lock = threading.Lock()
        self._clock, self._sleep = clock, sleep

    def wait(self) -> None:
        if not self.interval:
            return
        with self._lock:
            now = self._clock()
            start = max(now, self._next)
            self._next = start + self.interval
        if start > now:
            self._sleep(start - now)
