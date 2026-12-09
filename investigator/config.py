"""Settings: config.yaml (or config.example.yaml) + .env for secrets. Keys are never logged."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RUNS = ROOT / "runs"


@lru_cache
def load_config() -> dict[str, Any]:
    load_dotenv(ROOT / ".env")
    path = ROOT / "config.yaml"
    if not path.exists():
        path = ROOT / "config.example.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    _setup_tracing(cfg)
    return cfg


def _setup_tracing(cfg: dict[str, Any]) -> None:
    """LangSmith tracing is on only when a key exists, so tests and CI never send data anywhere."""
    if os.environ.get("LANGSMITH_API_KEY"):
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGSMITH_PROJECT", cfg.get("tracing", {}).get("project", "incident-investigator"))
        rate = cfg.get("tracing", {}).get("sample_rate")
        if rate is not None:     # e.g. 0.1 in production: trace 1 request in 10 (the free plan has 5k traces/month)
            os.environ.setdefault("LANGSMITH_TRACING_SAMPLING_RATE", str(rate))
    else:
        os.environ["LANGSMITH_TRACING"] = "false"


def has_api_key() -> bool:
    load_config()
    return os.environ.get("OPENAI_API_KEY", "").startswith("sk-")


def runs_dir() -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    return RUNS


def state_dir() -> Path:
    """Where the spend ledger lives. Local runs: runs/. In the container: INVESTIGATOR_STATE_DIR, a mounted
    bucket, so the daily cap survives a cold start (the container's own disk is wiped on every restart)."""
    path = Path(os.environ.get("INVESTIGATOR_STATE_DIR") or runs_dir())
    path.mkdir(parents=True, exist_ok=True)
    return path
