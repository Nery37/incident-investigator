"""Chat models by role (main, cheap) and helpers that always return token usage, so the budget sees every call."""
from __future__ import annotations

from typing import Any

from investigator.budget import BudgetTracker, Usage


def chat_model(role: str = "main", max_tokens: int = 1200, temperature: float = 0.0):
    from langchain_openai import ChatOpenAI

    from investigator.config import load_config
    name = load_config()["models"][role]
    return ChatOpenAI(model=name, temperature=temperature, max_tokens=max_tokens, timeout=90, max_retries=3)


def model_name(llm: Any) -> str:
    return getattr(llm, "model_name", None) or getattr(llm, "model", None) or "unknown"


def usage_of(message: Any, model: str) -> Usage:
    meta = getattr(message, "usage_metadata", None) or {}
    return Usage(meta.get("input_tokens", 0), meta.get("output_tokens", 0), model)


def structured(llm: Any, schema: type, messages: list, budget: BudgetTracker | None = None,
               run_name: str | None = None) -> Any:
    """Structured output + usage in one call (include_raw keeps the AIMessage with usage_metadata)."""
    if budget:
        budget.check()
    config = {"run_name": run_name} if run_name else None
    out = llm.with_structured_output(schema, include_raw=True).invoke(messages, config=config)
    if budget:
        budget.add(usage_of(out.get("raw"), model_name(llm)))
    parsed = out.get("parsed")
    if parsed is None:
        raise ValueError(f"model did not return a valid {schema.__name__}: {out.get('parsing_error')}")
    return parsed


def text(llm: Any, messages: list, budget: BudgetTracker | None = None, run_name: str | None = None) -> str:
    if budget:
        budget.check()
    config = {"run_name": run_name} if run_name else None
    msg = llm.invoke(messages, config=config)
    if budget:
        budget.add(usage_of(msg, model_name(llm)))
    return msg.content
