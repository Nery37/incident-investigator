"""Evals run thousands of LLM calls: they are not traced by default, so they do not burn the LangSmith quota
(5,000 traces/month on the free plan ran out during phase 9). EVAL_TRACING=1 turns tracing back on."""
import os

if os.environ.get("EVAL_TRACING") != "1":
    os.environ["LANGSMITH_TRACING"] = "false"
