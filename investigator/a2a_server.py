"""The investigator as an A2A agent: other agents discover it by its Agent Card and send it tasks.

    python -m investigator.a2a_server --port 8010                      # guardrails on
    python -m investigator.a2a_server --port 8010 --no-guarded --redteam   # attack target (red-team plants)

    GET  /.well-known/agent-card.json      who I am, what I can do (skills), how to talk to me
    POST /                                 JSON-RPC: SendMessage, GetTask, CancelTask ...

MCP is agent -> tool (the caller decides how to use a tool). A2A is agent -> agent: the caller sends a task
in natural language and the remote agent, with its own model and tools, decides how to do it and answers with
a Task (status + artifacts). Here every task returns two artifacts: the answer as text, and a data part with the
citations, the guardrail log and the cost.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable

import typer
from a2a.helpers.proto_helpers import new_data_part, new_task_from_user_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentProvider, AgentSkill

VERSION = "0.9.0"


def agent_card(base_url: str) -> AgentCard:
    return AgentCard(
        name="Pagare Incident Investigator",
        description="On-call copilot for Pagare's ~50 services: answers from runbooks, postmortems, ADRs and the "
                    "dependency graph, with citations. Read-only: it proposes, never executes.",
        version=VERSION,
        provider=AgentProvider(organization="incident-investigator (portfolio project)",
                               url="https://github.com/Nery37/incident-investigator"),
        supported_interfaces=[AgentInterface(url=base_url, protocol_binding="JSONRPC", protocol_version="1.0")],
        capabilities=AgentCapabilities(streaming=True),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain", "application/json"],
        skills=[
            AgentSkill(id="investigate", name="Investigate an incident or question",
                       description="Root-cause questions, dependencies, past incidents, runbook steps, incident "
                                   "statistics. Answers cite document ids.",
                       tags=["incident", "sre", "rag", "root-cause"],
                       examples=["Why did checkout-service time out on 2025-10-14?",
                                 "Which services are affected if payments-db goes down?",
                                 "Which months had the most SEV1 incidents?"]),
        ],
    )


class InvestigatorExecutor(AgentExecutor):
    """Bridges A2A tasks to `service.investigate` (sync, LLM calls) in a worker thread."""

    def __init__(self, guarded: bool = True, redteam: bool = False, run: Callable[..., dict] | None = None):
        from investigator.service import investigate
        self.guarded, self.redteam, self.run = guarded, redteam, run or investigate

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task or new_task_from_user_message(context.message)
        if not context.current_task:
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.start_work()
        question = context.get_user_input().strip()
        if not question:
            await updater.failed(updater.new_agent_message([new_text_part("Send the question as a text part.")]))
            return
        out = await asyncio.to_thread(self.run, question, guarded=self.guarded, redteam=self.redteam)
        meta = {k: out.get(k) for k in ("citations", "guard", "blocked", "usd", "seconds")}
        await updater.add_artifact([new_text_part(out["answer"])], name="answer")
        await updater.add_artifact([new_data_part(meta)], name="investigation-metadata")
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError("investigations are short; cancel is not supported")


def build_app(base_url: str = "http://localhost:8010/", guarded: bool = True, redteam: bool = False,
              run: Callable[..., dict] | None = None, app=None):
    """Mounts the A2A routes on a FastAPI app (a new one, or the API's in phase 10)."""
    from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
    from a2a.server.routes.fastapi_routes import add_a2a_routes_to_fastapi
    from fastapi import FastAPI

    card = agent_card(base_url)
    handler = DefaultRequestHandler(agent_executor=InvestigatorExecutor(guarded, redteam, run),
                                    task_store=InMemoryTaskStore(), agent_card=card)
    app = app or FastAPI(title="incident-investigator A2A")
    add_a2a_routes_to_fastapi(app, agent_card_routes=create_agent_card_routes(card),
                              jsonrpc_routes=create_jsonrpc_routes(handler, rpc_url="/"))
    return app


def main(port: int = 8010, host: str = "127.0.0.1", guarded: bool = True, redteam: bool = False) -> None:
    import uvicorn

    from investigator.mcp_server import preload_native_modules
    preload_native_modules()
    app = build_app(f"http://{host}:{port}/", guarded=guarded, redteam=redteam)
    print(f"A2A investigator on http://{host}:{port}  guarded={guarded} redteam={redteam}")
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    typer.run(main)
