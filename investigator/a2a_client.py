"""Talking to any A2A agent: resolve its Agent Card, send one message, collect the task's artifacts."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import httpx
from a2a.client import ClientConfig, create_client
from a2a.helpers.proto_helpers import new_text_part
from a2a.types import Message, Role, SendMessageRequest
from google.protobuf.json_format import MessageToDict


@dataclass
class Reply:
    text: str = ""
    data: dict = field(default_factory=dict)
    state: str = ""
    task_id: str = ""


def _collect(reply: Reply, artifacts) -> None:
    for art in artifacts:
        for part in art.parts:
            if part.HasField("text"):
                reply.text += part.text
            elif part.HasField("data"):
                reply.data |= MessageToDict(part.data)


async def ask(agent: str, text: str, context_id: str | None = None, http: httpx.AsyncClient | None = None,
              timeout: float = 120) -> Reply:
    """`agent` = base URL (the card is fetched from /.well-known/agent-card.json) or an AgentCard."""
    own = http is None
    http = http or httpx.AsyncClient(timeout=timeout)
    try:
        client = await create_client(agent, ClientConfig(httpx_client=http, streaming=False))
        msg = Message(message_id=uuid.uuid4().hex, role=Role.ROLE_USER, parts=[new_text_part(text)],
                      context_id=context_id or uuid.uuid4().hex)
        reply = Reply()
        async for ev in client.send_message(SendMessageRequest(message=msg)):
            if ev.HasField("task"):
                reply.task_id, reply.state = ev.task.id, ev.task.status.state
                reply.text, reply.data = "", {}
                _collect(reply, ev.task.artifacts)
            elif ev.HasField("artifact_update"):
                _collect(reply, [ev.artifact_update.artifact])
            elif ev.HasField("status_update"):
                reply.state = ev.status_update.status.state
            elif ev.HasField("message"):
                reply.text += "".join(p.text for p in ev.message.parts if p.HasField("text"))
        return reply
    finally:
        if own:
            await http.aclose()
