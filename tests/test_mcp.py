"""The MCP server through a real MCP client session (in memory): discovery, tools, resources, prompts, errors.
No Qdrant and no LLM: search_docs and investigate are only listed, not called."""
import asyncio
import json

from mcp.shared.memory import create_connected_server_and_client_session

from investigator.mcp_server import mcp


def run(coro_fn):
    async def go():
        async with create_connected_server_and_client_session(mcp) as client:
            return await coro_fn(client)
    return asyncio.run(go())


def test_discovery_lists_the_three_primitives():
    async def f(c):
        tools = {t.name for t in (await c.list_tools()).tools}
        templates = {t.uriTemplate for t in (await c.list_resource_templates()).resourceTemplates}
        resources = {str(r.uri) for r in (await c.list_resources()).resources}
        prompts = {p.name for p in (await c.list_prompts()).prompts}
        return tools, templates, resources, prompts
    tools, templates, resources, prompts = run(f)
    assert tools == {"search_docs", "query_graph", "get_incident", "investigate"}
    assert {"incident://{incident_id}", "service://{name}", "runbook://{runbook_id}"} <= templates
    assert "catalog://services" in resources
    assert prompts == {"triage"}


def test_tool_schema_comes_from_the_signature_and_docstring():
    async def f(c):
        return {t.name: t for t in (await c.list_tools()).tools}
    t = run(f)["search_docs"]
    assert t.inputSchema["required"] == ["query"] and "k" in t.inputSchema["properties"]
    assert "Hybrid search" in t.description


def test_query_graph_returns_both_directions():
    async def f(c):
        return await c.call_tool("query_graph", {"service": "auth-service"})
    r = run(f)
    data = r.structuredContent if r.structuredContent else json.loads(r.content[0].text)
    data = data.get("result", data)
    assert "session-cache" in data["depends_on"]
    assert "api-gateway" in data["depended_on_by"]


def test_errors_come_back_as_tool_errors_not_crashes():
    async def f(c):
        return (await c.call_tool("query_graph", {"service": "payments"}),
                await c.call_tool("get_incident", {"incident_id": "../../config"}))
    bad_service, traversal = run(f)
    assert bad_service.isError and "did you mean" in bad_service.content[0].text
    assert traversal.isError


def test_resources_and_prompt():
    async def f(c):
        pm = await c.read_resource("incident://PM-2025-001")
        svc = await c.read_resource("service://api-gateway")
        p = await c.get_prompt("triage", {"symptoms": "checkout 504s", "service": "checkout-service"})
        return pm, svc, p
    pm, svc, p = run(f)
    assert "PM-2025-001" in pm.contents[0].text
    assert "api-gateway" in svc.contents[0].text
    assert "checkout 504s" in p.messages[0].content.text and "query_graph" in p.messages[0].content.text
