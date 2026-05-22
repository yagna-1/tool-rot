import asyncio
import json
import socket
from pathlib import Path

import mcp.types as types
import numpy as np
import pytest
from mcp import ClientSession
from mcp.client.sse import sse_client

from tool_rot.bench import run_eval_report
from tool_rot.config import Config
from tool_rot.config import load_config
from tool_rot.context_api import ContextAPI
from tool_rot.embedder import EMBED_DIM
from tool_rot.logger import TurnLogger
from tool_rot.proxy import ToolRotProxy
from tool_rot.router import Router
from tool_rot.schema import slim_tool_schema
from tool_rot.upstream import UpstreamConnection, UpstreamManager


class ConstantEmbedder:
    _mode = "constant"

    def fit(self, corpus):
        self.corpus = corpus

    def encode(self, texts):
        vectors = np.ones((len(texts), EMBED_DIM), dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def encode_one(self, text):
        return self.encode([text])[0]


class FakeSession:
    def __init__(self, tools):
        self.tools = tools
        self.calls = []
        self.resources = [
            types.Resource(uri="file:///demo.txt", name="demo.txt"),
        ]
        self.prompts = [
            types.Prompt(name="summarize", description="Summarize content"),
        ]

    async def list_tools(self):
        return types.ListToolsResult(tools=self.tools)

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"called {name}")]
        )

    async def list_resources(self):
        return types.ListResourcesResult(resources=self.resources)

    async def read_resource(self, uri):
        return types.ReadResourceResult(
            contents=[
                types.TextResourceContents(
                    uri=uri,
                    text="resource contents",
                    mimeType="text/plain",
                )
            ]
        )

    async def list_prompts(self):
        return types.ListPromptsResult(prompts=self.prompts)

    async def get_prompt(self, name, arguments):
        return types.GetPromptResult(description=f"prompt {name}", messages=[])


def make_upstream(tools_by_server):
    upstream = UpstreamManager()
    for server_name, tools in tools_by_server.items():
        upstream._connections[server_name] = UpstreamConnection(
            name=server_name,
            session=FakeSession(tools),
            tools=tools,
        )
        for tool in tools:
            upstream._register_tool(server_name, tool.name)
    return upstream


def test_config_loads_context_token_from_env_reference(tmp_path, monkeypatch):
    monkeypatch.setenv("TOOL_ROT_CONTEXT_TOKEN", "secret")
    config_path = tmp_path / "tool-rot.toml"
    config_path.write_text(
        """
[proxy]
context_api_token = "${TOOL_ROT_CONTEXT_TOKEN}"
"""
    )

    config = load_config(config_path)

    assert config.proxy.context_api_token == "secret"


@pytest.mark.asyncio
async def test_context_api_requires_bearer_token():
    api = ContextAPI(port=4748, on_query=lambda query: None, auth_token="secret")

    class Request:
        headers = {"Authorization": "Bearer wrong"}

    assert not api._authorized(Request())

    Request.headers = {"Authorization": "Bearer secret"}
    assert api._authorized(Request())


@pytest.mark.asyncio
async def test_turn_logger_redacts_query_preview_by_default(tmp_path):
    logger = TurnLogger(tmp_path / "session.jsonl")
    await logger.log_turn(
        query_preview="secret query",
        tools_total=0,
        tokens_total=0,
        injected=[],
        routing_ms=0,
    )

    record = json.loads((tmp_path / "session.jsonl").read_text())

    assert record["query_preview"] == ""


@pytest.mark.asyncio
async def test_proxy_filters_namespaced_tools_and_forwards_original_call(tmp_path):
    github_tool = types.Tool(
        name="archive_repository",
        description="Archive a GitHub repository",
        inputSchema={"type": "object", "properties": {"repository": {}}},
    )
    slack_tool = types.Tool(
        name="post_message",
        description="Post to Slack",
        inputSchema={"type": "object", "properties": {"channel": {}}},
    )
    upstream = make_upstream({"github": [github_tool], "slack": [slack_tool]})
    router = Router(ConstantEmbedder(), tmp_path, ranking_mode="hybrid")
    router.build(upstream.all_tools_as_dicts())
    cfg = Config()
    cfg.proxy.k = 1
    proxy = ToolRotProxy(
        cfg,
        upstream,
        router,
        TurnLogger(tmp_path / "session.jsonl"),
    )
    proxy.set_query("archive the repository")

    tools = await proxy._route_tools()
    result = await proxy._forward_call("github.archive_repository", {"repository": "x"})

    assert [tool.name for tool in tools] == ["github.archive_repository"]
    assert result.content[0].text == "called archive_repository"
    assert upstream._connections["github"].session.calls == [
        ("archive_repository", {"repository": "x"})
    ]


@pytest.mark.asyncio
async def test_proxy_passes_through_resources_and_prompts(tmp_path):
    tool = types.Tool(
        name="noop",
        description="No-op",
        inputSchema={"type": "object"},
    )
    upstream = make_upstream({"demo": [tool]})
    router = Router(ConstantEmbedder(), tmp_path, ranking_mode="hybrid")
    router.build(upstream.all_tools_as_dicts())
    proxy = ToolRotProxy(Config(), upstream, router, TurnLogger(tmp_path / "session.jsonl"))

    resources = await upstream.list_resources()
    resource_contents = await upstream.read_resource(resources[0].uri)
    prompts = await upstream.list_prompts()
    prompt = await upstream.get_prompt("demo.summarize", None)

    assert resources[0].name == "demo.txt"
    assert resource_contents[0].text == "resource contents"
    assert prompts[0].name == "demo.summarize"
    assert prompt.description == "prompt summarize"
    assert hasattr(proxy, "server")


@pytest.mark.asyncio
async def test_proxy_serves_tools_over_sse(tmp_path):
    tool = types.Tool(
        name="noop",
        description="No-op",
        inputSchema={"type": "object"},
    )
    upstream = make_upstream({"demo": [tool]})
    router = Router(ConstantEmbedder(), tmp_path, ranking_mode="hybrid")
    router.build(upstream.all_tools_as_dicts())
    proxy = ToolRotProxy(Config(), upstream, router, TurnLogger(tmp_path / "session.jsonl"))
    port = _unused_port()
    server_task = asyncio.create_task(proxy.run_sse(port))
    await asyncio.sleep(0.5)
    try:
        async with sse_client(f"http://127.0.0.1:{port}/sse") as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                assert [tool.name for tool in listed.tools] == ["demo.noop"]
    finally:
        server_task.cancel()
        await asyncio.gather(server_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_proxy_increases_effective_k_after_miss(tmp_path):
    cfg = Config()
    cfg.proxy.k = 1
    cfg.proxy.auto_tune_k = True
    cfg.proxy.max_k = 3
    tools = [
        types.Tool(name="one", description="first", inputSchema={"type": "object"}),
        types.Tool(name="two", description="second", inputSchema={"type": "object"}),
        types.Tool(name="three", description="third", inputSchema={"type": "object"}),
    ]
    upstream = make_upstream({"demo": tools})
    router = Router(ConstantEmbedder(), tmp_path, ranking_mode="semantic")
    router.build(upstream.all_tools_as_dicts())
    proxy = ToolRotProxy(cfg, upstream, router, TurnLogger(tmp_path / "session.jsonl"))

    await proxy._route_tools()
    await proxy._forward_call("demo.three", {})
    routed_after_miss = await proxy._route_tools()

    assert proxy.effective_k == 2
    assert len(routed_after_miss) == 2


@pytest.mark.asyncio
async def test_proxy_refreshes_tools_and_rebuilds_router(tmp_path):
    session = FakeSession(
        [
            types.Tool(
                name="old_tool",
                description="Old tool",
                inputSchema={"type": "object"},
            )
        ]
    )
    upstream = UpstreamManager()
    upstream._connections["demo"] = UpstreamConnection(
        name="demo",
        session=session,
        tools=list(session.tools),
    )
    upstream._register_tool("demo", "old_tool")
    router = Router(ConstantEmbedder(), tmp_path, ranking_mode="hybrid")
    router.build(upstream.all_tools_as_dicts())
    proxy = ToolRotProxy(Config(), upstream, router, TurnLogger(tmp_path / "session.jsonl"))

    session.tools = [
        types.Tool(
            name="new_tool",
            description="New tool",
            inputSchema={"type": "object"},
        )
    ]
    stats = await proxy.refresh_tools("demo")

    assert stats["tools_indexed"] == 1
    assert router.get_entry("demo.new_tool") is not None
    assert router.get_entry("demo.old_tool") is None


def test_eval_report_compares_baselines(tmp_path):
    tools_path = tmp_path / "tools.json"
    queries_path = tmp_path / "queries.jsonl"
    tools_path.write_text(
        json.dumps(
            [
                {
                    "server_name": "github",
                    "name": "archive_repository",
                    "description": "Archive a GitHub repository",
                    "inputSchema": {"type": "object", "properties": {"repository": {}}},
                },
                {
                    "server_name": "slack",
                    "name": "post_message",
                    "description": "Post a Slack message",
                    "inputSchema": {"type": "object", "properties": {"channel": {}}},
                },
            ]
        )
    )
    queries_path.write_text(
        json.dumps(
            {
                "query": "archive repository",
                    "correct_tool": "github.archive_repository",
            }
        )
        + "\n"
    )

    report = run_eval_report(tools_path, queries_path, k=1, cache_dir=tmp_path)

    assert set(report["strategies"]) == {"all_tools", "compression", "semantic", "hybrid"}
    assert report["strategies"]["all_tools"]["recall_at_k"] == "100.0%"
    assert "recommendation" in report


def test_slim_tool_schema_removes_nonessential_metadata():
    schema = {
        "name": "create_ticket",
        "title": "Create Ticket",
        "description": "Create a ticket",
        "icons": [{"src": "https://example.com/icon.png"}],
        "execution": {"taskSupport": "optional"},
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "title": "Ticket Title",
                    "description": "Ticket title",
                    "examples": ["Bug"],
                }
            },
            "required": ["title"],
            "$schema": "https://json-schema.org/draft/2020-12/schema",
        },
    }

    slim = slim_tool_schema(schema)

    assert "icons" not in slim
    assert "execution" not in slim
    assert "$schema" not in slim["inputSchema"]
    assert "examples" not in slim["inputSchema"]["properties"]["title"]
    assert slim["inputSchema"]["properties"]["title"] == {
        "type": "string",
        "description": "Ticket title",
    }


def _unused_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
