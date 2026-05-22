import io
import json
from pathlib import Path

import mcp.types as types
import numpy as np
from click.testing import CliRunner

from tool_rot.cli import cli
from tool_rot.embedder import EMBED_DIM
from tool_rot.router import Router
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


def test_hook_posts_latest_user_query(monkeypatch):
    from tool_rot import hook

    payload = {
        "conversation": [
            {"role": "user", "content": "old request"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "route this query"},
        ]
    }
    captured = {}

    def fake_urlopen(request, timeout):
        captured["timeout"] = timeout
        captured["body"] = json.loads(request.data.decode())

        class Response:
            def close(self):
                pass

        return Response()

    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    monkeypatch.setattr(hook.urllib.request, "urlopen", fake_urlopen)

    try:
        hook.main()
    except SystemExit as exc:
        assert exc.code == 0

    assert captured["body"] == {"query": "route this query"}
    assert captured["timeout"] <= 0.5


def test_hook_adds_context_token_header(monkeypatch):
    from tool_rot import hook

    monkeypatch.setenv("TOOL_ROT_CONTEXT_TOKEN", "secret-token")

    assert hook._headers()["Authorization"] == "Bearer secret-token"


def test_upstream_returns_namespaced_tools_for_duplicate_names():
    manager = UpstreamManager()
    manager._connections = {
        "github": UpstreamConnection(
            name="github",
            session=None,
            tools=[
                types.Tool(
                    name="search",
                    description="Search GitHub repositories",
                    inputSchema={"type": "object"},
                )
            ],
        ),
        "linear": UpstreamConnection(
            name="linear",
            session=None,
            tools=[
                types.Tool(
                    name="search",
                    description="Search Linear issues",
                    inputSchema={"type": "object"},
                )
            ],
        ),
    }
    manager._tool_server_map = {
        "github.search": "github",
        "linear.search": "linear",
    }

    github_tool = manager.get_tool_object("github.search")
    linear_tool = manager.get_tool_object("linear.search")

    assert github_tool.name == "github.search"
    assert linear_tool.name == "linear.search"
    assert github_tool.description == "Search GitHub repositories"
    assert linear_tool.description == "Search Linear issues"


def test_router_hybrid_search_uses_names_and_schema_keywords(tmp_path):
    router = Router(ConstantEmbedder(), tmp_path, ranking_mode="hybrid")
    router.build(
        [
            {
                "server_name": "generic",
                "name": "do_action",
                "description": "Run an operation",
                "inputSchema": {"type": "object", "properties": {"value": {}}},
            },
            {
                "server_name": "github",
                "name": "archive_repository",
                "description": "Run an operation",
                "inputSchema": {"type": "object", "properties": {"repository": {}}},
            },
        ]
    )

    entries, _ = router.route("archive the repository", k=1)

    assert [entry.full_name for entry in entries] == ["github.archive_repository"]


def test_status_suggests_higher_k_after_routing_misses(tmp_path):
    from tool_rot.cli import compute_status_stats

    session_log = tmp_path / "session.jsonl"
    records = [
        {
            "event": "turn",
            "session_id": "abc123",
            "tools_total": 10,
            "tools_injected": 3,
            "tokens_total": 1000,
            "tokens_saved": 700,
            "routing_ms": 2,
        },
        {
            "event": "tool_call",
            "routing_hit": False,
            "k": 3,
            "suggested_k": 4,
        },
    ]
    session_log.write_text("\n".join(json.dumps(record) for record in records))

    stats = compute_status_stats(session_log)

    assert stats["routing_accuracy"] == "0.0%"
    assert stats["suggested_k"] == 4


def test_init_cursor_writes_one_line_integration_files():
    runner = CliRunner()

    with runner.isolated_filesystem():
        result = runner.invoke(cli, ["init", "cursor", "--filesystem", "."])

        config = Path("tool-rot.toml").read_text()
        cursor = json.loads(Path(".cursor/mcp.json").read_text())

    assert result.exit_code == 0
    assert 'embedder = "tfidf"' in config
    assert cursor["mcpServers"]["tool-rot"]["command"] == "tool-rot"
    assert cursor["mcpServers"]["tool-rot"]["args"] == [
        "serve",
        "--config",
        "tool-rot.toml",
    ]
