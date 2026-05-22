"""
tests/test_router.py
Unit tests for the routing engine.
Run with: pytest tests/ -v
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from tool_rot.embedder import Embedder, EMBED_DIM
from tool_rot.bench import run_benchmark
from tool_rot.router import Router, ToolEntry


SAMPLE_TOOLS = [
    {
        "server_name": "filesystem",
        "name": "read_file",
        "description": "Read the contents of a file from disk.",
        "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
    {
        "server_name": "github",
        "name": "create_pull_request",
        "description": "Create a pull request in a GitHub repository.",
        "inputSchema": {
            "type": "object",
            "properties": {"repo": {"type": "string"}, "title": {"type": "string"}},
        },
    },
    {
        "server_name": "slack",
        "name": "post_message",
        "description": "Post a message to a Slack channel.",
        "inputSchema": {
            "type": "object",
            "properties": {"channel": {"type": "string"}, "text": {"type": "string"}},
        },
    },
    {
        "server_name": "jira",
        "name": "get_ticket",
        "description": "Fetch a Jira issue by key with description and status.",
        "inputSchema": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
        },
    },
    {
        "server_name": "database",
        "name": "query",
        "description": "Execute a SQL SELECT query against the database.",
        "inputSchema": {
            "type": "object",
            "properties": {"sql": {"type": "string"}},
        },
    },
    {
        "server_name": "calendar",
        "name": "create_event",
        "description": "Create a calendar event with title, start, and attendees.",
        "inputSchema": {
            "type": "object",
            "properties": {"title": {"type": "string"}, "start": {"type": "string"}},
        },
    },
]


@pytest.fixture
def cache_dir(tmp_path):
    return tmp_path / ".tool-rot"


@pytest.fixture
def embedder(cache_dir):
    e = Embedder(cache_dir, model_name="tfidf")
    e.setup()
    return e


@pytest.fixture
def router(embedder, cache_dir):
    r = Router(embedder, cache_dir)
    r.build(SAMPLE_TOOLS)
    return r


class TestEmbedder:
    def test_setup_returns_mode(self, cache_dir):
        e = Embedder(cache_dir, model_name="tfidf")
        mode = e.setup()
        assert mode == "tfidf"

    def test_encode_returns_correct_shape(self, embedder):
        texts = ["hello world", "create a pull request", "query the database"]
        vecs = embedder.encode(texts)
        assert vecs.shape == (3, EMBED_DIM)
        assert vecs.dtype == np.float32

    def test_encode_single(self, embedder):
        vec = embedder.encode_one("post to slack")
        assert vec.shape == (EMBED_DIM,)

    def test_vectors_are_normalised(self, embedder):
        vecs = embedder.encode(["test sentence"])
        norms = np.linalg.norm(vecs, axis=1)
        assert abs(norms[0] - 1.0) < 1e-5

    def test_empty_input(self, embedder):
        result = embedder.encode([])
        assert result.shape == (0, EMBED_DIM)

    def test_similar_texts_closer_than_dissimilar(self, embedder):
        """Semantic similarity check: file ops should be closer to each other."""
        vecs = embedder.encode([
            "read a file from disk",
            "write content to a file",
            "create a calendar event",
        ])
        sim_file = float(np.dot(vecs[0], vecs[1]))
        sim_cross = float(np.dot(vecs[0], vecs[2]))
        assert sim_file > sim_cross, (
            f"Expected file ops to be more similar: {sim_file:.3f} vs {sim_cross:.3f}"
        )


class TestRouter:
    def test_build_indexes_all_tools(self, router):
        assert len(router.all_entries) == len(SAMPLE_TOOLS)

    def test_total_tokens_positive(self, router):
        assert router.total_tokens > 0

    def test_route_returns_k_results(self, router):
        entries, ms = router.route("post a message to slack", k=2)
        assert len(entries) == 2
        assert ms >= 0

    def test_route_returns_at_most_n_tools(self, router):
        entries, _ = router.route("do something", k=10)
        assert len(entries) == len(SAMPLE_TOOLS)

    def test_route_finds_slack_for_slack_query(self, router):
        entries, _ = router.route("send a message to the team on Slack", k=2)
        names = [e.tool_name for e in entries]
        assert "post_message" in names, f"Expected post_message in {names}"

    def test_route_finds_github_for_pr_query(self, router):
        entries, _ = router.route("open a pull request for my branch", k=2)
        names = [e.tool_name for e in entries]
        assert "create_pull_request" in names, f"Expected create_pull_request in {names}"

    def test_route_finds_db_for_sql_query(self, router):
        entries, _ = router.route("run a SQL SELECT query", k=2)
        names = [e.tool_name for e in entries]
        assert "query" in names, f"Expected query in {names}"

    def test_route_finds_calendar_for_meeting(self, router, embedder):
        if embedder._mode == "tfidf":
            pytest.skip("Semantic synonym test requires ONNX embedder")
        entries, _ = router.route("schedule a meeting for tomorrow", k=2)
        names = [e.tool_name for e in entries]
        assert "create_event" in names, f"Expected create_event in {names}"

    def test_route_finds_jira_for_ticket(self, router):
        entries, _ = router.route("get the Jira issue details", k=2)
        names = [e.tool_name for e in entries]
        assert "get_ticket" in names, f"Expected get_ticket in {names}"

    def test_route_finds_filesystem_for_file(self, router):
        entries, _ = router.route("read the config file", k=2)
        names = [e.tool_name for e in entries]
        assert "read_file" in names, f"Expected read_file in {names}"

    def test_get_entry_by_name(self, router):
        entry = router.get_entry("post_message")
        assert entry is not None
        assert entry.server_name == "slack"

    def test_get_entry_by_full_name(self, router):
        entry = router.get_entry("slack.post_message")
        assert entry is not None

    def test_entry_estimated_tokens_positive(self, router):
        for e in router.all_entries:
            assert e.estimated_tokens() > 0

    def test_index_save_and_load(self, router, embedder, cache_dir):
        router.save()
        router2 = Router(embedder, cache_dir)
        loaded = router2.load()
        assert loaded
        assert len(router2.all_entries) == len(SAMPLE_TOOLS)

    def test_accuracy_tracking(self, router):
        router.record_hit("post_message", {"post_message", "read_file"})
        router.record_hit("get_ticket", {"post_message", "read_file"})
        acc = router.accuracy()
        assert acc == 50.0

    def test_accuracy_none_when_no_calls(self, router):
        assert router.accuracy() is None

    def test_default_k_fallback(self, router):
        entries = router.get_default_k(3)
        assert len(entries) == 3


class TestToolEntry:
    def test_schema_text_includes_name_and_description(self):
        entry = ToolEntry(
            vector_id=0,
            server_name="test",
            tool_name="my_tool",
            full_name="test::my_tool",
            description="Does something useful",
            input_schema={"properties": {"param1": {}, "param2": {}}},
            raw_schema_json='{"name":"my_tool"}',
        )
        text = entry.schema_text()
        assert "my_tool" in text
        assert "Does something useful" in text
        assert "param1" in text

    def test_estimated_tokens_scales_with_json_size(self):
        small = ToolEntry(0, "s", "t", "s::t", "short", {}, '{"x":1}')
        large = ToolEntry(1, "s", "t2", "s::t2", "a" * 500, {}, '{"x":' + "a" * 1000 + '}')
        assert large.estimated_tokens() > small.estimated_tokens()


class TestBenchmark:
    def test_benchmark_runs_on_fixtures(self):
        """Full benchmark smoke test against the shipped fixtures."""
        fixture_dir = Path(__file__).parent.parent / "fixtures"
        tools_path = fixture_dir / "benchmark_tools.json"
        queries_path = fixture_dir / "benchmark_queries.jsonl"

        if not tools_path.exists() or not queries_path.exists():
            pytest.skip("Fixture files not found")

        with tempfile.TemporaryDirectory() as tmp:
            result = run_benchmark(
                tools_path,
                queries_path,
                k=3,
                cache_dir=Path(tmp),
            )

        assert result.queries_tested >= 98
        assert result.k == 3
        assert result.recall_at_k > 75
        assert result.avg_reduction_pct > 50
        assert result.avg_routing_ms < 500
        assert result.total_tokens_saved > 0

        print(f"\nBenchmark results:")
        print(f"  Recall@3:        {result.recall_at_k:.1f}%")
        print(f"  Token reduction: {result.avg_reduction_pct:.1f}%")
        print(f"  Avg routing ms:  {result.avg_routing_ms:.1f}ms")
        print(f"  Index build ms:  {result.index_build_ms:.0f}ms")
        print(f"  Embedder mode:   {result.embedder_mode}")
