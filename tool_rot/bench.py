"""
tool_rot/bench.py
Benchmark runner.
Tests routing accuracy (Recall@K) and token reduction against
the reference fixture or a custom tool set.
"""
from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .config import RoutingConfig
from .embedder import Embedder
from .router import Router
from .schema import slim_tool_schema


@dataclass
class QueryResult:
    query: str
    correct_tool: str
    routed_tools: list[str]
    routing_ms: float
    hit: bool
    tokens_saved: int
    tokens_total: int


@dataclass
class BenchmarkResult:
    queries_tested: int
    k: int
    recall_at_k: float
    avg_reduction_pct: float
    avg_routing_ms: float
    total_tokens_saved: int
    total_tokens_possible: int
    embedder_mode: str
    index_build_ms: float
    query_results: list[QueryResult] = field(default_factory=list)

    def as_dict(self, include_queries: bool = True) -> dict:
        d = {
            "queries_tested": self.queries_tested,
            "k": self.k,
            "recall_at_k": f"{self.recall_at_k:.1f}%",
            "avg_token_reduction": f"{self.avg_reduction_pct:.1f}%",
            "avg_routing_ms": round(self.avg_routing_ms, 2),
            "total_tokens_saved": self.total_tokens_saved,
            "total_tokens_possible": self.total_tokens_possible,
            "embedder_mode": self.embedder_mode,
            "index_build_ms": round(self.index_build_ms, 1),
        }
        if include_queries:
            d["breakdown"] = [
                {
                    "query": r.query[:80],
                    "correct_tool": r.correct_tool,
                    "routed_to": r.routed_tools,
                    "hit": r.hit,
                    "tokens_saved": r.tokens_saved,
                    "routing_ms": round(r.routing_ms, 2),
                }
                for r in self.query_results
            ]
        return d


def run_benchmark(
    tools_path: Path,
    queries_path: Path,
    k: int = 3,
    cache_dir: Optional[Path] = None,
    routing_config: Optional[RoutingConfig] = None,
) -> BenchmarkResult:
    """
    Run the full benchmark suite.

    tools_path:   JSON file with list of tool dicts
    queries_path: JSONL file, each line: {"query": "...", "correct_tool": "..."}
    k:            Number of tools to route per turn
    """
    if cache_dir is None:
        cache_dir = Path(tempfile.mkdtemp())
    if routing_config is None:
        routing_config = RoutingConfig(cache_dir=str(cache_dir))

    with open(tools_path) as f:
        tool_dicts = json.load(f)

    queries = []
    with open(queries_path) as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))

    embedder = Embedder(cache_dir, model_name=routing_config.embedder)
    embedder_mode = embedder.setup()

    router = Router(
        embedder,
        cache_dir,
        index_type=routing_config.index_type,
        ranking_mode=routing_config.ranking_mode,
    )

    t_build = time.monotonic()
    build_stats = router.build(tool_dicts)
    build_ms = (time.monotonic() - t_build) * 1000

    total_tokens = router.total_tokens
    tools_count = len(tool_dicts)

    results: list[QueryResult] = []
    for q in queries:
        query = q["query"]
        correct = q.get("correct_tool", "")

        routed_entries, routing_ms = router.route(query, k)
        routed_names = [e.full_name for e in routed_entries]
        routed_bare_names = [e.tool_name for e in routed_entries]

        bare_correct = correct.replace("::", ".", 1).split(".", 1)[-1]
        hit = bare_correct in routed_bare_names or correct in routed_names

        tokens_injected = sum(e.estimated_tokens() for e in routed_entries)
        tokens_saved = max(0, total_tokens - tokens_injected)

        results.append(
            QueryResult(
                query=query,
                correct_tool=correct,
                routed_tools=routed_names,
                routing_ms=routing_ms,
                hit=hit,
                tokens_saved=tokens_saved,
                tokens_total=total_tokens,
            )
        )

    hits = sum(1 for r in results if r.hit)
    recall = hits / max(1, len(results)) * 100
    avg_reduction = (
        sum(r.tokens_saved / max(1, r.tokens_total) for r in results)
        / max(1, len(results))
        * 100
    )
    avg_routing_ms = sum(r.routing_ms for r in results) / max(1, len(results))
    total_saved = sum(r.tokens_saved for r in results)
    total_possible = sum(r.tokens_total for r in results)

    return BenchmarkResult(
        queries_tested=len(results),
        k=k,
        recall_at_k=recall,
        avg_reduction_pct=avg_reduction,
        avg_routing_ms=avg_routing_ms,
        total_tokens_saved=total_saved,
        total_tokens_possible=total_possible,
        embedder_mode=embedder_mode,
        index_build_ms=build_ms,
        query_results=results,
    )


def run_eval_report(
    tools_path: Path,
    queries_path: Path,
    k: int = 3,
    cache_dir: Optional[Path] = None,
    routing_config: Optional[RoutingConfig] = None,
) -> dict:
    """Compare routing against all-tools and schema-compression baselines."""
    if cache_dir is None:
        cache_dir = Path(tempfile.mkdtemp())
    if routing_config is None:
        routing_config = RoutingConfig(cache_dir=str(cache_dir), embedder="tfidf")

    with open(tools_path) as f:
        tool_dicts = json.load(f)
    queries = []
    with open(queries_path) as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))

    total_tokens = _estimate_tool_tokens(tool_dicts)
    compressed_tokens = _estimate_tool_tokens(
        [
            slim_tool_schema(
                {
                    "name": tool.get("name"),
                    "description": tool.get("description", ""),
                    "inputSchema": tool.get("inputSchema", {}),
                }
            )
            for tool in tool_dicts
        ]
    )
    total_possible = total_tokens * max(1, len(queries))

    semantic_config = RoutingConfig(
        embedder=routing_config.embedder,
        index_type=routing_config.index_type,
        ranking_mode="semantic",
        cache_dir=str(cache_dir / "semantic"),
    )
    hybrid_config = RoutingConfig(
        embedder=routing_config.embedder,
        index_type=routing_config.index_type,
        ranking_mode="hybrid",
        cache_dir=str(cache_dir / "hybrid"),
    )
    semantic = run_benchmark(
        tools_path,
        queries_path,
        k=k,
        cache_dir=cache_dir / "semantic",
        routing_config=semantic_config,
    )
    hybrid = run_benchmark(
        tools_path,
        queries_path,
        k=k,
        cache_dir=cache_dir / "hybrid",
        routing_config=hybrid_config,
    )

    return {
        "queries_tested": len(queries),
        "tools_total": len(tool_dicts),
        "k": k,
        "strategies": {
            "all_tools": {
                "recall_at_k": "100.0%",
                "avg_token_reduction": "0.0%",
                "total_tokens_sent": total_possible,
            },
            "compression": {
                "recall_at_k": "100.0%",
                "avg_token_reduction": _format_pct(
                    1 - compressed_tokens / max(1, total_tokens)
                ),
                "total_tokens_sent": compressed_tokens * max(1, len(queries)),
            },
            "semantic": semantic.as_dict(include_queries=False),
            "hybrid": hybrid.as_dict(include_queries=False),
        },
        "recommendation": _recommend_strategy(semantic, hybrid),
    }


def _estimate_tool_tokens(tool_dicts: list[dict]) -> int:
    return sum(
        max(
            1,
            len(
                json.dumps(
                    {
                        "name": tool.get("name"),
                        "description": tool.get("description", ""),
                        "inputSchema": tool.get("inputSchema", {}),
                    },
                    separators=(",", ":"),
                )
            )
            // 4,
        )
        for tool in tool_dicts
    )


def _format_pct(value: float) -> str:
    return f"{max(0.0, value) * 100:.1f}%"


def _recommend_strategy(semantic: BenchmarkResult, hybrid: BenchmarkResult) -> str:
    if hybrid.recall_at_k >= semantic.recall_at_k:
        return "hybrid"
    return "semantic"
