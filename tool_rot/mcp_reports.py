"""
Reproducible savings reports against official open-source MCP servers.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .schema import slim_tool_schema

TOKEN_ESTIMATOR = "len(minified_json) // 4"


@dataclass(frozen=True)
class ServerSpec:
    slug: str
    label: str
    version: str
    name: str
    command: str
    args: list[str]
    always_inject: list[str]
    direct_call: tuple[str, dict[str, Any]]
    routed_call: tuple[str, dict[str, Any]]
    env: dict[str, str] | None = None
    k: int = 2


def estimate_tokens(obj: Any) -> int:
    return max(1, len(json.dumps(obj, separators=(",", ":"), default=str)) // 4)


def tool_to_dict(tool) -> dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description or "",
        "inputSchema": tool.inputSchema or {},
        "outputSchema": getattr(tool, "outputSchema", None),
    }


async def generate_official_mcp_reports(
    output_dir: Path,
    selected_servers: list[str] | None = None,
    include_combined: bool = True,
) -> list[dict[str, Any]]:
    """Generate savings reports for official MCP npm packages."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        specs = _official_specs(root)
        if selected_servers:
            selected = set(selected_servers)
            specs = [spec for spec in specs if spec.slug in selected]
        summary = []
        for spec in specs:
            path, report = await _measure_one(root, output_dir, spec)
            summary.append(_summary_row(path, report))
        if include_combined and len(specs) > 1:
            path, report = await _measure_combined(root, output_dir, specs)
            summary.append(_summary_row(path, report))
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary


def _official_specs(root: Path) -> list[ServerSpec]:
    fs_root = root / "fs-root"
    fs_root.mkdir(exist_ok=True)
    sample = fs_root / "sample.txt"
    sample.write_text("hello from filesystem MCP\n")
    memory_path = root / "memory.json"

    return [
        ServerSpec(
            slug="filesystem",
            label="@modelcontextprotocol/server-filesystem",
            version="2026.1.14",
            name="filesystem",
            command="npx",
            args=["-y", "@modelcontextprotocol/server-filesystem", str(fs_root)],
            always_inject=["filesystem.read_file", "filesystem.list_directory"],
            direct_call=("read_file", {"path": str(sample.resolve())}),
            routed_call=("filesystem.read_file", {"path": str(sample.resolve())}),
        ),
        ServerSpec(
            slug="memory",
            label="@modelcontextprotocol/server-memory",
            version="2026.1.26",
            name="memory",
            command="npx",
            args=["-y", "@modelcontextprotocol/server-memory"],
            env={"MEMORY_FILE_PATH": str(memory_path)},
            always_inject=["memory.create_entities"],
            direct_call=(
                "create_entities",
                {
                    "entities": [
                        {
                            "name": "tool-rot",
                            "entityType": "project",
                            "observations": ["routes MCP tools"],
                        }
                    ]
                },
            ),
            routed_call=(
                "memory.create_entities",
                {
                    "entities": [
                        {
                            "name": "tool-rot",
                            "entityType": "project",
                            "observations": ["routes MCP tools"],
                        }
                    ]
                },
            ),
        ),
        ServerSpec(
            slug="sequential-thinking",
            label="@modelcontextprotocol/server-sequential-thinking",
            version="2025.12.18",
            name="sequential",
            command="npx",
            args=["-y", "@modelcontextprotocol/server-sequential-thinking"],
            always_inject=["sequential.sequentialthinking"],
            direct_call=(
                "sequentialthinking",
                {
                    "thought": "Smoke test thought",
                    "nextThoughtNeeded": False,
                    "thoughtNumber": 1,
                    "totalThoughts": 1,
                },
            ),
            routed_call=(
                "sequential.sequentialthinking",
                {
                    "thought": "Smoke test thought",
                    "nextThoughtNeeded": False,
                    "thoughtNumber": 1,
                    "totalThoughts": 1,
                },
            ),
        ),
        ServerSpec(
            slug="everything",
            label="@modelcontextprotocol/server-everything",
            version="2026.1.26",
            name="everything",
            command="npx",
            args=["-y", "@modelcontextprotocol/server-everything"],
            always_inject=["everything.echo"],
            direct_call=("echo", {"message": "hello"}),
            routed_call=("everything.echo", {"message": "hello"}),
        ),
    ]


async def _measure_one(
    root: Path,
    output_dir: Path,
    spec: ServerSpec,
) -> tuple[Path, dict[str, Any]]:
    direct_params = _stdio_params(spec.command, spec.args, spec.env)
    direct_tools, direct_call = await _list_and_call(
        direct_params, spec.direct_call[0], spec.direct_call[1]
    )

    config = root / f"{spec.slug}.toml"
    _write_config(config, root / spec.slug, [spec], spec.always_inject, spec.k)
    routed_params = _stdio_params(
        sys.executable,
        ["-m", "tool_rot", "serve", "--config", str(config)],
        None,
    )
    routed_tools, routed_call = await _list_and_call(
        routed_params, spec.routed_call[0], spec.routed_call[1]
    )

    report = _summarize(
        spec.label,
        direct_tools,
        routed_tools,
        {
            "direct_tool": spec.direct_call[0],
            "tool_rot_tool": spec.routed_call[0],
            "direct_result_preview": direct_call[:2],
            "tool_rot_result_preview": routed_call[:2],
        },
    )
    report["mcp_server_version"] = spec.version
    report["tool_rot_config"] = {"k": spec.k, "always_inject": spec.always_inject}
    out = output_dir / f"{spec.slug}-mcp-savings.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    return out, report


async def _measure_combined(
    root: Path,
    output_dir: Path,
    specs: list[ServerSpec],
) -> tuple[Path, dict[str, Any]]:
    direct_tools = []
    for spec in specs:
        tools = await _list_tools(_stdio_params(spec.command, spec.args, spec.env))
        for tool in tools:
            tool["name"] = f"{spec.name}.{tool['name']}"
        direct_tools.extend(tools)

    config = root / "combined.toml"
    always_inject = [tool for spec in specs for tool in spec.always_inject]
    _write_config(config, root / "combined", specs, always_inject, 3)
    routed_params = _stdio_params(
        sys.executable,
        ["-m", "tool_rot", "serve", "--config", str(config)],
        None,
    )
    routed_tools = await _list_tools(routed_params)
    report = _summarize("combined official MCP stack", direct_tools, routed_tools)
    report["mcp_servers"] = [spec.label for spec in specs]
    report["tool_rot_config"] = {"k": 3, "always_inject": always_inject}
    out = output_dir / "combined-official-mcps-savings.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    return out, report


async def _list_tools(params: StdioServerParameters) -> list[dict[str, Any]]:
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            return [tool_to_dict(tool) for tool in listed.tools]


async def _list_and_call(
    params: StdioServerParameters,
    tool_name: str,
    arguments: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            result = await session.call_tool(tool_name, arguments)
            texts = [getattr(item, "text", "") for item in result.content]
            return [tool_to_dict(tool) for tool in listed.tools], texts


def _summarize(
    server_label: str,
    direct_tools: list[dict[str, Any]],
    routed_tools: list[dict[str, Any]],
    tool_call: dict[str, Any] | None = None,
) -> dict[str, Any]:
    direct_tokens = sum(estimate_tokens(tool) for tool in direct_tools)
    slim_tokens = sum(estimate_tokens(slim_tool_schema(tool)) for tool in direct_tools)
    routed_tokens = sum(estimate_tokens(tool) for tool in routed_tools)
    return {
        "scenario": "tools/list schema payload estimate for one turn",
        "token_estimator": TOKEN_ESTIMATOR,
        "mcp_server": server_label,
        "direct_mcp": {
            "tools_returned": len(direct_tools),
            "estimated_schema_tokens": direct_tokens,
            "tool_names": [tool["name"] for tool in direct_tools],
        },
        "schema_slimming_only_all_tools": {
            "tools_returned": len(direct_tools),
            "estimated_schema_tokens": slim_tokens,
            "token_reduction_vs_direct_pct": _reduction_pct(direct_tokens, slim_tokens),
        },
        "tool_rot": {
            "tools_returned": len(routed_tools),
            "estimated_schema_tokens": routed_tokens,
            "tool_names": [tool["name"] for tool in routed_tools],
        },
        "savings": {
            "tokens_saved_vs_direct_mcp": direct_tokens - routed_tokens,
            "token_reduction_vs_direct_mcp_pct": _reduction_pct(
                direct_tokens, routed_tokens
            ),
            "tokens_saved_vs_slimming_only": slim_tokens - routed_tokens,
            "token_reduction_vs_slimming_only_pct": _reduction_pct(
                slim_tokens, routed_tokens
            ),
        },
        "smoke_call": tool_call,
    }


def _summary_row(path: Path, report: dict[str, Any]) -> dict[str, Any]:
    return {
        "path": str(path),
        **report["savings"],
        "direct_tools": report["direct_mcp"]["tools_returned"],
        "tool_rot_tools": report["tool_rot"]["tools_returned"],
    }


def _write_config(
    path: Path,
    root: Path,
    specs: list[ServerSpec],
    always_inject: list[str],
    k: int,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    server_blocks = "\n".join(_server_block(spec) for spec in specs)
    path.write_text(
        f"""[proxy]
transport = "stdio"
k = {k}
always_inject = {json.dumps(always_inject)}

[routing]
embedder = "tfidf"
index_type = "flat"
ranking_mode = "hybrid"
cache_dir = {json.dumps(str(root / ".tool-rot-smoke"))}

[logging]
session_log = {json.dumps(str(root / ".tool-rot-smoke" / "session.jsonl"))}
verbose = false

{server_blocks}
"""
    )


def _server_block(spec: ServerSpec) -> str:
    args = ", ".join(json.dumps(arg) for arg in spec.args)
    env_line = ""
    if spec.env:
        env_pairs = ", ".join(
            f"{key} = {json.dumps(value)}" for key, value in spec.env.items()
        )
        env_line = f"env = {{ {env_pairs} }}\n"
    return (
        f"[[server]]\n"
        f"name = {json.dumps(spec.name)}\n"
        f"command = {json.dumps(spec.command)}\n"
        f"args = [{args}]\n"
        f"{env_line}"
    )


def _stdio_params(
    command: str,
    args: list[str],
    env: dict[str, str] | None,
) -> StdioServerParameters:
    merged_env = None
    if env:
        merged_env = dict(os.environ)
        merged_env.update(env)
    return StdioServerParameters(command=command, args=args, env=merged_env)


def _reduction_pct(baseline: int, current: int) -> float:
    return round((baseline - current) / max(1, baseline) * 100, 1)
