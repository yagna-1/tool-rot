"""
tool_rot/cli.py
Click CLI for tool-rot.
Commands: serve, status, bench, index, cc-snippet
"""
from __future__ import annotations

import asyncio
import json
import logging
import pickle
import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box
from rich.text import Text

from . import __version__

console = Console()

LOGO = """[bold red]tool[/bold red][white]-rot[/white]"""
VERSION = __version__


@click.group()
@click.version_option(VERSION, prog_name="tool-rot")
def cli():
    """
    tool-rot — semantic tool routing for MCP.
    Stop injecting all schemas. Inject only what matters.
    """
    pass


@cli.command()
@click.option("--config", "config_path", default="tool-rot.toml", show_default=True,
              help="Path to tool-rot.toml")
@click.option("--transport", type=click.Choice(["stdio", "sse"]), default=None,
              help="Override transport (stdio | sse)")
@click.option("--port", default=None, type=int, help="SSE listener port")
@click.option("--k", default=None, type=int, help="Tools to inject per turn")
@click.option("--verbose", is_flag=True, default=False, help="Log each routing decision")
def serve(config_path, transport, port, k, verbose):
    """Start the tool-rot MCP proxy."""
    from .config import load_config
    from .context_api import ContextAPI
    from .embedder import Embedder
    from .logger import TurnLogger
    from .proxy import ToolRotProxy
    from .router import Router
    from .upstream import UpstreamManager

    cfg = load_config(Path(config_path))

    if transport:
        cfg.proxy.transport = transport
    if port:
        cfg.proxy.port = port
    if k:
        cfg.proxy.k = k
    if verbose:
        cfg.logging.verbose = True

    if cfg.logging.verbose:
        logging.basicConfig(
            level=logging.DEBUG,
            format="[tool-rot] %(message)s",
            stream=sys.stderr,
        )
    else:
        logging.basicConfig(
            level=logging.WARNING,
            format="[tool-rot] %(message)s",
            stream=sys.stderr,
        )

    if not cfg.servers:
        console.print(
            "[red]No servers configured.[/red] Add [[server]] blocks to tool-rot.toml",
            err=True,
        )
        sys.exit(1)

    asyncio.run(_serve_async(cfg))


async def _serve_async(cfg):
    logger = logging.getLogger("tool-rot.serve")
    cache_dir = Path(cfg.routing.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    embedder = Embedder(cache_dir, model_name=cfg.routing.embedder)
    mode = embedder.setup()
    logger.warning(f"Embedder: {mode}")

    async with UpstreamManager() as upstream:
        total = 0
        for srv_cfg in cfg.servers:
            n = await upstream.connect(srv_cfg)
            total += n
        logger.warning(
            f"Connected to {upstream.connected_server_count} servers, "
            f"{total} tools total"
        )

        router = Router(
            embedder,
            cache_dir,
            index_type=cfg.routing.index_type,
            ranking_mode=cfg.routing.ranking_mode,
        )
        tool_dicts = upstream.all_tools_as_dicts()
        build_stats = router.build(tool_dicts)

        turn_logger = TurnLogger(
            Path(cfg.logging.session_log),
            verbose=cfg.logging.verbose,
            log_query_preview=cfg.logging.log_query_preview,
        )

        proxy = ToolRotProxy(cfg, upstream, router, turn_logger)
        proxy.set_build_stats(build_stats)
        upstream.on_tools_changed = proxy.refresh_tools

        ctx_api = ContextAPI(
            port=cfg.proxy.context_api_port,
            on_query=proxy.set_query,
            auth_token=cfg.proxy.context_api_token,
        )
        await ctx_api.start()

        try:
            if cfg.proxy.transport == "sse":
                await proxy.run_sse(cfg.proxy.port)
            else:
                await proxy.run_stdio()
        finally:
            await ctx_api.stop()


@cli.command()
@click.option("--session", "session_path", default=".tool-rot/session.jsonl",
              help="Path to session JSONL")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable JSON output")
def status(session_path, as_json):
    """Show session statistics."""
    path = Path(session_path)
    if not path.exists():
        if as_json:
            print(json.dumps({"error": "No session log found", "path": str(path)}))
        else:
            console.print(f"[dim]No session log at {path}[/dim]")
        return

    stats = compute_status_stats(path)

    if stats["turns_processed"] == 0:
        if as_json:
            print(json.dumps({"turns": 0}))
        else:
            console.print("[dim]Session log is empty[/dim]")
        return

    if as_json:
        print(json.dumps(stats, indent=2))
        return

    console.print()
    console.print(f"  {LOGO}  [dim]session status[/dim]")
    console.print()

    t = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    t.add_column(style="dim")
    t.add_column(style="bold white")

    t.add_row("Session ID", stats["session_id"])
    t.add_row("Turns processed", str(stats["turns_processed"]))
    t.add_row("Tools total", str(stats["tools_total"]))
    t.add_row("Avg tools injected", str(stats["avg_tools_injected"]))
    t.add_row("Tokens saved (total)", f"{stats['tokens_saved_total']:,}")
    t.add_row("Token reduction", f"[green]{stats['token_reduction_pct']}[/green]")
    t.add_row("Avg routing latency", f"{stats['avg_routing_ms']}ms")
    if stats.get("routing_accuracy"):
        t.add_row("Routing accuracy", stats["routing_accuracy"])
    if stats.get("suggested_k"):
        t.add_row("Suggested K", str(stats["suggested_k"]))

    console.print(t)
    console.print()


def compute_status_stats(path: Path) -> dict:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                pass

    turn_records = [r for r in records if r.get("event", "turn") == "turn"]
    call_records = [r for r in records if r.get("event") == "tool_call"]
    if not turn_records:
        return {"turns_processed": 0}

    turns = len(turn_records)
    tokens_saved = sum(r.get("tokens_saved", 0) for r in turn_records)
    tokens_total = sum(r.get("tokens_total", 0) for r in turn_records)
    avg_routing = sum(r.get("routing_ms", 0) for r in turn_records) / turns
    avg_injected = sum(r.get("tools_injected", 0) for r in turn_records) / turns
    last_total = turn_records[-1].get("tools_total", 0)
    session_id = turn_records[0].get("session_id", "?")
    reduction = round(tokens_saved / max(1, tokens_total) * 100, 1)

    stats = {
        "session_id": session_id,
        "turns_processed": turns,
        "tools_total": last_total,
        "avg_tools_injected": round(avg_injected, 1),
        "tokens_saved_total": tokens_saved,
        "token_reduction_pct": f"{reduction}%",
        "avg_routing_ms": round(avg_routing, 1),
    }

    if call_records:
        hits = sum(1 for r in call_records if r.get("routing_hit"))
        total = len(call_records)
        misses = total - hits
        stats["routing_accuracy"] = f"{round(hits / max(1, total) * 100, 1)}%"
        if misses:
            stats["suggested_k"] = max(r.get("suggested_k", 0) for r in call_records)

    return stats


@cli.command()
@click.option("--tools", "tools_path",
              default=None,
              help="JSON file with tool dicts (default: built-in fixture)")
@click.option("--queries", "queries_path",
              default=None,
              help="JSONL file with {query, correct_tool} (default: built-in fixture)")
@click.option("--k", default=3, show_default=True, help="Tools to inject per turn")
@click.option("--json", "as_json", is_flag=True, help="Output results as JSON")
@click.option("--no-breakdown", is_flag=True, help="Skip per-query breakdown")
def bench(tools_path, queries_path, k, as_json, no_breakdown):
    """Run benchmark: measures Recall@K and token reduction."""
    from .bench import run_benchmark

    fixture_dir = _fixture_dir()

    tp = Path(tools_path) if tools_path else fixture_dir / "benchmark_tools.json"
    qp = Path(queries_path) if queries_path else fixture_dir / "benchmark_queries.jsonl"

    if not tp.exists():
        console.print(f"[red]Tools file not found: {tp}[/red]", err=True)
        sys.exit(1)
    if not qp.exists():
        console.print(f"[red]Queries file not found: {qp}[/red]", err=True)
        sys.exit(1)

    if not as_json:
        console.print(f"\n  {LOGO}  [dim]benchmark[/dim]  k={k}\n")
        with console.status("Building index and running queries…"):
            result = run_benchmark(tp, qp, k=k, cache_dir=Path(".tool-rot"))
    else:
        result = run_benchmark(tp, qp, k=k, cache_dir=Path(".tool-rot"))

    if as_json:
        print(json.dumps(result.as_dict(include_queries=not no_breakdown), indent=2))
        return

    t = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    t.add_column(style="dim", width=30)
    t.add_column(style="bold white")

    t.add_row("Queries tested", str(result.queries_tested))
    t.add_row("K (tools injected)", str(result.k))
    t.add_row(
        "Recall@K",
        f"[green]{result.recall_at_k:.1f}%[/green]"
        f"  [dim](correct tool was in top-{k})[/dim]",
    )
    t.add_row(
        "Avg token reduction",
        f"[green]{result.avg_reduction_pct:.1f}%[/green]",
    )
    t.add_row("Avg routing latency", f"{result.avg_routing_ms:.1f}ms")
    t.add_row("Index build time", f"{result.index_build_ms:.0f}ms")
    t.add_row("Embedder", result.embedder_mode)

    console.print(t)

    if not no_breakdown:
        console.print()
        bt = Table(
            "Query",
            "Correct tool",
            "Routed to",
            "Hit",
            box=box.SIMPLE_HEAD,
            show_header=True,
        )
        for r in result.query_results[:20]:
            hit_str = "[green]✓[/green]" if r.hit else "[red]✗[/red]"
            routed = ", ".join(r.routed_tools[:3])
            bt.add_row(r.query[:50], r.correct_tool[:25], routed[:35], hit_str)
        if len(result.query_results) > 20:
            bt.add_row(f"…and {len(result.query_results) - 20} more", "", "", "")
        console.print(bt)

    console.print()


@cli.command("eval-report")
@click.option("--tools", "tools_path", default=None, help="JSON file with tool dicts")
@click.option("--queries", "queries_path", default=None, help="JSONL query eval set")
@click.option("--k", default=3, show_default=True, help="Tools to inject per turn")
@click.option("--output", "output_path", default=None, help="Write JSON report to path")
def eval_report(tools_path, queries_path, k, output_path):
    """Compare all-tools, compression, semantic, and hybrid routing."""
    from .bench import run_eval_report

    fixture_dir = _fixture_dir()
    tp = Path(tools_path) if tools_path else fixture_dir / "benchmark_tools.json"
    qp = Path(queries_path) if queries_path else fixture_dir / "benchmark_queries.jsonl"

    if not tp.exists():
        console.print(f"[red]Tools file not found: {tp}[/red]", err=True)
        sys.exit(1)
    if not qp.exists():
        console.print(f"[red]Queries file not found: {qp}[/red]", err=True)
        sys.exit(1)

    report = run_eval_report(tp, qp, k=k, cache_dir=Path(".tool-rot/eval"))
    if output_path:
        Path(output_path).write_text(json.dumps(report, indent=2))
        console.print(f"[green]Eval report written to {output_path}[/green]")
        return

    console.print(json.dumps(report, indent=2), markup=False)


@cli.command("mcp-smoke-report")
@click.option("--output-dir", default="reports", show_default=True)
@click.option(
    "--server",
    "servers",
    multiple=True,
    type=click.Choice(
        ["filesystem", "memory", "sequential-thinking", "everything"],
        case_sensitive=False,
    ),
    help="Official MCP server to include. Repeat to select multiple.",
)
@click.option("--no-combined", is_flag=True, help="Skip combined multi-server report")
def mcp_smoke_report(output_dir, servers, no_combined):
    """Generate reproducible savings reports against official MCP servers."""
    from .mcp_reports import generate_official_mcp_reports

    selected = list(servers) if servers else None
    summary = asyncio.run(
        generate_official_mcp_reports(
            Path(output_dir),
            selected_servers=selected,
            include_combined=not no_combined,
        )
    )
    console.print(f"[green]Wrote MCP smoke reports to {output_dir}[/green]")
    console.print(json.dumps(summary, indent=2), markup=False)


@cli.group()
def index():
    """Manage the tool schema index."""
    pass


@index.command("show")
@click.option("--server", default=None, help="Filter by server name")
@click.option("--json", "as_json", is_flag=True)
@click.option("--cache-dir", default=".tool-rot", show_default=True)
def index_show(server, as_json, cache_dir):
    """Show all indexed tools."""
    entries_path = Path(cache_dir) / "entries.pkl"
    if not entries_path.exists():
        msg = f"No index found at {entries_path}. Run 'tool-rot serve' first."
        if as_json:
            print(json.dumps({"error": msg}))
        else:
            console.print(f"[red]{msg}[/red]")
        return

    with open(entries_path, "rb") as f:
        entries = pickle.load(f)

    if server:
        entries = [e for e in entries if e.server_name == server]

    if as_json:
        data = [
            {
                "server": e.server_name,
                "name": e.tool_name,
                "full_name": e.full_name,
                "description": e.description[:80],
                "estimated_tokens": e.estimated_tokens(),
            }
            for e in entries
        ]
        print(json.dumps({"tools": data, "count": len(data)}, indent=2))
        return

    console.print(f"\n  {LOGO}  [dim]index — {len(entries)} tools[/dim]\n")
    t = Table("Server", "Tool", "Tokens", "Description", box=box.SIMPLE_HEAD)
    for e in entries:
        t.add_row(
            e.server_name,
            e.tool_name,
            str(e.estimated_tokens()),
            e.description[:60],
        )
    console.print(t)
    console.print()


@index.command("rebuild")
@click.option("--config", "config_path", default="tool-rot.toml")
def index_rebuild(config_path):
    """Force rebuild the index (connects to servers to refresh tool list)."""
    console.print("[yellow]Rebuilding index…[/yellow]")
    cache_dir = Path(".tool-rot")
    for f in ["index.bin", "entries.pkl"]:
        p = cache_dir / f
        if p.exists():
            p.unlink()
            console.print(f"  Deleted {p}")
    console.print("[green]Cache cleared. Index will rebuild on next 'tool-rot serve'.[/green]")


@cli.command("init")
@click.argument("client", type=click.Choice(["cursor"], case_sensitive=False))
@click.option("--filesystem", "filesystem_path", default=".", show_default=True)
@click.option("--config", "config_path", default="tool-rot.toml", show_default=True)
@click.option("--force", is_flag=True, help="Overwrite existing generated config")
def init(client, filesystem_path, config_path, force):
    """Create local config for one-command client integration."""
    if client.lower() != "cursor":
        raise click.ClickException("Only Cursor init is supported.")

    config_file = Path(config_path)
    cursor_file = Path(".cursor") / "mcp.json"

    if config_file.exists() and not force:
        raise click.ClickException(f"{config_file} already exists. Use --force to overwrite.")

    config_file.write_text(_default_config(filesystem_path))
    _write_cursor_mcp(cursor_file, config_file)

    console.print("[green]tool-rot Cursor integration ready[/green]")
    console.print(f"Wrote {config_file}")
    console.print(f"Wrote {cursor_file}")
    console.print("Start Cursor or reload MCP servers to use tool-rot.")


@cli.command("cc-snippet")
@click.option("--transport", type=click.Choice(["stdio", "sse"]), default="stdio")
@click.option("--config", "config_path", default="./tool-rot.toml")
def cc_snippet(transport, config_path):
    """Print the Claude Code settings.json snippet."""
    if transport == "stdio":
        snippet = {
            "mcpServers": {
                "tool-rot": {
                    "command": "tool-rot",
                    "args": ["serve", "--config", config_path],
                    "transport": "stdio",
                }
            }
        }
    else:
        snippet = {
            "mcpServers": {
                "tool-rot": {
                    "url": "http://127.0.0.1:4747/sse",
                    "transport": "sse",
                }
            }
        }

    hook_script = {
        "hooks": {
            "PreToolUse": [
                {
                    "matcher": "*",
                    "hooks": [
                        {
                            "type": "command",
                            "command": "tool-rot-hook",
                        }
                    ],
                }
            ]
        }
    }

    console.print(f"\n  {LOGO}  [dim]Claude Code integration[/dim]\n")
    console.print(
        "[bold]1. Add to .claude/settings.json → mcpServers:[/bold]"
    )
    console.print()
    console.print(
        json.dumps(snippet["mcpServers"], indent=2),
        markup=False,
    )
    console.print()
    console.print(
        "[bold]2. Optional: enable query-context hooks for per-turn routing:[/bold]"
    )
    console.print()
    console.print(
        json.dumps(hook_script, indent=2),
        markup=False,
    )
    console.print()
    console.print(
        "[dim]Without hooks, tool-rot falls back to default routing. With hooks, "
        "routing is per-turn accurate from turn 1.[/dim]"
    )
    console.print()


@cli.command("cursor-snippet")
@click.option("--transport", type=click.Choice(["stdio", "sse"]), default="stdio")
@click.option("--config", "config_path", default="./tool-rot.toml")
def cursor_snippet(transport, config_path):
    """Print a Cursor mcp.json snippet."""
    if transport == "stdio":
        snippet = {
            "mcpServers": {
                "tool-rot": {
                    "command": "tool-rot",
                    "args": ["serve", "--config", config_path],
                    "transport": "stdio",
                }
            }
        }
    else:
        snippet = {
            "mcpServers": {
                "tool-rot": {
                    "url": "http://127.0.0.1:4747/sse",
                    "transport": "sse",
                }
            }
        }

    console.print(f"\n  {LOGO}  [dim]Cursor integration[/dim]\n")
    console.print("[bold]Add to .cursor/mcp.json or your user MCP config:[/bold]")
    console.print()
    console.print(json.dumps(snippet, indent=2), markup=False)
    console.print()
    console.print(
        "[dim]Cursor can use tool-rot as a normal MCP server. Per-turn query "
        "hooks are Claude Code-specific today, so Cursor usage relies on the "
        "proxy's default routing unless your host posts query context to "
        "http://127.0.0.1:4748/query.[/dim]"
    )
    console.print()


def main():
    cli()


def _fixture_dir() -> Path:
    packaged = Path(__file__).parent / "fixtures"
    if packaged.exists():
        return packaged
    return Path(__file__).parent.parent / "fixtures"


def _default_config(filesystem_path: str) -> str:
    return "\n".join(
        [
            "[proxy]",
            'transport = "stdio"',
            "k = 3",
            "max_k = 8",
            "auto_tune_k = false",
            'always_inject = ["filesystem.read_file", "filesystem.list_directory"]',
            "",
            "[routing]",
            'embedder = "tfidf"',
            'index_type = "flat"',
            'ranking_mode = "hybrid"',
            'cache_dir = ".tool-rot"',
            "",
            "[logging]",
            'session_log = ".tool-rot/session.jsonl"',
            "verbose = false",
            "log_query_preview = false",
            "",
            "[[server]]",
            'name = "filesystem"',
            'command = "npx"',
            f'args = ["-y", "@modelcontextprotocol/server-filesystem", "{filesystem_path}"]',
            "",
        ]
    )


def _write_cursor_mcp(path: Path, config_file: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise click.ClickException(f"{path} is not valid JSON: {exc}") from exc

    existing.setdefault("mcpServers", {})
    existing["mcpServers"]["tool-rot"] = {
        "command": "tool-rot",
        "args": ["serve", "--config", str(config_file)],
        "transport": "stdio",
    }
    path.write_text(json.dumps(existing, indent=2) + "\n")
