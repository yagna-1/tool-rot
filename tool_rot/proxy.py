"""
tool_rot/proxy.py
The MCP proxy server. Intercepts tools/list responses to inject only
semantically relevant schemas. Forwards all tool calls unmodified.

Architecture:
  MCP Client (Claude Code) ──► tool-rot proxy ──► MCP Server A
                                                 ──► MCP Server B
                                                 ──► MCP Server N
  Context API (HTTP :4748) ──► sets current query for routing
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Optional

import mcp.types as types
from mcp.server import Server
from mcp.server.lowlevel.server import NotificationOptions
from mcp.server.models import InitializationOptions

from .config import Config
from .logger import TurnLogger
from .router import Router, ToolEntry
from .upstream import UpstreamManager

logger = logging.getLogger("tool-rot.proxy")
LEGACY_NAMESPACE_SEPARATOR = "::"
NAMESPACE_SEPARATOR = "."


class ToolRotProxy:
    """
    Wraps an mcp.server.Server to intercept tool listing and route
    tool schemas semantically per-turn.
    """

    def __init__(
        self,
        config: Config,
        upstream: UpstreamManager,
        router: Router,
        turn_logger: TurnLogger,
    ):
        self.config = config
        self.upstream = upstream
        self.router = router
        self.turn_logger = turn_logger

        self.server = Server("tool-rot")
        self._current_query: Optional[str] = None
        self._last_injected: set[str] = set()
        self._build_stats: dict = {}
        self._effective_k = config.proxy.k

        self._register_handlers()

    def set_query(self, query: str):
        """
        Update the current routing context.
        Called by the context API when a new user query arrives.
        """
        self._current_query = query.strip()
        logger.debug(f"Query context updated: {query[:80]}…")

    def set_build_stats(self, stats: dict):
        self._build_stats = stats

    @property
    def effective_k(self) -> int:
        return self._effective_k

    def _register_handlers(self):
        server = self.server

        @server.list_tools()
        async def handle_list_tools() -> list[types.Tool]:
            return await self._route_tools()

        @server.call_tool()
        async def handle_call_tool(
            name: str, arguments: dict[str, Any] | None
        ) -> types.CallToolResult:
            return await self._forward_call(name, arguments or {})

        @server.list_resources()
        async def handle_list_resources() -> list[types.Resource]:
            return await self.upstream.list_resources()

        @server.read_resource()
        async def handle_read_resource(uri):
            return await self.upstream.read_resource(uri)

        @server.list_prompts()
        async def handle_list_prompts() -> list[types.Prompt]:
            return await self.upstream.list_prompts()

        @server.get_prompt()
        async def handle_get_prompt(
            name: str,
            arguments: dict[str, str] | None,
        ) -> types.GetPromptResult:
            return await self.upstream.get_prompt(name, arguments)

    async def _route_tools(self) -> list[types.Tool]:
        """
        Return a semantically filtered list of tool schemas.
        This is the hot path — must be fast.
        """
        t0 = time.monotonic()
        k = self._effective_k
        total_tools = self.router.total_tokens
        all_entries = self.router.all_entries
        total_count = len(all_entries)

        if self._current_query:
            routed_entries, routing_ms = self.router.route(self._current_query, k)
            source = "semantic"
        else:
            routed_entries = self.router.get_default_k(k)
            routing_ms = 0.0
            source = "default"

        always_names = {
            _normalize_tool_name(name)
            for name in self.config.proxy.always_inject
        }
        always_entries = [
            e
            for e in all_entries
            if e.tool_name in always_names or e.full_name in always_names
        ]

        seen: set[str] = set()
        final_entries: list[ToolEntry] = []
        for e in routed_entries + always_entries:
            if e.full_name not in seen:
                seen.add(e.full_name)
                final_entries.append(e)

        self._last_injected = {e.full_name for e in final_entries}

        result_tools: list[types.Tool] = []
        for entry in final_entries:
            tool_obj = self.upstream.get_tool_object(entry.full_name)
            if tool_obj:
                result_tools.append(tool_obj)

        elapsed = (time.monotonic() - t0) * 1000
        await self.turn_logger.log_turn(
            query_preview=self._current_query,
            tools_total=total_count,
            tokens_total=self.router.total_tokens,
            injected=final_entries,
            routing_ms=round(elapsed, 2),
            source=source,
        )

        if self.config.logging.verbose:
            names = [e.tool_name for e in final_entries]
            logger.info(
                f"Routed {len(final_entries)}/{total_count} tools "
                f"[{source}] in {elapsed:.1f}ms: {names}"
            )

        return result_tools

    async def _forward_call(
        self, name: str, arguments: dict[str, Any]
    ) -> types.CallToolResult:
        """
        Forward ANY tool call to the correct upstream server.
        Tool execution is NEVER blocked — tool-rot only gates schema visibility.
        Also tracks routing accuracy.
        """
        normalized_name = _normalize_tool_name(name)
        hit = normalized_name in self._last_injected
        self.router.record_hit(name, self._last_injected)
        k_used = self._effective_k
        if not hit and self.config.proxy.auto_tune_k:
            max_k = min(self.config.proxy.max_k, len(self.router.all_entries))
            self._effective_k = min(max_k, self._effective_k + 1)
        await self.turn_logger.log_tool_call(
            called_tool=name,
            injected_tools=self._last_injected,
            hit=hit,
            k=k_used,
            tools_total=len(self.router.all_entries),
        )

        if not hit and self.config.logging.verbose:
            logger.warning(
                f"Accuracy miss: '{name}' called but not in injected set. "
                f"Consider increasing K (current={self.config.proxy.k})"
            )

        return await self.upstream.call_tool(name, arguments)

    async def refresh_tools(self, server_name: str) -> dict:
        """Refresh one upstream server's tools and rebuild the routing index."""
        await self.upstream.refresh_tools(server_name)
        stats = self.router.build(self.upstream.all_tools_as_dicts())
        self.set_build_stats(stats)
        self._last_injected = set()
        return stats

    async def run_stdio(self):
        """Run the proxy as a stdio MCP server."""
        from mcp.server.stdio import stdio_server

        async with stdio_server() as (read_stream, write_stream):
            init_options = InitializationOptions(
                server_name="tool-rot",
                server_version="0.1.0",
                capabilities=self.server.get_capabilities(
                    notification_options=NotificationOptions(tools_changed=True),
                    experimental_capabilities={},
                ),
            )
            await self.server.run(read_stream, write_stream, init_options)

    async def run_sse(self, port: int):
        """Run the proxy as an SSE MCP server."""
        import uvicorn
        from mcp.server.sse import SseServerTransport
        from starlette.applications import Starlette
        from starlette.routing import Route, Mount

        sse_transport = SseServerTransport("/messages/")

        async def handle_sse(request):
            async with sse_transport.connect_sse(
                request.scope, request.receive, request._send
            ) as streams:
                init_options = InitializationOptions(
                    server_name="tool-rot",
                    server_version="0.1.0",
                    capabilities=self.server.get_capabilities(
                        notification_options=NotificationOptions(tools_changed=True),
                        experimental_capabilities={},
                    ),
                )
                await self.server.run(streams[0], streams[1], init_options)

        starlette_app = Starlette(
            routes=[
                Route("/sse", endpoint=handle_sse),
                Mount("/messages/", app=sse_transport.handle_post_message),
            ]
        )

        config = uvicorn.Config(
            starlette_app, host="127.0.0.1", port=port, log_level="warning"
        )
        srv = uvicorn.Server(config)
        logger.info(f"SSE MCP server listening on http://127.0.0.1:{port}/sse")
        await srv.serve()


def _normalize_tool_name(name: str) -> str:
    return name.replace(LEGACY_NAMESPACE_SEPARATOR, NAMESPACE_SEPARATOR, 1)
