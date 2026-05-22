"""
tool_rot/upstream.py
Manages long-lived connections to all upstream MCP servers.
Uses AsyncExitStack to hold stdio_client / SSE contexts open for
the lifetime of the proxy.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

import mcp.types as types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .schema import slim_tool_schema

logger = logging.getLogger("tool-rot.upstream")
NAMESPACE_SEPARATOR = "."
LEGACY_NAMESPACE_SEPARATOR = "::"


@dataclass
class UpstreamConnection:
    name: str
    session: ClientSession
    tools: list[types.Tool] = field(default_factory=list)
    connected: bool = True


class UpstreamManager:
    """
    Connects to N upstream MCP servers and keeps them connected.
    Provides tool listing and tool call forwarding.
    """

    def __init__(self):
        self._exit_stack = AsyncExitStack()
        self._connections: dict[str, UpstreamConnection] = {}
        self._tool_server_map: dict[str, str] = {}
        self._bare_tool_server_map: dict[str, Optional[str]] = {}
        self._resource_server_map: dict[str, str] = {}
        self._prompt_server_map: dict[str, str] = {}
        self._bare_prompt_server_map: dict[str, Optional[str]] = {}
        self.on_tools_changed: Optional[Callable[[str], Awaitable[dict]]] = None

    async def __aenter__(self):
        await self._exit_stack.__aenter__()
        return self

    async def __aexit__(self, *args):
        await self._exit_stack.__aexit__(*args)

    async def connect(self, server_config) -> int:
        """
        Connect to a single server config. Returns number of tools found.
        server_config: ServerConfig instance from config.py
        """
        try:
            if server_config.is_remote():
                conn = await self._connect_sse(server_config)
            else:
                conn = await self._connect_stdio(server_config)

            self._connections[server_config.name] = conn

            for tool in conn.tools:
                self._register_tool(server_config.name, tool.name)

            logger.info(
                f"Connected to '{server_config.name}': {len(conn.tools)} tools"
            )
            return len(conn.tools)

        except Exception as e:
            logger.error(f"Failed to connect to '{server_config.name}': {e}")
            return 0

    async def _connect_stdio(self, config) -> UpstreamConnection:
        params = StdioServerParameters(
            command=config.command,
            args=config.args,
            env=config.resolved_env(),
        )
        read, write = await self._exit_stack.enter_async_context(
            stdio_client(params)
        )
        session = await self._exit_stack.enter_async_context(
            ClientSession(
                read,
                write,
                message_handler=self._message_handler(config.name),
            )
        )
        await session.initialize()
        result = await session.list_tools()
        return UpstreamConnection(
            name=config.name,
            session=session,
            tools=result.tools,
        )

    async def _connect_sse(self, config) -> UpstreamConnection:
        """Connect to a remote SSE MCP server."""
        try:
            from mcp.client.sse import sse_client
            read, write = await self._exit_stack.enter_async_context(
                sse_client(config.url)
            )
            session = await self._exit_stack.enter_async_context(
                ClientSession(
                    read,
                    write,
                    message_handler=self._message_handler(config.name),
                )
            )
            await session.initialize()
            result = await session.list_tools()
            return UpstreamConnection(
                name=config.name,
                session=session,
                tools=result.tools,
            )
        except ImportError:
            raise RuntimeError("SSE client not available in this MCP version")

    async def refresh_tools(self, server_name: str):
        """Re-fetch tools from one server (call after hot-reload)."""
        if server_name not in self._connections:
            return
        conn = self._connections[server_name]
        try:
            result = await conn.session.list_tools()
            conn.tools = result.tools
            self._tool_server_map = {
                name: mapped_server
                for name, mapped_server in self._tool_server_map.items()
                if mapped_server != server_name
            }
            self._rebuild_bare_tool_map()
            for tool in conn.tools:
                self._register_tool(server_name, tool.name)
        except Exception as e:
            logger.warning(f"Tool refresh failed for '{server_name}': {e}")
            conn.connected = False

    def all_tools_as_dicts(self) -> list[dict]:
        """Return all tools as dicts suitable for router indexing."""
        result = []
        for server_name, conn in self._connections.items():
            if not conn.connected:
                continue
            for tool in conn.tools:
                result.append(
                    {
                        "server_name": server_name,
                        "name": tool.name,
                        "description": tool.description or "",
                        "inputSchema": (
                            tool.inputSchema.model_dump()
                            if hasattr(tool.inputSchema, "model_dump")
                            else (tool.inputSchema or {})
                        ),
                    }
                )
        return result

    def get_tool_object(self, name: str) -> Optional[types.Tool]:
        """Get the types.Tool object by bare or namespaced name."""
        server_name = self._resolve_server_name(name)
        if not server_name:
            return None
        bare = self._bare_tool_name(name, server_name)
        conn = self._connections.get(server_name)
        if not conn:
            return None
        for t in conn.tools:
            if t.name == bare:
                return self._namespaced_tool(server_name, t)
        return None

    async def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> types.CallToolResult:
        """
        Forward a tool call to the correct upstream server.
        NEVER blocks - if the server is down, returns an error TextContent.
        """
        server_name = self._resolve_server_name(name)
        if not server_name:
            if self._is_bare_name(name) and self._bare_tool_server_map.get(name) is None:
                return types.CallToolResult(
                    isError=True,
                    content=[
                        types.TextContent(
                            type="text",
                            text=(
                                f"[tool-rot] Ambiguous bare tool '{name}'. "
                                "Call the namespaced tool name instead."
                            ),
                        )
                    ],
                )
            return types.CallToolResult(
                isError=True,
                content=[
                    types.TextContent(
                        type="text",
                        text=f"[tool-rot] No upstream server found for tool '{name}'",
                    )
                ],
            )
        bare = self._bare_tool_name(name, server_name)

        conn = self._connections.get(server_name)
        if not conn or not conn.connected:
            return types.CallToolResult(
                isError=True,
                content=[
                    types.TextContent(
                        type="text",
                        text=f"[tool-rot] Upstream server '{server_name}' is not connected",
                    )
                ],
            )

        try:
            return await conn.session.call_tool(bare, arguments)
        except Exception as e:
            logger.error(f"Tool call '{bare}' on '{server_name}' failed: {e}")
            return types.CallToolResult(
                isError=True,
                content=[
                    types.TextContent(
                        type="text",
                        text=f"[tool-rot] Tool call failed: {e}",
                    )
                ],
            )

    @property
    def connected_server_count(self) -> int:
        return sum(1 for c in self._connections.values() if c.connected)

    @property
    def total_tool_count(self) -> int:
        return sum(
            len(c.tools) for c in self._connections.values() if c.connected
        )

    def server_names(self) -> list[str]:
        return list(self._connections.keys())

    def _register_tool(self, server_name: str, tool_name: str) -> None:
        full_name = f"{server_name}{NAMESPACE_SEPARATOR}{tool_name}"
        legacy_full_name = f"{server_name}{LEGACY_NAMESPACE_SEPARATOR}{tool_name}"
        self._tool_server_map[full_name] = server_name
        self._tool_server_map[legacy_full_name] = server_name

        existing = self._bare_tool_server_map.get(tool_name)
        if existing is None and tool_name in self._bare_tool_server_map:
            return
        if existing and existing != server_name:
            self._bare_tool_server_map[tool_name] = None
            return
        self._bare_tool_server_map[tool_name] = server_name

    def _rebuild_bare_tool_map(self) -> None:
        self._bare_tool_server_map = {}
        for server_name, conn in self._connections.items():
            if not conn.connected:
                continue
            for tool in conn.tools:
                self._register_tool(server_name, tool.name)

    def _resolve_server_name(self, name: str) -> Optional[str]:
        if not self._is_bare_name(name):
            return self._tool_server_map.get(name)
        return self._bare_tool_server_map.get(name)

    def _namespaced_tool(self, server_name: str, tool: types.Tool) -> types.Tool:
        namespaced_name = f"{server_name}{NAMESPACE_SEPARATOR}{tool.name}"
        input_schema = (
            tool.inputSchema.model_dump()
            if hasattr(tool.inputSchema, "model_dump")
            else (tool.inputSchema or {})
        )
        slim = slim_tool_schema(
            {
                "name": namespaced_name,
                "description": tool.description,
                "inputSchema": input_schema,
            }
        )
        if hasattr(tool, "model_copy"):
            return tool.model_copy(
                update={
                    "name": namespaced_name,
                    "inputSchema": slim.get("inputSchema", input_schema),
                }
            )
        return types.Tool(
            name=namespaced_name,
            description=tool.description,
            inputSchema=slim.get("inputSchema", input_schema),
        )

    def _is_bare_name(self, name: str) -> bool:
        return (
            LEGACY_NAMESPACE_SEPARATOR not in name
            and name not in self._tool_server_map
        )

    def _bare_tool_name(self, name: str, server_name: str) -> str:
        dot_prefix = f"{server_name}{NAMESPACE_SEPARATOR}"
        legacy_prefix = f"{server_name}{LEGACY_NAMESPACE_SEPARATOR}"
        if name.startswith(dot_prefix):
            return name[len(dot_prefix):]
        if name.startswith(legacy_prefix):
            return name[len(legacy_prefix):]
        return name

    def tools_for_server(self, server_name: str) -> list[types.Tool]:
        conn = self._connections.get(server_name)
        return conn.tools if conn else []

    async def list_resources(self) -> list[types.Resource]:
        resources = []
        self._resource_server_map = {}
        for server_name, conn in self._connections.items():
            if not conn.connected:
                continue
            try:
                result = await conn.session.list_resources()
            except Exception as exc:
                logger.debug("Resource listing skipped for '%s': %s", server_name, exc)
                continue
            for resource in result.resources:
                self._resource_server_map[str(resource.uri)] = server_name
                resources.append(resource)
        return resources

    async def read_resource(self, uri) -> list[types.TextResourceContents | types.BlobResourceContents]:
        server_name = self._resource_server_map.get(str(uri))
        if not server_name:
            await self.list_resources()
            server_name = self._resource_server_map.get(str(uri))
        if not server_name:
            return [
                types.TextResourceContents(
                    uri=uri,
                    text=f"[tool-rot] No upstream server found for resource '{uri}'",
                    mimeType="text/plain",
                )
            ]
        conn = self._connections.get(server_name)
        if not conn or not conn.connected:
            return [
                types.TextResourceContents(
                    uri=uri,
                    text=f"[tool-rot] Upstream server '{server_name}' is not connected",
                    mimeType="text/plain",
                )
            ]
        result = await conn.session.read_resource(uri)
        return result.contents

    async def list_prompts(self) -> list[types.Prompt]:
        prompts = []
        self._prompt_server_map = {}
        self._bare_prompt_server_map = {}
        for server_name, conn in self._connections.items():
            if not conn.connected:
                continue
            try:
                result = await conn.session.list_prompts()
            except Exception as exc:
                logger.debug("Prompt listing skipped for '%s': %s", server_name, exc)
                continue
            for prompt in result.prompts:
                self._register_prompt(server_name, prompt.name)
                prompts.append(self._namespaced_prompt(server_name, prompt))
        return prompts

    async def get_prompt(
        self,
        name: str,
        arguments: dict[str, str] | None,
    ) -> types.GetPromptResult:
        server_name = self._resolve_prompt_server_name(name)
        if not server_name:
            return types.GetPromptResult(
                description=f"[tool-rot] No upstream server found for prompt '{name}'",
                messages=[],
            )
        conn = self._connections.get(server_name)
        if not conn or not conn.connected:
            return types.GetPromptResult(
                description=f"[tool-rot] Upstream server '{server_name}' is not connected",
                messages=[],
            )
        bare = self._bare_tool_name(name, server_name)
        return await conn.session.get_prompt(bare, arguments)

    def _message_handler(self, server_name: str):
        async def handle_message(message):
            if isinstance(message, Exception):
                logger.warning("Upstream message error from '%s': %s", server_name, message)
                return
            notification = getattr(message, "root", message)
            if isinstance(notification, types.ToolListChangedNotification):
                logger.info("Tool list changed for '%s'", server_name)
                if self.on_tools_changed:
                    await self.on_tools_changed(server_name)

        return handle_message

    def _register_prompt(self, server_name: str, prompt_name: str) -> None:
        full_name = f"{server_name}{NAMESPACE_SEPARATOR}{prompt_name}"
        legacy_full_name = f"{server_name}{LEGACY_NAMESPACE_SEPARATOR}{prompt_name}"
        self._prompt_server_map[full_name] = server_name
        self._prompt_server_map[legacy_full_name] = server_name

        existing = self._bare_prompt_server_map.get(prompt_name)
        if existing is None and prompt_name in self._bare_prompt_server_map:
            return
        if existing and existing != server_name:
            self._bare_prompt_server_map[prompt_name] = None
            return
        self._bare_prompt_server_map[prompt_name] = server_name

    def _resolve_prompt_server_name(self, name: str) -> Optional[str]:
        if (
            LEGACY_NAMESPACE_SEPARATOR in name
            or name in self._prompt_server_map
        ):
            return self._prompt_server_map.get(name)
        return self._bare_prompt_server_map.get(name)

    def _namespaced_prompt(self, server_name: str, prompt: types.Prompt) -> types.Prompt:
        namespaced_name = f"{server_name}{NAMESPACE_SEPARATOR}{prompt.name}"
        if hasattr(prompt, "model_copy"):
            return prompt.model_copy(update={"name": namespaced_name})
        return types.Prompt(
            name=namespaced_name,
            description=prompt.description,
            arguments=prompt.arguments,
        )
