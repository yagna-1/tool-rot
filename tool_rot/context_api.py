"""
tool_rot/context_api.py
Lightweight HTTP server on :4748 that accepts query context from
a Claude Code hook, allowing per-turn semantic routing.

The hook POSTs {"query": "..."} before the model turn.
The proxy reads this context on each tools/list call.

This is the bridge between the Claude Code hook layer (which sees the
conversation) and the MCP proxy layer (which sees the protocol).
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
from typing import Callable, Optional

from aiohttp import web

logger = logging.getLogger("tool-rot.context_api")


class ContextAPI:
    """
    Mini aiohttp server that receives query context from Claude Code hooks.

    Endpoints:
      POST /query    {"query": "user message text"}
      GET  /health   → 200 OK
    """

    def __init__(
        self,
        port: int,
        on_query: Callable[[str], None],
        auth_token: Optional[str] = None,
    ):
        self.port = port
        self.on_query = on_query
        self.auth_token = auth_token
        self._app = web.Application()
        self._runner: Optional[web.AppRunner] = None
        self._setup_routes()

    def _setup_routes(self):
        self._app.router.add_post("/query", self._handle_query)
        self._app.router.add_get("/health", self._handle_health)

    async def _handle_query(self, request: web.Request) -> web.Response:
        try:
            if self.auth_token and not self._authorized(request):
                return web.json_response({"ok": False, "error": "Unauthorized"}, status=401)
            body = await request.json()
            query = body.get("query", "").strip()
            if query:
                self.on_query(query)
                return web.json_response({"ok": True, "query_length": len(query)})
            return web.json_response({"ok": False, "error": "Empty query"}, status=400)
        except Exception as e:
            return web.json_response({"ok": False, "error": str(e)}, status=400)

    async def _handle_health(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "port": self.port})

    def _authorized(self, request: web.Request) -> bool:
        expected = f"Bearer {self.auth_token}"
        supplied = request.headers.get("Authorization", "")
        return hmac.compare_digest(supplied, expected)

    async def start(self):
        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", self.port)
        await site.start()
        logger.info(f"Context API listening on http://127.0.0.1:{self.port}")

    async def stop(self):
        if self._runner:
            await self._runner.cleanup()
