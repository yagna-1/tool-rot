"""
tool_rot/logger.py
Per-turn JSONL logging and session statistics.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .router import ToolEntry

logger = logging.getLogger("tool-rot.logger")


class TurnLogger:
    def __init__(
        self,
        log_path: Path,
        verbose: bool = False,
        log_query_preview: bool = False,
    ):
        self.log_path = log_path
        self.verbose = verbose
        self.log_query_preview = log_query_preview
        self._session_id = str(uuid.uuid4())[:8]
        self._lock = asyncio.Lock()

        self._turns = 0
        self._tokens_saved_total = 0
        self._routing_ms_total = 0.0
        self._hits = 0
        self._misses = 0

        log_path.parent.mkdir(parents=True, exist_ok=True)

    async def log_turn(
        self,
        query_preview: Optional[str],
        tools_total: int,
        tokens_total: int,
        injected: list[ToolEntry],
        routing_ms: float,
        source: str = "semantic",
    ):
        tokens_injected = sum(e.estimated_tokens() for e in injected)
        tokens_saved = max(0, tokens_total - tokens_injected)
        tool_names = [e.full_name for e in injected]

        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": "turn",
            "session_id": self._session_id,
            "query_preview": (query_preview or "")[:120] if self.log_query_preview else "",
            "tools_total": tools_total,
            "tools_injected": len(injected),
            "tool_names": tool_names,
            "tokens_total": tokens_total,
            "tokens_injected": tokens_injected,
            "tokens_saved": tokens_saved,
            "routing_ms": routing_ms,
            "routing_source": source,
        }

        async with self._lock:
            self._turns += 1
            self._tokens_saved_total += tokens_saved
            self._routing_ms_total += routing_ms

            try:
                with open(self.log_path, "a") as f:
                    f.write(json.dumps(record) + "\n")
            except OSError as e:
                logger.warning(f"Log write failed: {e}")

        if self.verbose:
            pct = round(tokens_saved / max(1, tokens_total) * 100, 1)
            logger.info(
                f"[{self._session_id}] routed {len(injected)}/{tools_total} tools "
                f"| saved {tokens_saved} tokens ({pct}%) | {routing_ms}ms"
            )

    def record_accuracy(self, hit: bool):
        if hit:
            self._hits += 1
        else:
            self._misses += 1

    async def log_tool_call(
        self,
        called_tool: str,
        injected_tools: set[str],
        hit: bool,
        k: int,
        tools_total: int,
    ) -> None:
        self.record_accuracy(hit)
        suggested_k = k if hit else min(tools_total, k + 1)
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": "tool_call",
            "session_id": self._session_id,
            "called_tool": called_tool,
            "injected_tools": sorted(injected_tools),
            "routing_hit": hit,
            "k": k,
            "suggested_k": suggested_k,
        }

        async with self._lock:
            try:
                with open(self.log_path, "a") as f:
                    f.write(json.dumps(record) + "\n")
            except OSError as e:
                logger.warning(f"Tool call log write failed: {e}")

    def stats(self, total_tools: int, total_tokens: int) -> dict:
        avg_injected = (
            (self._tokens_saved_total / self._turns)
            if self._turns > 0
            else 0
        )
        avg_routing_ms = (
            self._routing_ms_total / self._turns if self._turns > 0 else 0
        )
        accuracy = None
        total_acc = self._hits + self._misses
        if total_acc > 0:
            accuracy = f"{round(self._hits / total_acc * 100, 1)}% ({self._hits}/{total_acc} turns)"

        return {
            "session_id": self._session_id,
            "turns_processed": self._turns,
            "tools_total": total_tools,
            "total_schema_tokens": total_tokens,
            "tokens_saved_total": self._tokens_saved_total,
            "avg_routing_ms": round(avg_routing_ms, 1),
            "routing_accuracy": accuracy,
            "log_path": str(self.log_path),
        }
