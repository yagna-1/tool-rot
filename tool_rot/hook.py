"""
Claude Code hook entrypoint for sending per-turn query context to tool-rot.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

CONTEXT_API = "http://127.0.0.1:4748/query"
TIMEOUT_S = 0.5
MAX_QUERY_CHARS = 512
TOKEN_ENV = "TOOL_ROT_CONTEXT_TOKEN"


def extract_query(payload: dict) -> str:
    """Extract the latest user-facing query from a Claude Code hook payload."""
    conversation = payload.get("conversation", [])
    if conversation:
        for message in reversed(conversation):
            if message.get("role") != "user":
                continue

            content = message.get("content", "")
            if isinstance(content, str) and content.strip():
                return content.strip()[:MAX_QUERY_CHARS]
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict) or block.get("type") != "text":
                        continue
                    text = block.get("text", "").strip()
                    if text:
                        return text[:MAX_QUERY_CHARS]

    tool_use = payload.get("tool_use", {})
    if tool_use:
        name = tool_use.get("name", "")
        inputs = tool_use.get("input", {})
        if name:
            parts = [name]
            for value in list(inputs.values())[:2]:
                if isinstance(value, str) and len(value) < 100:
                    parts.append(value)
            return " ".join(parts)[:MAX_QUERY_CHARS]

    return ""


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        sys.exit(0)

    query = extract_query(payload)
    if not query:
        sys.exit(0)

    try:
        data = json.dumps({"query": query}).encode()
        request = urllib.request.Request(
            CONTEXT_API,
            data=data,
            headers=_headers(),
            method="POST",
        )
        response = urllib.request.urlopen(request, timeout=TIMEOUT_S)
        response.close()
    except (urllib.error.URLError, OSError):
        pass
    except Exception:
        pass

    sys.exit(0)


def _headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    token = os.environ.get(TOKEN_ENV)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


if __name__ == "__main__":
    main()
