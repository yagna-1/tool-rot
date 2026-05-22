# Client Setup

This guide gets `tool-rot` running with the official filesystem MCP server.

## 1. Install

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[dev,sse]"
```

## 2. Create `tool-rot.toml`

```toml
[proxy]
transport = "stdio"
k = 3
always_inject = ["filesystem.read_file", "filesystem.list_directory"]

[routing]
embedder = "tfidf"
index_type = "flat"
ranking_mode = "hybrid"
cache_dir = ".tool-rot"

[logging]
session_log = ".tool-rot/session.jsonl"
verbose = false
log_query_preview = false

[[server]]
name = "filesystem"
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "."]
```

## 3. Cursor

Add this to `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "tool-rot": {
      "command": "tool-rot",
      "args": ["serve", "--config", "./tool-rot.toml"],
      "transport": "stdio"
    }
  }
}
```

Or generate it:

```bash
tool-rot cursor-snippet
```

## 4. Claude Code

Add the MCP server:

```json
{
  "mcpServers": {
    "tool-rot": {
      "command": "tool-rot",
      "args": ["serve", "--config", "./tool-rot.toml"],
      "transport": "stdio"
    }
  }
}
```

Add the optional query-context hook:

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "*",
        "hooks": [
          {
            "type": "command",
            "command": "tool-rot-hook"
          }
        ]
      }
    ]
  }
}
```

Or generate both snippets:

```bash
tool-rot cc-snippet
```

## Context API Token

For local single-user use, the context API is bound to `127.0.0.1`. To require a bearer token for `POST /query`, set:

```bash
export TOOL_ROT_CONTEXT_TOKEN="change-me"
```

Then set the same value in config or rely on the environment:

```toml
[proxy]
context_api_token = "change-me"
```

`tool-rot-hook` automatically sends the token from `TOOL_ROT_CONTEXT_TOKEN`.
