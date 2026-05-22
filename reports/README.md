# Real MCP Savings Reports

These reports compare direct MCP `tools/list` schema payloads with the schemas returned through `tool-rot`.

Token counts are estimates using:

```text
len(minified_json) // 4
```

They are useful for relative comparison, not exact provider billing.

## Summary

| MCP setup | Direct tools | tool-rot tools | Tokens saved | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Filesystem | 14 | 3 | 2,094 | 79.2% |
| Memory | 9 | 2 | 1,736 | 75.5% |
| Sequential Thinking | 1 | 1 | 10 | 0.9% |
| Everything | 13 | 2 | 1,267 | 87.3% |
| Combined official stack | 37 | 7 | 5,436 | 71.6% |

## Report Files

- `filesystem-mcp-savings.json`
- `memory-mcp-savings.json`
- `sequential-thinking-mcp-savings.json`
- `everything-mcp-savings.json`
- `combined-official-mcps-savings.json`
- `summary.json`

## Notes

- The single-tool Sequential Thinking server has almost no routing upside because there is nothing to filter.
- The combined report uses four official MCP servers together: filesystem, memory, sequential-thinking, and everything.
- Each single-server report includes a harmless smoke call through direct MCP and through `tool-rot`.
