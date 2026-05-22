# Reproducing Real MCP Results

`tool-rot` ships a reproducible report command for comparing direct MCP schema payloads with the schemas returned through `tool-rot`.

## Requirements

- Python 3.10-3.12
- Node.js with `npx`
- Internet access for npm package resolution

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[dev,sse]"
```

## Run The Official MCP Report Suite

```bash
.venv/bin/tool-rot mcp-smoke-report --output-dir reports
```

This generates:

- `reports/filesystem-mcp-savings.json`
- `reports/memory-mcp-savings.json`
- `reports/sequential-thinking-mcp-savings.json`
- `reports/everything-mcp-savings.json`
- `reports/combined-official-mcps-savings.json`
- `reports/summary.json`

To run one server only:

```bash
.venv/bin/tool-rot mcp-smoke-report --server filesystem --no-combined --output-dir /tmp/tool-rot-reports
```

## Token Estimator

Reports use:

```text
len(minified_json) // 4
```

This is a stable relative estimate for comparing schema payloads. It is not exact provider billing.

## Real MCP Smoke Test

The npm-backed smoke test is opt-in locally:

```bash
RUN_REAL_MCP_SMOKE=1 .venv/bin/python -m pytest tests/test_real_mcp_smoke.py -q
```

CI runs this test on scheduled and manual workflows, not on every pull request.
