# Release Checklist

Run these checks before publishing or tagging a release.

## Local Verification

```bash
.venv/bin/python -m pytest tests -q
.venv/bin/python -m compileall tool_rot tests -q
.venv/bin/tool-rot --help
.venv/bin/tool-rot eval-report --k 3 --output /tmp/tool-rot-eval.json
```

## Real MCP Validation

```bash
RUN_REAL_MCP_SMOKE=1 .venv/bin/python -m pytest tests/test_real_mcp_smoke.py -q
.venv/bin/tool-rot mcp-smoke-report --output-dir reports
```

After regenerating reports, update the "Real MCP Results" table in `README.md` and `reports/README.md` if numbers changed.

## Packaging

```bash
rm -rf dist build *.egg-info
.venv/bin/python -m pip install build twine
.venv/bin/python -m build
.venv/bin/python -m twine check dist/*
```

## Manual Review

- Confirm `README.md` installation and client setup commands are current.
- Confirm `reports/summary.json` matches `reports/README.md`.
- Confirm generated files such as `.venv`, `.pytest_cache`, `.tool-rot`, and `*.egg-info` are not included in the release.
- Confirm no secrets or machine-local paths are present in committed reports or docs.
