# Routing Guide

`k` controls how many routed tool schemas are returned by `tools/list` before adding `always_inject` tools.

## Starting Points

| Total tools | Suggested `k` | Notes |
| ---: | ---: | --- |
| 1-5 | 1-2 | Routing savings are limited at this size. |
| 6-20 | 2-3 | Good default range for most local setups. |
| 21-50 | 3-5 | Run `bench` and watch routing misses. |
| 51-100 | 5-8 | Consider `auto_tune_k = true`. |
| 100+ | 8+ | Benchmark HNSW vs flat indexing on your corpus. |

## Workflow

1. Start with `k = 3`.
2. Run `tool-rot bench --k 3`.
3. Run your client normally and inspect `tool-rot status`.
4. If routing misses appear, increase `k` or enable `auto_tune_k`.
5. Keep `always_inject` for foundational tools such as file reads or search.

## Eval Quality

Token reduction alone is not enough. For production use, build a small query set from real user prompts and track:

- Recall@K
- token reduction
- routing latency
- routing misses from `.tool-rot/session.jsonl`

Use `tool-rot eval-report` for fixture-style comparisons and `tool-rot mcp-smoke-report` for real open-source MCP savings checks.
