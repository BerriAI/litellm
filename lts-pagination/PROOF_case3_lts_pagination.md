# LTS pagination backport of #55121, independent verification

Branch `litellm_backport_mcp_pagination_lts_1_108_x`, head `5c378d0509914200cf089107a5a86b54b20f08ea`, base `3961ecf4edb94aebe06069afb3422c1d922ce155`

Production change is one deleted line in `litellm/proxy/_experimental/mcp_server/catalog.py`, `context.client_ip,` removed from the cursor scope material. No production line is added, so there are no changed executable lines to cover. The test file gains 164 lines

## Mapped tests and coverage

Runner is `scripts/run_tests.sh` with `tests/unit/proxy/_experimental/mcp_server/test_catalog.py` and `test_state_tokens.py`

| Run | Result | Log |
|---|---|---|
| base source, base tests | 72 passed | `results/base.pytest.log` |
| head source, head tests | 91 passed | `results/head.pytest.log` |
| base source, head tests | 8 failed, 64 passed | `results/sensitivity.pytest.log` |

All 8 failures on base source are parametrizations of the new `test_continuation_returns_the_next_page_while_the_client_ip_keeps_the_same_visible_servers`, so they are caused by the change and expected

Coverage from these two test files at head is `catalog.py` 582 statements, 234 missed, 138 branches, 10 partial, 57%, and `state_tokens.py` 65 statements, 0 missed, 100% (`results/head.report.txt`)

## Gates

Merge base for every gate was the exact base SHA above, never main. `results/gates/gates.summary` records exit 0 for ruff format, MCP operation boundary, ruff source tree, ruff test tree, strict rule count, type discipline, test quality, circular imports, OpenAPI docs, type check, and import safety

## Live gateways

Each build ran from its source checkout with `scripts/start_gateway_noreload.sh`, its own Postgres database, and one dedicated Redis for both `router_settings` and `general_settings.coordination_redis`. On this release line `--reload` makes uvicorn ignore `--num_workers`, so the gateways ran without `--reload`. Both logs show 2 server processes and no ignored-workers warning (`results/live_workers_*.txt`). Two synthetic upstream servers (`scripts/upstream.py`) and two virtual keys were registered with `scripts/register.sh`. The client IP is the TCP source address

| Scenario, for each of `tools/list`, `prompts/list`, `resources/list`, `resources/templates/list` | Base `3961ecf4` | Head `5c378d05` |
|---|---|---|
| Full walk from one IP | 3 pages, 10 items | 3 pages, 10 items |
| Continuation, same IP | next page | next page |
| Continuation, IP changes, same visible servers | `-32602` | next page |
| Continuation, IP change removes a server | `-32602` | `-32602` |
| Continuation, IP change gains a server | `-32602`, 0 upstream list calls | `-32602`, 0 upstream list calls |
| Another caller presents the cursor | `-32602`, 0 upstream list calls | `-32602`, 0 upstream list calls |

Outputs are `results/live_driver_*.txt` and `results/live_extra_*.txt`. The only lines that differ between base and head are the four same-server-set rows

## Interactive Claude Code 2.1.332

Claude Code connected through `scripts/lb_shim.py` in flip mode, which sends requests that carry a cursor from 127.0.0.2 and all others from 127.0.0.1. In the terminal `/mcp` was typed, no model prompt was sent. On base the pane shows `litellm  couldn't load tools · connected` and the forwarder log has `-32602` for every continuation. On head it shows `litellm  10 tools` and every continuation returns 200 (`results/shim_lts_*.jsonl`). Screenshots are real terminal window captures in `screenshots/`

## Not verified

A cursor issued by one worker and continued on the other, and replay of an identical cursor, were not specifically exercised. The driver does not pin or record which worker served a request
