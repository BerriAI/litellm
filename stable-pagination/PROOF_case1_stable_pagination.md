# Verification: MCP pagination backport to stable/1.111.x (backport of #55121)

Base (PR target) `5da7b2353e560e137bfff716fa7247692fed7883`, head `ed22d63f32bc31fb27cc2af3f3dbce632226500d`, branch `litellm_backport_mcp_pagination_stable_1_111_x`.
Both gateways below were run from source checkouts at exactly these commits with 0 modified tracked files, sharing one venv built from the stable line's `uv.lock` (LiteLLM 1.111.1, Python 3.12.16, MCP SDK from the lockfile, pytest 9.0.3, coverage.py 7.14.0, ruff 0.15.3, basedpyright 1.39.7, Claude Code 2.1.332).

Production diff: one deleted line in `litellm/proxy/mcp_server/catalog.py` (`context.client_ip` removed from the `_caller_scope` material tuple), the same deletion as #55121. The test file diff is identical to main's.

## Mapped tests

```
python -m pytest tests/unit/proxy/mcp_server/test_catalog.py tests/unit/proxy/mcp_server/test_state_tokens.py -q -n 0 -p no:cacheprovider --timeout=300
```

| Run | Result |
|---|---|
| base `5da7b235` | 117 passed |
| head `ed22d63f` | 136 passed |
| head's `test_catalog.py` against base source (regression sensitivity) | 8 failed, 109 passed |

The 8 failures are all `test_continuation_returns_the_next_page_while_the_client_ip_keeps_the_same_visible_servers`, for another external IP and another internal IP on each of tools, prompts, resources and templates. They fail on base and pass on head, which is the fixed behavior.

## Coverage at head (scoped to the two mapped production files, not project coverage)

```
python -m coverage run --rcfile=<branch=True, include=litellm/proxy/mcp_server/catalog.py,litellm/proxy/mcp_server/state_tokens.py> -m pytest <same two files> -q -n 0 -p no:cacheprovider --timeout=300
```

```
Name                                       Stmts   Miss Branch BrPart  Cover
litellm/proxy/mcp_server/catalog.py          629    186    146     21    68%
litellm/proxy/mcp_server/state_tokens.py      65      0     20      0   100%
TOTAL                                        694    186    166     21    71%
```

Changed executable lines: the patch adds none (it deletes one tuple element). Touched function `_caller_scope`: 6 of 6 statements covered, and it has 0 branches.

## Gates at head, merge base `5da7b235`

Commands were run from the head checkout with the line's venv on PATH.

| Gate | Command | Result |
|---|---|---|
| Ruff format | `ruff format --check --exclude '/enterprise/' litellm/proxy/mcp_server/catalog.py` | exit 0 |
| MCP operation boundary | `python litellm/scripts/check_mcp_operation_boundary.py` | exit 0 |
| Ruff, source tree | `cd litellm && ruff check .` | exit 0 |
| Ruff, test tree | `ruff check --config .github/linters/ruff-tests.toml tests` | exit 0 |
| Strict ruff rule counts | `python litellm/scripts/ruff_strict_gate.py --base 5da7b2353e560e137bfff716fa7247692fed7883` | exit 0 |
| Type discipline | `python litellm/scripts/type_discipline_gate.py --base 5da7b2353e560e137bfff716fa7247692fed7883` | exit 0 |
| Test quality | `python litellm/scripts/test_quality_gate.py --base 5da7b2353e560e137bfff716fa7247692fed7883` | exit 0 |
| Circular imports | `cd litellm && python ../tests/documentation_tests/test_circular_imports.py` | exit 0 |
| OpenAPI docs | `python litellm/scripts/openapi_docs_gate.py --base 5da7b2353e560e137bfff716fa7247692fed7883` | exit 0 |
| basedpyright budget | `python litellm/scripts/type_check_gate.py --base 5da7b2353e560e137bfff716fa7247692fed7883` | exit 0 |

OpenAPI and basedpyright passed on the third attempt. Earlier attempts failed during environment provisioning, before either gate measured the change. Import safety also passed, for 11 passing checks in total.

The worktree had 0 modified tracked files after the gates.

## Live scenario (the #55121 rig)

Synthetic paginated upstream with `/pub/mcp` and `/int/mcp` (each list pages a few items at a time; 10 items per catalog across both servers), two gateways with `--num_workers 2`, each on its own Postgres database and its own dedicated `redis-server` used for both `router_settings` and `general_settings.coordination_redis`, `mcp_internal_ip_ranges: ["127.0.0.1/32", "127.0.0.2/32"]`, `syn_pub` public and `syn_int` internal-only. One virtual key with both servers granted is used for every request. The client IP is the TCP source address.

```
python scripts/upstream.py 4195 upstream.jsonl
python scripts/make_config.py <checkout>/litellm/proxy/dev_config.yaml <redis_port> config.yaml
scripts/start_gateway.sh <checkout> <venv> <database> config.yaml <port> gw.log      # env: DATABASE_URL, LITELLM_MASTER_KEY, LITELLM_SALT_KEY
scripts/register.sh http://127.0.0.1:<port> <rig-dir> <tag>
python scripts/driver_min.py http://127.0.0.1:<port> peer <caller-key-file>
python scripts/driver_extra.py http://127.0.0.1:<port> <caller-key-file> <other-caller-key-file> upstream.jsonl
```

Results were the same for `tools/list`, `prompts/list`, `resources/list` and `resources/templates/list`.

| Scenario | base `5da7b235` | head `ed22d63f` |
|---|---|---|
| Full walk from one IP | 3 pages, 10 items, 10 unique | 3 pages, 10 items, 10 unique |
| Continuation, unchanged IP (127.0.0.1 -> 127.0.0.1) | next page | next page |
| Continuation, IP change with the same visible servers (127.0.0.1 -> 127.0.0.2) | `-32602 Pagination scope or snapshot changed; start a fresh listing` | next page |
| Continuation, IP change that removes a server (127.0.0.1 -> 127.0.0.3) | `-32602` | `-32602` |
| Continuation, IP change that gains a server (127.0.0.3 -> 127.0.0.1) | `-32602`, 0 upstream list calls | `-32602`, 0 upstream list calls |
| Another caller presents the cursor | `-32602`, 0 upstream list calls | `-32602`, 0 upstream list calls |

Not verified on this backport: the cross-worker walk and identical cursor replay from #55121 were not rerun.

## Interactive Claude Code 2.1.332

Claude Code connects through a forwarder that changes only the TCP source address: requests carrying a cursor leave from 127.0.0.2, all others from 127.0.0.1.

```
python scripts/lb_shim.py <listen-port> http://127.0.0.1:<gateway-port> flip shim.jsonl
scripts/claude_tui.sh <base|head> <caller-key-file>      # mcp.json: {"mcpServers":{"litellm":{"type":"http","url":"http://127.0.0.1:<listen-port>/mcp/","headers":{"Authorization":"Bearer ${MCPBP_CALLER_KEY}"}}}}
```

In the terminal: type `/mcp`, Enter. No model prompt was sent.

| | base `5da7b235` | head `ed22d63f` |
|---|---|---|
| `/mcp` pane | `litellm  couldn't load tools · connected` | `litellm  10 tools` |
| Forwarder log, `tools/list` without cursor from 127.0.0.1 | 200, 4 tools, next cursor | 200, 4 tools, next cursor |
| Forwarder log, `tools/list` with cursor from 127.0.0.2 | `-32602` | 200, 4 tools, then 200, 2 tools, no next cursor |

Screenshots are real terminal captures. PNG compression was changed for transport without changing pixels, dimensions or colors.

![Before](screenshots/stable_base_5da7b235_claude_mcp.png)

![After](screenshots/stable_head_ed22d63f_claude_mcp.png)


## Additional execution details

**Case 1 (stable pagination, base `5da7b235`, head `ed22d63f`): worker count, import safety, provisioning**

**Workers.** Both gateways were started with `python litellm/proxy/proxy_cli.py --config <cfg> --port <port> --num_workers 2 --detailed_debug --reload --use_v2_migration_resolver`. Neither log has the `"workers" flag is ignored` warning.

| Gateway | reloader | parent | server processes |
|---|---|---|---|
| base `5da7b235` | 114432 | 114717 | 114767, 114768 |
| head `ed22d63f` | 115077 | 115367 | 115427, 115428 |

**Import safety.** Exit 0 at head, printed `[from litellm import *] OK! no issues!`. Run as the Makefile target's Python command directly in the line's venv, not through `make`/`uv run`, to avoid another environment build:
```
env -u DATABASE_URL PYTHONPATH=<head checkout> <venv>/bin/python -c "import litellm; from litellm import *; print('[from litellm import *] OK! no issues!', litellm.__file__)"
```

**Provisioning**, once per gateway (own Postgres database, own Redis used for both `router_settings` and `general_settings.coordination_redis`). Migrations apply at gateway boot.
```
mkdir -p <rig-dir> && cd <rig-dir> && umask 077
python3 -c 'import secrets;print(secrets.token_hex(16))' > dbpw
python3 -c 'import secrets;print("sk-"+secrets.token_hex(16))' > master_key
python3 -c 'import secrets;print("sk-"+secrets.token_hex(16))' > salt_key
sudo -u postgres psql -c "CREATE ROLE mcpbp LOGIN PASSWORD '$(cat dbpw)'"
sudo -u postgres psql -c "CREATE DATABASE <database> OWNER mcpbp"
redis-server --bind 127.0.0.1 --port <redis_port> --save '' --appendonly no --daemonize yes

python scripts/upstream.py 4195 upstream.jsonl
python scripts/make_config.py <checkout>/litellm/proxy/dev_config.yaml <redis_port> config.yaml
scripts/start_gateway.sh <checkout> <venv> <database> config.yaml <port> gw.log   # env: DATABASE_URL, LITELLM_MASTER_KEY, LITELLM_SALT_KEY
scripts/register.sh http://127.0.0.1:<port> <rig-dir> <tag>
python scripts/driver_min.py http://127.0.0.1:<port> peer <caller-key-file>
python scripts/driver_extra.py http://127.0.0.1:<port> <caller-key-file> <other-caller-key-file> upstream.jsonl
```
- `make_config.py` also sets `store_model_in_db: true` and `mcp_internal_ip_ranges: ["127.0.0.1/32", "127.0.0.2/32"]`.
- `register.sh` creates the public and internal synthetic MCP servers and two virtual keys through the gateway API with the master key.
- The Postgres and Redis lines are the equivalent of what I ran; I did not keep my literal provisioning command lines.

**Caveats to carry into the PR**
- OpenAPI and basedpyright gates exited 0 on the third attempt. The first two failed in the native build before the gate ran (inherited `DATABASE_URL`, then stopped for disk reserve).
- Cross-worker walk and identical cursor replay were not rerun: unverified.

The full report with these sections is attached.


Exact coverage configuration used by run_tests.sh

```ini
[run]
branch = True
relative_files = True
include = litellm/proxy/mcp_server/catalog.py,litellm/proxy/mcp_server/state_tokens.py
```
