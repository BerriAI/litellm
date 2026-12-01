# Stable OAuth backport of #55123, independent verification

Branch `litellm_backport_mcp_refresh_scope_stable_1_111_x`, head `73535dbb481739bb41e509a9e1d214dcd24794c5`, base `5da7b2353e560e137bfff716fa7247692fed7883`

Production change is in `litellm/proxy/mcp_server/discoverable_endpoints.py` (13 added or changed lines, 2 removed). The main branch `needs_scopes` merge is not part of this backport

## Mapped tests and coverage

Runner is `scripts/run_tests.sh`, test file `tests/unit/proxy/mcp_server/test_discoverable_endpoints.py`

| Run | Result | Log |
|---|---|---|
| base source, base tests | 872 passed | `results/base.pytest.log` |
| head source, head tests | 914 passed | `results/head.pytest.log` |
| base source, head tests | 15 failed, 899 passed | `results/sensitivity.pytest.log` |

All 15 failures on base source are parametrizations of the 5 new refresh-scope tests, so they are caused by the change and expected

Coverage of the touched file at head is 1227 statements, 119 missed, 418 branches, 38 partial, 88% (`results/head.report.txt`). All 8 executable added or changed lines ran. `_with_server_refresh_scope` has 4 of 4 statements and 2 of 2 branches, `_managed_authorization_scope` has 10 of 10 statements (`results/changed_lines.txt`)

## Gates

Merge base for every gate was the exact base SHA above, never main. `results/gates/gates.summary` records exit 0 for ruff format, MCP operation boundary, ruff source tree, ruff test tree, strict rule count, type discipline, test quality, circular imports, OpenAPI docs, type check, and import safety

## Live flow against the real provider

Both builds ran from source with 2 workers, the same `scripts/oauth_config.yaml` (an `oauth2` authorization_code server with no client credentials and no configured scopes), one dedicated Redis for router and coordination, and a fresh task database each. Login was started by interactive Claude Code (`claude mcp login`) and consent was given by a human in a browser. Every upstream redirect came from `GET /v1/mcp/server/oauth/<id>/authorize`

| | Base `5da7b235` | Head `73535dbb` |
|---|---|---|
| Scopes sent to the provider | 39, no `offline_access` | 40, with `offline_access` |
| Grant saved by the gateway | 35 scopes | 36 scopes, the same 35 plus `offline_access` |
| Refresh token saved | no | yes |
| Connect page after the grant is saved | starts authorization again | starts authorization again |
| Claude Code localhost callback | not reached | not reached |
| `tools/list` with the grant owner's virtual key | not run | 200, 26 tools |
| Read-only `tools/call` (`atlassianUserInfo`) | not run | 200, no error |
| Forced upstream refresh | not possible, no refresh token | access and refresh token both replaced, new 8 hour expiry, 36 scopes kept, call 200 |

Files are in `live_base/` and `live_head/`. Token values, authorization codes, state values and tool response bodies are not recorded. Tokens are compared by a 10 character SHA-256 prefix only

## Limits of this evidence

A full Claude Code login did not complete on either build. The provider granted this account fewer scopes than requested, and the release line treats a saved grant that does not cover every requested scope as not connected, so the Connect page authorizes again. That check is the same on base and head and is outside this backport. No successful CLI callback is claimed

The provider `invalid_request` error described for the baseline was not reproduced. The baseline completed the code exchange and saved a 35 scope grant without a refresh token

The refresh was forced by backdating `expires_at` in the task database row (`scripts/oauth_expire_cred.py`) and restarting the gateway. Backdating alone did not trigger a refresh, the first call after it still returned 200 with unchanged tokens. The cause was not investigated

The tool calls used a virtual key created for the gateway user that owns the grant, not Claude Code's own gateway token. One read-only tool was called, no write tools, no model inference

Not exercised live and covered by the mapped tests only are prior grant merging, omitted, narrower and explicitly empty token response scopes, and passthrough and unmanaged OAuth modes
