# Main scope-refusal recovery: baseline f8d7ea42 vs candidate 0d9ceb2b

Verification evidence only. Nothing here changes product code. The candidate is one commit on the main baseline, opened as PR #55550.

| | SHA |
|---|---|
| Baseline (merge base) | `f8d7ea422d124b5b25f1d6eba3c19578c5738ac8` |
| Candidate | `0d9ceb2be78f491cd50030755399633931548876` |

`git merge-base` of the two is the baseline. The diff touches `litellm/proxy/mcp_server/db.py` (9 lines), `litellm/proxy/mcp_server/mcp_server_manager.py` (30 lines) and their two mapped test files. No Rust or Cargo input changes, so the same Rust bridge artifact serves both sides.

A later test-only commit, `1cc30569`, is covered in `final-tip-1cc30569/README.md`. Everything else in this file was run at `0d9ceb2b`.

## Setup

- Rust bridge: CI artifact `rust-bridge-46722829835-1` (id 15526529988) from workflow run 46722829835, whose head SHA is the baseline. 102198826 bytes, sha256 `6af36597668ca507c0ab1d629d68071e7b5a824529da67f5aa37c9b38a4556b0`, matched after download. No local Rust build.
- The artifact needs glibc 2.39 and the host has 2.35, so everything runs in a `python:3.12-slim` container (glibc 2.41, Python 3.12.16) with host networking. The source worktree is mounted read-only at `/src` for the live runs and tests.
- Dependencies come from the baseline's `uv.lock` export in a dedicated environment. Prisma client generated from the baseline schema. Task-owned Postgres database with one synthetic user and server.
- Gateway: 2 workers plus Redis, config in `scripts/gateway_config.yaml`, start script `scripts/harness_gw.sh`. A source checkout does not expose `litellm_cli`, `gateway` or package metadata for `litellm`, so the container `PYTHONPATH` adds the checkout's `litellm/cli` under that name, `litellm/runtime`, and the `dist-info` directory from the CI wheel. No install and no tracked file changed.
- MCP provider: `scripts/fake_scope_mcp.py`, a local MCP server with its own OAuth authorization server. A refused method answers HTTP 403 with `WWW-Authenticate: Bearer error="insufficient_scope", scope="admin:x"`. All tokens are synthetic.
- Stored grant reads go through `scripts/main_fx_grantd.py`, one long-lived process with one database client. It prints scope count, refresh token presence and `needs_scopes`, never token values.

## 1. Refusal matrix through the gateway (2 workers + Redis)

Commands: `scripts/main_fx_matrix.sh` and `scripts/main_fx_bodies.py`, same key, grant and fixture on both sides. The note is cleared before each row.

| Operation refused | Caller sees (both sides) | `needs_scopes` on baseline | `needs_scopes` on candidate |
|---|---|---|---|
| `tools/list` | 200, 0 tools | `['admin:x']` | `['admin:x']` |
| `tools/call` | 403 with the `insufficient_scope` challenge | `['admin:x']` | `['admin:x']` |
| `prompts/list` | 200, 0 prompts | none | `['admin:x']` |
| `prompts/get` | 200 with a JSON-RPC error | none | `['admin:x']` |
| `resources/list` | 200, 0 resources | none | `['admin:x']` |
| `resources/templates/list` | 200, 0 templates | none | `['admin:x']` |
| `resources/read` | 200 with a JSON-RPC error | none | `['admin:x']` |

Full caller responses are in `baseline/refusal_bodies_2workers.json` and `candidate/refusal_bodies_2workers.json`. `caller_bodies_baseline_vs_candidate.txt` compares status, `WWW-Authenticate`, content type and parsed body for the allowed and the refused call of each operation: 14 pairs, 0 different. The baseline was also run with 1 worker (`baseline/refusal_matrix_1worker.txt`) with the same result. No case needs a single worker or a reload.

## 2. Grant races (product functions, real Postgres row, explicit barriers)

Command: `scripts/main_grant_checks.py litellm.proxy.mcp_server.db`. 15 scenarios on each of 3 grant shapes (with `grant_id` and `connected_at`, with `connected_at` only, with neither), 45 rows. The script calls the product's own grant functions from the checkout and holds a local token endpoint open to force each ordering. Worker count does not apply.

`grant_checks_baseline_vs_candidate.diff` is the whole difference. Three rows change, all on the grant with neither field:

- H1, refusal reads, refresh completes, refusal writes. Baseline loses the note, candidate keeps `['write:b']` on the refreshed grant.
- I2, refusal reads, grant invalidated, refusal writes. Baseline records no note, candidate records it. The access token stays blank and the grant stays hidden from callers on both sides, so the note does not restore the grant.
- H5, two refusals reading the same row. Same two scopes, stored in the other order.

Unchanged on all shapes: new consent wins over a racing refusal or refresh, a deleted row or a BYOK replacement is not touched, an invalidated grant stays hidden, and a new consent after a note and an invalidation stores the new grant with no note.

Row I4 (refresh in flight while the grant is invalidated) is printed as FAIL by the script on both sides and on all three shapes. That is the script's expectation being stricter than the product: the refreshed tokens are stored after the invalidation. It is existing main behaviour, identical before and after, and outside this change.

## 3. Tests

Runner: `scripts/harness_pt.sh` (pytest in the same container).

- The 26 cases the candidate adds (`test_refusal_read_before_a_save_lands_only_on_the_same_grant`, `test_managed_prompt_or_resource_refusal_notes_only_an_insufficient_scope_on_the_callers_grant`): 26 passed, `candidate/focused_new_tests.log`.
- The same 26 with the baseline's `db.py` and `mcp_server_manager.py` bind-mounted over the candidate's inside the container, no tracked file modified: 10 failed, 16 passed, `candidate/sensitivity_new_tests_on_baseline_prod.log`. The 10 are the 8 prompt and resource `insufficient-scope` cases and the legacy refresh and invalidate cases.
- `tests/unit/proxy/mcp_server/test_db_credentials.py` and `test_mcp_server_manager.py` in full with branch coverage: 1826 passed, `candidate/mapped_cov.log`.
- Changed lines, `candidate/changed_line_branch_coverage.txt`: `db.py` 1 of 1 executable changed line covered with both branches taken, `mcp_server_manager.py` 18 of 18 executable changed lines covered, no branch points on them.

## 4. Gates against the merge base

Runner: `scripts/harness_gates.sh` and `scripts/harness_gates_in.sh`, ruff 0.15.3, logs in `candidate/gates/`. All exit 0: ruff format on the changed files, MCP operation boundary, ruff on `litellm`, ruff on `tests`, strict ruff delta, type discipline delta, test quality delta, circular imports, and the two migration checks. The three delta gates computed base counts locally at `f8d7ea42` and report no rule grew.

## 5. Next sign-in after a refusal (candidate only, gateway HTTP routes, not the dashboard)

A source checkout of main has no dashboard build, so `/ui/connect` returns 404 here. `scripts/main_fx_connect.py` sends the requests the dashboard Connect button and Finish form send, read from `hooks/useUserMcpOAuthFlow.tsx`, `components/networking.tsx` and `components/chat/ConnectFlowBanner.tsx`: `POST /v2/login`, `GET /authorize/flow`, `POST /v1/mcp/server/oauth/{id}/register`, `GET /v1/mcp/server/oauth/{id}/authorize`, the provider redirect and gateway `/callback`, `POST /v1/mcp/server/oauth/{id}/token`, `POST /v1/mcp/server/{id}/oauth-user-credential`, then `POST /authorize/complete`. The sign-in itself is started by Claude Code (`claude mcp login`) and the final code is delivered to its loopback listener. PKCE and state are generated by the script, not by the page, so this is not a UI end-to-end run.

Observed in `candidate/consent/consent_scope_upgrade.txt`, 2 workers plus Redis:

1. First sign-in stores a grant with 6 scopes and no note. All 7 operations return 200.
2. The fixture refuses `resources/read` unless the token carries `admin:x`. The caller gets 200 with the JSON-RPC error and the grant now has `needs_scopes ['admin:x']`.
3. The next sign-in: `GET /authorize/flow` lists the 5 configured scopes, and the gateway's authorize route sends the provider a request for those plus `offline_access` and `admin:x`. The fixture grants all 7.
4. The stored grant has 7 scopes including `admin:x` and no note. Claude Code prints that it is authenticated.
5. All 7 operations return 200, including `tools/list`, `tools/call` and the previously refused `resources/read`.

This sequence was not repeated on the baseline. The candidate does not change the sign-in code.

## 6. Wider MCP unit directory

`tests/unit/proxy/mcp_server` in full on the candidate: 7988 passed, 22 failed, 1 skipped (`candidate/mcp_dir_regression.log`). The 22 are 21 tests in `test_semantic_tool_filter.py` (`No module named 'semantic_router'`) and 1 in `test_mcp_tool_search.py` (`No module named 'psutil'`). Both modules are absent from this environment. The same 22 fail with the baseline's two production files mounted (`baseline/regression_failures_on_baseline_prod.log`), so they are not attributed to the candidate.

## What this does not show

- No UI end-to-end run on main. A source checkout of main has no dashboard build, so the Connect page is not served in this rig. Section 5 drives the same gateway routes over HTTP instead.
- The canonical basedpyright delta gate and the OpenAPI docs gate were not run here, because each provisions its own environment or builds the base's native module. As a weaker substitute, basedpyright 1.39.7 from the existing environment on the two changed files reports the same count at base and head (`candidate/gates/basedpyright_changed_files_*.txt`). The absolute count reflects this environment, not the canonical one. CI on the PR is the authority for both gates.
- The provider is a local fixture. Nothing here is a claim about a real third-party provider.
- Row I4 above is recorded, not judged.
