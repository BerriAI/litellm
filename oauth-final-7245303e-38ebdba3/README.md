# Final verification of the MCP OAuth backports, stable `7245303e` and LTS `38ebdba3`

Verification only. No product source was edited by the verifier and nothing here opens, changes or merges a PR

| | Stable 1.111.x line | LTS 1.108.x line |
|---|---|---|
| Before, release merge base | `5da7b2353e560e137bfff716fa7247692fed7883` | `3961ecf4edb94aebe06069afb3422c1d922ce155` |
| After, final tip | `7245303e62b132077852cd343f56b218e68c3eef` | `38ebdba3aa8732b9afe04e25155a156739776973` |
| Last tip that changed production code | `045a2617f4743c7422bf1e4bbe71c160535b29a5` | `f8f59c609dc16d8a2ee584d7c9011f7ddd4bf443` |
| `git diff <production tip> <final tip> -- litellm enterprise` | empty | empty |

The commits after the production tip add tests only (89 lines in 3 test files). Live and barrier evidence captured at the production tip therefore applies to the final tip, and each such item below is labelled with the SHA it was captured at. Tests, coverage and gates were rerun at the final tip

## Open item: fresh `offline_access` issuance on LTS

Not yet observed on LTS at the final source. It needs one human acceptance on Atlassian's consent screen, which was requested and is pending. Until then the LTS grant in the task database is the one issued by the base build: 35 scopes, no refresh token, no `offline_access`. Every LTS live result below runs on that retained grant and none of them shows a refresh token being issued or used on LTS. The stable line has this evidence (fresh acceptance at an earlier head with the same authorization request, then refresh at the production tip, see the stable After section)

## Shared setup

Gateway started from a source checkout of the SHA named in each step, no image and no wheel

```
python litellm/proxy/proxy_cli.py --config config.yaml --host 127.0.0.1 --port <port> --num_workers 1 --detailed_debug --use_v2_migration_resolver
```

`config.yaml` (sanitized, the private-origin file. The public-origin file differs only in the Redis port)

```yaml
model_list: []
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
  coordination_redis:
    host: 127.0.0.1
    port: <redis port>
router_settings:
  redis_host: 127.0.0.1
  redis_port: <redis port>
mcp_servers:
  atlassian_mcp:
    url: https://mcp.atlassian.com/v2/mcp
    transport: http
    auth_type: oauth2
    oauth2_flow: authorization_code
    allow_all_keys: true
```

Environment, names only: `LITELLM_MASTER_KEY`, `LITELLM_SALT_KEY`, `DATABASE_URL`, `PROXY_BASE_URL`, `UI_USERNAME`, `UI_PASSWORD`. Postgres and Redis are local and task-owned

Claude Code, interactive commands as a user runs them

```
claude mcp add --transport http atlassian <gateway>/atlassian_mcp/mcp
claude mcp login --no-browser atlassian      # prints the authorization URL, opened in a browser
claude mcp list
claude                                       # then /mcp, Enter
```

Two origins were used and are named per step. Public: the gateway behind a TLS edge with a public hostname, used for every run that involved the human's browser. Private: `http://127.0.0.1:4413` as `PROXY_BASE_URL`, no edge, no TLS, own Redis, Claude Code talking to the gateway directly. The private origin was used so that the public LTS rig could stay untouched while the acceptance is pending

Read calls go through the gateway with a virtual key: `scripts/priv_tools.py <keyfile>` (initialize, `tools/list`) and `scripts/priv_tools.py <keyfile> atlassian_mcp-atlassianUserInfo '{}'`. Grant inspection is `scripts/oauth_read_grant.py`, which prints counts, booleans and 10-character hash prefixes only

Three kinds of evidence are kept apart throughout
- Real Atlassian: the cases under Before and After
- Synthetic local MCP server with its own OAuth server (`scripts/fake_scope_mcp.py`): the scope-refusal section. Atlassian was never observed returning `insufficient_scope` and nothing here claims it did
- Database barrier scenarios on synthetic grant rows: the concurrency section

## Stable

### Before (`5da7b235`)

Captured 2026-12-01 01:17 to 01:20 UTC on the public origin with the human's own browser. Not rerun, the base is unchanged. Files: `../stable-oauth/live_base/`, `screenshots/stable_base_5da7b235_claude_mcp_before_consent.png`

#### Sign in from Claude Code

1. `claude mcp login --no-browser atlassian`, URL opened in the browser. The gateway page shows Connect
2. Connect goes to Atlassian. The authorization request carries 39 scopes and no `offline_access`
3. The human picks the site and accepts. The browser returns to the gateway page, which shows Connect again
4. Connect goes to Atlassian again. The gateway log shows the same register and authorize routes repeating
5. Stored grant after the acceptance: access token present, no refresh token, 35 of 39 scopes, `offline_access` not granted

#### List tools and read

1. Not reachable, Claude Code never finishes signing in. `claude` then `/mcp` shows the server needing authentication

#### Token refresh

1. Not possible, the stored grant has no refresh token

#### Sign in again on the existing grant

1. Same as the first case, every attempt goes back to Atlassian

### After (production tip `045a2617`, tests and gates at `7245303e`)

Fresh acceptance captured 2026-12-01 01:30 UTC at the earlier stable head `73535dbb` on the public origin (files `../stable-oauth/live_head/`, and `../stable-oauth-combined-64fb5324/` for the first completed sign-in on that grant). Steps 3 onward of the first case and the other three cases were captured at `045a2617` on the private origin with the grant that acceptance produced, no new consent. Files: `stable/production_tip/live/`, `screenshots/stable_head_045a2617_claude_mcp_list.png`, `screenshots/stable_head_045a2617_claude_mcp_detail.png`

#### Sign in from Claude Code

1. At `73535dbb`: Connect goes to Atlassian with 40 scopes including `offline_access`, the human accepts, and the stored grant has 36 scopes with `offline_access` and a refresh token
2. At `73535dbb`: the Connect page still sends the browser back to Atlassian and Claude Code does not finish signing in. Atlassian granted 36 of the 40 requested scopes and that head treated a partial grant as not connected. The later commits on this branch fix that, which steps 3 and 4 show
3. At `045a2617`: `claude mcp login --no-browser atlassian`, the gateway page shows Finish connecting
4. Finish connecting returns `303` from `POST /authorize/complete`, Claude Code prints `Authenticated with "atlassian"`, 0 requests to Atlassian

#### List tools and read

1. `claude mcp list` shows `✔ Connected`. `claude` then `/mcp` shows connected, authenticated, 26 tools (screenshots)
2. `tools/list` returns 200 with 26 tools
3. `tools/call atlassian_mcp-atlassianUserInfo` returns 200 with `isError` false

#### Token refresh

1. Grant before: 36 scopes, `offline_access`, refresh token present, `connected_at` present
2. The stored expiry is moved into the past (`scripts/oauth_expire_cred.py`) and the gateway is restarted
3. `tools/call atlassian_mcp-atlassianUserInfo` returns 200 with `isError` false
4. Grant after: access and refresh token hash prefixes both changed, still 36 scopes with `offline_access`, `connected_at` kept, no refusal note

#### Sign in again on the existing grant

1. `claude mcp login --no-browser atlassian` after the refresh, the page shows Finish connecting
2. `303` from `POST /authorize/complete`, `Authenticated`, 0 requests to Atlassian

#### Final tip smoke (`7245303e`, private origin)

1. `tools/list` 200 with 26 tools, `tools/call atlassian_mcp-atlassianUserInfo` 200 with `isError` false, `claude mcp list` Connected, on the retained stable grant. `stable/final_tip/smoke/smoke.txt`

## LTS

### Before (`3961ecf4`)

The acceptance and the stored grant were captured 2026-12-01 03:32 UTC on the public origin with the human's own browser (the loop was reported by the human, grant summary in `../lts-oauth-combined-e8e5d2d3/`). The interactive pane and the redirect were captured 2026-12-01 07:50 UTC on the private origin, from the base source on a copy of the task database holding that same grant, stopping at Atlassian's sign-in page with no sign-in and no consent. Files: `lts/baseline_pane/`, `screenshots/lts_base_3961ecf4_claude_mcp_needs_sign_in.png`

#### Sign in from Claude Code

1. `claude mcp login --no-browser atlassian`, URL opened in the browser
2. The stored grant exists (35 scopes, no refresh token), yet the gateway answers `307` on the authorize route and the browser lands on `auth.atlassian.com/authorize`, then Atlassian's sign-in page. No Finish connecting step is offered
3. With the human's browser this is the loop: accept, return to Connect, sent to Atlassian again

#### List tools and read

1. `claude` then `/mcp` shows `atlassian`, Status `needs sign-in` (screenshot)

#### Token refresh

1. Not possible, the stored grant has no refresh token

#### Sign in again on the existing grant

1. Same as the first case

### After (production tip `f8f59c60`, tests and gates at `38ebdba3`)

All on the retained base-issued grant, no new consent. Public-origin steps: `lts/production_tip/live/`. Private-origin pane on a copy of the task database: `lts/production_tip/live_private_pane/`, `screenshots/lts_head_f8f59c60_claude_mcp_detail.png`. The task database carries a scope-refusal note on this grant that the verifier placed there with the product's own `record_oauth_scope_refusal`, so that the pending acceptance exercises re-authorization. For the steps marked "note removed" the note was taken off for the capture, and put back afterwards on the public database

#### Sign in from Claude Code

1. Note removed. `claude mcp login --no-browser atlassian`, the gateway page shows Finish connecting
2. `200` from `POST /authorize/complete` through the edge (`303` on the private origin), Claude Code prints `Authenticated with "atlassian"`, 0 requests to Atlassian
3. Note in place. The same sign-in is sent to `auth.atlassian.com/authorize` with 40 scopes including `offline_access`. A signed-out headless browser got Atlassian's error page there, not a usable form, so this step shows the request only
4. Pending: the human's acceptance of that request, then a grant with a refresh token and the note cleared

#### List tools and read

1. Note removed. `claude mcp list` shows `✔ Connected`. `claude` then `/mcp` shows connected, authenticated, 26 tools (screenshot, private origin)
2. `tools/list` returns 200 with 26 tools
3. `tools/call atlassian_mcp-atlassianUserInfo` returns 200 with `isError` false

#### Token refresh

1. Pending the acceptance. The retained grant has no refresh token, so nothing can be refreshed and nothing here should be read as a refresh on LTS
2. The refresh code path is the same change as on stable and is covered at this tip by the mapped unit tests and the barrier scenarios below

#### Sign in again on the existing grant

1. Note removed. A second `claude mcp login` again shows Finish connecting and completes with 0 requests to Atlassian

#### Final tip smoke (`38ebdba3`, private origin, copy of the task database, note removed in the copy)

1. `tools/list` 200 with 26 tools, `tools/call atlassian_mcp-atlassianUserInfo` 200 with `isError` false, `claude mcp list` Connected. `lts/final_tip/smoke/smoke.txt`

## Scope refusal and re-authorization, synthetic MCP server through the gateway

Local server `scripts/fake_scope_mcp.py` answers a chosen operation with HTTP 403 and `WWW-Authenticate: Bearer error="insufficient_scope", scope="<scope>"`. Gateway from source, Claude Code signs in to it the normal way. Run with `scripts/fx_matrix.sh` and `scripts/fx_reauth.sh`. Outputs in `fixture/`

| Step | Stable `045a2617` | LTS `f8f59c60` |
|---|---|---|
| Refusal note recorded on the caller's grant, per operation (`tools/list`, `tools/call`, `prompts/list`, `prompts/get`, `resources/list`, `resources/templates/list`, `resources/read`) | 7 of 7 | 7 of 7 |
| Next Claude Code sign-in asks the authorization server for the prior scopes plus the refused one | yes, 6 plus 1 | yes, 8 plus 1 |
| New grant holds the merged scopes and the note is cleared | yes | yes |
| `resources/read` afterwards | 200 | 200 |

## Concurrency and legacy grants, database barrier scenarios

`scripts/review_boundary_checks.py` (A to G) and `scripts/review_legacy_grant_checks.py` (H0 to H9, each on a current grant and on a legacy grant without `connected_at`) run the product's grant functions against a task database with explicit barriers and a local token endpoint. Captured at `1085dc88` (stable) and `bb73dc44` (LTS), whose production code is identical to the production tips, and again under coverage at the production tips

| | Stable | LTS |
|---|---|---|
| A to G | 7 of 7 pass | 7 of 7 pass |
| H1 to H9, current grant | 9 of 9 pass | 9 of 9 pass |
| H1 to H9, legacy grant | 9 of 9 pass | 9 of 9 pass |

Review findings and their evidence are in `../review-findings-dc13225e-6fce52ad/` (replica-routing claim: false positive with a runtime spy, legacy grant claim: confirmed and repaired, delegated listing fixture: test input corrected)

## Tests, coverage and gates

| | Stable `7245303e` | LTS `38ebdba3` |
|---|---|---|
| The 4 new test cases alone | 4 passed | 4 passed |
| 7 mapped test files at the final tip | 2,981 passed, 0 failed | 2,784 passed, 0 failed |
| 3 outbound-credential test files on the release base | 59 passed | 59 passed |
| Tests of the production tip on old-tip production (`64fb5324`, `e8e5d2d3`) | 50 failed, 2,927 passed | 50 failed, 2,730 passed |
| Same tests on the release base | does not collect, `record_oauth_scope_refusal` does not exist there | same |
| Changed executable lines vs release base, unit tests only | 113 of 114 | 113 of 114 |
| Changed executable lines, unit tests plus barrier supplement | 114 of 114 | 114 of 114 |
| 10 gates plus import safety at the final tip | all exit 0, type check on its second run (see below) | all exit 0 |

- On stable the type-check gate exited 1 on its first run because the gate could not provision its own environment (`uv sync` failed while building the package, before basedpyright ran). That is a verification infrastructure failure, the cause was not identified further, and its log is kept as `stable/final_tip/gates/gate_type_check.log`. The gate was run once more at the same SHA in the same worktree, provisioned, and exited 0 with 94,298 errors total against the base ceiling, the same total as at `045a2617` (`retry_type_check.log`). No source was changed for this
- The 50 old-tip failures are the same 8 new or changed test functions on both lines, which is the regression sensitivity. Release-base results for the 4 unchanged mapped files were recorded earlier and are reused (`../stable-oauth/`, `../lts-oauth-combined-e8e5d2d3/`)
- The two coverage figures are separate measurements and are not merged into one claim. The unit figure comes from `coverage run -m pytest` over the 7 mapped files in one process with branch coverage. The supplement is the barrier scripts above run under the same coverage settings at the production tip (`supp_cov.sh`), combined with `coverage combine`. Nothing is excluded and no threshold is waived
- The one changed line unit tests do not execute is the early return in the refusal retry of `_record_oauth_scope_refusal` (stable `db.py` 2008, LTS 1980), taken when the row is gone, undecodable or unchanged on re-read. Barrier scenarios H6 and H8 execute it against a real database

Touched functions, branches at the final tip, unit tests only

| Function | Stable | LTS | Missed arcs |
|---|---|---|---|
| `_store_refreshed_oauth_credential` | 12 of 12 | 12 of 12 | none |
| `store_user_oauth_credential` | 16 of 16 | 16 of 16 | none |
| `get_user_oauth_credential` | 4 of 4 | 4 of 4 | none |
| `_note_scope_refusal` | 2 of 2 | 2 of 2 | none |
| `_record_oauth_scope_refusal` | 9 of 10 | 9 of 10 | the changed line above, 10 of 10 with the supplement |
| `AuthorizationCodeRefresher._refresh` | 12 of 14 | 12 of 14 | untouched lines: server not found, identity-binding enforce check |
| `_store_per_user_token_server_side` | 3 of 4 | 3 of 4 | untouched line: no access token |
| `_vendor_credential_state` | 3 of 4 | 3 of 4 | untouched line: no database client |
| `refresh_user_oauth_token` | 7 of 14 | 7 of 14 | untouched lines: binding check, missing refresh token or token URL, non-403 error, empty access token |
| `get_tools_page` | 17 of 20 | 17 of 20 | untouched lines: static header merge |
| `_call_regular_mcp_tool` | 28 of 40 | 29 of 42 | untouched lines: header merging |

Every missed arc with its source line is listed in `<line>/final_tip/branch_miss_attribution_head.txt` (unit only) and `branch_miss_attribution_combined.txt` (with the supplement), produced by `scripts/branch_attr.py`

Rerun from a checkout of the final tip

```
coverage run --rcfile=<line>/final_tip/coveragerc -m pytest <7 mapped test files> -q -n 0
coverage json -o head.json
python scripts/changed_line_cov.py <checkout> <release base sha> head.json <8 production files>
python scripts/branch_attr.py <checkout> <release base sha> head.json <8 production files>
```

`scripts/final7_run.sh` is the exact runner, `scripts/gates_stable.sh` and `scripts/gates_lts.sh` run the gates

## Interactive Claude Code evidence, what exists and what does not

| Capture | Exists |
|---|---|
| Stable base pane before consent | yes, `screenshots/stable_base_5da7b235_claude_mcp_before_consent.png` |
| Stable production tip pane, list and detail | yes |
| LTS base pane | yes, private origin, copy of the task database |
| LTS production tip pane | yes, private origin, copy of the task database, note removed in the copy |
| LTS pane after a fresh acceptance | no, pending |
| Screen recording | no, none was made |
| The human's browser screens of the loop | not saved by the verifier |

All sign-ins were driven with `claude mcp login` in a terminal and `/mcp` in the interactive pane. `claude -p` was not used

## Resources and cleanup

Left running on purpose: the public LTS gateway at `f8f59c60` with its edge, Redis and task database, for the pending acceptance. Everything else used here was task-owned and local (private gateway, second Redis, synthetic MCP server, fixture gateways, a copy of the LTS task database) and was stopped or emptied after the last capture. Worktrees were clean after every run (`gates_dirty_after.txt` is 0)
