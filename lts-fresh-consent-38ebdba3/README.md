# LTS fresh consent at the final tip `38ebdba3`

Supplement to `../oauth-final-7245303e-38ebdba3/README.md`, which left one item open on LTS: a new authorization that receives a refresh token, followed by refresh and a second sign-in on that grant. That item is now observed. Nothing in the earlier directory was changed. Captured 2026-12-01 19:15 to 19:21 UTC

## What ran

LTS PR head `38ebdba3aa8732b9afe04e25155a156739776973` (PR 55435, confirmed unchanged before the run). Its production code is identical to the consolidated tip `f8f59c60` (empty production diff). The release base for comparison is `3961ecf4`, whose behavior is in the earlier directory and was not rerun

The gateway process ran from a clean git worktree checked out at `38ebdba3`. The startup log prints the import path of `litellm` and the worktree's `git rev-parse HEAD`, and both matched that worktree and SHA. `PYTHONPATH` was the worktree, its `enterprise` directory and its `litellm-proxy-extras` directory. One gateway process served the consent (started 19:01:45 UTC) and a second one, started the same way at 19:16:57 UTC, served the forced refresh and the second sign-in. The task database, Redis and the public TLS edge were the same throughout

Upstream is the real Atlassian remote MCP server and Atlassian's real authorization server. The consent was given once by a human in their own browser on the public origin. Everything else was driven by the verifier

## Setup and commands

Scripts are in `scripts/` here and in `../oauth-final-7245303e-38ebdba3/scripts/`. Paths, hostnames and keys are replaced or read from private files

1. `oauth_start_gw.sh <worktree> <venv> <database> <label>` starts the gateway on port 4412 behind the edge (`public_edge_router.py`)
2. `watch_accept.sh` polls the stored grant with `oauth_read_grant.py`, which prints field names, counts and hash prefixes only
3. The human opens `https://<public-gateway-host>/_start`. Each visit runs `oauth_fresh_login.sh`, which starts `claude mcp login --no-browser atlassian` in a terminal (`oauth_claude.sh <label> login`) and redirects the browser to that login's authorization URL
4. `oauth_claude.sh <label> list`, then `oauth_tools.py <key-file>` and `oauth_tools.py <key-file> atlassian_mcp-atlassianUserInfo '{}'`
5. `oauth_expire_cred.py` sets the stored `expires_at` into the past, the gateway is restarted to drop its in-memory token, and the read call is repeated
6. `oauth_connect_page.py <state-file>` opens `/_start` in a headless browser that has the gateway session but no Atlassian session, and clicks through

## Before the consent (same source, same database, 19:03 UTC)

The stored grant was the one issued by the base build: 35 scopes, no refresh token, no `offline_access`, and a scope-refusal note for `write:bitbucket:agent-interface`. This was read with `oauth_read_grant.py` and recorded in the verifier's notes. No JSON file of that read was saved, the same state is in the earlier directory

## Observed steps

1. 19:15:02 the gateway redirected the human's browser to Atlassian's authorize endpoint with 40 scopes including `offline_access`. One redirect, no second trip to Atlassian
2. 19:15:07 the grant was rewritten. `results/watcher_first_seen.json` and `results/grant_after_consent.json`: refresh token present, 36 scopes, `offline_access` granted, `connected_at` present, no `needs_scopes` field
3. 19:15:11 the Claude Code terminal printed `Authenticated with "atlassian"` (`results/cli_login_tail.txt`). The gateway logged `POST /authorize/complete` 303 and no 401
4. `claude mcp list` shows `✔ Connected` (`results/claude_mcp_list.txt`)
5. `tools/list` 200 with 26 tools (`results/tools_list.txt`). Read-only `atlassianUserInfo` 200, `isError` false (`results/read_call.txt`)
6. Forced refresh. `expires_at` moved to 2026-11-29 (`results/expire.txt`, `results/grant_expired_before_refresh.json`), gateway restarted, the read call returned 200 (`results/read_call_forced_refresh.txt`). Afterwards the access token hash prefix changed from `3ce1cdf75c` to `fe5972e0e0` and the refresh token hash prefix from `9b684db1fd` to `c93391e5c7`, with a new expiry, the same 36 scopes, `offline_access` and `connected_at` kept and no note (`results/grant_after_forced_refresh.json`). `claude mcp list` still `✔ Connected`
7. Second sign-in at 19:18. The gateway page offered "Finish connecting" with no "Connect" button, `POST /authorize/complete` returned, the terminal printed `Authenticated` again, and the edge logged no redirect to Atlassian (`results/second_login.txt`)
8. 19:21 the interactive Claude Code `/mcp` pane on this grant: `screenshots/lts_final_38ebdba3_claude_mcp_list_after_fresh_consent.png` (atlassian, 26 tools) and `screenshots/lts_final_38ebdba3_claude_mcp_detail_after_fresh_consent.png` (connected, authenticated, 26 tools). These are a real interactive session in a terminal, no `claude -p`. The public hostname in the detail image was covered with a labelled box after capture, nothing else was edited

## What this does not show

The refusal note was placed by the verifier with the product's own `record_oauth_scope_refusal`, for a scope chosen to make the next sign-in ask for more. Atlassian never refused that scope in a real call here. The authorization request did include it, and the new grant does not contain it: the grant is the previous 35 scopes plus `offline_access`. So this run shows the note being cleared by a completed sign-in and the request carrying the noted scope. It does not show a provider refusal being recorded, and it does not show a previously refused scope being granted. The merged-scope case is only shown against the synthetic MCP server in the earlier directory

The second sign-in was driven by the verifier's headless browser, not by the human. No operation that writes to Atlassian was attempted. No screen recording was made
