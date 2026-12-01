# Stable OAuth backport, combined #51788 + #55123

Candidate `64fb53241c3244010178bfb34249eb592b0cc813` on `litellm_backport_mcp_refresh_scope_stable_1_111_x`, base `5da7b2353e560e137bfff716fa7247692fed7883`. The previous tip `73535dbb481739bb41e509a9e1d214dcd24794c5` (#55123 only) is an ancestor. The one new commit carries main commit `96e2df461de8cb8c25873289b426be346417d6e0` (#51788). Its changed lines under `litellm/` are identical to the main commit, 111 changed lines compared line for line

## Why #51788 is needed

On the old tip the Connect page treats a stored grant as connected only when every requested scope is in it (`grant_covers_scopes`). The provider granted 36 of the 40 requested scopes, so the page sent the browser back to the provider on every visit and the Claude Code login never finished. That is recorded in `../stable-oauth/`. With #51788 the grant is connected unless it carries a `needs_scopes` note written after the provider refused a call for a scope

## Live result on the same stored grant

The grant is the one saved during the earlier run on `73535dbb` (36 scopes including `offline_access`, refresh token). No new consent was given. The browser part was driven headless through the same edge as before

| Step | Old tip `73535dbb` (recorded earlier) | Combined `64fb5324` |
|---|---|---|
| Connect page with the grant stored | redirects to the provider again | "Finish connecting", no provider request |
| `POST /authorize/complete`, CLI `POST /token` | not reached | 303, 200 |
| Claude Code `mcp login` | never finished | "Authenticated", exit 0 |
| `claude mcp list` | not connected | Connected |
| `tools/list` with a virtual key | 26 tools | 26 tools |
| Read-only `atlassianUserInfo` | 200 | 200, `isError` false |
| Forced refresh (grant marked expired, gateway restarted) | tokens rotated | both tokens rotated, new eight hour expiry, 36 scopes kept |
| Grant carries a `needs_scopes` note | not applicable | Connect page goes to the provider authorize URL with 40 scopes including `offline_access` |

Files are in `live_head/`. Token values never appear, only SHA-256 prefixes that show rotation

## Tests and gates

| | Result |
|---|---|
| Mapped tests at base (4 files) | 2848 passed |
| Mapped tests at head | 2884 passed |
| Head test files on base source | 25 failed, 2699 passed, 1 file cannot be imported because it imports `record_oauth_scope_refusal` |
| Changed executable lines under `litellm/` | 42 of 42 executed |
| Gates against `5da7b235` | format, MCP boundary, ruff `litellm`, ruff `tests`, strict ruff counts, type discipline, test quality, circular imports, OpenAPI docs, basedpyright, import safety, all exit 0 |

The 25 failures are all in the tests added or changed by #51788 and #55123, listed in `results/sensitivity2.pytest.log`. `results/sensitivity.pytest.log` is the first attempt, which stopped at the import error

## Not verified

- The provider itself returning `insufficient_scope`. The note was written with the product function `record_oauth_scope_refusal` against the task database, then removed by the rig. The path from a real 403 to the note is covered by the unit tests only
- A new consent clearing the note. No consent was requested on this build
- The old-tip column was not rerun in this session
- GitHub CI status
