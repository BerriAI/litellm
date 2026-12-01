# LTS combined OAuth backport (#51788 + #55123), interim verification

Status: INTERIM, not merge-ready. Written 2026-12-01 06:20 UTC. Verification only, no source edits by the verifier

| | SHA |
|---|---|
| Base (`lts/1.108.x` merge base) | `3961ecf4edb94aebe06069afb3422c1d922ce155` |
| Previous #55123-only tip | `e241f7e8cd961c6d26e03b372ff4cb15adca8c93` |
| Combined tip, fully tested | `99c3d0ce69d10ae5dee7d4e4a7f142e0ccca2370` |
| Final tip (test-only fixture repair) | `e8e5d2d3c6fe5498012358876f007a7ada3894b7` |

`e8e5d2d3` is one commit on `99c3d0ce`, one test file, one line. `git diff 99c3d0ce e8e5d2d3 -- litellm` is empty, so production code is identical at both tips

## Pending, explicitly not verified yet

- Forced refresh at the combined build. The only retained LTS grant came from the base build, so it has no refresh token and no `offline_access`. One new user acceptance is required
- A fresh saved grant clearing `needs_scopes`. The note is left on the retained grant so that acceptance proves it
- Full mapped tests, base sensitivity, coverage and the 10 gates plus import safety at `e8e5d2d3`. Running at the time of writing. Only the four formerly affected cases have been run at `e8e5d2d3`
- The provider itself returning `insufficient_scope`. The note was written with the product function `record_oauth_scope_refusal` against the task database. The upstream path is covered by unit tests only
- GitHub CI and open bot review findings on the #51788 code

## Tests and gates

| | `99c3d0ce` vs `3961ecf4` | `e8e5d2d3` |
|---|---|---|
| Base mapped tests (4 files) | 2651 passed | pending |
| Head mapped tests | 2 failed, 2685 passed | pending |
| The 4 cases of `test_managed_listing_refused_for_a_scope_notes_it_on_the_callers_grant` | 2 failed, 2 passed | 4 passed (`results-e8e5d2d3/four_cases.log`) |
| Head tests on base source | 26 failed, 2501 passed, 1 file not importable on base | pending |
| Changed executable production lines covered | 42 of 42 | pending |
| 10 gates plus import safety | all exit 0 | pending |

The 2 failures at `99c3d0ce` were the unpaginated cases. The test made `client.list_tools_result` raise, but the LTS unpaginated path calls `client.list_tools`, so nothing raised. `e8e5d2d3` changes the fixture to `client.list_tools`. Assertions are unchanged

## Live, source build, retained grant, headless, no new consent

Retained grant: saved by the base build `3961ecf4` on 2026-12-01 03:32 UTC, 35 of 39 requested scopes, access token, no refresh token, no `offline_access`

| Check | Old code (`3961ecf4`, same condition as `e241f7e8`) | `99c3d0ce` | `e8e5d2d3` |
|---|---|---|---|
| Connect page with that grant | returns to the provider authorize route (loop) | "Finish connecting", no provider request | same |
| Claude Code `mcp login` | never finished | Authenticated | Authenticated |
| `claude mcp list` | not connected | Connected | Connected |
| `tools/list` via virtual key | not run | 26 tools | 26 tools |
| Read-only `atlassianUserInfo` | not run | 200, `isError` false | 200, `isError` false |
| Grant with `needs_scopes` note | n/a | returns to provider authorize, 40 scopes with `offline_access` | same |
| Stale gateway session cookie on the test edge | n/a | 0 responses with 401, provider login reached | 0 responses with 401, provider login reached |
| Forced refresh | n/a | PENDING | PENDING |

For the `e8e5d2d3` recheck the note was removed, the happy path run, and the note written again with the product function. See `results-e8e5d2d3/live_head/`

No token, code, cookie value, key or account identifier is in these files. Token fields appear only as presence flags and 10-character SHA-256 prefixes
