# /audit report, BerriAI/litellm PR #58679 (LIT-11195), head 9eb34967344

Verdict: PASS at `9eb34967344639ae5a5f224f59cf1734d76f9dab`. Every selected row is VERIFIED there. One row failed at the head this audit started on (`1d038d4a094`): R21, the silent model shadow of a redact-mode no-log Responses or Messages request lost its request tags on its spend row. That FAIL row ends with the fix commit `9eb34967344`, and every head leg reran at that commit.

Where it ran: every leg ran on the GCP VM (32 cores), in the caller's prepared trees, laptop lane per the audit skill's `references/remote-lane.md`. Each tree used the Rust bridge backup `~/rig-lit11195/_rust_9d7f89a.abi3.so` (Rust sources match at base and head), its own `.venv`, and one Postgres container `aud9x58679-pg` on VM port 29801 as the server for `run.py`'s per-worker scratch databases. Each worker had its own Redis, upstream, database and proxy. No load or throughput number is reported.

## Pins

- Base (merge base, checked with `git merge-base` for both the starting head and `9eb34967344`): `9d7f89acc7552d3c2532f65082cc06cc5374c31a`. Worktree `~/wt/lit11195-aud-b8` (detached), VM tree `~/w/lit11195-aud-b8-499fd9fa`. The two PR integration files do not exist on main, so I copied the head's `tests/integration/observability/test_no_log_redact_mode.py` and `tests/integration/observability/test_audit_no_log_redact_mode.py` into the base tree's `tests/` (untracked, md5 recorded in each lane's `.meta`). The base tree has no product changes
- Product head: `9eb34967344639ae5a5f224f59cf1734d76f9dab`, the PR head after the caller's fix. Tests ran at `3dab5ea45c7d874e2275ae6f0122d411f74194cc` on local branch `aud9-58679`, which is that head plus this audit's two test-only commits. VM tree `~/w/lit11195-aud-h8-72b80145`, synced with one `cvm run`. In every lane's `.meta`, `litellm.__file__` resolves inside its own tree, and `endpoints.py` md5 74c31afb5c004d3428086c94bb67489f matches the Mac worktree
- Product diff against the merge base: the same 15 files under `litellm/` as the e47b83481bb audit (`product-9eb34967344.diff`). `9eb34967344` changes only `_redacted_no_log_marker` in `litellm/router_rust/invoke/endpoints.py`, plus its unit test
- Main drift since the last audit (f307fe552ad..9d7f89acc75) changed the integration harness in 7 commits, so step 10 required rerunning every cell. Main's #61680 (`dd4340c637b`) also caused a semantic conflict with the PR (below)

## Commits on aud9-58679 (local, not pushed)

- `5887e935bb52a1aa353a26067e02a08ea45f15ca` `test(observability): check the request tags on the spend row of a redact-mode no-log request's silent model shadow`. File `tests/integration/observability/test_audit_no_log_redact_mode.py` (33 insertions). Adds R21 for `/v1/responses` and `/v1/messages`
- `3dab5ea45c7d874e2275ae6f0122d411f74194cc` `test(observability): check that a redact-mode no-log request's silent shadow hands its guardrail the headers a plain shadow gets`. File `tests/integration/observability/test_audit_no_log_redact_mode.py` (31 insertions, 14 deletions). Rewrites R20 as a parity cell (reason below)
- Both were first committed on `1d038d4a094` (as `09879d2351b` and `1ca783b17dc`), then rebased onto `9eb34967344`. `ruff format --check` passes. `ruff check` reports the same 3 findings the file already had at the PR head (I001, F401 `socket`, F841) and none from these commits. They add no credential-shaped literal

## Rounds

Seeds `INTEGRATION_SEED=58679` and `INTEGRATION_ORDER_SEED=1195`. Group `extensions` (`providers` for its 3 controls), `INTEGRATION_WORKERS=4`, `INTEGRATION_PROXY_READY_SECONDS=240`, `LITELLM_PRISMA_COMMAND_TIMEOUT=300`. The license was the only secret, sent on stdin. Runner `lane.sh`, head round `round-head-r2.sh`, results under `lanes/res-<label>/` (`junit.xml`, `execution.json`, per-worker proxy, upstream and Redis logs), logs at `lanes/<label>.log`, tree and md5 proof at `lanes/<label>.meta`.

| lane | tree | selection | result |
|---|---|---|---|
| `r1-base` | base | 60 node ids, with R20 in its earlier form | 49 failed, 11 passed in 1075 s. The 11 that pass are the expected-same rows C1, C2, C3 x2, C4 x5 and R21 x2. The 48 expected reds fail because `eventually` waits for no-log events, counts or rows that main never produces, plus R13, where main's failure rows store the no-log prompt. The 49th red is R20 in its earlier form, which asserted behavior that main dropped in #61680 (below) |
| `r2-base-R20` | base | the rewritten R20 parity cell | 1 passed |
| `r2-head1` | head `9eb34967344` + tests `3dab5ea45c7` | 60 node ids (`selection.txt`) | 60 passed in 299 s |
| `r2-head2` | same | same 60, same seeds | 60 passed in 293 s. Same collected and passed sets as `r2-head1` |
| `r2-ctl-extensions` | same | 92 control node ids (`controls-extensions.txt`) | 90 passed, 2 skipped. Both skips are the checked-in `BUG: a /v1/responses stream logs the raw text a post_call guardrail masked for the caller` in `test_presidio_masking_endpoints.py` (lines 604 and 690), also skipped on main |
| `r2-ctl-providers` | same | 3 silent model shadow controls (`controls-providers.txt`) | 3 passed |

Matrix: `matrix-r2.md` (60 rows; columns base, head 1, head 2, expected, verdict; 0 rows differ from the inventory). The base column merges `r1-base` with `r2-base-R20`. The inventory, with invariants, code paths and exclusions, is `inventory.md`.

Superseded runs at `1d038d4a094`, kept as evidence, are under `lanes/oldhead-1d038d4a094/`. `r1-head1` and `r1-head2` each had 58 passed and 2 failed, the 2 failures being R21. Unit tests had 7159 passed.

## Contracts (summary of the matrix)

| row | contract | base -> head | cells |
|---|---|---|---|
| R1, R2 | With redact mode, a no-log request on chat, Responses and Messages is logged, counted, costed and stored as a content-free row, with no prompt or answer. This holds from raw HTTP and from the OpenAI and Anthropic SDKs (sync, async, streamed, embeddings, text completion). The plain twin request keeps its content | red -> green | 13 |
| R3, R12, R13, R14 | No-log requests that fail (provider 400 on chat, OCR, Gemini format), are blocked by a guardrail, time out with retries, or are cut mid-stream log failures and rows without the prompt. Timed-out attempt rows are content-free and billed the plain twin's prompt tokens and spend | red -> green | 6 |
| R4 | The redaction opt-out header and a key's or team's `turn_off_message_logging: false` do not un-redact a no-log request | red -> green | 3 |
| R5 | OTel v2 and legacy OTel spans carry usage and no prompt | red -> green | 2 |
| R6, R7, R8 | Custom callbacks get no raw request, raw response, served stream text, raw hidden payload, OCR document or Gemini contents. They still see `no-log: true` and keep LiteLLM's own hidden_params values | red -> green | 6 |
| R9 | s3_v2 keeps dropping no-log requests in redact mode | red -> green | 1 |
| R10, R11 | The cache hit and router fallback paths stay redacted | red -> green | 2 |
| R15 | With the spend logs ledger off, both in-process and through the collector fallback, success and failure rows stay content-free | red -> green | 6 |
| R16, R17 | The silent model shadow on Responses, Messages and chat is logged redacted with a content-free row. `x-litellm-disable-callbacks`, and a key list with non-string entries, keep the turned-off callbacks off the shadow | red -> green | 6 |
| R20 | The guardrail on a redact-mode no-log request's shadow sees the same headers as the guardrail on a plain request's shadow (only `user-agent` on main since #61680), and both primaries' guardrails get the client's `x-tenant-id` | green -> green | 1 |
| R21 | The spend row of a redact-mode no-log Responses or Messages request's shadow has the same request tags as its primary's row (`User-Agent: audit-client`, `User-Agent: audit-client/<id>`), as on main | green -> green at `9eb34967344` (red at `1d038d4a094`) | 2 |
| R18 | The complexity router's routing decision drops `signals`, `matched_keyword` and `escalation_keyword` for a no-log request and keeps the tier | red -> green | 1 |
| R19 | A logging_only Presidio guardrail does not put the no-log prompt back into callbacks or rows | red -> green | 1 |
| C1 to C4 | Default and explicit `skip`, `global_disable_no_log_param` with and without redact, and non-boolean `no-log` values all behave as before | green -> green | 9 |
| X1 | During a Postgres outage, a 24-request no-log burst on two workers lands every call id once, content-free, counted in Prometheus, generic_api and OTel, and still dropped by S3 | red -> green | 1 |

## FAIL row R21, fixed in 9eb34967344

Observed at `1d038d4a094`: `probe-r21` passed on base (`lanes/probe-r21-base.log`) and failed at the head (`lanes/oldhead-1d038d4a094/probe-r21-head.out`). Both head runs failed the same 2 cells. On the head, the spend row of a redact-mode no-log `/v1/responses` or `/v1/messages` request's shadow stored `request_tags` `[]`. Its primary's row, and a plain request's shadow, carried the client's `User-Agent` tags.

Root cause: main's #61680 (`_mirror_logged_request` in `litellm/router_rust/invoke/endpoints.py`) gives every Responses and Messages shadow a copy of the caller's url, method, body and safe headers as `proxy_server_request`. `StandardLoggingPayloadSetup.get_request_tags` reads the User-Agent tags from those headers. The PR's `_redacted_no_log_marker` is spread after that copy and replaced it with `{"body": {"no-log": True}}`, so a no-log shadow lost its headers. This is a semantic conflict from the merge of main: neither side is wrong alone.

Fix: the caller's `9eb34967344` keeps #61680's copy and only sets its body to `{"no-log": True}`, with an extended unit test in `tests/unit/test_router_silent_experiment.py`. At `9eb34967344`, R21 passed twice. The P1 mutant (the pre-fix marker put back) turned R21 red again.

## R20 rewritten as a parity cell

R20 asserted that the guardrail on a no-log request's shadow gets the client's `x-tenant-id`. It was red on base, because since #61680 every Responses and Messages shadow's guardrail reads the mirrored headers, which keep only `user-agent` and the safe headers. `generic_guardrail_api._extract_inbound_headers` reads `proxy_server_request.headers` first. A probe (`lanes/probe-shadow-tenant-*.jsonl`) showed three things. On base, a plain request's shadow and a no-log request's shadow both hand their guardrail only `user-agent`. At `1d038d4a094`, a redact-mode no-log shadow alone handed it the full client header set, because the marker dropped the mirrored headers. With the fix shape, both get only `user-agent`. The caller agreed that R20 must not assert pre-#61680 behavior. It now checks that the no-log shadow's guardrail sees the same headers as a plain shadow's guardrail, and that both primaries get `x-tenant-id`. It is green on base and at `9eb34967344`, and red at `1d038d4a094` and with P1.

## Fix-commit mutants

Details are in `mutants.md`. At `9eb34967344` I put back each pre-fix form in a scratch copy of the head tree, and every one turned its mapped cell red:

- P1, the marker before `9eb34967344`: R21 x2 and R20
- M3, no marker: R17 `header`
- M2, the 5060c7f39d0 marker without disabled callbacks: R17 `header`
- M1, before d208bd063d2: R17 mixed key list
- M4, before a85174a3768: R18
- M6, before e1b491a9e87's hidden_params allowlist: R6 non-streaming
- M7, the served-stream guard removed: R6 streaming

The pre-5b7e8704a53 failure estimate is not reachable here, since it needs a race the harness never loses, so its unit test is the evidence for it.

## Unit evidence (no integration claim)

I ran all 15 unit files the PR changes, whole, at `9eb34967344` on the VM with `-n 4`: 7159 passed, 9 subtests passed, 0 failed, 0 skipped (`lanes/unit-r2-head.log`, `lanes/unit-r2-head.xml`). They include `tests/unit/test_router_silent_experiment.py` with the fix's extended marker test, which checks that the shadow keeps the url, `user-agent`, the `extra_spend_tag_headers` header and `no-log: true`. They also cover the mode table, the config load, the prompt cache and adaptive router skips, the legacy OTel and s3_v2 gates, `_callback_names`, the collector event, the spend row predicate, and `test_a_failed_no_log_request_that_redact_mode_logs_counts_the_prompt_it_sent`.

## Exclusions (reasons in `inventory.md`)

- E1: prompt cache alert streaks, adaptive router learning and the legacy OTel gate are unit tables over a predicate input that R6 proves reaches every v1 logger
- E2: pass-through routes bypass the ingress rewrite. Main's #61191 is noted there
- E3: config parse errors, `/config/update`, and the SDK setting
- E4: declared decisions that follow message redaction. Main's #61631 now redacts `/v1/search` queries
- E5: budget counting
- E6: no regex or caller-sized loop
- E7: equivalent cases
- E8: main drift outside the PR's gate

No live cell is selected, since no row depends on a vendor verdict or a real deployment's error shape.

## Unverified rows

None.

## Observations for the caller (not cell failures)

- Main still stores a failed skip-mode no-log request's prompt when `store_prompts_in_spend_logs` is on. In `r1-base` at `9d7f89acc75`, where R13's no-log request runs in skip mode, a chat request whose retries time out wrote 2 failure rows (the call and `-attempt-0`), neither content-free. Both rows' `proxy_server_request` holds `"no-log": true` and the prompt marker. Redact mode makes these rows content-free (R13). The PR does not touch skip mode
- The PR body goes stale on two points. Its guardrail-header cases (G1, G4, M6) and the line "A silent model shadow of one of these requests is logged the same way" were written before the fix. Since `9eb34967344`, a no-log shadow's guardrail gets the same headers as any other shadow's: only `user-agent` and the safe headers, never `x-tenant-id`. That is main's behavior since #61680. Also, the body's caveat that `/v1/search` queries reach logs may be stale, because main's #61631 (in this head) redacts them. No cell asserts that
- The 2 controls skipped in `test_presidio_masking_endpoints.py` are a checked-in BUG skip on main, unrelated to this PR

## Left behind for the caller

- No process, port or container of this run is still up. After the last lane I removed the container `aud9x58679-pg` (VM port 29801) and the scratch trees `~/aud9x58679/` (the mutant and probe copies). Afterwards no `aud9x58679` container existed, nothing listened on VM ports 29800 to 29869, and no process ran under either VM tree
- VM: the trees `~/w/lit11195-aud-h8-72b80145` and `~/w/lit11195-aud-b8-499fd9fa` with their venvs and the Rust bridge copy each lane step made in `litellm/rust_bridge/_rust.abi3.so`, plus this run's files under their `.cvm-out/` (lane scripts, node id lists, `lanes/`, `unit/`). I scanned them for the license value and found no hits. I did not touch `~/rig-lit11195/_rust_9d7f89a.abi3.so`
- Mac: the untracked test copies in `~/wt/lit11195-aud-b8/tests/integration/observability/` (`test_no_log_redact_mode.py`, `test_audit_no_log_redact_mode.py`, md5 503e57efccdee0a97c0eafd2ac0e07d6 for the audit file). The commits `5887e935bb5` and `3dab5ea45c7` are on local branch `aud9-58679` in `~/wt/lit11195-aud-h8`, not pushed. Lane results are under `~/rigs/lit11195/stamp/aud9/lanes/`
