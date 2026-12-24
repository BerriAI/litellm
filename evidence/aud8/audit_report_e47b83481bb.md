# /audit report, BerriAI/litellm PR #58679 (LIT-11195), head e47b83481bb

Verdict: PASS. Every selected row is VERIFIED. No cell differed from the inventory, and no product fix is needed.

Where it ran: every leg ran on the Mac (Mac run), as the round's brief set (the VM disk is 95% full and earlyoom killed the Rust bridge builds there). Laptop lane per the audit skill's `references/remote-lane.md`: one Rust bridge built at the head (Rust sources identical at base and head), venv `~/wt/lit11195/.venv` (Python 3.13), Postgres.app on 127.0.0.1:21950, per-worker Redis, upstream, database and proxy from `run.py`'s worker isolation. No load or throughput number is reported.

## Pins

- Base (merge base, checked with `git merge-base`): `f307fe552ad94aceb6e27082569aee573bf370aa`, worktree `~/wt/lit11195-aud-b8`, detached. The two PR integration files do not exist on main, so the head copies of `tests/integration/observability/test_no_log_redact_mode.py` and `tests/integration/observability/test_audit_no_log_redact_mode.py` were copied into the base tree's `tests/` (untracked there, byte-identical to the head commit below). No product file was changed in either tree
- Product head: `e47b83481bba0ea6adff4c1baf7dfb42930b20cf` (the PR head). Tests ran at `cd4dcb096ab05a2da05f2e67c7405973644bac32` on local branch `aud8-58679`, which is the PR head plus this audit's test-only commit
- Tree proof: from each tree's cwd with the lane's `PYTHONPATH`, `litellm.__file__` and `litellm.rust_bridge.__file__` resolve inside that tree. `litellm_enterprise` resolves to `~/wt/lit11195` (the venv's editable install, clean at `e47b83481bb`), and `litellm/enterprise` is identical at base and head
- Harness: `tests/integration/_support`, `conftest.py`, `run.py`, the observability `conftest.py` and `proxy_config.yaml` are identical at base and head

## Commit on aud8-58679 (not pushed)

- `cd4dcb096ab` `test(observability): cover silent shadows, callback disabling, routing decisions, and logging-only masking in the no-log redact mode audit`, files `tests/integration/observability/test_audit_no_log_redact_mode.py` (250 insertions, 16 deletions) and `tests/integration/observability/test_no_log_redact_mode.py` (19 insertions, 2 deletions). It adds R16, R17, R18, R19 and R20, extends R6 and R13, and tightens every content-free row check from the stored request alone to the stored request, messages and response. Both files pass at that commit twice (below)
- The only new literal passed as an `api_key` is `synthetic-guardrail-key` on the scripted guardrail service, the same non-secret placeholder `tests/integration/providers/test_responses_bridge_item_marks_guardrail_wire.py` uses. `proof_scrub.py check` lists it with the two `api_key` placeholders the files already had (`integration-anthropic-key`, `integration-gemini-key`)

## Rounds

Seeds `INTEGRATION_SEED=58679`, `INTEGRATION_ORDER_SEED=1195`, group `extensions`, `INTEGRATION_WORKERS=4` (the `run_integration.sh` default for the group), `INTEGRATION_PROXY_READY_SECONDS=240`, `LITELLM_PRISMA_COMMAND_TIMEOUT=300`, the license from the `.env` as the only secret. Lanes ran one after another (other assessors share the Mac). Runner `lane.sh`, round `round.sh`, results under `lanes/res-<label>/` (`junit.xml`, `execution.json`, per-worker proxy, upstream and Redis logs) and logs at `lanes/<label>.log`.

| lane | tree | selection | result |
|---|---|---|---|
| r1-base | base | 58 node ids (`selection.txt`) | 48 failed, 10 passed in 962 s. The 10 that pass are the expected-same rows (C1, C2, C3 x2, C4 x5, R20). Every failure is an `eventually` waiting for the no-log request's event, count or row that main never produces, plus R13, where main's failure rows store the no-log prompt |
| r1-head1 | head | same 58 | 58 passed in 157 s |
| r1-head2 | head | same 58, same seeds | 58 passed in 160 s. Collected and passed sets equal r1-head1 |
| r1-ctl-extensions | head | 89 control node ids (`controls-extensions.txt`) | 87 passed, 2 skipped. Both skips are checked-in `pytest.skip("BUG: a /v1/responses stream logs the raw text a post_call guardrail masked for the caller")` in `test_presidio_masking_endpoints.py`, on main too |
| r1-ctl-providers | head | 3 control node ids (`controls-providers.txt`) | 3 passed |

Matrix: `matrix-r1.md` (58 rows, base, head 1, head 2, expected, verdict; 0 differ). Inventory with invariants, defects, code paths and exclusions: `inventory.md`.

## Contracts (summary of the matrix)

| row | contract | base -> head | cells |
|---|---|---|---|
| R1, R2 | A redact-mode no-log request on chat, Responses and Messages, from raw HTTP and from the OpenAI and Anthropic SDKs (sync, async, streamed, embeddings, text completion), is logged, counted, costed and stored as the content-free row, with no prompt or answer; the plain twin keeps content | red -> green | 13 |
| R3, R12, R13, R14 | Failed (provider 400 on chat, OCR, Gemini-format), guardrail-blocked, timed-out with retries, and cut-mid-stream no-log requests log failures and rows without the prompt; timed-out attempt rows are content-free and billed the plain twin's prompt tokens and spend | red -> green | 6 |
| R4 | Redaction opt-out header, key and team `turn_off_message_logging: false` do not un-redact no-log | red -> green | 3 |
| R5 | OTel v2 and legacy OTel spans carry usage and no prompt | red -> green | 2 |
| R6, R7, R8 | Custom callbacks get no raw request, raw response, served stream text, raw hidden payload, OCR document or Gemini contents; they still see `no-log: true` in the stored client body and keep LiteLLM's own hidden_params values | red -> green | 6 |
| R9 | s3_v2 keeps dropping no-log in redact mode | red -> green | 1 |
| R10, R11 | Cache hit and router fallback paths stay redacted | red -> green | 2 |
| R15 | Spend logs ledger off, in-process and through the collector fallback, success and failure rows | red -> green | 6 |
| R16, R17, R20 | Silent model shadow on Responses, Messages and chat is logged redacted with a content-free row; `x-litellm-disable-callbacks` and a key list with non-string entries keep the turned-off callbacks off the shadow; the shadow's guardrail still gets the client's headers | red -> green (R20 green both) | 7 |
| R18 | Complexity router routing decision drops `signals`, `matched_keyword`, `escalation_keyword` for no-log, keeps the tier | red -> green | 1 |
| R19 | A logging_only Presidio guardrail (main's #59557 re-derivation) does not put the no-log prompt back into callbacks or rows | red -> green | 1 |
| C1 to C4 | Default and explicit `skip`, `global_disable_no_log_param` with and without redact, non-boolean `no-log` values: unchanged | green -> green | 9 |
| X1 | Postgres outage during a 24-request no-log burst on two workers: every call id lands once, content-free, counted in Prometheus, generic_api and OTel, still dropped by S3 | red -> green | 1 |

## Fix-commit mutants

Detail in `mutants.md`. Seven of eight pre-fix forms turned their mapped cell red at the request path: before d208bd063d2 (R17 mixed key list), before e1b491a9e87's shadow header handoff, that is the 5060c7f39d0 marker (R17 header), before 5060c7f39d0 (R16 Responses and Messages, once the content-free check covers messages and response), before a85174a3768 (R18), before e1b491a9e87's hidden_params allowlist (R6), without 0dc43ae6b12's served-stream guard (R6 streaming), and before 6981703eec7, that is the e1b491a9e87 marker (R20). The pre-5b7e8704a53 failure estimate was not caught: it only fails when the sync failure handler has already redacted `model_call_details` in place before the proxy failure hook estimates, a race the harness never lost. R13 still proves the head bills correctly, and the deterministic evidence is the unit test named below.

## Unit evidence (no integration claim)

All 15 unit files the PR changes, run whole at the head on the Mac with `-n 4`: 7089 passed, 6 subtests passed, 0 failed (`unit-head.log`, `unit-head.xml`). They include the mode and global flag table, config load of known and unknown `no_log_mode`, the prompt cache detector and adaptive router hook skips, the legacy OTel raw span gate, the s3_v2 legacy gate, the shadow marker and `_callback_names` shapes, the collector event, the spend row predicate, and `test_a_failed_no_log_request_that_redact_mode_logs_counts_the_prompt_it_sent`.

## Exclusions (reasons in `inventory.md`)

Prompt cache alert streaks, adaptive router learning and the legacy OTel gate as unit tables over a predicate input R6 proves reaches every v1 logger (E1); pass-through routes, which bypass the ingress rewrite (E2); config parse errors, `/config/update`, the SDK setting (E3); declared decisions that follow message redaction (E4); budget counting (E5); no regex or caller-sized loop (E6); equivalent cases such as the Langfuse disable header (E7); main drift outside the PR's gate (E8). No live cell is selected, since no row depends on a vendor verdict or a real deployment's error shape.

## Unverified rows

None.

## Observations for the caller (not cell failures)

- Skip mode stores a failed no-log request's prompt in its spend rows, on main and on the head. In `r1-base` (main, where the request is a skip-mode no-log request) and in a probe at the head in explicit `skip` mode (`lanes/probe-skip-failrow2.log`, scratch tree with the head's product code), a no-log chat request whose retries time out wrote 2 failure rows with `proxy_server_request` holding the prompt, and none of them content-free, with `store_prompts_in_spend_logs: true`. The PR does not touch skip mode, and in redact mode the same rows are content-free (R13). The PR body says these rows are "the content-free rows `skip` mode writes", which holds for success rows only. It is a pre-existing main leak worth its own ticket, and the PR text could say "content-free" without crediting skip mode
- The PR body's Caveats still describe MCP tool arguments and results as reaching logs for no-log requests in redact mode. Main's #60792 (merged into this head) now drops MCP tool arguments and results from message-redacted logs, so that line may be stale. No cell asserts it
- The 2 controls skipped in `test_presidio_masking_endpoints.py` are a checked-in BUG skip on main, unrelated to this PR

## Left behind for the caller

- No process, port, container or Postgres database of this run is still up (checked after the last lane: no process under either worktree or `stamp/aud8`, no `aud8x58679-` container, no listener on 29800 to 29860, no database beyond the defaults on 21950)
- Paths: the untracked test copies in `~/wt/lit11195-aud-b8/tests/integration/observability/` (`test_no_log_redact_mode.py`, `test_audit_no_log_redact_mode.py`); the Rust bridge copies already in both worktrees; the scratch mutant tree `~/rigs/lit11195/stamp/aud8/mut/tree` (860 MB, holds a skip-mode probe test appended to its copy of the audit file); lane results under `~/rigs/lit11195/stamp/aud8/lanes/`
- The commit `cd4dcb096ab` on local branch `aud8-58679` in `~/wt/lit11195-aud-h8`, not pushed
