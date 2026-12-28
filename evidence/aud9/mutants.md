# Fix-commit mutants, PR #58679 at head 9eb34967344 (GCP VM run)

Every mutant was applied to `~/aud9x58679/mut` on the VM, a copy of the head tree `~/w/lit11195-aud-h8-72b80145` at `9eb34967344` plus the audit's test commits `5887e935bb5` and `3dab5ea45c7` (md5 of `endpoints.py` 74c31afb5c004d3428086c94bb67489f matches the head tree). `mutate2.py` restores each touched file from a pristine copy before it applies a mutant, and the tree was restored after the last lane (md5 checked). Group `extensions`, `INTEGRATION_WORKERS=4`, seeds `58679` and `1195`. Logs and junit under `lanes/mut/`.

| lane | pre-fix form put back | cells | result | caught |
|---|---|---|---|---|
| `mut2-P1` | before `9eb34967344`: the shadow's `proxy_server_request` is only `{"body": {"no-log": true}}` | R16 x3, R17 x3, R20, R21 x2 | R21 `/v1/responses` and `/v1/messages` red (no-log shadow row has no `User-Agent` request tags), R20 red (the no-log shadow's guardrail gets the full client header set while a plain shadow's gets only `user-agent`), the other 6 green. 3 failed, 6 passed | yes |
| `mut2-M3` | before 5060c7f39d0: no marker at all | same 9 | R17 `header` red (Prometheus counted the shadow the header turned off), the other 8 green. 1 failed, 8 passed | yes, through R17 |
| `mut2-M2` | the 5060c7f39d0 form: the marker without the disabled callbacks | R17 x3, R20 | R17 `header` red, the other 3 green | yes |
| `mut2-M1467` | before d208bd063d2 (`_callback_names` drops a list holding a non-string), before a85174a3768 (prerouting reads only header or global redaction), before e1b491a9e87's hidden_params allowlist (no `custom_llm_provider`), and without the served-stream guard in `proxy/utils.py`, together | R17 x3, R18, R6 x2 | R17 `header-and-mixed-key-list` red (Prometheus counted the shadow), R18 red (`matched_keyword` kept), R6 `non-streaming` red (`custom_llm_provider` became `redacted-by-litellm`), R6 `streaming` red (served stream text in the callback), R17 `header` and `chat-header` green. 4 failed, 2 passed | yes, each of the four |

M3 says that after main's #61680 the marker's `proxy_server_request` half is no longer what keeps a Responses or Messages shadow's no-log body: #61680's own copy of the request carries the client body with `no-log: true`, so R16 stays green without the marker. The marker still matters for the disabled callbacks (R17) and, since `9eb34967344`, it no longer changes anything else about the shadow's request (P1 vs head on R20 and R21).

Not run: the pre-5b7e8704a53 failure estimate (M5), because it only fails when the sync failure handler has redacted `model_call_details` in place before the proxy failure hook estimates, a race the harness never loses; the unit test `test_a_failed_no_log_request_that_redact_mode_logs_counts_the_prompt_it_sent` is its evidence. The e1b491a9e87 shadow form (M8) is covered by P1, since both give the no-log shadow a different `proxy_server_request` than #61680 gives every other shadow.

## Probes at the earlier head `1d038d4a094` (history, the evidence for the fix)

| lane | tree | result |
|---|---|---|
| `probe-r21-base` / `probe-r21-head` | base / `1d038d4a094` | R21 x2 passed on base, failed at `1d038d4a094` (shadow `request_tags` `[]`) |
| `mut-F1` | `1d038d4a094` with the fix shape later pushed as `9eb34967344` | R16 x3, R17 x3, R21 x2 passed; the old R20 (shadow guardrail gets `x-tenant-id`) failed |
| `mut-M3b` | `1d038d4a094` with no marker | R17 `header` and the old R20 failed |
| `probe-tenant-*` | base, `1d038d4a094`, F1 | header names each guardrail call got on `/v1/responses`: on base a plain shadow and a no-log shadow both get only `user-agent`; at `1d038d4a094` the no-log shadow alone got the full client set including `x-tenant-id`; with F1 both get only `user-agent` |
| `probe-r20p-*` | base scratch, `1d038d4a094`, F1 | the rewritten R20 parity cell passed on base and with F1, failed at `1d038d4a094` |
