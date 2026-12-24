# Fix-commit mutants (Mac run)

Each mutant puts one fix commit's pre-fix code back into a scratch copy of the head tree (`mut/tree`, rsynced from `~/wt/lit11195-aud-h8` without `.git`, mutated by `mut/mutate.py`), then runs the cells mapped to that fix on two workers. The worktrees were never changed outside `tests/`.

| mutant | pre-fix form of | cells run | result | lane log |
|---|---|---|---|---|
| M1 | d208bd063d2 (`_callback_names` drops a key list that holds a non-string) | R17 x3 | `header-and-mixed-key-list` FAILED, other two PASSED | `lanes/mut-gamma-M1.log` |
| M2 | 5060c7f39d0 form of `_redacted_no_log_marker` (shadow gets no-log only, no disabled callbacks) | R17 x3, R20 | R17 `header` FAILED, the rest PASSED | `lanes/mut-beta-M2.log` |
| M3 | before 5060c7f39d0 (shadow loses the client's no-log) | R16 x3 | `/v1/responses` and `/v1/messages` FAILED (shadow row not content-free), chat PASSED (chat shadows take `_silent_kwargs`, not this path) | `lanes/mut-alpha2.log` |
| M4 | before a85174a3768 (prerouting reads only header or global redaction) | R18 | FAILED (`matched_keyword` kept) | `lanes/mut-alpha.log` |
| M5 | before 5b7e8704a53 (failure estimate reads `model_call_details["messages"]`) | R13 | PASSED, not detected; see below | `lanes/mut-alpha.log`, `lanes/mut-alpha2.log` |
| M6 | before e1b491a9e87 (hidden_params allowlist without `custom_llm_provider`) | R6 x2 | non-streaming FAILED (`custom_llm_provider` redacted) | `lanes/mut-alpha.log` |
| M7 | `_record_served_stream_output` without the no-log guard | R6 x2 | streaming FAILED (the answer reached the custom callback) | `lanes/mut-alpha.log` |
| M8 | e1b491a9e87 form (shadow's `proxy_server_request` holds only the disable header) | R17 x3, R20 | R20 FAILED (shadow guardrail got no `x-tenant-id`), R17 PASSED | `lanes/mut-delta-M8.log` |

M3 to M7 ran together in one tree (`mut-alpha`), since each touches a different function and its cells read different outputs; M3 was rerun (`mut-alpha2`) after R16 gained the three-column content-free check, which is what catches it.

M5 is not caught at the request path. The estimate only goes wrong when the sync failure handler has already replaced `model_call_details["messages"]` in place when the proxy failure hook estimates the prompt, and on this harness the hook won that race on every run (an OpenAI deployment twice and a Gemini deployment once; the Gemini param was dropped afterwards since it added no distinct failure). R13 still asserts the head bills a timed-out no-log request exactly like its plain twin. The deterministic evidence for the fix is the unit test `tests/unit/proxy/test_proxy_utils_model_creation_and_error_logging.py::test_a_failed_no_log_request_that_redact_mode_logs_counts_the_prompt_it_sent`, which ran green at head.
