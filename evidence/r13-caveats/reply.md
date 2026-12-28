The Caveats section for #58679 at `9eb34967344` against `main` `9d7f89acc75`, with the proof check judged on the body's proof at `d208bd063d2` and `stamp/aud8` at `e47b83481bb`, since `stamp/aud9/audit_report_9eb34967344.md`, `stamp/aud9/validation-proof.md` and `stamp/lpr9/validation-proof.md` did not exist when assessed:

````markdown
### High

- The posted proof predates this head and does not carry to it.
  - Before ran at `54648499a11` and After at `d208bd063d2`. This head sits on `main` `9d7f89acc75`, 952 commits later, and the body's carry record stops at `d208bd063d2`.
  - Since then, `main`'s #61680 (merged in at `1d038d4a094`) changed what every silent model copy carries on the Before side, and the fix `9eb34967344` changed what the redact-mode `no-log` copy carries on the After side. Those copies are what the headline and guardrail cases check. The body's guardrail case shows both guardrail calls getting `x-tenant-id`, which neither this head nor its merge base does now (next bullet).
  - The last passing /audit ran at `e47b83481bb`, before both changes. The fresh /audit and /live-pr-risk at this head had not written their proof when this was assessed.
  - A before and after at `9d7f89acc75` and `9eb34967344` closes this.
- The PR's own integration test for silent model guardrail headers fails here.
  - The test gives a model and its `silent_model` a guardrail that forwards `x-tenant-id`, sends a `no-log` `/v1/responses` request with that header in redact mode, and expects both guardrail calls to get the tenant.
  - Since `9eb34967344`, the silent model's copy keeps only the `user-agent`, Anthropic, trace, and `extra_spend_tag_headers` headers, so its guardrail gets no `x-tenant-id`. That matches what `main` now does for every silent model copy, plain or `no-log`.
  - The PR's unit test at the same head expects exactly those headers, so the two tests contradict each other.
  - Integration tests skip PRs without the `run-ci` label, so CI here is green, and the test first fails in `main`'s scheduled run after merge.

### Medium

- In redact mode, LiteLLM's own extra model calls still log a `no-log` prompt.
  - The admin sets `no_log_mode: redact` and adds an LLM-as-a-judge guardrail, or a complexity router with an LLM classifier. A client sends `/v1/chat/completions` with `"no-log": true`.
  - The client's own call is logged redacted. The judge's model call asks for no redaction at all, and the classifier's call asks only for message redaction, so loggers get its raw provider request with the prompt.
  - On `main` these calls of a `no-log` request are logged the same way, and the docs PR says so.
- Redact mode still sends parts of a `no-log` request's input and answer to loggers.
  - A client sends `/v1/messages` with `"no-log": true`, a `system` prompt, and a tool. Custom callbacks get the messages as `redacted-by-litellm`, but the system prompt and the tool definitions as sent.
  - In a `/v1/responses` answer, an MCP call's arguments and output stay in clear while the answer text is redacted.
  - A request sent with the message redaction header logs the same things, and the docs PR lists them.
- In redact mode, a `no-log` Anthropic request with prompt caching leaves a 24-hour record.
  - The admin sets `no_log_mode: redact`. A client sends `/v1/messages` to an Anthropic model with `"no-log": true` and a `cache_control` block.
  - The prompt cache observer stores a `prompt-cache-observation:*` entry for 24 hours, in Redis or in memory, with a fingerprint of the prompt prefix and its cached token count, and cache-aware routing reads it. On `main` a `no-log` request stores nothing there.
- Only loggers on the v2 logging API can keep dropping `no-log` requests.
  - The ticket offered `honors_no_log` (v2) or a v1 flag. Only the v2 option exists, and only `s3_v2` sets it.
  - Langfuse, the legacy `s3` callback, and custom callbacks get every `no-log` request, redacted. Usage counted from `s3_v2` then misses requests the legacy `s3` callback records.
- In redact mode, the adaptive router and prompt cache alerts still skip `no-log` requests.
  - A team that sends every `/v1/chat/completions` request with `"no-log": true` to an adaptive router model is never learned from, the same as on `main`, while the same request sent with the message redaction header is.
  - Prompt cache alerts skip these requests too. The ticket asked that every callback run on them, as it does for the header.
- Pass-through routes still drop `no-log` requests in redact mode.
  - A team that sends `"no-log": true` through `/bedrock` or `/vertex_ai` stays missing from Prometheus, OTel, and Langfuse after the admin turns redact on. The docs PR says so.
- The legacy OTel logger drops the raw request span instead of redacting it.
  - With `LITELLM_OTEL_V2` unset, a redact-mode `no-log` request gets the `litellm_request` span but no `raw_gen_ai_request` child span, which plain and header-redacted requests get.
- Keys and teams allowed to turn off redaction cannot do so for `no-log` requests.
  - With the message redaction header, a key allowed to opt out can send `litellm-disable-message-redaction: true`, and a key or team with `turn_off_message_logging: false` logs the content.
  - In redact mode both are ignored for `no-log` requests, which are always logged redacted. The docs PR says so.

### Low

- In redact mode, `no-log` traffic now counts toward deployment budgets.
  - With a deployment budget set, requests get 429 once `no-log` traffic has spent it. On `main` that traffic never counted.
- A `previous_response_id` follow-up to a `no-log` Responses turn still fails.
  - On a model LiteLLM serves through chat completions, such as Anthropic, it gets 400 `Previous response with id '...' not found` in both modes, since the spend row it rebuilds from holds no content.
- The admin's own v1 loggers, guardrails, and `pre_call` hooks see `no-log` as false.
  - Only the stored client request body keeps `no-log: true`. Guardrails still get the prompt, as on `main`.
- MCP tools the gateway runs for a `no-log` request are logged as their own calls.
  - A client sends `/v1/responses` with `"no-log": true` and a LiteLLM MCP server as a tool. Each tool call is logged to every logger, `s3_v2` included, in both modes, as on `main`.
- A misspelled value such as `no_log_mode: Redact` stops the proxy at startup.
  - The error reads `Input should be 'skip' or 'redact'`.
- Setting `no_log_mode` through `/config/update` never takes effect.
  - With `store_model_in_db: true` the stored value is not applied, so only the config file sets the mode, and the Admin UI has no control for it.
- A `no-log` value other than the boolean `true`, such as the string `"true"`, is ignored in both modes.
- Setting `litellm.no_log_mode = "redact"` in the Python SDK changes nothing.
  - An SDK call sent with `"no-log": true` still reaches no callback, since only proxy requests switch to redaction.
- Rolling back to a release without the setting quietly returns to dropping `no-log` requests.

Evidence

- High, proof: `git rev-list --count 54648499a11..9d7f89acc75` is 952. `git merge-base --is-ancestor dd4340c637b` (#61680) exits 1 for `e47b83481bb` and 0 for the head, so #61680 came in with `1d038d4a094`. `git show 9eb34967344` changes `_redacted_no_log_marker` (`litellm/router_rust/invoke/endpoints.py:1792-1798`). The body says "Last updated: d208bd063d2", and its `G1` block prints `x-tenant-id` on the shadow's guardrail call for every leg. `stamp/aud8/audit_report_e47b83481bb.md` pins base `f307fe552ad` and head `e47b83481bb`. `git diff f307fe552ad...e47b83481bb` and the head's PR diff differ in product code only by `9eb34967344` (`product_e47.diff` against `product.diff`). The three fresh proof files above were absent at the final check. CI at the head: `gh pr checks 58679` 86 pass, 14 skipping, run `52389888751` on `9eb3496…`.
- High, test: `tests/integration/observability/test_audit_no_log_redact_mode.py:1012-1033` asserts `[tenant, tenant]`, with the guardrail's `extra_headers: [x-tenant-id]` at `:320-327` and no `extra_spend_tag_headers` in the rig. `_mirror_logged_request` (`endpoints.py:1700-1711`) keeps only `_GENERIC_MIRROR_SAFE_HEADERS` (`:1587`), `user-agent`, and `extra_spend_tag_headers`, and `_extract_inbound_headers` reads `proxy_server_request.headers` first (`generic_guardrail_api.py:216`), falling back to metadata headers only when that is empty. Probe `stamp/cav/r13-assessor/probe1.py` on the VM head tree, output `probe1.out`: the redact-mode `no-log` shadow's guardrail forwards `["user-agent", "x-team"]` with no tenant, the same as the plain and skip-mode shadows (main's path), while the pre-fix shadow form forwarded `x-tenant-id`; the shadow's request tags now equal the primary's. `tests/unit/test_router_silent_experiment.py:1821` expects the shadow's headers to be exactly `user-agent` and `x-team` (10 passed on the VM, `.cvm-out/cav13/unit-silent.log`). `.github/workflows/test-integration.yml:44` runs on a PR only for `run-ci`, and the PR has no labels. Corroboration from the caller's /audit lane: `stamp/aud9/lanes/oldhead-1d038d4a094/mut-F1.log:35` shows this test FAILED with the fix applied, and its passing round 2 ran the head plus local test commit `3dab5ea45c7`, which is not in the pinned head.
- Medium, own model calls: `llm_as_a_judge/__init__.py:248` calls `judge_acompletion` with only `metadata`. `complexity_router.py:2931-2949` sends a `proxy_server_request` body without `no-log` and only `turn_off_message_logging`, and the raw provider request redaction (`redact_messages.py:1683`) runs only when `is_redacted_no_log_call` finds `no-log` in that body.
- Medium, inputs and answer: `redact_messages.py` has no `"system"` handling (`grep -c` 0), `_PROVIDER_REQUEST_FIELDS_KEPT_FOR_NO_LOG` keeps `tools` (`:1094`), and `_redacted_responses_api_output_item` (`:1002-1050`) has branches for messages, reasoning, compaction, `function_call`, `custom_tool_call`, and `image_generation_call`, none for `mcp_call`.
- Medium, cache record: `PromptCacheObserver` (`proxy/hooks/prompt_cache_prediction.py:51-101`) is a plain callback with no redaction or `no-log` check, fingerprints the raw wire request, and writes with `_RETENTION_SECONDS = 86_400` (`llms/anthropic/prompt_cache_prediction.py:865`).
- Medium, v2-only: `s3_v2.py:365` is the only `honors_no_log=True`, `custom_logger_v2/selection.py:27` the only drop rule, and v1 callbacks gate only on `should_run_callback` (`litellm_logging.py:4703`).
- Medium, adaptive router and alerts: `adaptive_router/hooks.py:280` and `prompt_cache_alerts/detector.py:217` return early on `is_redacted_no_log_call`, which the header never sets.
- Medium, pass-through: `pass_through_endpoints/success_handler.py:210` and `background_response_creator.py:94` keep their own `no-log` handling, untouched by the diff.
- Medium, legacy OTel: `opentelemetry.py:1747` returns before the raw span.
- Medium, opt-out: `litellm_pre_call_utils.py:3834-3837` turns off the client opt-out, and `:4332` forces `turn_off_message_logging: True`.
- Low, budgets: `RouterBudgetLimiting` (`router_strategy/budget_limiter.py:180`) is a plain callback that `should_run_callback` skips for `no-log` in skip mode, while the rate limiter already ran on them (`parallel_request_limiter_v3.py:1251`).
- Low, `previous_response_id`: `transformation.py:790-816` rebuilds the conversation from spend logs, and `is_no_log_call` (`spend_tracking_utils.py:1521-1527`) makes those rows content-free in both modes.
- Low, false `no-log`: `litellm_pre_call_utils.py:4332` sets `no-log: False`, and `:3681` keeps `True` only in the body snapshot.
- Low, MCP tools: `responses/mcp/litellm_proxy_mcp_handler.py:1125-1140` logs each tool call with a new body of `{name, arguments}` and no `no-log`.
- Low, misspelled value: `proxy_server.py:7932-7933` validates against `Literal["skip", "redact"]`.
- Low, `/config/update`: `_apply_litellm_settings_db_values` (`proxy_server.py:9650-9656`) sets only `LITELLM_SETTINGS_SAFE_DB_OVERRIDES` (`constants.py:2269`), which has no `no_log_mode`, and `git grep -c no_log_mode` finds nothing under `ui/litellm-dashboard/src`.
- Low, non-boolean: `redacts_no_log_request` checks `request.get("no-log") is True` (`redact_messages.py:1731`).
- Low, SDK: `is_redacted_no_log_call` (`redact_messages.py:1735-1742`) reads only `proxy_server_request.body`, which SDK calls do not have.
- Low, rollback: the default is `skip` (`litellm/__init__.py`), and older releases have no setting.
````

```text
Left behind: no processes, ports, containers, databases, or worktrees. Every probe and the unit run ran to exit under timeout.
VM (~/w/lit11195-cav-h8-885e4704): .cvm-out/cav13/unit-silent.log. The first probe1 run did not set PYTHONDONTWRITEBYTECODE, so it may have written __pycache__ files for modules that had none.
Mac: ~/rigs/lit11195/stamp/cav/r13-assessor/ (probe1.py/.out/.err, probe2.py/.out/.err, head file copies *_head.py, pr-body.md, docs3708.diff, checks.txt, product.diff, product_e47.diff, reader lists, this reply.md). No .env value was read or sent.
Note: two early probe2 attempts reached the real Gemini and Mistral APIs before respx took over the transport, each with the placeholder key "fake-key" and a meaningless marker prompt; both got 400/401. probe2's final run (Gemini-format callback kwargs) found no top-level prompt field, so it backs no caveat.
```
