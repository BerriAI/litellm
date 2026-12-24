The Caveats section for #58679 at `e47b83481bb` against `main` `f307fe552ad`, assessed on the Mac with the body's proof at `d208bd063d2` and `stamp/qa7`/`stamp/lpr7`, since `stamp/aud8` and `stamp/lpr8` held no report or proof yet:

````markdown
### High

- The posted proof ran before two merges of `main` and was not redone.
  - Before ran at `54648499a11` and After at `d208bd063d2`. The head `e47b83481bb` now sits on `main` `f307fe552ad`, 557 commits later, and the body does not say why the old proof still holds there.
  - Those commits change the logging code that redact mode runs through. For example, MCP tool calls the gateway runs now follow their request's redaction (#60792), and the legacy OTel span now shows a `/v1/messages` system prompt as `redacted-by-litellm`. The two merges also resolved conflicts in `opentelemetry.py`, `litellm_logging.py`, and `redact_messages.py`.
  - A before and after at `f307fe552ad` and `e47b83481bb` closes this. A check by the assessor at those two commits (Mac run, curl, real OpenAI and Anthropic calls) found the chat and `/v1/messages` cases still flip, but the body does not show that.

### Medium

- In redact mode, LiteLLM's own extra model calls still log a `no-log` prompt.
  - The admin sets `no_log_mode: redact` and adds an LLM-as-a-judge guardrail, or routes through a complexity router with an LLM classifier. A client sends `/v1/chat/completions` with `"no-log": true`.
  - The client's own call is logged redacted. The judge's model call reaches custom callbacks and OTel with the prompt in clear, in its messages, its standard logging payload, and its `litellm_request` span.
  - The classifier's call redacts its messages, but its raw provider request still holds the prompt. Custom callbacks get that request, and the legacy OTel logger exports it in a `raw_gen_ai_request` span.
  - By code read, the auto router and its embedding call, the switchyard router, the complexity router's embedding and Jev classifiers, and its context compaction summary also pass on only message redaction and leave the same raw request.
  - On `main` these calls of a `no-log` request leak as much or more, and a request sent with the message redaction header leaks them the same way. The docs PR says so.
- Redact mode still sends parts of a `no-log` request's input to logging tools.
  - The admin sets `no_log_mode: redact`. A client sends `/v1/messages` with `"no-log": true`, a `system` prompt, and a tool.
  - A custom callback gets the messages as `redacted-by-litellm`, but the system prompt and the tool description in clear. The tool description also reaches every logger in the standard logging payload. The legacy OTel span does show the system prompt as `redacted-by-litellm`.
  - The same holds for `response_format` schemas, `prediction` content, vector store queries and results, MCP tool arguments and results, `/v1/search` queries, A2A messages, provider error text, and the caller's `user`, `metadata`, and tags. By code read, so do the `prompt_variables` a client fills into a managed prompt.
  - A custom callback can also find the prompt in the raw `httpx_response` of an Anthropic Messages or Gemini request, in the exception of a failed request, and in the provider request of a failed silent model shadow.
  - A request sent with the message redaction header logs the same things, and the docs PR lists them. The client is not told that its `no-log` requests now reach these tools.
- In redact mode, a `no-log` Anthropic request with prompt caching leaves a 24-hour cache record.
  - The admin sets `no_log_mode: redact` and keeps the built-in proxy hooks. A client sends `/v1/messages` to an Anthropic model with `"no-log": true` and a `cache_control` block.
  - The prompt cache observer stores a `prompt-cache-observation:*` entry for 24 hours, in Redis or in memory. It holds a SHA-256 fingerprint of the prompt prefix and the cached token count, and cache-aware routing reads it. On `main` a `no-log` request stores nothing there.
- Only loggers on the v2 logging API can keep dropping `no-log` requests.
  - The ticket offered `honors_no_log` (v2) or a v1 flag. Only the v2 option exists, and only `s3_v2` uses it.
  - Every older-style logger, including Langfuse, the legacy `s3` callback, and custom callbacks, gets each `no-log` request in redacted form. Usage counted from `s3_v2` then misses requests that the legacy `s3` callback records.
- In redact mode, the adaptive router and prompt cache alerts still ignore `no-log` requests.
  - The admin sets `no_log_mode: redact` and serves a team through an adaptive router model. The team sends every `/v1/chat/completions` request with `"no-log": true`.
  - The router records none of that team's turns, so it never learns which model suits their sessions, the same as on `main`. The same request sent with the message redaction header is recorded.
  - Prompt cache alerts skip these requests too, so a team whose traffic is all `no-log` never gets a prompt cache alert.
  - The ticket asked for every callback to run on these requests, as it does for the header. The docs PR says the adaptive router skips them.
- Pass-through routes still drop `no-log` requests in redact mode.
  - A team that sends `"no-log": true` through `/bedrock` or `/vertex_ai` stays missing from Prometheus, OTel, and Langfuse after the admin turns redact on. The docs PR says so.
- The legacy OTel logger drops the raw request span instead of redacting it.
  - With `LITELLM_OTEL_V2` unset, a `no-log` request in redact mode gets the `litellm_request` span but no `raw_gen_ai_request` child span. Plain and header-redacted requests get that child span.
- Keys and teams that may turn off redaction cannot do so for `no-log` requests.
  - The ticket asked that `no-log` act like the `x-litellm-enable-message-redaction` header. With that header, a key allowed to opt out can send `litellm-disable-message-redaction: true`, and a key or team with `turn_off_message_logging: false` logs the content.
  - In redact mode both are ignored for `no-log` requests, which are always logged redacted. The docs PR says so.

### Low

- In redact mode, `no-log` requests count toward budgets and rate limits.
  - With a deployment budget set, a `no-log` request gets 429 once that budget is spent, where `main` answered 200.
- A `previous_response_id` follow-up to a `no-log` Responses turn still fails.
  - On a model LiteLLM serves through chat completions, such as Anthropic, the follow-up gets 400 `Previous response with id '...' not found` in both modes.
- The admin's own v1 loggers, guardrails, and `pre_call` hooks see `no-log` as false.
  - Only `proxy_server_request.body` keeps the value the client sent. Guardrails still get the prompt and still block.
- Some `no-log` prompts are still logged, the same as on `main`.
  - A request rejected at login, such as one with an unknown key, reaches callbacks and Langfuse with its prompt.
  - `log_pre_api_call` hooks, router fallback events, guardrails, and `pre_call` hooks still get the prompt.
- MCP tools that LiteLLM runs for a `no-log` request are logged as their own calls.
  - A client sends `/v1/responses` with `"no-log": true` and a LiteLLM MCP server as a tool. Each tool the gateway runs is logged to every logger, `s3_v2` included, in both modes.
  - In redact mode those calls hide their arguments and results. In skip mode they keep them, the same as on `main`.
- A misspelled value such as `no_log_mode: Redact` stops the proxy at startup.
  - The error reads `Input should be 'skip' or 'redact'`.
- Setting `no_log_mode` through `/config/update` answers 200 but never takes effect.
  - With `store_model_in_db: true`, the proxy stores `{"litellm_settings": {"no_log_mode": "redact"}}`, but `no-log` requests are still dropped, right away and after a restart. Only the config file sets the mode, and the Admin UI has no control for it.
- A `no-log` value other than the boolean `true`, such as the string `"true"`, is ignored in both modes.
- Setting `litellm.no_log_mode = "redact"` in the Python SDK changes nothing.
  - An SDK call sent with `"no-log": true` still reaches no callback, since only proxy requests switch to redaction.
- Rolling back to a release without the setting quietly returns to dropping `no-log` requests.
- The new integration test files first run on `main` after merge, since the PR has no `run-ci` label.
- The required unit check is red on this head because one shard ran no tests.
  - The `endpoints-and-responses` job timed out downloading its Rust bridge build, so `unit passed` failed. Every other unit shard passed.

Evidence

- High: `git log --first-parent d208bd063d2..e47b83481bb` shows only the merges `227cb847cb8` and `e47b83481bb`. `git log 54648499a11..f307fe552ad | wc -l` is 557. `git show --remerge-diff` of both merges shows the conflicts in `opentelemetry.py`, `litellm_logging.py`, and `redact_messages.py`. `272bab3133d` is #60792. The body's proof says "Last updated: d208bd063d2". `stamp/aud8` and `stamp/lpr8` held no report or proof when assessed, so this used the body's proof with `stamp/qa7` and `stamp/lpr7`. Assessor check: `stamp/cav/r11-assessor/rig/{base,head}/drive.txt` and `spans-out.txt`. At `f307fe552ad` the `no-log` chat and Messages calls reached no callback or span. At `e47b83481bb` both reached the callback with redacted messages and no user marker, and each had a `litellm_request` span with token counts and cost.
- Medium, own model calls: `complexity_router.py:517` and `context_compaction.py:504` pass on only `should_redact_message_logging`. `_no_log_request_redactions` (`redact_messages.py:1667`) runs only when `is_redacted_no_log_call` finds `proxy_server_request.body["no-log"]`. Assessor check R4 (header-redacted chat) on both sides: the callback got `additional_args.complete_input_dict.messages[0].content` with the prompt. The judge evidence is from an earlier assessor's Mac run at `5060c7f39d0`, `stamp/cav/r5c-assessor/run/analyze-headR.txt` lines 18-22 (judge `messages`, standard logging payload, `litellm_request` `gen_ai.input.messages`). Between the two bases, `main` changed nothing in `llm_as_a_judge/__init__.py` or the complexity router but one session-kwargs line in `context_compaction.py`.
- Medium, inputs beyond messages: assessor check R2 at `e47b83481bb` (`no-log` `/v1/messages`). The callback's dump held the system marker at `kwargs.system`, `optional_params.system`, `litellm_params.system`, and `proxy_server_request.body.system`, and the tool marker at `tools[0].description` and `standard_logging_object.model_parameters.tools[0].description`. The header twin R3 held the same nine paths on both sides. Both spans showed `gen_ai.system_instructions = redacted-by-litellm` (`opentelemetry.py:566`). `_redacted_responses_api_output_item` (`redact_messages.py:1002`) has no `mcp_call` branch.
- Medium, prompt cache record: `prompt_cache_prediction.py:866` builds the `prompt-cache-observation:` key and has no `no-log` or redaction check.
- Medium, v2-only dropping: `s3_v2.py:259` and `custom_logger_v2/selection.py:27` are the only `honors_no_log` and `is_redacted_no_log_call` drop paths. The legacy loggers gate only on `should_run_callback`.
- Medium, adaptive router and alerts: `adaptive_router/hooks.py:280` and `prompt_cache_alerts/detector.py:217` return early on `is_redacted_no_log_call`. They do not check the header.
- Medium, pass-through: `pass_through_endpoints/success_handler.py:210` and `background_response_creator.py:94` keep their own `no-log` handling, which the diff does not touch.
- Medium, legacy OTel raw span: `opentelemetry.py:1747` returns before the raw span. In the assessor check, `proxy-head.log` has 2 `raw_gen_ai_request` spans, for the header requests R3 and R4, and none for `no-log` R1 and R2.
- Medium, opt-out ignored: `litellm_pre_call_utils.py:3786-3789` turns off the client opt-out, and `:4277` forces `turn_off_message_logging: True` for these requests.
- Low, budgets: `stamp/lpr3/out/budget-1w/compare.txt` b02 and b03 `NOLOG` (base 200, head 429). The diff and both merges leave the limiter untouched.
- Low, `previous_response_id`: the spend row stays content-free (`spend_event.py:294`, `is_no_log_call` at `spend_tracking_utils.py:1552`), so there is nothing to rebuild the conversation from.
- Low, v1 loggers see false: `litellm_pre_call_utils.py:4277` sets `no-log: False`. `:3672` keeps `True` only in the body snapshot.
- Low, prompts still logged: the rejected-at-auth path runs before `add_litellm_data_to_request`. The diff does not touch `log_pre_api_call` or fallback events.
- Low, MCP tools: `litellm_proxy_mcp_handler.py:1111-1127` builds each tool call's log with a new `proxy_server_request` body, `{name, arguments}`, and no `no-log`. `redact_messages.py:1795` passes the request's redaction to it.
- Low, misspelled value: `proxy_server.py:7936` validates against `Literal["skip", "redact"]`.
- Low, `/config/update`: `_apply_litellm_settings_db_values` (`proxy_server.py:9652`) sets only `LITELLM_SETTINGS_SAFE_DB_OVERRIDES` (`constants.py:2255`), and that list has no `no_log_mode`.
- Low, non-boolean: `redacts_no_log_request` (`redact_messages.py:1709`) checks `request.get("no-log") is True`.
- Low, SDK: `is_redacted_no_log_call` (`redact_messages.py:1719`) reads only `proxy_server_request.body`, which SDK calls do not have.
- Low, rollback: the default is `skip` (`litellm/__init__.py:1773`), and older releases have no setting.
- Low, integration tests: `gh pr view 58679 --json labels` returns `[]`.
- Low, CI: `gh pr checks 58679` shows 85 pass and 2 fail. The `endpoints-and-responses` job log (`gh api .../jobs/159285730443/logs`) ends with `The action has timed out` in "Download the Rust bridge artifact" and has no `junit.xml`.
````

```text
Left behind: no processes (probe proxies 22916 and 23098 stopped, ports 29711 and 29712 free), no containers, no worktrees created. Files: ~/rigs/lit11195/stamp/cav/r11-assessor/ (rig/ with config, callback, scrubbed dumps, proxy logs, master_key.txt; diffs; CI log; this reply). Scanned for .env key values: none.
```
