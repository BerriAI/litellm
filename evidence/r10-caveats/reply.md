Round 6 caveats for #58679 at d208bd063d2. The proof check passed on qa7 plus lpr6 (lpr7 had no validation-proof.md yet), so no proof caveat.

````markdown
### Medium

- In redact mode, LiteLLM's own extra model calls still log a `no-log` prompt.
  - The admin sets `no_log_mode: redact` and adds an LLM-as-a-judge guardrail, or routes through a complexity router with an LLM classifier. A client sends `/v1/chat/completions` with `"no-log": true`.
  - The client's own call is logged redacted. The judge's model call reaches custom callbacks and OTel with the prompt in clear, in its messages, its standard logging payload, and its `litellm_request` span.
  - The classifier's call redacts its messages, but its raw provider request still holds the prompt. Custom callbacks get that request, and the legacy OTel logger exports it in a `raw_gen_ai_request` span.
  - By code read, the auto router and its embedding call, the switchyard router, the complexity router's embedding and Jev classifiers, and its context compaction summary also pass on only message redaction and leave the same raw request.
  - On main these calls of a `no-log` request leak as much or more, and a request sent with the message redaction header leaks them the same way. The docs PR says so.
- Redact mode still sends parts of a `no-log` request's input to logging tools.
  - The admin sets `no_log_mode: redact`. A client sends `/v1/messages` with `"no-log": true`, a `system` prompt, and a tool. Callbacks get the messages as `redacted-by-litellm`, but the system prompt and the tool description arrive in clear.
  - The same holds for `response_format` schemas, `prediction` content, vector store queries and results, MCP tool arguments and results, `/v1/search` queries, A2A messages, provider error text, and the caller's `user`, `metadata`, and tags. By code read, so do the `prompt_variables` a client fills into a managed prompt.
  - A custom callback can also find the prompt in the raw `httpx_response` of an Anthropic Messages or Gemini request, in the exception of a failed request, and in the provider request of a failed silent model shadow.
  - A request sent with the message redaction header logs the same things, and the docs PR lists them. The client is not told that its `no-log` requests now reach these tools.
- In redact mode, a `no-log` Anthropic request with prompt caching leaves a 24-hour cache record.
  - The admin sets `no_log_mode: redact` and keeps the built-in proxy hooks. A client sends `/v1/messages` to an Anthropic model with `"no-log": true` and a `cache_control` block.
  - The prompt cache observer stores a `prompt-cache-observation:*` entry for 24 hours, in Redis or in memory. It holds a SHA-256 fingerprint of the prompt prefix and the cached token count, and cache-aware routing reads it. On main a `no-log` request stores nothing there.
- Only loggers on the v2 logging API can keep dropping `no-log` requests.
  - The ticket offered `honors_no_log` (v2) or a v1 flag. Only the v2 option exists, and only `s3_v2` uses it.
  - Every older-style logger, including Langfuse, the legacy `s3` callback, and custom callbacks, gets each `no-log` request in redacted form. Usage counted from `s3_v2` then misses requests that the legacy `s3` callback records.
- In redact mode, the adaptive router and prompt cache alerts still ignore `no-log` requests.
  - The admin sets `no_log_mode: redact` and serves a team through an adaptive router model. The team sends every `/v1/chat/completions` request with `"no-log": true`.
  - The router records none of that team's turns, so it never learns which model suits their sessions, the same as on main. The same request sent with the message redaction header is recorded.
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
  - With a deployment budget set, a `no-log` request gets 429 once that budget is spent, where main answered 200.
- A `previous_response_id` follow-up to a `no-log` Responses turn still fails.
  - On a model LiteLLM serves through chat completions, such as Anthropic, the follow-up gets 400 `Previous response with id '...' not found` in both modes.
- The admin's own v1 loggers, guardrails, and `pre_call` hooks see `no-log` as false.
  - Only `proxy_server_request.body` keeps the value the client sent. Guardrails still get the prompt and still block.
- Some `no-log` prompts are still logged, the same as on main.
  - A request rejected at login, such as one with an unknown key, reaches callbacks and Langfuse with its prompt.
  - `log_pre_api_call` hooks, router fallback events, guardrails, and `pre_call` hooks still get the prompt.
- A misspelled value such as `no_log_mode: Redact` stops the proxy at startup.
  - The error reads `Input should be 'skip' or 'redact'`.
- Setting `no_log_mode` through `/config/update` answers 200 but never takes effect.
  - With `store_model_in_db: true`, the proxy stores `{"litellm_settings": {"no_log_mode": "redact"}}`, but `no-log` requests are still dropped, right away and after a restart. Only the config file sets the mode, and the Admin UI has no control for it.
- A `no-log` value other than the boolean `true`, such as the string `"true"`, is ignored in both modes.
- Setting `litellm.no_log_mode = "redact"` in the Python SDK changes nothing.
  - An SDK call sent with `"no-log": true` still reaches no callback, since only proxy requests switch to redaction.
- Rolling back to a release without the setting quietly returns to dropping `no-log` requests.
- The new integration test files first run on main after merge, since the PR has no `run-ci` label.
- CI's unit and lint jobs have not run on this head.
  - The branch conflicts with `main`, so GitHub started no `pull_request` workflows on `d208bd063d2`. Only Bugbot and Veria ran there.

**Evidence**

- Helper calls: `internal_call_metadata.py:257-260` hands helper calls only `turn_off_message_logging`, and `redact_messages.py:1636-1644` needs the client's `no-log` in `proxy_server_request.body`, which `auto_router.py:302` and `switchyard_router.py:185` replace with their own body. Round 9's live probe at `5060c7f39d0` still holds, since `git diff 5060c7f39d0 d208bd063d2` touches no helper-call file. Docs PR `logging.md` says these calls can log the prompt.
- Inputs: `redact_messages.py:1203-1244` redacts the logged messages, guardrail info, model parameters, errors, and response, and leaves `metadata` and tools alone. `litellm_logging.py:9242-9251` puts `prompt_variables` into the logged metadata. The PR body's QA marks the tool names, caller metadata, and `/v1/messages` system prompt as reaching callbacks, Langfuse, and spans.
- Cache record: `proxy/hooks/prompt_cache_prediction.py:51-101` is a plain `CustomLogger` with no `no-log` or redaction check. It fingerprints `httpx_response.request` and writes with `ttl=_RETENTION_SECONDS`, which `llms/anthropic/prompt_cache_prediction.py:850` sets to `86_400`.
- v2 only: `grep -rn "honors_no_log=True" litellm/` returns only `integrations/s3_v2.py:365`, and its Rust sink `callbacks-s3-log/src/sink.rs:127` is the only Rust one. `should_run_callback` (`litellm_logging.py:4494-4520`) has no v1 opt-out for redact mode.
- Adaptive router and alerts: `router_strategy/adaptive_router/hooks.py:280-281` and `integrations/prompt_cache_alerts/detector.py:217-218` return early only for `is_redacted_no_log_call`, so header-redacted requests still go through. QA at `e1b491a9e87` (`qa5-adaptive-r-head.txt`) shows the `no-log` session recording nothing while its plain twin is recorded. The ticket reads "Every callback runs with inputs/outputs redacted".
- Pass-through: no file under `proxy/pass_through_endpoints/` calls `add_litellm_data_to_request`, so the rewrite at `litellm_pre_call_utils.py:4224` never runs there, and `success_handler.py:209` keeps `"no-log": True`. Docs PR `logging.md` says pass-through routes keep skipping.
- Legacy OTel: `integrations/opentelemetry.py:1703-1704` returns before it creates `raw_gen_ai_request` for these calls. The PR body's QA legacy OTel row shows `litellm_request` only.
- Opt-out: `litellm_pre_call_utils.py:3733-3736` forbids the client opt-out when `_redacts_no_log`, and line 4224 overrides the key or team `turn_off_message_logging` with `True`. The PR body's QA row reads "opt-out ignored".
- Budgets: line 4224 sets `no-log` to false, so `litellm_logging.py:4499-4507` no longer skips the router budget callbacks. LPR `budget` cell carried from `4faab94c88a`.
- `previous_response_id`: the PR body's QA row "Same 400; plain twin 200 on both legs" and LPR4 `s3cold-1w`.
- `no-log` seen as false: `litellm_pre_call_utils.py:4224` writes `"no-log": False`, and only the body snapshot at line 3619 restores `True`.
- Still logged: `qa5-authfail5-r-head.txt` shows an unknown-key 401 whose Langfuse observation and callback event hold the marker, the same as Before. `proxy/utils.py:2246-2248` logs no `no-log` field for proxy-only errors.
- Misspelled value: `proxy_server.py:7211-7212` validates with `TypeAdapter(Literal["skip", "redact"])`, and the PR body's carried `no_log_mode: Redact` case shows the workers fail.
- `/config/update`: `proxy_server.py:8868-8873` applies only `LITELLM_SETTINGS_SAFE_DB_OVERRIDES` (`constants.py:2239`), which lacks `no_log_mode`. Startup `load_config` (`proxy_server.py:1943`) runs before `setup_prisma_client` (line 2014), so the DB value never reaches the `no_log_mode` branch. LPR4 `dbcfg-1w` saw `no-log` still skipped 70 s later.
- Non-boolean: `redact_messages.py:1632` requires `request.get("no-log") is True`.
- SDK: `sdk_mode_probe.head.log` in this round's folder prints `litellm.__file__` from the head tree and `mode=redact no-log=True events=[]`, the same as `mode=skip no-log=True`.
- Rollback: the Before proxy started with `no_log_mode: redact` in its config (`qa7-rig-config-r-base.yaml:38`, `qa7-rig-boot-r-base.log` "ready on 27510"), and `qa7-headline-r-base.txt` shows no metric, span, or callback event for the `no-log` request.
- Integration tests: `.github/workflows/test-integration.yml:44` runs on a PR only with the `run-ci` label, and `gh pr view 58679 --json labels` returns `[]`.
- CI: `gh api repos/BerriAI/litellm/pulls/58679` returns `mergeable_state: dirty`, and `gh api repos/BerriAI/litellm/commits/d208bd063d2/check-runs` returns 2 runs, Cursor Bugbot and Veria.
````

Left behind: no processes, ports, containers, or worktrees. Files only, under ~/rigs/lit11195/stamp/cav/r6-assessor/.
