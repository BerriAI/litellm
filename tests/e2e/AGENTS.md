# e2e harness conventions

Code-style rules for writing tests under `tests/e2e/`. The harness already encodes the plumbing. Your job is the feature-specific behavior, not reinventing it. For what a complete test must do (the lifecycle contract, asserting both recorded state and enforced behavior) and how to run a suite, see `CONTRIBUTING.md` in this directory. Repo-wide conventions live in the root `AGENTS.md`

## What good looks like

Only what a real provider proves. If it holds against our scripted upstream: `tests/integration`

```python
def test_pre_call_masks_pii_on_chat_completions(self, client: GuardrailsClient, resources: ResourceManager, scoped_key: str) -> None:
    name = f"e2e-presidio-pre-chat-{unique_marker()}"
    _register_presidio(client, resources, name=name)
    email = _fake_email()
    _assert_eventually_masked(
        lambda: client.chat(scoped_key, MODEL, _pii_prompt(unique_marker(), email), guardrails=[name], max_tokens=128),
        _first_content,
        email=email,
    )
```

Marker per run, so a leftover guardrail cannot pass it. `resources.defer(...)` at creation, so a failed
assert still tears down. Assert what the caller receives

## Where it goes

By the surface a customer would name: `guardrails`, `llm_translation`, `management`. Mutation check
deferred. It needs credentials

## Suite folders

Each subdirectory under `tests/e2e/` is one suite, scoped to an endpoint family or behavior area. If you add a new folder, you must add a line here describing what kind of tests belong in it, so the layout stays self-describing. `gateway/` is the exception: it holds proxy configuration only and never tests

- `migrations/` - isolated Docker startup, concurrent migration, crash recovery, and legacy database compatibility. Set `LITELLM_MIGRATION_TESTS=1` to run this suite manually. No CI workflow invokes it. These tests own their proxy containers and databases, so they do not use the shared proxy preflight or shared database cleanup

- `llm_translation/` - Azure realtime translation is explicitly skipped pending investigation of intermittent missing transcripts and remains unqualified. The Bedrock Runtime backend in `test_responses_bridge_prompt_cache_turns_e2e.py` is skipped for the same stage IAM reason as the Codex suite. The `test_prompt_cache_growth_*_e2e.py` files run every deployment in `DEPLOYMENTS` in `prompt_cache_growth.py` through their endpoint, so testing a new model is adding one entry per provider deployment there with that provider's helper (`_openai`, `_azure`, `_bedrock_mantle`). The GPT-6.2 Azure deployments there use `AZURE_EAST_US`, a second Azure resource read from `AZURE_EASTUS_API_BASE` and `AZURE_EASTUS_API_KEY`, because the resource behind `AZURE_API_BASE` is in East US 2, where Azure does not offer a `gpt-6.2-sol` deployment (checked 2026-11-30). OpenAI translation and other Azure realtime cases remain enabled. LLM endpoint and provider-translation behavior: passthrough, custom pricing, OCR, and the non-chat inference endpoints (`/v1/responses`, `/v1/messages`, `/embeddings`, `/v1/rerank`, `/v1/audio/speech`, `/v1/images/generations`), each against a deployment the test creates via `/model/new` and deletes on teardown
- `model_launch/` - the gate for new models: every model in `launch_models.json` holds a multi-turn tool-calling conversation on every provider route listed for it, through `/v1/responses`, `/v1/chat/completions` and `/v1/messages`, sending its whole history back each time. The cost map guard fails a pull request that adds an Anthropic, OpenAI or Gemini chat model without an entry here, and changing the file is what makes the PR e2e gate run the suite. Give a model that cannot run here (no access, not a text model) a reason under `not_launched_here`. The Claude prompts ask for thinking, text, thinking and then a tool call because that order is what broke replay on shipped releases, so keep it when editing them. They also say the sentence cannot be read before the tool call, because Claude Opus 5.6 ended about four turns in ten on the sentence without that. `previous_response_id` runs on OpenAI in `test_model_launch_e2e.py` and on every route LiteLLM bridges in `test_previous_response_id_e2e.py`, since those routes rebuild the history from spend logs, which keep a whole thinking signature only on a gateway whose `MAX_STRING_LENGTH_PROMPT_IN_DB` is raised, as the launch stack's is. The other files replay history written somewhere else. `test_history_from_previous_release_e2e.py` rewrites three real turns the way releases before #60994 wrote them and holds two more, `test_model_switch_e2e.py` hands two turns one model wrote to another (the previous model of the family on each route its `previous_in_family` entry lists, the router fallback backend, and each pair in `cross_family_switches`), and `test_responses_websocket_e2e.py` holds the conversation over the Responses WebSocket. A new model needs a `previous_in_family` entry naming the older model, only the routes that still serve it, and `refuses_launch_history` with the provider's reason when the older model will not continue the new one's conversation, and goes in `thinks_after_text` when it writes thinking after text on the suite's prompts, which makes the previous-release case fail as "shape not produced" when no attempt writes that. The launch build runs pytest with `--dist loadfile`, so each file runs on one worker, and a new case goes in a file of its own once it would push a file past about 40 minutes
- `access_control/` - the gateway's authorization and error-shape contract: per-key model allow-lists, route-group permissions (`allowed_routes`), and unknown-model validation
- `embeddings/` - the `/embeddings` endpoint across providers
- `batches/` - the `/batches` endpoint. GovCloud batch coverage is explicitly skipped until its infrastructure is provisioned. Other missing credentials and provider errors remain failures
- `realtime/` - realtime websocket sessions, including the pipecat audio path
- `quota_management/` - quota enforcement and accounting, one subfolder per behavior: `ratelimit/` (rpm/tpm blocks, window reset, pacing headers on live traffic), `budgets/` (budget definition, enforcement, and reset windows: key, team, tag, soft, multi-window), and `spend_tracking/` (spend logging and cost attribution on `/spend/*`). The batch cost row attribution case in `spend_tracking/` is explicitly skipped, because the SpendLogs ledger writes no cost row for a $0 batch and a batch with a cost does not finish within one run
- `management/` - key/team/user/organization management routes: create/update/delete persistence via the info routes, team membership, and llm-only-key route denials (API surface, not Playwright)
- `a2a/` - the A2A (agent-to-agent) surface: admin registration via `/v1/agents`, proxy-fronted card discovery at `/.well-known/agent-card.json`, and JSON-RPC `message/send` invocation, driving agents backed by the litellm completion bridge (a real provider) and asserting protocol-version normalization (0.3 vs 1.0)
- `mcp/` - the MCP server surface against Datadog by default, with separate manual Atlassian Rovo checks. The semantic tool filter test turns on a proxy-wide setting, so it is marked `proxy_wide_config` and runs on the redeployed managed-files stack after the main run, never next to it
- `logging/` - logging-integration delivery (datadog and friends)
- `security/` - secret handling and log-leak protection
- `router/` - routing and reliability behavior (fallbacks, cooldowns)
- `perf/` - performance-category tests, kept OUT of the main suite: throughput/load SLO tests are a different testing category from functional e2e (variance-driven, historically flaky) and live outside this suite until re-implemented as their own pipeline (LIT-5163). Do not add a live load test that runs in the default collection. What lives here: the weekly session-anomaly test (`test_weekly_session_anomaly_e2e.py`, Claude Code-shaped multi-turn sessions against real providers with ceilings on error rate, cache read/write, turn time, and spend, marked `weekly` and deselected unless `E2E_WEEKLY_ANOMALY` is set, run by hand since its weekly workflow never had working Bedrock credentials), the Redis chaos test (`test_redis_chaos_e2e.py`, locust load against mock deployments split round robin over `/chat/completions` and `/v1/messages`, one endpoint per simulated user, with `CLIENT PAUSE ALL` on the proxy's Redis mid-run to simulate it being down outright, asserting zero failed requests on every endpoint, budgeting RSS and CPU-per-request as ratios against the same run's healthy phase, and holding p50/p90/p99 latency and log-bytes-per-request to flat ceilings (a ratio cannot bound those two: an open breaker skips Redis instead of waiting on it, so the chaos phase can measure cheaper than baseline while still being far slower than a user should see), needs a proxy booted from `gateway/redis_chaos_ci_config.yml` on the same host with `E2E_PROXY_PID` and `E2E_PROXY_LOG` set, marked `redis_chaos`, deselected unless `E2E_PERF_TESTS` is set and excluded from the per-PR selector like the rest of `perf/`, driven by `.github/workflows/test-e2e-redis-chaos.yml` and by the Buildkite `e2e-redis-chaos` step in project-releaser, which runs the proxy, Postgres and Valkey co-located with pytest in one pod and sets the opt-in). The memory tests (`test_reliability_memory_e2e.py`, run by the perf lane on its own fresh stack: every worker's RSS as read at collection time, before any test traffic, must sit under a fixed idle budget, the check for a DB-backed boot that idles near the pod limit the way v1.100.x did, and a few hundred failing requests with retries and fallbacks must not grow proxy RSS past a loose ceiling over the measured batches, the check for the v1.100.0 retry-breadcrumb leak). The memory soak (`test_memory_soak_e2e.py`, also run by the perf lane, alone with `perf_case=memory_soak`) sends batches split evenly across served, streamed, failed and retry-into-fallback calls with SpendLogs writes on, and holds the slope of the workers' summed RSS per request and the summed RSS kept per request after forced full collections under ceilings, the check for per-request leaks such as the Redis batch scope one fixed in #50751. New perf tests go here too, marked `perf`, behind the same `E2E_PERF_TESTS` opt-in. The perf cases (`test_perf_cases.py`, one `PerformanceTestCase` per module in `perf/cases/`, no `_e2e` suffix) are the request-performance runs. A case names what the gateway was deployed with (model groups and guardrails, written out in the gateway's config: the `proxy_config` block of project-releaser's perf helm values in the lane, `gateway/perf_ci_config.yml` locally, with each deployment's mock knobs in an `x-mock-knobs` extra header so the model ids are real ones like `gpt-6-luna` and `anthropic.claude-sonnet-5`) and lists what the test creates and sends: teams, Keycloak JWT users, virtual keys, `RequestShape`s (a coding-agent session from `perf/setup/corpus/` whose input-token size is drawn per request from the shape's range, with or without tools, and the output cap), a `Traffic` plan (seed, rps, request count, endpoint, shape and stream shares, or a `Ramp` that steps the rate up through the run, built with `ramped()`, whose plan carries each request's send second and whose run reports `sustained_rps`, the last step the pod held, scored in `perf/setup/ramp.py`, with every step's latency, completed rate, non-200s, CPU per request, and Redis latency cut from the samplers' time-stamped `Series` (`perf/setup/series.py`) to the step's window and emitted as `perf_ramp_step_<rps>_<reading>` JUnit properties for the dashboard) and `Limit`s (one metric at one percentile under one ceiling, or over one floor for `sustained_rps`). The infra side lives in `perf/setup/`: `provision.py` checks the deployed config matches the case and builds the callers, `plan.py` draws the request list from the seed, `run.py` replays it from a separate Locust process (`locustfile.py`) that builds each body right before sending and records status, header, first-byte, first-token and total time per request, and `observe.py` joins all of that with what the mocks received and the workers' RSS to score every `Limit`. Limits are about what the caller sees and what the gateway costs: every non-blocked request is a 200 (`unexpected_status_count`), the seconds the gateway added per request at p50 and p99 (`gateway_added_seconds`, to the first token on streams), the client's time to the first token of a stream at p50 and p99 (`time_to_first_token_seconds`, mock delay included), worker memory growth (`memory_growth_megabytes`), and the Postgres statements and Redis commands a request waits on before it is forwarded (`postgres_calls_per_request`, `redis_calls_per_request`: auth and routing reads, the rate-limiter script), with the work the gateway does after the response or on a timer (spend writes, daily aggregates, config reloads) reported separately as `postgres_background_calls_per_request` and `redis_background_calls_per_request`; the same overhead as the gateway itself reports it, read from the `x-litellm-overhead-duration-ms` header per request (`litellm_overhead_seconds`, gated next to `gateway_added_seconds`, the outside reading of the same thing, so the two can be charted together) and the gateway's own end-to-end time from `x-litellm-response-duration-ms` (`litellm_response_seconds`), the run mean of the gateway's `litellm_redis_latency` histogram from a `/metrics` scrape before and after the run (`telemetry.py`, `prometheus_redis_latency_mean_seconds`), and the database's own view of the run from the same `pg_stat_statements` rows: execution seconds per wall second (`postgres_active_sessions`, the average-active-sessions number RDS reports as DB load) and the slowest statement's mean (`postgres_slowest_statement_seconds`, named in the detail), each under a ceiling set from the first local runs and due a retune once the lane has its ten-run baseline; `datastore.py` reads `pg_stat_statements` before and after the run and holds a Redis `MONITOR` connection during it, sorts each statement by verb and table and each command by key, and the run output lists the top statements and commands per bucket so a red run names what grew. Whether a body, a guardrail call or a spend row is right is printed as a diagnostic, never a limit, that is the functional suites' job. The providers and the guardrail are out-of-process servers in `perf/setup/mocks/` (`server.py openai|anthropic|bedrock|guardrail`, each answering with a reply generated for the request in that provider's wire format, sized from the prompt and output cap, a tool call when tools were offered, waiting the case's `mock_latency` first, request logs at `/mock/requests` and `/mock/calls`), reached through `E2E_PERF_MOCK_*_URL` by both the gateway config and the test. Adding a perf test is adding a module with a `CASE` to `perf/cases/`; a new deployment or guardrail is a config change; a new metric is a name in `Metric` plus a branch in `observe.observe`
- `other/` - the holding-pen suite for the `other.*` registry cluster with no home of its own yet: the master-key auth gate, JWT auth (access tokens issued by a real Keycloak realm, `idp.py` plus `idp_realm.json`, whose JWKS the proxy's `JWT_PUBLIC_KEY_URL` points at, see CONTRIBUTING.md for the start command and config block), and the process-lifecycle health probes (liveness, public readiness, authenticated readiness diagnostics). Promote a cluster out once it is large/stable enough for its own suite
- `gateway/` - proxy configuration only (`litellm-config.yml`). No tests
- `antigravity/` - no tests yet, only the harness that drives the real Antigravity CLI through the gateway: `harness.py` runs `agy --print --output-format stream-json` in gateway mode (`AGY_LLM_GATEWAY_URL`, `AGY_LLM_GATEWAY_API_KEY`, `AGY_LLM_GATEWAY_WIRE_PROTOCOL=genai`, and `AGY_LLM_GATEWAY_MODELS`) under the `cli_harness` lockdown, so every request lands on `/v1beta/models/{model}:streamGenerateContent`, and `run.py` reads the CLI's NDJSON events into the tool calls, answer, and token usage of a run. `agy` picks its request shape from the model name, so a deployment a test hands it must be registered under the provider's real model name. The CLI release is pinned in `cli_release.json` the way `codex/package.json` pins Codex. Google ships `agy` as a tarball with only a SHA-512, so the pin holds the version, each platform's versioned tarball URL, and our own SHA-256 of that tarball, and `python tests/e2e/antigravity/install_cli.py <directory>` downloads the pinned tarball, checks the SHA-256 before unpacking, and puts `agy` in that directory. To move the pin, read the new version and URLs from `https://antigravity-cli-auto-updater-974169037036.us-central1.run.app/manifests/<platform>.json`, check each download against the manifest's SHA-512, and write its SHA-256. Covered by `tests/e2e_harness/antigravity/`
- `claude_code/` - the Claude Code compatibility matrix: drives the real `claude` CLI (and HTTP probes) against a proxy for each feature x provider cell, reporting tagged-union outcomes via the `compat_result` fixture. Ships its own driver/builder/publisher, covered by `tests/e2e_harness/claude_code/`. The HTTP probes ride the shared transport (`ProxyClient.count_tokens` / `ProxyClient.messages`). The CLI-driving path stays bespoke. `pr_gate_version_resolver.py` only forwards to `cli_harness/npm_version_resolver.py`, because the Buildkite runner images still run that path and install @latest without it
- `cli_harness/` - no tests, only the plumbing every suite that drives a real coding-agent CLI shares: `npm_version_resolver.py` picks the CLI release to install (the newest npm release at least three days old, run by CI as `python tests/e2e/cli_harness/npm_version_resolver.py <npm package>`, stdlib only), `lockdown.py` gives the CLI subprocess an allowlisted env and a fresh empty HOME so it never sees the runner's credentials or dotfiles, and `rate_limiter.py` is the cross-process token bucket per upstream that keeps parallel CLI runs under one request rate. The compatibility table code is shared too. `compat_results.py` records one JSON line per cell through `results_hook`, `compat_matrix.py` turns those lines into the table and finds regressions through `MatrixCli`, `expected_failures.py` holds `with_expected_failures`, `require_feature` and `MissingFeature`, and `reruns.py` reruns a failed assertion once. `mcp_server.py` is the stdio MCP server the suites hand their CLI, and `stripes.py` draws the striped PNG the vision rows attach. Covered by `tests/e2e_harness/cli_harness/` and the suites' own harness tests. Code only one CLI suite needs stays in that suite
- `codex/` - the Codex compatibility suite: drives the real `codex exec --json` CLI through the gateway, one class per row (the command round trip, a file edit with the patch tool, a long session that follows a chain of files one command at a time, auto-compaction, where Codex reads a random value, compacts through the gateway and is asked for the value after the file is deleted, and an MCP tool, where Codex calls the tool of `mcp_server.py`, a stdio MCP server the test hands it with `add_mcp_server`, on a first and a resumed turn, and the same tool renamed through the server's `TOOL_NAME` env var to a name over 64 characters, which Bedrock refuses unless the gateway shortens it and maps it back, and a sub-agent, where Codex's multi-agent v2 hands a helper a random codeword as its task with shell tools off so the helper can only learn it from the task, and the helper's own final reply is read from its rollout, and the round trip plus auto-compaction again with the deployment named after the real model, so Codex's `/v1/models` catalog gives it the provider's full entry instead of the generic one, which the round trip first checks against the tool mode Codex's own catalog for that provider gives the model, the bundled one for OpenAI and Azure and Codex's `amazon-bedrock` or `amazon-bedrock-runtime` one for Bedrock, as each setup's `codex_entry` names, while for Claude and Gemini, which no Codex catalog lists, the check is that the gateway adds no tool mode either, the round trip under the real name in Fast mode, where `exec(fast=True)` sets `service_tier="priority"` like picking `/fast` does, prompt caching, where the turn must report cached input tokens, reasoning effort at `model_reasoning_effort="high"`, where the turn must report reasoning tokens, vision, where Codex names the colors of an attached image without running a command, structured output through `--output-schema`, web search with `web_search="live"`, and a heartbeat from the Codex desktop app, which the CLI cannot send, so that row sends the request by hand with the OpenAI SDK, a thread that ends on an assistant reply followed by a `function_call_output` with a `name` and a null `call_id` whose text asks for a random value, and a fallback on a resumed turn, where one model group holds the setup's deployment at `order` 1 and a deployment on another provider at `order` 2, the first one is re-registered at an unreachable address before the second turn and put back before the third, and Codex must still know every earlier value while the spend logs show which deployment answered), each row parametrized over `SETUPS` in `setups.py`, one `pytest.param` per setup (GPT on Bedrock Mantle, Bedrock Runtime, Azure OpenAI and OpenAI, plus Claude on Bedrock, Gemini on Vertex AI and Claude Opus on Azure AI Foundry). A row with setups broken by a known bug parametrizes over `with_expected_failures({<setup id>: <reason>, ...})`, which is `SETUPS` with a strict xfail on each named setup. The fallback row parametrizes over `with_fallbacks()`, which adds the second deployment (OpenAI, or Azure when the setup is OpenAI) and declares its provider and model in the setup's `Subject`. The model-switch row (`test_switch_model_e2e.py`) has Codex reason on the setup's model, then resume the same thread on a second model and asks for a value from a file deleted in between. It parametrizes over `switching_to(...)`, which hands each setup its `SecondModel` and declares that model's provider and model in the setup's `Subject`, and it checks the turn really ran on the second model with `CodexHarness.turn_models`. It carries the `encrypted_content_affinity_stack` marker, so it is deselected unless `E2E_ENCRYPTED_CONTENT_AFFINITY_STACK` is set on a run against a proxy with `router_settings.optional_pre_call_checks: ["encrypted_content_affinity"]`, since without that setting the gateway can hand one provider another's encrypted reasoning. The xfail only expects the `MissingFeature` a row raises with `require_feature` when the feature it checks is missing from the run, so a setup error, a Codex crash, any other failed assertion or a timeout in that cell still fails. The `setup` fixture registers that setup's deployment under a fresh name via `/model/new` with a key scoped to it, and the `codex` fixture points Codex at it. `real_name_setup` and `real_name_codex` do the same under the setup's `real_model_name` (`gpt-6.1-sol`, `claude-sonnet-5-5`, `gemini-4-neon`, `claude-opus-5-5`) as a team model on a throwaway team with a team key, since LiteLLM pools deployments that share a name and parallel tests would otherwise share one. Everything is deleted on teardown. `harness.py` gives each test a throwaway HOME and CODEX_HOME whose `config.toml` points a custom `responses` provider at the gateway and has Codex read its model list from the gateway's `/v1/models` (`model_catalog_url` on the provider), with the sandbox on (`workspace-write`) and approvals off, and runs the CLI under `cli_harness`'s env lockdown and rate limiter. `add_mcp_server` marks the server `required`, so Codex waits for it to start before a turn's first request. Without that, Codex sends the first request before the server is up, and on a resumed turn the model calls the tool from its history before Codex has registered it. `run.py` reads the JSONL events into a `CodexRun`: the commands with their output, the patched files, the MCP tool calls with the text they returned, the last agent message as `answer`, the usage, the number of completed web searches and the errors, where an error's `status_code` is what lets the suite's 5xx rerun rule catch a turn Codex gave up on. `codex exec --json` prints nothing when Codex compacts, so `rollout.py` reads the compactions and each turn's model from the thread's rollout file under CODEX_HOME/sessions, and a compaction is remote when its replacement history kept the provider's `compaction` item. `subagents` reads the sub-agents a thread spawned from their own rollouts, whose `session_meta` names that thread as their parent, each with its final replies and whether it forked the parent's conversation (`forked_from_id`), so the sub-agent row can reject a helper that saw the codeword in inherited history instead of its task. `exec` takes `enable` and `disable`, Codex feature names it passes as `--enable` and `--disable`. `exec` and `resume` take `compact_after_tokens`, which forces Codex's remote compaction (`compaction_trigger` items over `/v1/responses`, the path Codex otherwise only takes for OpenAI and Azure) on the gateway provider and compacts once the context grows past that many tokens. A row that needs other CLI flags (`--image`, `--output-schema`, `--config` overrides) calls `exec_with_flags`, or passes `flags` to `resume`. A test passes on a random value the model can only learn through the gateway, never on the model's wording or the exact command it typed. Web search is the one row with no such value, since no web page holds it, so it passes on a completed `web_search` item, which Codex only prints when the provider's search came back through the gateway. It needs `codex` on PATH and fails without it. The Bedrock Runtime setup is explicitly skipped until stage IAM permits `bedrock:InvokeModel` on its default project. The other setups still run, and skipped Runtime cases do not qualify that route. `package-lock.json` here is the one pin of the `@openai/codex` release. The Buildkite runner image installs the `@openai/codex-linux-x64` tarball it names, checked against its `integrity` hash, and puts that binary on PATH. Run `npm ci` here and put `tests/e2e/codex/node_modules/.bin` on PATH to run the same release locally. To move to a newer Codex, run `npm install --save-exact @openai/codex@<version>` here with a release at least three days old and run this suite against it before the change merges, since a new Codex release can change what Codex sends. A test in this folder that fails on an `AssertionError`, `MissingFeature` included, is rerun once, on top of the network and 5xx rerun rules in `pytest.ini`, because a model can skip a step on one turn and take it on the next. The `pytest_collection_modifyitems` hook in `codex/conftest.py` adds that rerun, and the table keeps the last attempt. The rerun is a `flaky` marker, and pytest-retry, a plugin in the `ci` dependency group that the e2e runners do not install, reads the same marker and retries any error, a crash included, so a local run in a venv that has it passes `-p no:pytest-retry`. `compat_results.py` and `matrix_builder.py` build the compatibility table, see "Codex compatibility table" below. Covered by `tests/e2e_harness/codex/`
- `copilot/` - the GitHub Copilot CLI compatibility suite: drives the real `copilot -p --output-format=json` CLI (npm `@github/copilot`, pinned in `package-lock.json`) through the gateway with its bring-your-own-key settings and no GitHub login (`COPILOT_OFFLINE=true`), one `TestCopilot<Row>` class per row file. Rows: none yet. Each row is parametrized over `SETUPS` in `setups.py`, every deployment in `MODELS` crossed with the two wire formats Copilot can send, `chat` (`COPILOT_PROVIDER_TYPE=openai`, chat completions to `/v1/chat/completions`) and `messages` (`COPILOT_PROVIDER_TYPE=anthropic`, Anthropic Messages to `/v1/messages`), so a setup id reads `<model>-<wire>`, like `claude_bedrock-messages`. The models are GPT on OpenAI, Bedrock Mantle and Bedrock Runtime (`gpt-6.2-sol`), GPT on Azure OpenAI (`gpt-6.1-sol`, since the resource behind `AZURE_API_BASE` offers no `gpt-6.2-sol`), Claude Sonnet on Bedrock, Claude Opus on Azure AI Foundry and Gemini on Vertex AI. The Bedrock Runtime setups are skipped for the same stage IAM reason as the Codex suite. The `setup` fixture registers the deployment under a fresh name via `/model/new` with a key scoped to it and deletes both on teardown. `harness.py` runs the CLI under `cli_harness`'s env lockdown and rate limiter in a throwaway HOME and COPILOT_HOME, with `COPILOT_MODEL` set to the gateway's model name and `COPILOT_PROVIDER_MODEL_ID` set to the real model name, which is what a user sets so Copilot picks the right prompt and token limits, and without which Copilot sends `temperature=0` on the Messages wire, which Claude Opus 5.5 refuses. The gateway key is passed in `COPILOT_PROVIDER_API_KEY` and hidden from the model's shell and MCP servers with `--secret-env-vars`, and `add_mcp_server` writes a local server into COPILOT_HOME's `mcp-config.json`. `run.py` reads the JSONL events into a `CopilotRun` (the session id from the closing `result` line, since a resumed session prints no `session.start`, each finished tool call with its output, including freeform tools whose arguments are plain text, the last assistant message as `answer`, the number of model calls, and the `session.error` events with their status code). Each turn runs in its own process group, so a timeout also kills the shell commands and MCP servers it started. A test passes on a random value the model can only learn through the gateway, never on wording. GPT refuses prompts and tool descriptions that call the value a secret or a code, so say value. Rows with setups broken by a known bug parametrize over `with_expected_failures({<setup id>: <reason>})`, a strict xfail that only swallows `MissingFeature`, and an unknown setup id there is an error. A failed assertion is rerun once, like in `codex/`. With `COPILOT_COMPAT_RESULTS_PATH` set, the cells are recorded the way the Codex compatibility table describes, with `TestCopilot` as the row class prefix, and `python -m copilot.matrix_builder build ... --copilot-version <version>` builds the table. Run `npm ci` here and put `tests/e2e/copilot/node_modules/.bin` on PATH to run it. Move to a newer Copilot CLI with `npm install --save-exact @github/copilot@<version>`, picking a release at least three days old (`python tests/e2e/cli_harness/npm_version_resolver.py @github/copilot`). Covered by `tests/e2e_harness/copilot/`
- `ui/` - the Admin UI browser suite: Playwright in TypeScript, driving the dashboard served by a live proxy on port 4000 (seeded postgres + mock LLM upstream, see its `run_e2e.sh`). It is a self-contained npm package with its own lockfile and does not use the Python harness, pytest markers, or the shared transport. The Python rules in this file (typed models, `Result` unions, basedpyright zero-error gate) do not apply inside it. Its only Python file, `fixtures/mock_llm_server/server.py`, is excluded from the e2e basedpyright gate via the `[tool.pyright]` in `pyproject.toml`. Its specs follow the dashboard's rule against testing what shadcn and Base UI already guarantee, in `litellm/ui/litellm-dashboard/AGENTS.md`

## MCP suite: real Datadog by default

Except for the manual Atlassian checks below, every test under `tests/e2e/mcp/` must exercise the proxy against the real Datadog remote MCP server. Do not add a compose service, FastMCP fixture, mock upstream, or any other fake MCP host for this suite

- Register via `register_datadog_mcp` in `tests/e2e/mcp/datadog_mcp.py` (or extend that helper if you need a different `toolsets=` / `allowed_tools` slice of the same Datadog endpoint). That posts `/v1/mcp/server` with `url=datadog_mcp_url(...)` and static headers `DD-API-KEY` / `DD-APPLICATION-KEY` from the process env
- Auth is Datadog's documented CI/header path, not a browser OAuth authorize/token dance. Hard-fail when `DD_API_KEY` or `DD_APP_KEY` is missing (`assert_dd_mcp_creds`). Never skip for a missing fake upstream
- Prefer calling real Datadog tools that prove the product path (e.g. `search_datadog_logs` for list/call and permission denials). Seed a unique marker (`e2e-datadog-mcp-*`) in a chat completion when you need a log the tool can find. Dual-read with `dd_logs` from conftest when delivery matters
- Delete the MCP server (and any keys) through `resources.defer` the same way every other suite tears down
- If a new MCP behavior cannot be covered with Datadog's tool surface, say so in the PR and get agreement before inventing another upstream. The default is always Datadog
- Gateway-managed OAuth (an authorize/token dance and per-user stored tokens) is out of scope here, since Datadog only takes static headers. Those flows are integration tests against an owned authorization-server double, in `tests/integration/mcp/test_mcp_oauth_flows.py` and, for a chat completion calling the tool with the caller's stored token, the F2-chat cases of `tests/integration/security/test_mcp_slots.py`. Do not add a third-party OAuth upstream that needs a saved browser login

### Manual Atlassian Rovo checks

Use a pre-provisioned, read-only Rovo connection. Set `LITELLM_PROXY_URL` and the harness's `LITELLM_MASTER_KEY`. The tests use a separate member key to verify the server ID and alias through the shared transport and to list and call tools with the MCP SDK. Keep both checks out of CI, including RC and stable releases. `CI`, `BUILDKITE`, or `GITHUB_ACTIONS` overrides the opt-in.

Set `E2E_MCP_ATLASSIAN_KEY` to the member key. Set the matching `E2E_MCP_ATLASSIAN_SERVER_ID` and `E2E_MCP_ATLASSIAN_ALIAS`. From an independent Jira read, set `E2E_MCP_ATLASSIAN_CLOUD_ID` to the lowercase cloud UUID, `E2E_MCP_ATLASSIAN_ISSUE_KEY` to the canonical key, and `E2E_MCP_ATLASSIAN_SUMMARY_MARKER` to the exact summary. The test checks the site in Jira's `https://api.atlassian.com/ex/jira/<cloud ID>/` issue URL. It never edits Jira.

The ordinary read can pass with one page. Run it with `E2E_MCP_HOSTED=1 E2E_FIXTURE_MODE=live python -m pytest --reruns 0 tests/e2e/mcp/test_atlassian_native_e2e.py::test_atlassian_native_read`.

For pagination, use a separate read-only sandbox connection to [Rovo's flat catalog](https://developer.atlassian.com/cloud/rovo-mcp/guides/supported-tools/) at `https://mcp.atlassian.com/v2/mcp?tools=all`. Use a service account with `read:jira:agent-interface`. Grant the member the same read-only catalog the account sees. On gateways with [session retention](https://github.com/BerriAI/litellm/pull/57828), configure `LITELLM_SALT_KEY` and include the server ID or name in `LITELLM_MCP_SESSION_BOUND_LISTING_SERVERS` on every worker.

On the trusted setup host only, bind `ATLASSIAN_QA` to the gateway's upstream token. From the repo root, run `PYTHONPATH=tests/e2e E2E_MCP_HOSTED=1 E2E_FIXTURE_MODE=live python tests/e2e/mcp/run_atlassian_pagination.py`. The runner lists Rovo directly and removes the token before it starts pytest. It supplies `E2E_MCP_ATLASSIAN_TOOL_PAGES` for that run only. Do not set it by hand. Both listings must put `getJiraIssue` after page one and agree on every tool before the member calls it. A one-page catalog cannot prove pagination.

## Codex compatibility table

The `codex/` suite's results also build a table in the shape of `claude_code/sample_compatibility-matrix.json`, with one row per row class and one column per setup. When `CODEX_COMPAT_RESULTS_PATH` names a file, the `pytest_runtest_makereport` hook in `codex/compat_results.py` (re-exported by `codex/conftest.py`) appends one JSON line per test phase that decides a cell. It runs in the process that ran the test, so each xdist worker appends its own lines and the controller writes none. Point each run at a fresh path, because the file is only ever appended to. A cell is a test in a `test_<row>_e2e.py` file, inside a `TestCodex<Row>` class, parametrized over `deployment`. The row id is `<row>` from the file name, the row name is the class name split into words (`TestCodexWebSearch` is "Web search"), with an all-caps word kept as it is (`TestCodexMCPTool` is "MCP tool"), and the column is the test's parametrize id, which is the setup id. A new row therefore needs no edit outside its own test file. Each line is:

```json
{"nodeid": "...", "row": "web_search", "row_name": "Web search", "setup": "vertex_ai", "outcome": {"status": "known_gap", "reason": "..."}}
```

The outcome is the cell's status:

| status | from | extra field |
|---|---|---|
| `pass` | the test passed | none |
| `fail` | a failed setup or call, or a strict xfail that passed | `error`, the first line, at most 500 chars |
| `known_gap` | a strict xfail that failed | `reason`, the xfail reason |
| `not_tested` | a skip, or no test ran for the cell | `reason` when skipped |

`python -m codex.matrix_builder build --results <jsonl> --out <json> --litellm-version <version> --codex-version <version>` (run from `tests/e2e`) writes `{"schema_version": "1", "generated_at", "litellm_version", "codex_version", "providers": [<setup ids>], "features": [{"id", "name", "providers": {<setup id>: <outcome>}}]}`. `--codex-version` is the version the run's `codex --version` printed, without its `codex-cli ` prefix, so the table names the Codex that actually ran. The columns are the `SETUPS` ids in order, then any other id the results name. The last attempt of a test wins, so a rerun that passed is a pass, and a `pass` or `known_gap` after a failed attempt carries `first_attempt_error`, that attempt's error, so a flaky cell stays visible. A cell with several tests is the worst of them, in the order `fail`, `known_gap`, `pass`, `not_tested`, and a `pass` or `known_gap` cell joins its tests' `first_attempt_error` values. `python -m codex.matrix_builder regressions --old <json> --new <json>` prints the cells that were `pass` in the old table and are anything else in the new one, each with `feature_id`, `feature_name`, `provider`, `old_status`, `new_status` and `error`, and exits 3 when there is one. A missing old or new table is an error, never an empty baseline. A cell that was `pass` and is gone from the new table, because its row or setup was dropped, is a regression with `new_status` `missing`. Bump `schema_version` on any change a reader of the old shape would misread

## Lay the pattern down in a class

Keep the cases for one feature inside a class so the file reads as a spec for how that feature behaves in production. The class name says what is under test. Each method is one behavior. Think of it as documenting the contract, with the rough intent being

```python
# pseudo-code to convey intent, not the real API
class TestPromptCompression:
    def test_prompt_compression_add_to_virtual_key(self):
        new_key = self.resources.create_key(user_id, compression=True)  # turn the feature on
        resources._defer(new_key)  # queue key deletion

    def test_prompt_compression_accumulate_spend(self, key_id, user_id):
        for _ in range(10):
            response = self.resources.proxy.post("gemini-3.8-flash", key_id, user_id)
        compressed_value = ...
        assert response.cost == compressed_value  # the cost was actually reduced
```

That snippet only conveys intent. What you actually write uses the real harness: the `client` fixture for your suite, the `scoped_key` fixture for an auto-deleted key, typed pydantic bodies from `models.py`, and `unwrap(...)` on the tagged-union result. `tests/e2e/llm_translation/test_custom_pricing_e2e.py` is the reference to copy from. It creates a scoped key, drives a real gemini call, polls `/spend/logs` to a deadline for the cost-breakdown row, then asserts the input and output costs match the configured custom rates and that a sibling deployment kept its own price. Read it before writing yours

## Use the shared transport, never touch requests directly

Every HTTP call goes through the shared transport, never through `requests.*` in a test. `e2e_http.py` is the only module permitted to call `requests.*`, and that is enforced in CI by `tests/code_coverage_tests/check_e2e_no_raw_requests.py`. A test that imports requests will fail the check

One deliberate exception: LLM-endpoint calls in `llm_translation/` go through the real provider SDKs (OpenAI, Anthropic) via the suite's `sdk` fixture (`llm_translation/sdk_clients.py`), because that is what customers actually run against the proxy (LIT-4577). The `codex/` heartbeat row uses the same clients, since the Codex CLI cannot send a heartbeat. The SDKs raise their own typed exceptions on failure, which is exactly the customer-observable contract. Management routes (model/key CRUD, spend read-back) and endpoints no official SDK covers (e.g. `/v1/rerank`, `/v1/ocr`, custom passthrough paths) stay on the shared transport. Raw HTTP client imports remain banned either way

The shape is layered so tests stay declarative

`transport.py` exposes a `Transport` Protocol with `post`, `get`, `delete`, `send`, `stream`, `probe`, plus `bearer(key)` and the `master` header. `HttpTransport` fulfils it, and `SplitTransport` routes each call by path to the data plane or the control plane so a split control-plane/data-plane deployment works without any change in the test

`proxy_client.py` holds `ProxyClient`, a frozen dataclass that wraps a `Transport` and adds the operations tests reuse: `generate_key` / `delete_key` / `key_info`, `model_info`, the LLM calls `chat` / `chat_stream` / `embed` / `ocr`, the spend read-back `spend_logs`, and the poll helpers `poll_logs_for_key` / `poll_logs_for_request_id` that loop to `poll_timeout` instead of sleeping once. It is exposed as the session-scoped `proxy` fixture (see tests/e2e/conftest.py), which each suite's `client` fixture depends on and injects. Add a new route as a method here so other suites get it for free

Each suite provides its own `client` fixture (see `llm_translation/passthrough_client.py`), a frozen dataclass that holds the shared `ProxyClient` (as `.proxy`) and adds suite-specific routes. Cleanup runs through that same `ProxyClient`, so whatever keys or customers your test creates get torn down by the `resources` fixture

Request and response bodies are typed pydantic models in `models.py`. Only the fields a test reads are modelled, and nothing passes raw dicts. Outcomes come back as a `Result[R]` tagged union (`Success`, `NetworkError`, `UnauthorizedError`, `RateLimitedError`, `ValidationError`, `UnknownApiError`). Handle them with `match`, or call `unwrap(...)` when a non-success should fail the test. The harness hard-fails and never skips: a test marked `e2e` fails when no proxy answers its liveness probe, and once a request reaches the proxy any wrong behavior is likewise a hard failure, so a missing proxy turns the run red instead of being mistaken for a pass

Mark live tests with `@pytest.mark.e2e` (on the class or the module). Coverage of the harness itself lives outside the suite in `tests/e2e_harness/` (see its `AGENTS.md`) and runs without a proxy, so nothing under `tests/e2e/` is a markerless test. A test that measures the proxy itself (RSS, latency) cannot share the stack with the rest of the suite, so it goes in `perf/`, marked `perf`. Use `scoped_key` for a fresh all-models key that auto-deletes, `resources` when you need to create and tear down more than a key, and `unique_marker()` from `e2e_config` to keep prompts, tags, and customer ids from colliding across concurrent runs and the shared response cache

## Record and replay fixtures

`E2E_FIXTURE_MODE` scopes the proxy's provider-bound traffic: `live` (the default, and what an unset variable means: nothing changes), `record` (the proxy's provider calls are forwarded to the real provider through a local edge server and written to a fixture bundle), or `replay` (the edge answers those calls from the bundle, so the run makes zero provider calls and spends nothing). Test-to-proxy traffic always goes over the wire in every mode: record and replay both need the live proxy and database, because the point is that key auth, routing, cost calculation, and spend-log writes execute for real while only the provider is swapped out. Breaking any of those in the proxy turns a replay run red

The seam is `provider_edge.py`: `start_provider_edge` boots an in-process HTTP server (one shared instance per pytest process, `e2e_config.provider_edge_base` is the accessor) that mounts each supported provider under a path prefix (`EDGE_MOUNTS`: `/openai` -> `https://api.openai.com`, `/anthropic` -> `https://api.anthropic.com`). A test participates by registering its deployment with `api_base=provider_edge_base("openai")` plus the provider's path suffix. `quota_management/spend_tracking/test_provider_edge_spend_e2e.py` is the reference. In live mode the accessor returns None and the deployment defaults to the real provider, so an edge-wired test runs in all three modes unchanged. Non-wired tests hit their providers live in every mode. The edge binds `E2E_PROVIDER_EDGE_BIND_HOST` (default 127.0.0.1) and advertises `E2E_PROVIDER_EDGE_ADVERTISE_HOST` in the api_base it hands out, for proxies running in containers

A bundle (default `tests/e2e/.fixtures`, override with `E2E_FIXTURE_DIR`) is a directory: `manifest.json` carries the record timestamp, harness git version, and format version, and each test gets a subdirectory holding one JSON file per provider call in call order (`0000-post-openai-v1-chat-completions.json`). Request headers are never stored (provider credentials never touch disk), non-JSON request bodies store a canonicalized sha256 digest instead of the bytes, `multipart/form-data` bodies store their ordinary fields plus a JSON list of the uploaded parts' `[field, filename, content-type]` triples and a digest of their content, so the per-request random boundary and the envelope never reach the key, and responses store status, filtered headers, and the verbatim body base64-encoded, which is part of why bundles are gitignored. Responses come in two shapes told apart by a `kind` tag: an ordinary one holding a single base64 body, and, for a response the provider streamed (`content-type: text/event-stream`), one holding its transfer chunks in order plus why the stream ended early if it did, so replay reproduces the split points the provider chose instead of one coalesced body. `fixture_bundle.py` owns the format, and `BUNDLE_FORMAT_VERSION` is checked on load, so a bundle recorded under older rules is refused by name rather than partially read. Record serves the proxy the same filtered stored response replay will serve later, chunk for chunk on a stream, so the two modes are byte-identical from the proxy's side of the socket. Replay does not reproduce the provider's inter-chunk timing (chunks go out as fast as the socket takes them), so a test that judges streaming on the clock, such as the `stream_event_arrivals` lead between the first content delta and `message_stop`, gates that assertion on `provider_paces_stream()` and proves only the event grammar in replay

Multipart identity is the fiddly corner, and the rules exist because each one had a collision behind it. A part counts as an upload when it carries a filename or declares its own content type, and everything else is an ordinary field. Field names get a `name[n]` suffix on repeats, with a literal `[` doubled first, so a form that repeats `purpose` never keys the same as one that literally sends `purpose[1]`. A field whose name reads as a credential is stored as `<secret>`, which stays key-preserving because the key is recomputed from the stored request rather than saved alongside it, so the live request carrying the real value still matches its redacted fixture. A field value that is not UTF-8 is stored as a base64 sha256 digest, base64 and not hex because the canonicalizer rewrites any 64-character hex run to `<sha256>` and would fold every binary value onto one key. The uploaded parts contribute a JSON list rather than a `field:filename` string, so a separator inside a filename cannot impersonate a field boundary, and their byte length is stored for a reader's benefit but deliberately left out of the key, since the canonicalizer absorbs timestamp and id drift inside a file that changes its length

Replay matches calls per test by canonical key: `fixture_canonical.py` canonicalizes the recorded request (volatile headers and credential fields out, unique markers, generated ids, uuids, and timestamps replaced with fixed placeholders, object keys sorted) and the key is the method, edge path, and a content hash, so identity survives re-records and machine changes while any real content drift comes back as an HTTP 599 naming the computed key, the closest recorded key with its file, and a content diff, and never falls through to a live call. Matching is order-independent across distinct keys (concurrent calls may interleave) and FIFO within one key (a retry loop replays its responses in recorded order). A passed test must also consume its whole recording, or teardown fails it naming a leftover key. Either way the fix is always to re-record with `E2E_FIXTURE_MODE=record`. Every rewrite rule lives in `fixture_canonical.py`, so a new volatile header, credential field name, or generated-id shape is one edit there. Record starts fresh every time: it wipes the previous bundle (refusing to wipe a directory that is not a bundle) and never reads it. A replay bundle whose manifest is older than seven days hard-fails at collection time naming the bundle's age, so replay can never certify against fixtures that have drifted more than a week from the live providers

A replayed response carries the recorded provider response id, and `LiteLLM_SpendLogs.request_id` (the table's primary key) is that id, so a replay against a database that still holds the record run's rows silently dedupes its spend inserts and any spend assertion goes red with zero matching rows and nothing in the proxy log. Run both modes with `E2E_RESET_SPEND_LOGS=1` (plus `DATABASE_URL` in the runner env) so each session truncates the table after itself, or replay against a fresh database, which is the CI shape

The same id reuse reaches the managed-object tables. A replayed `/v1/files` or `/v1/batches` response carries the recorded provider object id, and `LiteLLM_ManagedObjectTable.model_object_id` is unique, so a unified batch create replayed against a database that still holds the record run's row fails on a Prisma unique-constraint violation, which surfaces as a 500, makes the router retry, and exhausts the recording. Replay the batches suite against a fresh database, or truncate `LiteLLM_ManagedObjectTable` and `LiteLLM_ManagedFileTable` before the run

Edge-wired today: `quota_management/spend_tracking/test_provider_edge_spend_e2e.py` (the reference), `llm_translation/test_chat_completions_contract_e2e.py`, the OpenAI registrations in `llm_translation/test_embeddings_endpoint_e2e.py`, the Anthropic deployments in `llm_translation/test_messages_e2e.py` including the streaming test, and the OpenAI batch deployment behind `batches/` (`capabilities.openai_batch_params`). The mount base is not the same for both providers: OpenAI deployments register `f"{base}/v1"`, Anthropic deployments register `base` on its own, because litellm's Anthropic handler appends `/v1/messages` to `api_base` itself where the OpenAI handler appends only `/chat/completions`. Recording one suite locally is two runs against a proxy you already have up:

```bash
E2E_FIXTURE_MODE=record E2E_FIXTURE_DIR=/tmp/e2e-fixtures E2E_RESET_SPEND_LOGS=1 uv run pytest tests/e2e/llm_translation/test_chat_completions_contract_e2e.py
E2E_FIXTURE_MODE=replay E2E_FIXTURE_DIR=/tmp/e2e-fixtures E2E_RESET_SPEND_LOGS=1 uv run pytest tests/e2e/llm_translation/test_chat_completions_contract_e2e.py
```

Point the proxy at bogus provider credentials for the replay run and it still has to pass: that is the whole proof that nothing left the process. Bundles are never committed. `tests/e2e/.fixtures` is gitignored because a bundle holds verbatim provider response bodies and hard-fails after seven days. CI records and replays this lane on a schedule in `.github/workflows/e2e_record_replay.yml`, publishing the bundle as a private `e2e-fixtures-bundle` artifact instead of committing it, selecting the tests with the `@pytest.mark.replayable` marker, and proving the bogus-credentials replay hermetic by counting provider egress with `.github/scripts/e2e_egress_sentinel.py`

Current limits: Bedrock cannot be mounted in record or replay (SigV4 signs the Host header, so a rewritten api_base fails signature verification). A test that needs to observe the Converse body registers its own `LiveEdge` with `provider_edge_bedrock.bedrock_signer` re-signing the forwarded request, and carries the `provider_edge_host` opt-in marker because the gateway must reach the pytest host, which the Buildkite ephemeral stack cannot, so those tests are deselected unless `E2E_PROVIDER_EDGE_HOST_REACHABLE` is set, as on a local run whose gateway can reach the pytest host. Deployments baked into the proxy's config file cannot be edge-wired (only `/model/new` registrations can carry the edge api_base), and a file upload routed by `custom_llm_provider` through the proxy's `files_settings` block never passes a deployment at all, so the batches `model_param` and `provider_fallback` scenarios keep uploading live in every mode

## Typing

The harness is fully typed with no error budget: `make lint-e2e-basedpyright` must report zero basedpyright errors, and CI enforces that on any PR touching `tests/e2e/**/*.py`, `tests/e2e_harness/**/*.py`, `litellm/**/*.py`, `pyproject.toml` or `uv.lock`. When a response field is untyped, model it in `models.py` (just the fields you read) and let pydantic validate it, rather than threading a `dict` or `Any` through the test

## Typed test metadata

Separate from the coverage registry and additive to it: `@meta(Subject(...))` from `e2e_metadata.py` says what a test DRIVES, as closed enums rather than a string id. `@pytest.mark.covers("cell.id")` is untouched and keeps working exactly as before. The two markers coexist on the same test, and `@meta` always goes BELOW `@covers` so `Item.location` still anchors at the first decorator and every `source` deep link stays put

```python
@pytest.mark.covers("quota_management.budget.key.blocks_over_limit")
@meta(
    Subject(
        domain=Domain.SPEND_BUDGETS,
        providers=(Provider.ANTHROPIC,),
        models=(CHEAP_ANTHROPIC_MODEL,),
        mode=Mode.NONSTREAM,
    )
)
def test_bare_key_blocks_over_its_own_budget(...) -> None: ...
```

`route` is the endpoint the test is checking: `TEAM_MANAGEMENT` for a `/team/update` test, `SPEND_REPORTING` for a `/spend/logs` test, `MESSAGES` for a test of spend on `/v1/messages`. A test whose chat call only triggers the behavior under test, like the budget block above, leaves it unset, since its steps already name the call

Every pytest test under `tests/e2e/` declares a `Subject` with at least its `domain`, except the `perf/` suite, which is kept out of the default collection. The harness's own tests in `tests/e2e_harness/` carry none, since they drive nothing. The fields themselves stay optional, since a test that makes no LLM call has no provider, model or mode to name. Every field is a closed enum, so a typo is a basedpyright error at the call site rather than a property that silently never appears. `providers`, `models` and `capabilities` are tuples even with one member, because one test node routinely drives several: the claude_code matrix runs haiku, sonnet and opus in a single body, and a spend test calls two providers on one key. Declare every provider and every model the test drives, fallbacks included. The three are independent sets with no positional pairing between them (one provider x three models is the common case), and each is deduped and sorted at declaration so the committed run artifacts diff cleanly. `models=("gpt-5.5")` is a str and not a tuple, so anything but a tuple raises a `TypeError` where the decorator runs and shows up as a collection error naming the file. `Subject` is serialized with `dataclasses.asdict`, so a new scalar field needs no serializer edit. Empty fields emit no `<property>` at all. A declared model names the constant the test drives (`CHEAP_ANTHROPIC_MODEL`, the file's own `BACKEND`), never a copy of its value, so the property cannot claim one model while an env override runs another. `e2e_metadata` and its call sites never import litellm, only the stdlib, pytest and pydantic: `Provider` mirrors litellm's `LlmProviders` values instead of importing them, because tests/e2e is shipped to the runner image on its own and a `from litellm...` at module scope would make the litellm package a hard dependency of COLLECTING the suite. `TestProviderMirrorsLitellm` in `tests/code_coverage_tests/test_e2e_metadata.py` fails on drift wherever litellm is importable and skips where it is not, so adding a provider is one line in `e2e_metadata`

Declared fields ride out as JUnit `<property>` entries behind the fixed prefix, the same way steps do: each scalar under its field name, and each plural value as a repeated property under its SINGULAR name (`provider`, `model`, `capability`). The results JSON downstream regroups them under the plural key, so `providers`, `models` and `capabilities` are arrays there, `[]` when empty

## Recorded test steps

`@step` from `e2e_metadata.py` goes on harness helpers (client methods and poll loops), never on a test. Each call adds one plain-English sentence to the running test's list of steps, in call order, so the list reads as what the test did. The step is recorded before the helper runs, so when a test fails, its last step is where it failed. Nobody writes steps by hand. They come from the calls the test actually made, so they can't drift from what happened

Every harness has steps: `ProxyClient`, each suite's own client, and the module-level helpers that create resources, poll or drive a CLI. Every new public method or function that does something (an HTTP call, a poll, a login, a CLI run) gets a `@step`. Pure builders, parsers and `_private` helpers don't. `TestLabelTemplates` in `tests/code_coverage_tests/test_e2e_metadata.py` finds every `@step` under tests/e2e on its own, so a new harness is checked without being registered anywhere: each dotted placeholder has to name a real field that is always set, and any request model a label can print has to hide its secret fields

### Writing a label

Write the label for someone who will never open the code, and fill it in from the helper's own parameters:

```python
@step("Generate a virtual key with {body}")
def generate_key(self, body: KeyGenerateBody) -> str: ...

@step('Send a /chat/completions request to {model} with the prompt "{content}"')
def chat(self, key: str, model: str, content: str, *, max_tokens: int = 16) -> StreamingResponse: ...
```

A test that generates a key with an RPM limit and then sends one request shows:

```
Generate a virtual key with models: claude-haiku-4-5 and rpm limit: 3
Send a /chat/completions request to claude-haiku-4-5 with the prompt "reply with one word d3940a1c4288"
```

A request model prints only the fields the test set, and a dotted placeholder like `{body.litellm_params.model}` prints just one field. A field marked `Field(repr=False)` never prints, so mark every secret field that way, along with any field that can name an internal host (`api_base`, `langfuse_host`), and never put a key, token or credential in a label. As a backstop, the recorder replaces the value of every secret-named environment variable (`*_KEY`, `*_SECRET`, `*_TOKEN`, `*_PASSWORD`, `*_CREDENTIALS`) with `***` wherever it shows up in a label. That only covers secrets the environment holds, so a key the proxy hands back during the test is still never named in a label. A placeholder that isn't one of the helper's parameters fails at import, and a literal brace is written `{{id}}`. A filled-in label is squashed onto one line and cut at 200 characters

### Nesting and the step log

Only the outermost step records. `ProxyClient.create_model` calls `register_model`, and domain clients call into `ProxyClient`, so each layer can carry its own label and the test still shows one step per action, worded at the level the test called

On a `@contextmanager` helper, put `@step` above `@contextmanager`. The setup and cleanup around the `yield` count as that one step, and the test's own code inside the `with` records its steps as usual. A plain generator function is rejected at import because its body runs interleaved with the caller's. A decorated helper that warns about its caller uses `stacklevel=2 + STEP_FRAMES`, since the wrapper adds a frame. Nesting is tracked per thread, so a helper that hands work to worker threads still records their steps

Back-to-back identical steps collapse into one, so a poll loop shows up once. The log keeps the latest 50 steps and notes how many earlier ones it dropped, since the end is where a failure happened. It is cleared when each test starts and saved after setup and again after the test body, so a test that errors in a fixture keeps what it recorded. Teardown steps are left out so cleanup never shows up after the step a test failed on

### Where steps end up

Each step is its own `<property name="step">` in the JUnit XML (`junit_properties.py`), because free text has no separator that is safe to join on. project-releaser gathers them into a `steps` array in the results JSON. The tests for all of this sit outside the suite, in `tests/code_coverage_tests/test_e2e_metadata.py` and `test_e2e_junit_report.py`. The second one runs real pytest with `--junitxml` under `-n 2` and checks what lands in the XML

## Coverage registry

The set of tests we want is a registry checked into this repo, one row per behavior. That file is the definition of done and the denominator. Each e2e test declares what it covers with `@pytest.mark.covers("...")`, and a small collector diffs the registry against the tests and ships coverage to the existing Grafana. No Allure, no new dependencies

Coverage is organized as module > feature > test. Dashboard modules are `Core LLMs`, `Non-Core LLMs`, `MCPs`, `Management/UI`, `Reliability & Performance`, `Quota Management`, `Logging & Guardrails`, and `Other`. The Loki stdout formatter maps those display modules to log-safe labels (`core_llms`, `non_core_llms`, `mcp`, `management_ui`, `reliability_performance`, `quota_management`, `logging_guardrails`, and `other`) without changing JSON or Prometheus labels. A feature is either an endpoint (`/chat/completions`) or a behavior (fallbacks, rate limits) that is config-driven, with no route of its own. A cell reads like `llm.chat_completions.bedrock_converse.tool_use.stream.works`

The metric is coverage: the share of registry rows that have a passing covering test, reported to Grafana per module so a gap surfaces as an uncovered row rather than a silent absence

Tests do not declare a dashboard module directly. They only declare the registry cell id with `@pytest.mark.covers("...")`. The registry row decides the module, tier, endpoint, and dashboard rollup. Run `python -m coverage_registry.collector --strict` when you want CI to reject unknown marker ids. Add `--fail-on-collection-errors` when the job should also fail on pytest collection errors.

Skipping a test gives its cell back to the gap list: the collector counts a cell as covered only when a test pytest would actually run declares it, and prints the cells left claimed only by skipped tests. So a `@pytest.mark.skip` on a red cell is honest bookkeeping, not a way to keep the number up.

### Naming grammar per module

LLMs - endpoint features (subject = the route), seeded from the Claude Code compat matrix. `chat_completions`, `messages`, and `responses` roll up to `Core LLMs`. Other LLM endpoints, including `batches` and `realtime`, roll up to `Non-Core LLMs`.

```
llm.<endpoint>.<route>.<capability>.<streaming>.<assertion>
  endpoint   : chat_completions | messages | responses | embeddings | batches | files
               | rerank | images_generations | audio_speech | audio_transcriptions | moderations
               | realtime
  route      : openai | azure_openai | anthropic | bedrock_converse | bedrock_invoke | vertex
               | azure_foundry | bedrock_mantle | cohere | together_ai | ollama | ollama_chat
               (vocab varies per endpoint, messages is anthropic-format only)
  capability : basic | tool_use | prompt_cache_5m | vision | thinking | structured_output
               | service_tier | mid_conversation_system
  streaming  : stream | nonstream   (omit where n/a)
  assertion  : works | cost_logged | cache_hit
  label (not in id): model = haiku-4.5 | sonnet-4.6 | opus-4.7 | gpt-*
  e.g.  llm.chat_completions.bedrock_converse.tool_use.stream.works
        llm.messages.anthropic.prompt_cache_1h.nonstream.cache_hit
```

Management / UI - endpoint features (surface tag: api | ui)

```
mgmt.<endpoint>.<assertion>
  endpoint  : key.generate | key.update | key.delete | team.new | user.new
              | budget.new | model.add | ... (one per management route)
  assertion : persists | member_forbidden | admin_only | happy_path
  e.g.  mgmt.key.generate.persists        (surface=api)
        mgmt.key.generate.happy_path      (surface=ui)
```

MCPs - endpoint features with the protocol op as the variant

```
mcp.<operation>.<auth_family>.<assertion>
  operation   : list_tools | call_tool | list_resources | read_resource | list_prompts | get_prompt
  auth_family : none | api_key | bearer | oauth
  assertion   : succeeds | denied_without_permission
  e.g.  mcp.call_tool.oauth.succeeds
```

Reliability & Performance - behavior features (no route, endpoint is exercised_on)

```
reliability.<behavior>.<variant>.<assertion>
  behavior  : fallback | retry | cooldown | timeout | routing | cache | circuit_breaker | perf
  variant   : <trigger>   5xx | context_window | content_policy | 429 | timeout
              <strategy>  simple_shuffle | usage_based | latency_based | cost_based | least_busy
              <dimension> latency | throughput | session_anomaly | memory | idle_memory   (perf only, SLO/threshold assertion, not binary)
  assertion : routes_to_fallback | succeeds_within_retries | picks_under_tpm | returns_cached
              | trips_then_recovers | under_slo
  e.g.  reliability.fallback.context_window.routes_to_fallback     exercised_on=[chat_completions]
        reliability.cooldown.429.trips_then_recovers               exercised_on=[chat_completions, messages]
```

Quota Management - behavior features (entity- or config-driven caps and their accounting, endpoint is exercised_on)

```
quota_management.<behavior>.<variant>.<assertion>
  behavior  : ratelimit | budget | spend_tracking
  variant   : <ratelimit>      rpm | tpm | priority_generous | priority_strict
              <budget>         key | internal_user | end_user | organization | team | team_member | tag
                               | model_access_group | model_max | soft | key_multi_window
                               | team_multi_window | fallback | spend_counter
              <spend_tracking> chat_completions | stream | messages_bridge | embeddings
                               | cache_hit | key_rollup | concurrent_burst | tags | end_user
                               | per_model | failure | spend_calculate | pagination | key_attribution
                               | websearch_interception
  assertion : blocks_over_limit | resets_after_window | headers_report_remaining | picks_under_tpm
              | blocks_then_resets | resets_windows_independently | alerts_without_blocking
              | isolates_per_model | isolates_per_member | isolates_per_group | enforced_across_keys
              | routes_to_fallback | reseed_matches_db | reports_spend | logs_cost | zero_cost
              | matches_sum_of_logs | loses_no_spend | attributes_spend | writes_own_rows
              | writes_failure_row | attributes_provider | returns_cost | keeps_total | joins_key | reports_alias_and_email
              | health_rows_keep_service_account | retrieve_batch_cost_joins_retrieving_key
              | poller_batch_cost_joins_creating_key | bills_under_request_session
  e.g.  quota_management.ratelimit.rpm.blocks_over_limit           exercised_on=[chat_completions, messages]
        quota_management.budget.key.blocks_over_limit              exercised_on=[chat_completions]
```

Logging & Guardrails - behavior features (config-driven, endpoint is exercised_on)

```
logging.<integration>.<event>.<assertion>
  integration : langfuse | s3 | otel | prometheus | datadog | ...
  event       : success | failure | stream
  assertion   : logs_spend | writes_object | exports_metric
  e.g.  logging.langfuse.success.logs_spend                        exercised_on=[chat_completions]

guardrail.<provider>.<hook_point>.<assertion>
  provider   : presidio | lakera | bedrock | aporia | ...
  hook_point : pre_call | post_call | during | logging_only
  assertion  : blocks | masks | allows
  e.g.  guardrail.presidio.pre_call.masks                          exercised_on=[chat_completions]
```

Other - holding pen (endpoint or behavior)

```
other.<area>.<case>.<assertion>
  area : auth | lifecycle | config | ...
  rule : audited periodically, and a cluster here promotes to a new component
  e.g.  other.auth.jwt.valid_token_allows
        other.lifecycle.readiness.reports_db
```

## Hard Rules
- no comments in code unless they are truly necessary

- no unit tests of a product feature under `tests/e2e`, and no mock tests or monkeypatching of code anywhere in it: a product feature is proven end to end against a live proxy, never with a unit test. if a contributor asks you to write an end to end test, do NOT stage a unit test with it. If you find a product gap, call it out in the PR description. the harness's own plumbing is tested outside the suite, in `tests/e2e_harness/` (mirroring this folder's layout), because the Buildkite e2e run copies `tests/e2e/` into the runner image and runs every test in it, so a harness test in here would count as a product test in the nightly numbers. those tests run without a proxy and take their inputs as arguments or env vars (setting an env var through pytest's `monkeypatch` fixture is fine, patching a function, class, or module is not), and no coverage-registry or compat-matrix cell rests on them. judge a change inside one of them by that standard, not as a misplaced product test

- use model management endpoints to create new models for a test. this could be in a conftest / inline for each test. ask the user what they want.

- do not overengineer a test, i need you to write readable, clean code of what would look like a natural user scenario

- when it comes to typing an input schema for an api endpoint, have it type X = A | B | C ... where X = exhaustive union of all supported input schemas and A, B, C typically are composed by a base type. types are only pretty for a api request / response body. make sure to compose types instead of repeating the same base attributes over and over again.
 
- spin up a local proxy by running the litellm proxy locally (`litellm --config <your-e2e-config>.yml --port 4000`, see CONTRIBUTING.md), make sure all tests pass. if a test fails due to an internally found issue, let users know to create a linear ticket for it. 

- do not use xfail markers, tests should be written in a form that the end user expects it to pass
- the `model_launch/` suite may mark a leg that an open bug fails on main a strict xfail whose reason says what the bug does, so the leg keeps running on every launch build and rc and goes red once the bug is fixed. Strict only, and never on a flaky leg
- the `codex/` suite is the other exception: each setup that a LiteLLM or provider bug breaks may carry the strict xfail `with_expected_failures` in `codex/setups.py` adds, which expects only a `MissingFeature` from the row's feature check, with a plain one-sentence reason for that setup, so it keeps running and goes red once the bug is fixed. Strict only, and never on a flaky setup (one that passes some runs and fails others)

- a cell addresses the stack through its front door (`PROXY_BASE_URL`) the way a customer does, never a gateway pod by address, and proves a cross-replica property with N independent calls through that door, naming the miss odds (2^-N at two pods) in its docstring. `PROXY_REPLICA_URLS` is for read-backs that are per pod by nature (polling until a management write has converged on every replica, `/metrics`, RSS), never for steering the scenario a cell asserts on at a chosen pod

## Provider response cache

The provider response cache can share the stage Valkey instance through a `rediss://` URL. Set `E2E_PROVIDER_CACHE_REDIS_CLUSTER=1` for a cluster-aware client, including ElastiCache Serverless. Keep the dedicated HMAC key and namespace, and restrict test cleanup to keys in the test's own namespace
