# OpenTelemetry instrumentation

This package produces OpenTelemetry traces for LiteLLM. It is enabled by the
`LITELLM_OTEL_V2` environment variable (`is_otel_v2_enabled()` in
[`config.py`](./model/config.py)); when unset, nothing in this package runs.

## What gets traced

A traced proxy request produces one trace with two kinds of spans:

```
SERVER span  "POST /v1/chat/completions"        ← FastAPI instrumentation
├── INTERNAL span  "auth /v1/chat/completions"   ← auth phase     ┐
│   ├── CLIENT span  "postgres.select LiteLLM_VerificationToken"  │
│   └── CLIENT span  "postgres.select LiteLLM_TeamMembership"      │
├── INTERNAL span  "execute_guardrail …"         ← guardrail       │ this package
├── INTERNAL span  "cache.get llm_response"       ← response cache  │
│   └── CLIENT span  "redis.get llm_response"                      │
├── INTERNAL span  "route gpt-4o"                 ← deployment pick │
│   └── CLIENT span  "redis.mget router_cooldowns"                 │
├── CLIENT span    "chat gpt-4o"                  ← LLM call        │
└── CLIENT span    "postgres.update LiteLLM_UserTable" ← spend flush┘
```

The gen-ai spans are siblings under the server span. In particular the guardrail
span is a sibling of the LLM call, not a child of it: pre/during/post-call
guardrail hooks are part of the request lifecycle (a pre-call guardrail runs
before the LLM call even starts), so they belong directly under the server span,
alongside the LLM call.

Request-level spans (LLM call, guardrail) parent to the server span via an
**explicit anchor** — `context.set_request_root_span` captures the server span
once at request entry, and `resolve_request_span_context` reads it — rather than
to whatever span is momentarily active. Ambient-only parenting was wrong at two
boundaries: inside the live `auth` phase span the active span is `auth` (so the
span would nest under auth), and a pass-through request closes its span from a
detached `asyncio.create_task` where the server span is no longer active (so the
span orphaned into its own trace). The anchor — a contextvar inherited by those
child tasks — gives a stable parent in both cases. DB/service spans keep ambient
parenting so an auth DB lookup still nests under `auth`.

The anchor is also what `litellm.request.route` is read from: `request_root_http_route`
returns the server span's own `http.route`, so the LLM call span cannot disagree with
its parent about which endpoint served the request. That means the route template on a
normal route and the literal path on a passthrough prefix, because the passthrough hook
rewrote the attribute; an MCP call anchors the same server span, so it reports the
`/mcp` mount point. Attributes stay readable after a span ends, so the async close
callback reads the same value. Where no server span was anchored at all, the route the
proxy recorded at auth (`metadata.user_api_key_request_route`) is the backstop.

**Which service calls become spans (`spans.span_role_for_service`).** LiteLLM's
service-logging layer instruments many internal functions, but only some are
traceable units of work:

- **`DB_CALL` (CLIENT)** — outbound datastore calls (redis, postgres,
  `batch_write_to_db`), carrying `db.system.name` / `db.operation.name` semconv.
- **`SERVICE` (INTERNAL)** — genuine internal work worth a span (background
  budget/reset jobs, pod-lock manager).
- **metrics-only (no span)** — `self` (the `track_llm_api_timing` wrapper, which
  duplicates the LLM-call span), `router` (duplicates the request), and
  `proxy_pre_call` (a guardrail's real span is `execute_guardrail …`). These
  still feed Prometheus/Datadog through their own hooks; they just never enter
  the trace. `auth` is also excluded here because it gets a **live phase span**
  instead (see below).

Redis spans are named `"{service}.{verb} {target}"` (e.g. `"redis.get llm_response"`,
`"redis.mget auth_objects"`), the `{db.operation.name} {target}` shape of the OTel
database conventions: the verb comes from the cache method
(`spans._SERVICE_VERB_BY_CALL_TYPE`), the target from the producer running the
call inside `litellm._internal_context.service_target(...)` and is a key family
(`llm_response`, `auth_objects`, `router_cooldowns`, `router_cooldowns_usage`,
`router_usage`, `router_budgets`, `router_session_pins`, `rate_limits`,
`model_budgets`, `session_budgets`, `session_iterations`, `sensitive_route_pins`,
`prompt_cache_pins`, `prompt_cache_predictions`, `spend_counters`, `config_params`,
`daily_report_schedule`), never a key. The whole `auth` phase runs under
`auth_objects`, so every cache read it triggers is `redis.get auth_objects` /
`redis.mget auth_objects`, and so does the post-call spend write-back into the
same auth objects. A proxy hook or routing strategy declares its family once, on
its entrypoints, with `@with_service_target("rate_limits")`, so every read and
write it issues (helpers included) carries it; the response-cache facade
(`Cache.get_cache` / `async_get_cache` / `add_cache` / `async_add_cache` /
`async_add_cache_pipeline`) opens the `cache.get llm_response` /
`cache.set llm_response` phase itself, so a lookup issued by the native bridge
is phased and targeted like one issued by `caching_handler.py`. The verb is the
Redis command the method issues (`get`, `mget`, `set`, `sadd`, `incr`, `ttl`,
`expire`, `delete`, `rpush`, `lpop`, `scan`, `ping`), so the cooldown fail counter
shows as `redis.incr router_cooldowns` followed by `redis.ttl router_cooldowns` /
`redis.expire router_cooldowns`. Background producers declare a family the same
way (`pod_lock`, `budget_reset`, `spend_queue`, `health_check`, `scheduler_queue`,
`managed_files`, `mcp_servers`, ...), so a job tick renders `redis.set pod_lock`
rather than a bare `redis.set`; `tests/unit/test_internal_context.py` scans every
module under `litellm/` and `enterprise/` that calls a shared cache and fails when
one has no declared family, with the process-local `InMemoryCache` callers listed
as the only exemptions. A batch op carries the family that was active when it was
declared, so the routing prefetch armed before deployment selection
(`RoutingPrefetch.arm`) is `router_cooldowns` when only cooldown keys go out,
`router_usage` when only usage counters do, and `router_cooldowns_usage` when both
ride the same MGET, whichever pipeline or standalone read later settles it. Every `call_type` the Redis cache layer emits maps to a verb,
so the `{service} {call_type}` fallback is unreachable for Redis (a test asserts
it). Postgres helpers are `postgres.{verb} {table}`
(`"postgres.select LiteLLM_VerificationToken"`, `"postgres.update LiteLLM_TeamTable"`,
`"postgres.insert LiteLLM_SpendLogs"`): the SQL verb comes from
`_POSTGRES_OPERATION_BY_CALL_TYPE` in `model/spans.py`, the table from that map when
the helper only touches one model and from the event's `table_name` metadata (the
`PrismaClient` CRUD literals, or a `LiteLLM_*` model name from `db_span`)
otherwise. A helper the map does not know, or one whose table did not resolve,
keeps `"postgres {call_type}"`, so a half-named `"postgres.select"` never ships;
every `PrismaClient` CRUD call site passes a literal `table_name` and a static scan
in the unit tests holds that line. A raw statement no producer wraps is
named by `_TrackedPrismaEngine` itself from the Prisma payload (`postgres.select
LiteLLM_UserTable` for `query_raw`, `postgres.set statement_timeout`, `postgres.ping`
for the health probes), see https://github.com/BerriAI/litellm/pull/44240. The verb
lands on `db.operation.name`, the table on `db.collection.name` and `"{VERB} {table}"`
on `db.query.summary`. Every other non-Redis service keeps `"{service} {call_type}"`
(`"reset_budget_job reset_budget"`): one scheme, `{service}.{verb} {target}`
when the method maps to a verb and `{service} {call_type}` otherwise, and never a
count, key or id in the name. Either way the raw method name stays on
`litellm.service.call_type` (and the bare `call_type` the metrics are keyed by; for
Redis it is also `db.operation.name`), the target lands on
`litellm.service.target`, and the litellm call chain that issued the call
(`_retrieve_from_cache <- _async_get_cache`) travels as
`ServiceLoggerPayload.caller` onto `litellm.service.caller`, with the forwarding
frames (cache facades, circuit-breaker guards, the native execution's
`lifecycle`/`streams` drivers) skipped so it names the code that wanted the call,
and `unknown` when its own frames are all forwarders.
The cache key itself is never on the span: it is unbounded and carries key hashes
and session ids, and the span is already named by key family. Like every other
span they parent to the
**ambient** context, falling back to the threaded `litellm_parent_otel_span` only
when ambient has no live span; a background job with neither starts its own root
trace.

**Post-response work is its own trace.** Spend tracking, the response cache write
and the spend-counter increment all run after the response is on the wire, so they
add nothing to the request's latency. Parenting them under the (already ended)
server span stretched the request trace past the request itself, which is what a
viewer shows as trace duration. `context.resolve_service_span_context` detaches
a call in two cases: it was logged from the post-response phase
(`litellm._internal_context.post_response_phase`, entered by the success
handlers and by the response-cache write task, inherited by every task spawned
inside), or it finished after the resolved parent ended. Either way it starts a
**new root trace** carrying a **span link** back to the request span (the
`FollowsFrom` relationship of OpenTracing; the default `:link` propagation style
of the OTel Ruby ActiveJob and Sidekiq instrumentations). The phase check matters
for streaming: the stream-finished callbacks run before the ASGI server span
closes, so by end time alone the cache write would look like request latency.
Identity Baggage still rides along, so the detached span keeps its team / key /
user attributes. Only an SDK span detaches: a sampled-out or remote
`NonRecordingSpan` is never recording but is still the right parent. A call that
ended before the server span did stays a child even when its
`asyncio.create_task`-dispatched hook runs after the response.

Caller-supplied `event_metadata` is **sanitized** before it reaches a span
(primitives only, no live objects, no secrets/headers, bounded) — see
`payloads.sanitize_event_metadata`.

**Live phase spans.** `auth` is wrapped in a real, active span
(`logger.phase_span`) for the duration of authentication, so the DB lookups it
triggers nest **under** it instead of flattening onto the server span. The
response cache does the same: the lookup runs inside `cache.get llm_response`
(a child of the server span, so its Redis read sits before `chat {model}` in
causal order) and the write inside `cache.set llm_response`. Deployment selection
runs inside `route {model_group}` (`Router.async_get_available_deployment`, the
requested group, never the deployment it picks), so the cooldown, usage and
model-id reads the router issues nest under it, before `chat {model}`; the phase
is opened in Python, never inside the native lifecycle. The one known ordering
limitation is the native path (`LITELLM_RUST`): its lifecycle fires pre-call
logging before it yields the cache await, so `cache.get llm_response` starts after
`chat {model}` there, and moving it needs native changes that
`litellm/rust_bridge/AGENTS.md` forbids. The write runs from
the post-response phase, so that span is a linked root rather than a child that
would stretch the request, and the Redis write it issues nests under it instead
of starting a third trace (`context.post_response_root`). Identity
Baggage (team/key/user) is seeded once the key resolves, so every post-auth span
inherits it; auth-internal DB lookups that run before the key is known stay
unlabeled, which is correct.

**Status.** On success a span's status is left `UNSET` (the semconv default,
matching the FastAPI server span); only a genuine error sets `ERROR`.

- **Server spans** (one per HTTP route) are created by the
  `opentelemetry-instrumentation-fastapi` package. It stamps `http.*` attributes
  and extracts inbound `traceparent` headers, unless `OTEL_IGNORE_CONTEXT_PROPAGATION` is `true`
  (`ignores_context_propagation` in `plumbing/named_trace.py`). That flag starts every HTTP server span as the
  root of a new trace, so the request's spans sit in the proxy's own trace, the SDK's sampler decides whether it
  is recorded, and a `trace_id` in the request metadata can name it. Trace context the proxy injects upstream
  names the proxy's trace, even when a route forwards or sets a `traceparent`, unless `preserve_trace_context` is
  set, and the `tracestate` sent beside it is only `litellm-caller=<trace id>`, the trace id of the caller the
  request did not continue (nothing when the caller sent no `traceparent`). An agent or tool that calls the proxy
  back with both headers keeps that caller's LiteLLM trace id and spend-log session, so the whole flow stays one
  session. Headers copied as sent still carry the caller's values:
  `forward_traceparent_to_llm_provider`, an A2A agent served through a model provider (`custom_llm_provider`), A2A
  `tasks/get`, and A2A `tasks/resubscribe`.
  LiteLLM's own trace id, the spend-log session, and baggage still follow the caller's headers as with the flag
  off. This package does **not** create
  server spans. It renames passthrough server spans, sets `litellm.call_id` on
  them, and returns each sampled server span to the client in a `traceresponse`
  response header (`trace_response.py`). A relayed upstream `traceresponse` is
  kept, and the server span links to it when that upstream restarted the trace.
- **Gen-AI spans** (LLM calls, guardrails, internal service calls) are created
  by this package from LiteLLM's logging callbacks. Request-level spans parent to
  the server span via the captured anchor; DB/service spans parent to the active
  span (ambient) so they nest under the request phase that triggered them.

Both kinds share a single `TracerProvider`, so they belong to the same trace
and export through the same configured exporters. FastAPI middleware can only be
added before the app starts serving, so the app is instrumented at
import time **without** a provider — it binds to the OTel global
`ProxyTracerProvider`. Once config (and the callbacks) is loaded, the proxy
publishes the chosen logger's `TracerProvider` as the global via
`trace.set_tracer_provider(...)`, and the server spans delegate to it. When a
preset callback (`arize`, `langfuse_otel`, …) is configured, its provider
becomes the global, so server spans export to that backend too.

## How a request flows

1. **App creation** (`proxy_server` import): when the gate is on,
   `mount.instrument_fastapi_app(app)` calls `FastAPIInstrumentor.instrument_app`
   with no provider (the middleware stack is frozen once the app serves, so this
   can't wait for startup). It binds to the OTel global `ProxyTracerProvider`. Noisy
   non-LLM routes are excluded by default (`mount._DEFAULT_EXCLUDED_ROUTES`): health
   checks (`/health*`), the Prometheus scrape (`/metrics`), and static UI/docs assets
   (`/litellm-asset-prefix`, `/_next`, `/ui`, `/swagger`, `/scalar`, `/docs`,
   `/openapi.json`, favicons, `/.well-known`) — so load-balancer polling, metric
   scrapes, and asset fetches don't flood traces. Entries are substring-matched, so
   `/metrics` also drops the `/model/metrics` admin-analytics spans. Set
   `OTEL_PYTHON_FASTAPI_EXCLUDED_URLS` to override the whole set (e.g. `""` to trace
   everything, or your own comma-separated path list). A lazily registered route is not
   in the route table when its first request's span starts, so `LazyFeatureMiddleware`
   has `mount` name that span again once the route is loaded.
2. **Startup** (`proxy_server.proxy_startup_event`): after the config (and
   callbacks) is loaded, the already-registered preset `OpenTelemetryV2` logger
   is reused — or a generic one reading `OTEL_*` envs is built when no preset is
   configured — and its `TracerProvider` is published as the OTel global with
   `trace.set_tracer_provider(...)`. The proxy tracer then delegates to it, so
   server spans and gen-ai spans share one provider and the same trace.
3. **Request**: the FastAPI instrumentation starts the server span and makes it
   the active context for the request task. The proxy's first call into the V2
   logger (`create_litellm_proxy_request_started_span`, at the auth boundary)
   **captures it as the request anchor** (`set_request_root_span`), so every later
   request-level span has a stable explicit parent regardless of what is active
   when it emits.
4. **LLM call span (born at the boundary)**: `OpenTelemetryV2.log_pre_api_call`
   runs synchronously in the request task, just before the upstream call, and
   **opens** the LLM-call span there, parented to the anchored server span
   (`resolve_request_span_context`). The open span is held in a bounded cache keyed
   by `litellm_call_id` (a primitive the callback kwargs carry at both `pre_call`
   and close), so no live `Span` ever travels through a `litellm_params` metadata
   dict. For the boundary hook to fire at all, the logger is registered into
   `litellm.input_callback` — the list `Logging.pre_call` iterates. The async
   success/failure callback later
   **closes** it: it builds an `LLMCallSpanData` from the typed
   `standard_logging_object` (token usage and cost are computed only by then),
   stamps the attributes, sets status, and ends the span. The sync callback is a
   no-op (closing is async-only). When `pre_call` runs off the request task — a
   sync-only provider driven through a thread pool, where contextvars (and so the
   anchor) don't follow — no parent is visible there, so creation is **deferred**
   to the async callback, whose worker context was copied from the request task at
   enqueue and so still carries the anchor. A deferred span starts at the provider
   handoff (`api_call_start_time`), not at the logging object's creation, so it
   bounds the provider attempt rather than the whole request. **Pass-through** endpoints call
   `logging_obj.pre_call` in the request task too, then close from a detached
   `asyncio.create_task`; the anchor (not the by-then-inactive server span) keeps
   their LLM-call span in the request's trace. `pre_call` is litellm's generic
   "log the attempt" hook, so it also fires for synthetic proxy-gate error logs
   (auth/rate-limit rejections); those carry `LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL`
   and are skipped, so a request rejected before reaching a provider never produces
   a phantom CLIENT span.
5. **Guardrails / services**: the post-call and service hooks emit guardrail and
   service spans the same way — typed data → engine → span. Service spans
   (Redis/Postgres) are dispatched by `litellm/_service_logger.py`, which
   recognizes the V2 `OpenTelemetryV2` logger (a plain `CustomLogger`, not a
   subclass of the legacy `OpenTelemetry`). It hands every service call to the
   logger — including calls with no parent span — and the V2 adapter decides the
   role (`DB_CALL` vs `SERVICE`), the parent (ambient → threaded → root), and
   whether the call is a traceable operation or a metrics-only ping. Guardrail
   span data is built from the typed, provider-agnostic
   `StandardLoggingGuardrailInformation` — no single provider's field shape is
   assumed.
6. **Export**: each span ends and is handed to the provider's span processors,
   which export to the configured backends (OTLP, console, in-memory, …).

## Components

### Sources of truth (`model/`, no OpenTelemetry import)

These define the shape of a span without depending on the OTel SDK, so they can
be imported anywhere. They live in [`model/`](./model) and form a closed set —
nothing here imports outside it:

- [`semconv.py`](./model/semconv.py) — attribute-key constants (`gen_ai.*`, `http.*`,
  `litellm.*`), the GenAI operation/provider enums, and the functions that map
  LiteLLM provider/call-type strings onto convention values.
- [`spans.py`](./model/spans.py) — the span registry: every span role, its OTel span
  kind, its place in the hierarchy, and its name builder.
- [`payloads.py`](./model/payloads.py) — frozen dataclasses (`LLMCallSpanData`,
  `GuardrailSpanData`, `ServiceSpanData`, …) built from heterogeneous logging
  payloads via `from_*` classmethods.
- [`config.py`](./model/config.py) — `OpenTelemetryV2Config`, a pydantic-settings
  model that reads `OTEL_*` / `LITELLM_OTEL_*` env vars, plus the feature gate.
  `capture_span_content` gates whether prompt/response bodies may be written as
  span attributes; it defaults **off** (`no_content`). A team or key can override
  the global mode per OTel v2 destination with `capture_message_content`; omitted
  values follow the proxy's own callback for that backend, else the global mode. The Baggage allowlists are
  configurable, not hard-coded: set `LITELLM_OTEL_BAGGAGE_PROMOTED_KEYS` /
  `LITELLM_OTEL_BAGGAGE_METADATA_KEYS` /
  `LITELLM_OTEL_BAGGAGE_TEAM_METADATA_KEYS` (comma-separated) as env vars, or
  `baggage_promoted_keys` / `baggage_metadata_keys` /
  `baggage_team_metadata_keys` (YAML lists) under `callback_settings.otel` in
  `config.yaml` — the latter reach the config through the logger's constructor
  kwargs. `baggage_team_metadata_keys` is empty by default, so none of a team's
  free-form metadata is promoted until each sub-key is explicitly allowlisted.
  To suppress service spans that would start their own trace, set `LITELLM_OTEL_EMIT_BACKGROUND_SERVICE_SPANS=false`
  or `emit_background_service_spans: false` under `callback_settings.otel`. That covers background jobs with no
  request parent and the post-response work (the response-cache write, the Redis batch flush, success-callback DB
  reads) that would otherwise become a root linked to its request. Model call spans are always exported, and one
  made after the response, like a shadow eval's classifier call, stays in its request's trace.
  To put the model sent to the provider in `gen_ai.request.model` on LLM call spans, set
  `LITELLM_OTEL_PROVIDER_MODEL_AS_REQUEST_MODEL=true`, or `provider_model_as_request_model: true` under
  `callback_settings.otel` for the `otel` callback alone. The model group then moves to `litellm.model_group`.
  It defaults **off**. Vendor presets listed as callbacks need the env var.
  `excluded_services` withholds datastore spans from key/team `callback_vars`
  destinations or the operator's own exporters: set
  `LITELLM_OTEL_EXCLUDED_SERVICES` (comma-separated) or `excluded_services`
  (a YAML list) under `callback_settings.otel`, naming the datastore services
  to withhold (`redis`, `postgres`, `batch_write_to_db`, `redis_*`, or their
  `db.system.name` spellings `redis` / `postgresql`). Set
  `LITELLM_OTEL_EXCLUDED_SERVICES_SCOPE` or `callback_settings.otel.excluded_services_scope`
  to one of `tenant` (the default), `operator`, or `all` (both). The YAML settings
  override their environment equivalents. With scope `operator` or `all`, a YAML
  `excluded_services: null` or `excluded_services: []` clears the global list;
  omit the YAML list to inherit the environment list. Unknown names are logged and ignored;
  invalid scopes are logged and use `tenant`. Team and key callback values are
  validated when saved, and invalid values are rejected. A tenant span is withheld when its `db.system.name` /
  `db.system` attribute is in the set, so request root, auth, guardrail and
  model spans can never be excluded. Team and key destinations can replace the
  global set with `excluded_services` in their own `callback_vars`; `"none"`
  means no datastore spans are excluded, while an omitted value follows the
  tenant default. Destination overrides do not change the operator policy or set
  the scope. They require OTel v2 and are accepted only
  on `langfuse_otel`, `arize`, `weave_otel`, `newrelic` and `mixpanel` callbacks.
  Restart the proxy to apply changes. The operator policy matches LiteLLM service
  identity even if the SDK drops span attributes. It applies to LiteLLM-managed
  OTel v2 operator exporters, including generic OTLP
  and vendor presets. It filters LiteLLM datastore service calls, not third-party
  instrumentation, legacy OTel v1, or caller-supplied tracer providers. Request,
  auth, route, cache phase, and model spans are kept under the default full scope.
  To also suppress standalone LiteLLM service and job traces, set
  `LITELLM_OTEL_EMIT_BACKGROUND_SERVICE_SPANS=false`. If an operator and a tenant export to the same account, the account
  can still receive one copy of a span the operator excludes if tenant routing
  allows it. Tenant exclusions still identify datastores by span attributes, so
  this can happen even when both exclude the datastore if SDK limits drop or
  truncate the identifying attributes. With a low SDK span attribute limit,
  a Postgres tenant copy can retain endpoint metadata, such as the database
  namespace, that the tenant export normally strips. Without operator filtering,
  the same account already receives that metadata in the operator copy.
  If you embed LiteLLM, keep this setting constant across operator logger
  instances. With different policies in one process, shared-account deduplication
  can skip the tenant copy based on a sibling logger that does not receive service
  events, leaving the account without that datastore span. Manually configured
  SDK destinations pointing to the same account can send duplicate tenant copies.
- [`baggage.py`](./model/baggage.py) — the single definition of which request-identity
  values are promoted into Baggage (so child spans inherit them) and under which
  attribute keys. A team or key destination can list extra `requester_metadata.<key>`
  paths in `baggage_metadata_keys` in its own `callback_vars`. They are never written
  into Baggage: the tenant fan-out adds them as `litellm.metadata.<key>` to that
  destination's view of each span, on top of the global list, so the operator's
  exporter and other destinations never see them. A key the span already carries
  wins, and names of proxy identity fields and `requester_metadata.headers.*` (the
  request headers the proxy copies there) are rejected when saved.
- [`utils.py`](./model/utils.py) — value coercion, JSON serialization, and
  extractor-table application, shared across the package.

### Engine

- [`emitter.py`](./emitter.py) — `SpanEmitter.emit(role, data)`: dedupe → start
  the span → run the mapper chain to stamp attributes → set status → end. It
  owns no attribute keys. The dedupe set (which coalesces the sync+async firing
  of one request) is a bounded LRU so it can't grow without limit.
- [`mappers/`](./mappers) — each mapper turns typed span data into a flat
  `{attribute key: value}` dict. They compose: listing several mapper names in
  the config layers multiple attribute vocabularies onto the same span.
  - `genai` — the canonical OpenTelemetry GenAI vocabulary, always present.
    `OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental` switches its
    `gen_ai.input.messages` and `gen_ai.output.messages` from the OpenAI chat
    shape to the convention's `{"role", "parts"}` shape.
  - `legacy` — an additional vocabulary using the older semconv-ai / Traceloop
    attribute key names, for backends that read those.
  - `openinference`, `langfuse`, `weave`, `langtrace`, `mixpanel` — vendor vocabularies.
  - `resolve_mappers(names)` turns config names into mapper instances.

### Plumbing (`plumbing/`)

The OTel-SDK wiring. Everything here imports only `model/` and each other; it
lives in [`plumbing/`](./plumbing):

- [`providers.py`](./plumbing/providers.py) — builds the `TracerProvider`, its exporters
  (from `ExporterSpec`s), and the span processor that copies allowlisted Baggage
  entries onto every span. `register_exporter_factory(kind, factory)` lets a
  preset contribute a custom exporter `kind` (e.g. one that fetches an auth
  token lazily) without coupling this module to any vendor.
- [`context.py`](./plumbing/context.py) — trace-context and Baggage read/write helpers.
- [`routing.py`](./plumbing/routing.py) — `TenantTracerCache`: when a request carries
  team/key-scoped vendor credentials, route its spans through a credential-keyed
  `TracerProvider` so one logger serves many tenants. The cache is a bounded LRU
  that flushes + shuts down evicted providers, since the key derives from
  request-supplied credentials and must not grow (or leak threads) without limit.
- [`export_metrics.py`](./plumbing/export_metrics.py) — span export counters, so trace loss
  is alertable. Every exporter that sends to a destination (the operator's, a key's, a
  team's) reports `litellm_otel_spans_exported_total`,
  `litellm_otel_span_export_failures_total`, and `litellm_otel_spans_dropped_total` on
  `/metrics`, and the same three as `litellm.otel.*` counters on the `litellm` meter.
  Labels are `destination` (the backend, such as `arize`, `langfuse_otel`, or `otel` for a
  plain OTLP endpoint), `scope` (`operator` or `tenant`), and on the dropped counter
  `reason` (`export_failed`, `queue_full`, `forward_failed`, `pending_cap`). The endpoint
  and credentials are never labels. The failure counter carries no status code, since the
  SDK exporters return only success or failure. Set `OTEL_PYTHON_SDK_INTERNAL_METRICS_ENABLED=true`
  to get the SDK's own `otel.sdk.exporter.*` metrics with the gRPC or HTTP status, at the
  cost of one series per exporter instance.
- [`metrics.py`](./plumbing/metrics.py) — GenAI client metric instruments. The
  six `gen_ai.client.*` histograms are recorded through the meter resolved by
  `providers.resolve_meter_provider`: an injected provider wins (tests/DI),
  otherwise the operator's globally configured `MeterProvider` is reused so its
  readers/exporters receive them alongside the server metrics, and one is built
  and registered as the global only when none is set (mirroring how V2 owns trace
  export). A **failed** call records `gen_ai.client.operation.duration` too,
  carrying the semconv `error.type` (the mapped provider exception's class name),
  so the histogram covers the whole traffic and failure-rate panels are buildable;
  the other five instruments describe a completed generation and are skipped
  rather than filled with a fabricated zero. `error.type` is stamped after the
  cardinality filter, so an `otel.attributes` list cannot merge the failure series
  back into the success series. A proxy-gate rejection (auth / rate limit) records
  nothing, for the same reason it gets no span: no upstream call happened.
  Both paths cap their attributes at `METRIC_ATTRIBUTE_CEILING` before the
  operator's own `otel.attributes` filter runs, so the filter can narrow the set
  but never widen it. The ceiling is what keeps series count bounded by the
  deployment's own key/team/user/deployment count instead of by its traffic: a
  label value that moves per request mints a time series per request, which both
  bills per request on a hosted backend and leaves a histogram that cannot be
  aggregated. So client-supplied and per-request metadata (`requester_metadata`,
  `spend_logs_metadata`, `user_api_key_end_user_id`, `requester_ip_address`) is
  metric-ineligible and belongs on spans, where cardinality is free. To put a
  `spend_logs_metadata` key on the server span, list it as `spend_logs_metadata.<key>` in
  `server_span_metadata_keys` (`LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS`). It lands as
  `litellm.spend_logs_metadata.<key>` once guardrails have set its final value. Routes
  without the proxy's post-call step, such as pass-through, MCP and realtime, get it only
  when they fail, and a request refused at auth or sent with `no-log` never gets it. The
  only way onto metrics is a `requester_metadata.<key>` the operator lists in
  `metric_metadata_keys` (`LITELLM_OTEL_METRIC_METADATA_KEYS`). Each listed key is added on top of the
  ceiling, after the filter, as `litellm.metadata.<key>`. A worker keeps the first 100
  label sets that carry listed values, each counted with the metric's other labels;
  later requests are recorded without the listed keys, so the setting adds at most 100
  series per metric, 200 on token usage, which records input and output apart. Values
  over 128 characters are dropped.
  Header paths and identity names are refused there. The
  `hidden_params` label carries only `model_id`, the deployment identity a
  per-deployment panel joins on. `api_base` is excluded despite naming the same
  deployment, because it is a documented per-call parameter and so is caller-chosen
  in SDK use. Because the shared validator accepts every span attribute name, a
  filter that names a metric-ineligible one logs a warning once when the filter
  resolves rather than silently emitting nothing for it.
- [`events.py`](./plumbing/events.py) — GenAI client events. Gated on
  `enable_events` (`LITELLM_OTEL_INTEGRATION_ENABLE_EVENTS`), a failed LLM call
  records the semconv `gen_ai.client.operation.exception` log event at severity
  WARN, carrying `exception.type` / `exception.message` / `exception.stacktrace`
  and correlated to the failed span through the trace and span ids. The
  `LoggerProvider` is resolved like the meter provider, except that an explicit
  `NoOpLoggerProvider` global is an operator opt-out that builds no recorder at
  all. The deprecated `error.*` span attributes and the `exception` span event
  are still stamped by the emitter for backwards compatibility.

### Adapter

- [`logger.py`](./logger.py) — `OpenTelemetryV2`, a `CustomLogger` that
  translates LiteLLM's logging callbacks into typed span data and hands them to
  the engine. The LLM-call span is opened at the `log_pre_api_call` boundary
  (parented to the live server span via ambient context) and closed at the async
  success/failure callback; the open span is held in a bounded cache keyed by
  `litellm_call_id`, never threaded through a metadata dict. The logger registers
  itself into `litellm.input_callback` so `Logging.pre_call` fires the boundary
  hook.
- [`mount.py`](./mount.py) — `instrument_fastapi_app(app)`, the single call site
  that attaches `opentelemetry-instrumentation-fastapi` for SERVER spans. It owns
  the health-check exclusion default (`OTEL_PYTHON_FASTAPI_EXCLUDED_URLS`) and the
  passthrough span-naming hook (`PASSTHROUGH_PREFIXES`) so `proxy_server` carries
  no OTel detail. A safe no-op when the gate is off or the instrumentation package
  is absent; must be called at app-creation time (the middleware stack freezes
  once the app serves).

### Presets

- [`presets/`](./presets) — each preset reads one integration's env vars and
  returns an `OpenTelemetryV2Config` (exporter destination + mapper vocabularies
  + resource attributes). `PRESET_BY_CALLBACK` maps a callback name (`"arize"`,
  `"langfuse_otel"`, …) to its preset. Integrations that support team/key-scoped
  credentials also provide a per-request OTLP header builder
  (`DYNAMIC_HEADERS_BY_CALLBACK`). Presets do **no** network I/O at build time:
  AgentOps, for example, mints its JWT lazily inside a custom exporter on the
  first export (in the `BatchSpanProcessor` worker thread), never on the event
  loop. A preset built while another `OpenTelemetryV2` logger is already
  registered (a key or team `logging` entry naming `arize`, say, beside the
  operator's `otel`) keeps only the exporters it contributed itself: the
  registered logger already delivers every call to the operator's collector, so
  a copy of those base exporters would emit each `chat` span there twice. A
  preset that contributes no exporter of its own (Langtrace is a mapper over the
  operator's collector) keeps the base exporters it has nothing to replace with.

## Extending

- **A new attribute vocabulary for a backend**: add a mapper in `mappers/`
  (a class with a `map(data) -> AttributeMap` method, typically built from
  `key -> extractor` tables) and register it in `mappers/__init__._PLAIN_MAPPERS`.
  If it spells declared tool definitions out per index, register it in
  `_TOOL_DEFINITION_MAPPERS` instead and take the shared attribute budget in its
  constructor, so the family stays bounded span-wide rather than per vocabulary.
- **A new integration**: add a preset in `presets/` that returns an
  `OpenTelemetryV2Config`, and register it in `presets/__init__.PRESET_BY_CALLBACK`.
  If it supports dynamic credentials, add a header builder to
  `DYNAMIC_HEADERS_BY_CALLBACK`.
- **A new span kind**: add a role to `spans.py` (registry entry + name builder),
  a payload dataclass in `payloads.py`, and a branch in the relevant mapper(s).
