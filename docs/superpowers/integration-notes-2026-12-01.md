# Integration notes (2026-12-01)

Branch `feature/integration`, cut from `main` 98dc110af2. Branches merged with `git merge --no-ff`
in the planned main order; `rerere` recorded every resolution below. Nothing was compiled, no
cargo command was run: everything here is read-and-edit only.

## Merge order and conflicts

| # | Branch | Conflicting files | Notes |
|---|---|---|---|
| 1 | mcp-assembly | 0 | |
| 2 | p12-replay | 0 | |
| 3 | a2a-followups | 0 | |
| 4 | p10-tenancy | 3 | `api-http/Cargo.toml`, `api-http/src/admin/mod.rs`, `domain/src/ids.rs` |
| 5 | p10-pages | 2 | ledger, register |
| 6 | p10-spend | 7 | |
| 7 | p10-ops | 12 | |
| 8 | p10-reqlogs | 15 | |
| 9 | guardrails-batch | 1 | register |
| 10 | p10-maintenance | 8 | |
| 11 | p10-models | 17 | |
| 12 | mcp-oauth | 3 | |
| 13 | openapi-types | NOT MERGED | see "Unmerged: openapi-types" |
| 14 | p10-pages-data | 0 | same head as p10-pages (d8e1f2591a), already contained |

Edits that are not conflict hunks do not replay: `920cdb177d` (settings rig), `404c5884b0` (Task 46), and
three made inside merge commits (p10-ops: `StateConflict` for the KEK transition; p10-reqlogs: one
`AdminSection` with `export_max_rows`; p10-maintenance: the billing import bound from
`[admin.limits]`). To keep them, merge `feature/integration` itself into main (or re-apply them).

## Resolutions (branch pair, file, what was kept)

Appended lists were kept from both sides (modules, `TABLE_ROUTES` rows, `utoipa` paths and
schema lists, ledger sections, register sections, matrix fixtures). Notable ones:

- p10-tenancy x mcp-assembly, `domain/src/ids.rs`: both define `AccessGroupId`. One definition
  kept, next to `ToolId` and `LimitTemplateId`. `api-http/Cargo.toml`: `rmcp`, `rand`, `base64` all kept.
- p10-pages / p10-ops / p10-reqlogs / guardrails-batch / mcp-oauth, register: sections numbered
  98 (pages), 99 (ops), 100 (request log chain), 101 (old guardrail names), 102 (MCP authorization
  server) after 97. The ledger sections of every track were kept in order of merge.
- p10-spend x p10-tenancy, `server/identity_wiring.rs`, `startup.rs`: `IdentityParts` carries
  `login_capture`, `instance` and `logout_hook`; all three are filled in `startup.rs`.
- p10-ops, `api-http/src/admin/openapi.rs`: the `TABLE_ROUTES` rows of spend/billing-operations ended in a
  tuple that was opened in one side and closed in the other; the closing `),` was restored.
- p10-ops, `server/config.rs`: `[system]` field gets `#[serde(default)]` (the attribute was lost in the
  textual merge); `[admin]` and `[system]` checks both run.
- p10-ops x p10-spend/tenancy, `identity_wiring.rs`: the second `AdminAuth::new` of p10-ops was
  dropped (the throttled one of p10-tenancy stays), `license_api` and `me_routes` of p10-ops kept.
- p10-reqlogs x p10-tenancy, `app/admin/settings.rs`, `ports/settings.rs`, `api-http/admin/settings.rs`:
  `get_defaults/put_defaults` (tenancy, `?org_id=`) and `get_override/put_override` (request log
  policy, `?org_id=&team_id=`) coexist. `store` now takes `(org, team)` and both `put` and
  `put_override` go through it (the tail of `put_override` was a copy of it); `SettingsAdmin::new`
  takes `pattern_limits`; `put_defaults` validates with the same `pattern_limits`. `ports::SettingsRepo`
  keeps both `org_bounds` and `team_org`.
- p10-reqlogs, `server/config.rs`: `AdminSection` and `RequestLogSection` text was interleaved by git; both
  structs rebuilt in full.
- p10-reqlogs, `infra_postgres/request_log_schema.rs` (add/add): same prefix on both sides; the two
  extra tests of p10-reqlogs kept.
- p10-maintenance, `http_identity/admin_identity.rs`: `AdminRig::build(case, creation, throttle, maintenance)`
  with constructors `with_invitations`, `with_throttle`, `in_maintenance`.
- p10-models x p10-reqlogs/tenancy, `app/admin/settings.rs`: `SettingsAdmin` holds both
  `pattern_limits` and `global_groups` (`with_global_groups`); the routing defaults check runs in `put`
  before `store`. `identity_wiring.rs`: `.with_global_groups(..)` chained after `pattern_limits`; the
  tenancy routes replace `team_routes`, pricing and passthrough wiring appended.
- p10-models, `tests/app/jobs_p3.rs`: p10-ops tests (health log, manual check) and p10-models tests
  (margin pricing of the probe) interleaved; all kept.
- mcp-oauth, `startup.rs`: `mcp_gateway::admin(..).await?` (now async) followed by ops and model wiring.

## Task 46 (server assembly)

The assembly pieces already exist in the merged tree (`identity_wiring` mounts the management
routers of identity/tenancy/spend/settings/pricing/passthrough, `ops_wiring`, `models_wiring`,
`mcp_gateway`, `mcp_wiring`, `p9_wiring`, `request_log_routes`; `http_listen` mounts all of them and
the console for `Role::All | Role::Admin` only). So no `admin_wiring.rs` or `request_log_wiring.rs`
was created (the plan listed them; creating them would only move code). Changes made:

- `request_log_services` takes the role: the queue, the writer task, the policy refresh and the hook
  exist on `All | DataPlane` only (log event `request_log_writer_started`); the four leader-elected
  request log jobs are registered on every role (the scheduler elects what the role runs).
  The old code returned before registering the jobs when the redactor could not be built.
- `/admin/v1/access-groups` is mounted once (tenancy router); the MCP access group router is no
  longer mounted (semantic conflict 1).
- `[admin.limits]` is one struct (`bulk_max_items`, `export_max_rows`); `[billing] import_max_items`
  removed, the billing import uses `[admin.limits] bulk_max_items` (plan Task 46b). The example
  config gains `[postgres.pools] logging`, `[console]`, `[request_log]`, `export_max_rows`.
- `POST /system/kek` invalid transition returns 409 `state_conflict` (`AdminFailure::StateConflict`).
- `resend` is an `Expensive` throttle class (`EXPENSIVE_SEGMENTS`), with a test.
- Tests: `tests/test_suite/suite/server/p10_wiring.rs` (9 of the 10 planned; see below).

Not done: `p10_wiring::rbac_capabilities_replace_the_platform_table` and the `RbacCapabilities`
replacement of `PlatformCapabilities`: no branch contains the Task 3 `RbacCapabilities` (grep finds no
such type), so the test has nothing to run against.

## Unmerged: openapi-types

The branch rewrites `TABLE_ROUTES` from 4-tuples to 6-tuples with `Request::{None, Free, Schema(..)}`
and `Reply::..` for every row, and a test (`no_admin_operation_has_an_untyped_json_body_off_the_allowlist`)
keeps them typed. The merged tree has 362 table rows against the 218 of the branch's base: 144 rows
added by p10-tenancy (organizations, teams, projects, users, end-users, tags, service accounts,
limit templates, access groups, grants, tenant defaults, memberships), p10-spend (spend, exports,
billing operations), p10-ops (health, system, cache, provider connections, invitations), p10-models
(model groups, deployments, credentials, routing, meta) have no request body or reply type. That
needs a typing pass (and `ToSchema` types for those routes) by the owner of openapi-types, on top of
this branch; a text merge cannot invent it. Its other conflicts are plain appends (`invitations.rs`,
`mcp_settings.rs` structs after the new handlers; the schema list in `openapi.rs`; `openapi_doc.rs`
tests next to the legacy-route tests). Also needed once, at GO: regenerate the committed OpenAPI
documents and run `xtask sqlx-prepare` (many branches added `sqlx::query!` calls).

## Semantic conflicts a text merge does not show

1. **Two `/admin/v1/access-groups` surfaces** (mcp-assembly `mcp_catalog::access_groups_router`,
   `ports::mcp_catalog::AccessGroupRow`, `app::mcp::access::AccessGroupService`, servers as members,
   `PUT {id}` replaces the server set; p10-tenancy `tenant_objects`, `ports::tenancy::AccessGroupRow`,
   `GrantAdmin`, `PATCH {id}`, `PUT {id}/members` writes model group members). Mounted together,
   axum panics at startup on the overlapping GET/POST/GET{id}/DELETE routes. Both write
   `access_group_members`, each leaving the other's member kind untouched. Done in Task 46: only the
   tenancy router is mounted. Recommended: extend the tenancy `PUT {id}/members` body with
   `mcp_servers` (reusing the MCP catalog validation), delete the MCP access group router, service
   and tests, and keep one `AccessGroupRow`.
2. **Duplicate `AdminSection`/`AdminLimitsSection`** (p10-spend and p10-tenancy both defined them in
   `server/config.rs`, in different places, so git merged both). Fixed, one definition.
3. **Bulk bound named twice** (`[billing] import_max_items`, `[admin.limits] bulk_max_items`). Fixed to
   the plan's `bulk_max_items`.
4. **Writes sealed under a KEK while it rotates.** `AdminFailure::KekRotating` (p10-models) is produced only
   by credential writes (`CredentialRepoError::StaleKek`). Other writers that seal under the KEK
   (p10-ops provider connection tokens, MCP credentials of mcp-assembly and mcp-oauth) were not checked
   for the same stale-KEK answer; to verify, and map them to `KekRotating` where they can fail the same
   way.
5. **Access to `me/provider-connections`** (p10-ops: only `member` and platform roles hold
   `ProviderConnections`; team and org administrators do not) must match what the p10-pages
   `chat-credentials` page shows to a team or organization administrator when that page is wired to it.
6. **p10-pages "not available" pages**: the routes of p10-tenancy, p10-ops, p10-spend, p10-reqlogs and
   p10-models now exist; the pages still render "unavailable" and the follow-up list in the p10-pages
   ledger entry (4) is the wiring to do on this branch.
7. **Request log writer drain.** `RequestLogWriter::fill` waits up to `batch_interval` for more
   records and does not watch the shutdown token, so a `batch_interval` longer than the shutdown
   grace loses the batch in flight. Recommended: validate `request_log.batch_interval <=
   request_log.shutdown_grace` (and the server `shutdown_grace`) in `RequestLogSection::check`, or
   select on the token in `fill`. The p10_wiring test uses 3 s against a 5 s grace.
8. **`ActiveProbe` and `HealthView` health log** is wired twice (`startup.rs` for the probe and the
   router, `ops_wiring.rs` for the manual check); both use `PgHealthChecks`, no conflict, but the
   manual check and the circuit rows share one writer type and one table; keep it that way.
9. **Route parameter names** at the same position differ (`/admin/v1/sessions/{id}` and
   `/admin/v1/sessions/{session_id}/request-logs`): fine with matchit 0.8 (remapped), recorded so
   nobody downgrades it.
10. **Register numbers**: `main` already repeats 55 to 63 (pre-existing); the numbers added here are
    98 to 102.

## Second pass (coordinator list of 2026-12-01)

1. Re-merged p10-pages (playground fix), p10-pages-data (register section 103) and mcp-oauth twice
   (second time register section 104); no code conflicts.
2. Semantic conflict 1 resolved: `PUT /admin/v1/access-groups/{id}/members` takes `model_group_ids` and
   `mcp_server_ids` (a kind left out stays; at least one is required) and writes both in one
   transaction with one owner revision bump. Ports: `MemberSet`, `set_members`, `mcp_server_owners`.
   Server rule moved from the MCP service: live and approved (`approval_status = 'active'`), a global
   group holds global servers, an organization group holds global servers and its own. The MCP access
   group router, `AccessGroupService`, `AccessGroupRepo` and their routes are deleted; grants of
   groups (`/admin/v1/mcp-grants`) stay. Left over: `AdminResource::McpAccessGroups` (and its
   permission name `mcp_access_groups`) has no user now; removing it touches the authz matrix tests,
   so it is left for the owner of that table. Authorization of the member write is the tenancy rule
   (`AccessGroups`).
3. Semantic conflict 3 resolved: `SealFailure` is `{StaleKek, Failed}`; `TeamSealer` reports a data key
   the active KEK does not wrap (and "no active KEK known") as `StaleKek`; `UserCredentialError` gains
   `StaleKek` for the organization key. Provider connections, agent secrets, memory values and per-user
   MCP credentials answer 503 `kek_rotating` (`AdminError::kek_rotating`); the data-path users of the
   team sealer (L2 cache, integration payloads, async jobs, request log bodies, responses) keep their
   own degrade-or-retry behavior. One test per family: provider connections, agents, memory, MCP user
   credentials. `me/provider-connections` is self-service for every console session (authz matrix, commit
   578dd3ded6): the p10-pages `chat-credentials` page has no `requires`, which matches; its route names
   in `specs/top.ts` are placeholders, the real ones are `me/provider-connections/{credential_name}/start`,
   `/poll` and `DELETE .../{credential_name}`.
4. Semantic conflict 4 resolved: `RequestLogWriter::fill` watches the shutdown token, the batch in flight
   is written at once; `request_log.batch_interval` may not exceed `request_log.shutdown_grace`.
5. `RbacCapabilities` replaces `PlatformCapabilities` (one type, wired in `startup.rs`). It is the
   platform table (`[inference] capabilities`) as the base of every principal. NOT done: the per-key
   and per-team lists (`api_keys.capabilities`, `teams.capabilities`, plan OD-17) because their
   storage stays design-gated; `domain::permissions::effective_capabilities` is ready for them and
   `Principal` carries no list yet. The plan's test text (a team's `capabilities` containing
   `deployment_pin` lets that team's key pin a deployment) cannot be written without the columns; the
   test `app::inference::controls::rbac_capabilities_replace_the_platform_table` pins the table form.

## Price version audit of the later phases of an operation

Ruling: one price version and one pricing anchor per operation, fixed at admission; a later phase
(bound, settle, true-up, late evidence) is priced under the recorded version, never the current one.

Fixed (read from the versioned store through `PriceBook`, fail closed, no fallback to current):
- `jobs/runs.rs` `waiting_run`: the later run phases are bounded under the run's recorded version.
- `jobs/poll.rs` `settlement`: an async job (every kind) settles under `claim.facts.price_version`;
  a version that cannot be had leaves the job unsettled and retried
  (`job_price_version_unavailable`). Found because the run-phase settle priced from the current
  snapshot (0.009 instead of 0.018 after the margin ended).

Single phase or pinned, no change (decided from the code):
- `jobs/batches.rs:641` `price_group`: admission only; version taken at `:419` and the anchor at
  `:420` in the same call; the settlement of the batch is `poll.rs`, fixed above.
- `jobs/probe.rs:551`: one `Snapshot` and one `price_version` are taken per probe run (`:748`,
  `:832`) and passed to `prepare`, `execute` and `settle`; the settle prices at `dispatch.priced_at`
  from the same snapshot as the bound.
- `jobs/async_jobs.rs:942`: the entry only prices the refusal settlement of the same `create` call
  (`settle_refusal`, `:1205` uses `Usage::default()`), so the cost is zero under any prices and the
  recorded `price` labels it. The snapshot is re-read after admission, which can only change the
  entry, not an amount.
- `resources/misc.rs:2448` and `resources/vector_store_api.rs:280`: one snapshot load, one anchor;
  the bound and the settlement share the same `prices` and `adjustments` locals of the call.
- `inference/attempt.rs:1136`: priced from the `Frozen` of the call (`f.snapshot`, `f.price`,
  `f.frozen.priced_at`), frozen at the start; retries and hedges of the call reuse it.
- `session/helpers.rs:316`: one call, locals shared by bound and settlement.
- `session/engine.rs:237`: `open` pins `price`, `prices`, `adjustments` and `priced_at` in `Live`
  at open; every turn of the long-lived session is bounded and settled from `Live`, and
  `snapshot.load()` appears only in `open` (`:222`), so a version published during the session is
  not seen by later turns.
- `session/realtime.rs:500` (`live_wire`): reads the snapshot only to pick the realtime wire of a
  group from its deployments' providers; it prices nothing.
- `session/ws_responses.rs:214` (`fix_model`): resolves the model and admits the session permit
  with `session_plan` (no bound); it prices nothing.
- ws_responses turns, read from the code: every turn is `CallPipeline::run` (`ws_responses.rs:362-376`),
  which freezes the snapshot at `inference/pipeline.rs:530`, the version at `:612` and the anchor at
  `:632`, bounds under them (`:650`) and settles from the same `Frozen` (`attempt.rs:1136`, anchor
  `f.frozen.priced_at`). A turn is one admission and one settlement; no turn reads a later snapshot,
  and the permit release at `ws_responses.rs:477-494` settles with no items, so nothing is priced.

## Full suite run 1 (9892 passed, 246 failed): classification and fixes

- 217 `StaleServerBinary` and the pdf worker: the binaries were not rebuilt before the tests. The
  checkpoint script now builds litellm-server, litellm-sandbox-runner and litellm-infra-documents
  (with litellm-pdf-worker) before every test run.
- Code defects: the OAuth flow was consumed before its owner was checked (another user's attempt
  burned it); it now peeks and checks the owner, and only the owner takes it, with the atomic
  `take` (a Lua GET+DEL) unchanged; a test pins that two concurrent owner completions issue one code.
  `stored_headers` dropped the allowlisted `content-type` because it reused the upstream
  forwarding floor; it now has its own allowlist and strip list, and `controls::is_never_forwarded`
  is untouched. A held `post_call` pipeline text no longer sends an empty skeleton frame before its verdict.
- Test defects and stale expectations: `/me` features map scanned for the word secret (names of
  licensed features, not values); the personal rights of a user without a role (design 8.11); an
  unlicensed create is refused by design (scim); the unset request-logging default keeps no bodies;
  the idempotency record keeps the status and a null body; the schema seeds override revision 0;
  `plugins` has created_at, updated_at, version; AgentCore refuses a bearer header credential;
  the console build has bare `startsWith('https://')` guards; strict scan (console harness env
  allowlist entry, a test name ending in `_live`); replay gate (the `+` row of 7.3.8 is the generic
  adapter, not a sample provider; `dist_dir` wipes its directory per call).
- Floor of the parity section test: `sections.len() >= 25`. The A.3/A.4 headings give 25 sections
  (23 A.3 tokens, the A.4 lead and A.4.1) on feature/p12-replay too, so the earlier `> 25` could
  never hold; the floor only guards against a parser that finds too few.

## Round 3: authentication of the P8 admin routers, the agents routes, and checkpoint follow-ups

Routers moved to `AdminAuthority` and `AdminCaller` (the identity, models and tenancy pattern):
`api-http::integrations` (`/admin/v1/integrations`, exports, policies, consents), `alerting`
(`/admin/v1/alert-channels` and the other alert routes), `guardrails` (`/admin/v1/guardrails`) and
`guardrail_lists` (`/admin/v1/content-filter-lists`). An API key is checked by the same API
authentication chain as before; without one the session cookie is, and an unsafe method then also
needs the CSRF token. Each route keeps the permission its use case decides (nothing is looked at in
the edge); the error body of an authentication refusal is now the admin envelope. Not moved:
`api-http::ops` (`/health/backlog`, `/health/shared-status`) are operator endpoints of the data plane
answered to the drain token or a platform administrator key; the console never calls them, so
giving them sessions would widen who may authenticate to them for no reader. The routers that call
`authenticate_inference` (memory, workflows, search, the agent list) are data-plane routes and stay.
Tests: `api_http::{guardrails, integrations, alerting, guardrail_lists}::management_authentication_
takes_keys_and_sessions_with_the_csrf_rule` (no credential 401, session with the right 200, API key
with the right 200, session without the right 403, API key without the right 403, session write
without the CSRF token 403, session write with the CSRF token reaches the route).

Agents: `/admin/v1/agents` was not mounted by the server. `AgentService` is now built over
`PgAgentRepo`, `HttpAgentOutbound`, `SnapshotAgentCredentials` (an organization's agent credential
is opened for that organization's rows only, no host or platform fallback), `PgSearchModels` and an
embedder: the inference pipeline (`SubCallRunner`) on an instance that serves the data plane, a
refusing embedder on an instance that does not (the search by meaning answers unavailable there).

Lists and the visible scope: the `me`, `models`, `tenancy` and other list routes answer a caller who
may read none of the rows with an empty page and 200, `list_scope` / `visible_scope` returning
nothing; design 8.11 states the rows of a list are the ones the caller may see (the model of
`visible_scope`), so a test of "denied" on a list route expects an empty page, a 403 only where the
read is gated as a whole (settings, reports). A 403 on a list would tell a caller that rows exist.

Own MCP credentials (`/admin/v1/me/mcp-servers`, the credential PUT): a platform administrator that
has no home organization resolves to no gateway user, so both the read of the list and the write
of a key answer 403 from `own_user`, before any server is looked at. The id in the path and the JSON
body are read before the use case (`path_id`, `json_body`), so a path that is not an id (the template
`{server_id}`) answers 404 and a body that is not JSON answers 400 whoever asks. Test:
`http_mcp::admin_me::a_platform_administrator_without_a_home_organization_is_refused_alike_on_reads_and_writes`.

MCP degraded start: a failed first subscription of the instance channel no longer fails startup; it
is retried until Redis answers. Every session operation still fails closed on the unavailable
store; `server::startup::redis_unreachable_still_becomes_ready_with_degraded_check` also pins that
the MCP route refuses a caller with no credential while Redis is down.

Findings of the fixtures: a price override keyed by a bare model name (`llama3`) is a second catalog
entry with no capability, found before the catalog's own `ollama/llama3`; the cost bound refuses it
for want of a context window. Overrides of a catalog model use the catalog's key. An organization's
own deployment may not name a loopback or private address, so the snapshot loader drops it. The
analytics error report no longer holds a pooled connection while it waits for another from the same
pool. The replay gate's bridge term is `lossy rows + 2 x 2 x 18` (ADR 010: 2 successes per bridge
and stream mode, 18 bridges); the test had doubled it.

SCIM token issuance is not license-gated, by the design and by the reference. Design 8.21.7 titles the
SCIM server "需 `scim` 授权" and gates it at runtime (`Gate::runtime`, a SCIM request is blocked
unlicensed); the gated write points of the `scim` feature are named in the gating status paragraph of
Appendix A.3.12 ("门控部分的状态"): the provider's create, enable, role-ceiling lowering and delete
through `ProviderAdmin`, and token issuance is not among them. The Python reference
(`a713ed6bab:litellm/proxy/management_endpoints/scim/scim_v2.py`) puts `premium_user_check` on the SCIM
v2 routes, and has no token object of its own to gate. So an unlicensed deployment cannot create the
SCIM provider (403 `license_required`, `identity-providers` create) and its SCIM requests are blocked;
issuing a token for a provider that exists stays a right of the provider's administrators.
