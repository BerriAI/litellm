# Verification checklist: feature/merge-all

Branch `feature/merge-all`, cut from `feature/integration` at `8c53915317`; lane branches were cut from `d2ebf72d87`. Nothing here has been compiled: the merge was done with no cargo, npm or go. The checklist is run once at GO, in the order of section D.

Conventions: a filter is a module path substring given to `cargo test --test test_suite <filter>`; "compile risk" is a place where two lanes touched the same item and the merge was resolved by reading both sides, so a type or name mismatch is the likely first error.

## A. DDL changes in scripts/schema.sql since d2ebf72d87

The integration head `8c53915317` has no DDL change over `d2ebf72d87`, so all of this comes from the lanes (30 insertions, 5 deletions). No table is defined twice.

| # | Change | Lane |
|---|--------|------|
| A1 | `teams.allowed_agents uuid[]` (NULL unrestricted, empty = none reachable) | policy-a2a |
| A2 | `api_keys.allowed_agents uuid[]` (same semantics, intersected with the team) | policy-a2a |
| A3 | `api_keys.allowed_cache_controls text[]` (NULL unrestricted, empty array refuses every cache control: fail closed) | a3-features |
| A4 | new table `prompt_sync_runs` (one row per external prompt source; CHECKs tie outcome to failed_refs and error_summary) | vector-prompts |
| A5 | new table `beta_header_schedule` (singleton row, `id = 1`, interval 1..8760 hours) | p9-gateway-misc |
| A6 | `billing_operations.taken_over_from uuid, taken_over_at timestamptz` | vector-prompts (commit 73497057d6, `worker_is_gone`) |
| A7 | `event_outbox.kind` CHECK gains `request_end` | p6-p8-residuals |
| A8 | `guardrail_configs.in_spend` becomes nullable (`boolean`, NULL = driver default `Metering.in_spend`); was `NOT NULL DEFAULT false` | guardrail-logging-only |
| A9 | `mcp_oauth_clients.token_endpoint_auth_method text NOT NULL DEFAULT 'client_secret_basic'` with CHECK in (none, client_secret_basic, client_secret_post) | mcp-debts |
| A10 | `access_group_members.claude_code_plugin_id uuid REFERENCES claude_code_plugins (id)`; CHECK `num_nonnulls(...) = 1` now covers four columns; UNIQUE NULLS NOT DISTINCT gains the column | memory-skills |
| A11 | `settings.namespace` CHECK gains `claude-code-marketplace` | memory-skills |

Rebuild check: A10 references `claude_code_plugins`. Checked: `claude_code_plugins` is created at line 572 of schema.sql, before `access_group_members` (line 1548), so no table move is needed.

## B. New or changed sqlx::query! texts by lane

Total added `query!`, `query_as!` and `query_scalar!` call sites in crates (git diff of each lane against its merge-base): **133**, all in `crates/infra-postgres/src`. Their offline metadata under `.sqlx/` must be regenerated (section D step 2); merged `.sqlx/` files were taken from either side and are not authoritative.


Texts whose SQL changed (not only new ones), from the lane ledgers:

- a3-features: `auth.rs` `lookup` and `lookup_id` (extra selected column `allowed_cache_controls`); `keys.rs` `insert_successor` and `insert_key` (column added).
- guardrail-logging-only: `guardrails.rs` reads and writes of `in_spend` (nullable).
- p6-p8-residuals: any insert into `event_outbox` with kind `request_end`.
- vector-prompts: `billing_ops.rs` manual resolve gated on `worker_is_gone` (reads `taken_over_from`).
- memory-skills: `access_group_members` inserts and selects (column `claude_code_plugin_id`).
- mcp-debts: `mcp_oauth_clients` insert and select (`token_endpoint_auth_method`).
- policy-a2a: team and key reads and writes of `allowed_agents`.

Call sites added per lane and file:

```
console-mcp-pages|crates/infra-postgres/src/ui_plugins.rs x9
console-routes|crates/infra-postgres/src/admin_limits.rs x3
console-routes|crates/infra-postgres/src/admin_models.rs x2
console-routes|crates/infra-postgres/src/catalog.rs x3
guardrail-logging-only|crates/infra-postgres/src/billing/mod.rs x1
guardrail-logging-only|crates/infra-postgres/src/event_log.rs x1
guardrail-logging-only|crates/infra-postgres/src/request_log/query.rs x1
mcp-debts|crates/infra-postgres/src/mcp_servers.rs x3
mcp-features|crates/infra-postgres/src/mcp_servers.rs x1
mcp-openapi-jobs|crates/infra-postgres/src/mcp_jobs.rs x8
memory-skills|crates/infra-postgres/src/admin_grants.rs x3
memory-skills|crates/infra-postgres/src/claude_code_plugins.rs x9
memory-skills|crates/infra-postgres/src/memories.rs x3
memory-skills|crates/infra-postgres/src/skills.rs x1
p12-drills|crates/infra-postgres/src/restore_gate.rs x21
p6-p8-residuals|crates/infra-postgres/src/integrations.rs x1
p9-gateway-misc|crates/infra-postgres/src/beta_headers.rs x4
p9-gateway-misc|crates/infra-postgres/src/catalog.rs x1
policy-a2a|crates/infra-postgres/src/admin_keys.rs x1
policy-a2a|crates/infra-postgres/src/agents.rs x2
provider-wiring|crates/infra-postgres/src/spec_attestations.rs x2
router-controls|crates/infra-postgres/src/provider_budgets.rs x7
routing-subscriptions|crates/infra-postgres/src/admin_models.rs x1
routing-subscriptions|crates/infra-postgres/src/admin_router_profiles.rs x8
routing-subscriptions|crates/infra-postgres/src/agent_identities.rs x12
routing-subscriptions|crates/infra-postgres/src/keys.rs x1
routing-subscriptions|crates/infra-postgres/src/spend_admin.rs x2
routing-subscriptions|crates/infra-postgres/src/subscription_accounts.rs x8
server-cli|crates/infra-postgres/src/schema.rs x5
tests-a3-rest|crates/infra-postgres/src/spend_alerts.rs x1
vector-prompts|crates/infra-postgres/src/billing_ops.rs x1
vector-prompts|crates/infra-postgres/src/prompts.rs x2
vector-prompts|crates/infra-postgres/src/resources.rs x1
workflows-compliance|crates/infra-postgres/src/compliance.rs x2
workflows-compliance|crates/infra-postgres/src/workflows.rs x2
```

## C. Generated artifacts to regenerate

| Artifact | Command (section D) | Why |
|----------|--------------------|-----|
| `.sqlx/query-*.json` | `xtask sqlx-prepare` | section B; then `xtask sqlx-prepare --check` must pass |
| `console/openapi/admin.json`, `console/openapi/data_plane.json` | the openapi export step | lanes changed `crates/api-http/src/admin/openapi.rs` and `data_plane_openapi.rs`; never hand-edit, the merge took one side |
| `console/src/api/schema.d.ts` | the types regeneration step | derived from the two documents above |
| `clients/terraform-provider-litellm/internal/openapispec/openapispec.go` | the client openapi step (`xtask openapi_client`) | embeds the management document |
| `docs/parity/ledger.toml` | `xtask parity` check | 4589 lines changed by parity-backfill and the test lanes |
| `Cargo.lock` | resolved by cargo on the first `cargo check` | the merge was textual over 14 manifests (cli, client, domain, infra-cache-object, infra-cache-semantic, infra-integrations-sinks, infra-providers-azure-ai, infra-providers-native, infra-redis, server, tests, xtask); any pin disagreement shows as a resolver error, fix it in the manifest, never relax a version to a pre-release |

## D. Ordered build steps (run once, strictly one compile at a time; stop at 96% disk)

Disk check before each heavy step: `df -k /System/Volumes/Data | awk 'NR==2{printf "%.1f\n",$3*100/($3+$4)}'`. One `test_suite` link at a time (18 GB RAM).

1. Rebuild the database from `scripts/schema.sql` (terminate connections, DROP, CREATE, apply). The test database is `litellm_rust_test` on the unix socket `/tmp:5432`, user `litellm_rust`.
2. `xtask sqlx-prepare` against that database. Commit the `.sqlx/` changes.
3. Regenerate the openapi documents and `console/src/api/schema.d.ts`; regenerate `openapispec.go`.
4. One `cargo check` over the workspace to read every compile error at once (section E lists where to look first). Fix them together, then proceed.
5. Build `litellm-server`, `litellm-sandbox-runner`, `litellm-infra-documents`.
6. Full suite, once:
   `LITELLM_TEST_PG_ADMIN_URL='postgres:///litellm_rust_test?host=/tmp&port=5432&user=litellm_rust' LITELLM_TEST_REDIS_URL=redis://127.0.0.1:6379 cargo test --profile release-fast --test test_suite`
   Profile ruling (coordinator, session ruling): every verification run uses `--profile release-fast`; one plain `--release` run happens after the merge into main and is done by the coordinator.
7. Console: `npm run typecheck`, `npm test` (vitest), then `npm run test:e2e` (playwright). Vitest cases named in the ledgers: `src/pages/top.test.tsx -t "chat::"`, `src/pages/budgetAdjustments.test.tsx`, `integrations.test.tsx`, `platform.test.tsx`.
8. Terraform provider (`/opt/homebrew/bin/go`): `go vet ./...` then `go test ./...` in `clients/terraform-provider-litellm`.
9. `cargo clippy --profile release-fast --all-targets --all-features -- -D warnings`.
10. `xtask sqlx-prepare --check`.
11. Mutation pass over the candidates of section F, built in batches (one build per batch, not per mutant).
12. Report "MERGE-ALL READY" with numbers only when 6, 9, 10 and 11 are green. Do not merge into main.

## E. Per-lane filters and compile risks

### E1. Compile risks to read first (merge-resolution points)

1. `crates/app/src/inference/pipeline.rs`: `InternalCall` gained flags from several lanes (`guarded`, `run_gateway_plugins`, `skip_plugins`); every `InternalCall { .. }` literal in app, server and tests must name all fields. `parse_body` (checked): the `caching` field is removed from the body, then `parse_controls` reads the headers and `litellm` object, then `apply_caching_flag` runs on the parsed controls: `caching:false` sets no_cache and no_store (a conflicting explicit `false` is refused), `caching:true` is refused (design line 9845, the administrator decides per group), any other value is invalid. The key's `allowed_cache_controls` is judged afterwards in `judge_controls` over the same two controls, so both lanes' intents hold. Tests that assert which error wins: `domain::controls` and `app::inference` controls cases.
2. `crates/server/src/p9_wiring.rs` and `startup.rs`: tests-dataplane's own `skill_routes` wiring was dropped; skills routes come from `platform_plane` (memory-skills), which uses the same `skills_local` library API. Checked: no test calls `skill_routes` or builds `Inference { skills, .. }`; the dataplane skills tests are either library-level (`api_http::skills_routes`, over `skills_local::{attach, public_router}`) or run the real server (`server::p4_wiring`, `server::p9_wiring`), so nothing needed rewriting. Watch `server::p4_wiring local_skill_routes_and_public_discovery_are_served` and `server::p9_wiring skill_routes_answer_and_one_organization_never_sees_anothers_skills`.
3. `crates/server/src/p8_wiring.rs`, `p9_wiring.rs`, `mcp_gateway.rs`, `config.rs`: policy engine (policy-a2a), tool bridge, rag and the platform plane all wire into the same builders; look for duplicate imports and `ControlContext` / `KeyAdmission` / `NewKey` / `RoutingPolicy` struct literals that lack a new field (`agent`, `allowed_agents`, `cache_controls`, `allowed_cache_controls`).
4. `crates/infra-postgres/src/keys.rs`, `crates/ports/src/keys.rs`, `crates/app/src/admin/keys.rs`: `allowed_agents` (policy-a2a) and `allowed_cache_controls` (a3-features) both extend the key row; the `user_key` test helper needed `agent: None` after the server-cli merge.
5. `crates/domain/src/router/policy.rs`, `crates/domain/src/cache.rs`: tag filter, provider budgets, priority queue, cache-control injection and smart routing all extend the same policy and cache structs.
6. `xtask/src/release_check.rs`, `xtask/src/main.rs`: `check_client_major` and `api_major` existed in both p11-client-cli and p12-tooling and were unified; `CLIENT_OPENAPI_PATH` (p12-tooling) was replaced by `openapi_client::DEFAULT_SPEC`. The Terraform provider version arm yields `None`; confirm `tests/test_suite/suite/xtask/release_check.rs` agrees.
   Terraform provider version (checked): `collect_versions` returns `provider: None` because the provider declares no version in the tree; `main.go` has `var version = "dev"` set at release by goreleaser (`-X main.version`) from the release tag. There is nothing to compare, so `None` is correct; the doc comment now says so.
7. `crates/app/src/mcp/bridge.rs` (tool-bridge, mcp-features, mcp-semantic-filter, rag-pipeline all extend it) and `tests/test_suite/suite/http_mcp/oauth.rs`.
8. `Command::Drain` (checked, resolved): the code never read `LITELLM_DRAIN_TOKEN`; the token is `server.drain_token` of the config file (inline or a `secret://env/<VAR>` reference, the project secret-reference pattern). Only the subcommand help text named the variable; fixed. The missing-token refusal is covered by `server::probe drain_without_env_token_exits_2` (exit 2, message names `server.drain_token`). Also repaired in that file: a helper that referenced an out-of-scope `fx` and a truncated module header.
9. Stale `mcp_catalog_snapshots` paragraph (design line 2261): rewritten to say the table is not built, alert dedup is `event_outbox_dedup`, `event_dedup` and `alert_state`, the pinned catalog lives in `mcp_pinned_catalogs`; matches the code (`app::mcp::discovery::{alert_drift, alert_blocked}`) and schema.sql.
10. Phase-tagged names: the lanes ADDED none (checked over every added file and added identifier; `heuristic_v1` and `heuristic_v2` are the legacy classifier values named by the design, `task_supervision` is about runtime tasks). Pre-existing, left alone: `crates/server/src/{p4,p8,p9}_wiring.rs`, `p3_wiring`, `p10_wiring`, `tests/.../xtask/deps_p3.rs`, `jobs_p2.rs`, `jobs_p3.rs`, `billing_p2.rs`, `p4_ports.rs`, `p8_ports.rs`, `p5_*` test files (free_quota, assembly, aliases, ledger, search_port, owner_filter, spec_attestations, spec_loader, override_overlay, service_tier, service_units, training_override, extra_endpoints, model_info_refresh, oauth_refresh), `p4_*` test files, `snapshot_p3`, `p10_closure`, `p8_events`, and the ADR files adr_035, adr_037, adr_042.
11. Test module declarations: every `.rs` under `tests/test_suite/suite` is declared by a parent `mod` (checked after the last merge; the only apparent miss, `e2e/recorded/embeddings.rs`, is declared with `#[path]`).

### E2. Per-lane filters (derived from each lane's changed test files; `touch` lists the crates changed)

```
tests-dataplane
  filters: api_http::inference api_http::legacy_route_parity api_http::media_routes api_http::passthrough_routes api_http::resources_routes api_http::responses_routes api_http::skills_routes api_http::traces_routes http_identity::admin_agents server::p4_wiring 
  touch: api-http,server,tests,
tests-admin-tenancy
  filters: http_identity http_identity::admin_branch_dependent_routes http_identity::admin_identity http_identity::admin_legacy_login_license http_identity::admin_legacy_management_routes http_identity::admin_models http_identity::admin_parity http_identity::admin_provider_budget_routes http_identity::admin_spend http_identity::admin_spend_legacy_routes http_mcp::oauth p10_closure 
  touch: tests,
tests-mcp-guard
  filters: api_http::guardrails app::guardrails domain::controls domain::guardrails http_identity http_identity::admin_claude_code_plugin_read http_identity::admin_policies http_identity::admin_policy_templates http_identity::admin_prompts http_mcp::admin_me http_mcp::downstream http_mcp::legacy http_mcp::oauth http_mcp::servers infra_guardrails infra_guardrails::driver_names 
  touch: api-http,domain,tests,
a3-features
  filters: api_http::error app::auth app::cache app::config app::inference app::keys domain domain::cache_control_injection domain::controls domain::models http_identity::admin_identity infra_postgres::snapshot_p3 
  touch: api-http,app,domain,infra-postgres,ports,tests,
tests-a3-rest
  filters: api_http api_http::rag_routes api_http::request_log_mw app::alerting app::inference app::license app::resources domain domain::alerting_types domain::controls domain::router 
  touch: app,console,domain,infra-postgres,ports,server,tests,
  new query! sites: 1
tests-a3-core
  filters: api_http api_http::gateway_headers app::admin app::router infra_alerting::gated 
  touch: tests,
p12-drills
  filters: api_http api_http::capability_switch api_http::passthrough_routes app app::async_jobs app::jobs_inventory app::passthrough app::policy app::providers e2e e2e::drills infra_postgres::billing server server::p3_wiring xtask xtask::drill 
  touch: api-http,app,infra-postgres,server,tests,xtask,
  new query! sites: 21
p12-tooling
  filters: bench bench_g3 bench_g6 e2e e2e::drills infra_postgres::billing xtask xtask::coverage_gate xtask::gates xtask::parity xtask::release xtask::release_check xtask::zero_python 
  touch: app,infra-postgres,tests,xtask,
parity-backfill
  filters: api_http::legacy_route_parity 
  touch: tests,
p7-closeout-docs
  filters: 
  touch: tests,
p11-terraform
  filters: client client::terraform 
  touch: clients,tests,
p11-client-cli
  filters: cli cli::agents cli::autoroute cli::chat cli::configure cli::credentials cli::debug cli::exit_codes cli::keys cli::login cli::output cli::statusline cli::surface cli::updown client client::data_plane client::fixture client::pipeline client::sdk_replacement client::tls client::transport main xtask xtask::client_clippy xtask::deps xtask::openapi_client xtask::release_check 
  touch: cli,client,tests,xtask,
server-cli
  filters: api_http::openapi_doc app app::cli_login_keys http_identity http_identity::admin_cli_login_keys http_identity::admin_gateway_tokens http_identity::admin_identity infra_postgres infra_postgres::schema_init server server::config server::db_init server::probe server::task_supervision 
  touch: api-http,app,infra-postgres,ports,server,tests,
  new query! sites: 5
compression-skills
  filters: app app::mcp app::platform app::plugin_assembly app::plugin_rerun app::sandbox app::subcall domain domain::compression infra_redis infra_redis::sandbox_cache server server::code_exec_config 
  touch: app,domain,infra-documents,infra-redis,ports,server,tests,
tool-bridge
  filters: api_http::inference app::guardrails app::inference app::mcp 
  touch: api-http,app,server,tests,
policy-a2a
  filters: app::admin app::agents app::policy http_identity::admin_keys server::p10_wiring server::p9_wiring 
  touch: api-http,app,domain,infra-a2a,infra-postgres,ports,server,tests,
  new query! sites: 3
p9-gateway-misc
  filters: api_http api_http::claude_code_gateway api_http::legacy_route_parity app::platform app::providers app::router domain domain::beta_headers infra_providers infra_providers::anthropic infra_providers::decisions_hosted_providers main not_applicable_features server::config 
  touch: api-http,app,domain,infra-catalog,infra-postgres,infra-providers-anthropic,infra-providers-azure-ai,infra-providers-compat,infra-providers-core,ports,server,tests,
  new query! sites: 5
router-controls
  filters: api_http api_http::prioritization_header app::admin app::inference app::router domain domain::budget_window domain::priority_queue domain::tag_filter infra_redis infra_redis::budget_window infra_redis::priority_queue 
  touch: api-http,app,domain,infra-postgres,infra-redis,ports,server,tests,
  new query! sites: 7
smart-routing
  filters: app::admin app::p4_ports app::providers app::router domain domain::router domain::smart_adaptive domain::smart_baseline domain::smart_classifiers domain::smart_complexity domain::smart_quality domain::smart_session_rules e2e::recorded infra_http::k8s infra_providers::anthropic infra_providers::azure_ai infra_providers::bedrock infra_providers::compat infra_providers::compat_response infra_providers::core infra_providers::google infra_providers::media_gate infra_providers::ollama infra_providers::openai infra_providers::spec infra_providers::wire infra_redis infra_redis::smart_breaker server::p5_tokenizer_wiring 
  touch: api-http,app,domain,infra-postgres,infra-redis,ports,tests,
routing-subscriptions
  filters: app::admin app::agents app::async_jobs app::inference app::p4_ports app::providers app::router app::session domain domain::smart_routing_profile domain::subscription e2e::recorded http_identity http_identity::admin_identity http_identity::admin_routing_subscriptions infra_http::k8s infra_providers::anthropic infra_providers::azure_ai infra_providers::bedrock infra_providers::compat infra_providers::compat_response infra_providers::core infra_providers::google infra_providers::media_gate infra_providers::ollama infra_providers::openai infra_providers::spec infra_providers::wire server::p5_tokenizer_wiring 
  touch: api-http,app,console,domain,infra-postgres,ports,server,tests,
  new query! sites: 32
mcp-jwt-signer
  filters: app::mcp domain::mcp http_mcp::oauth infra_mcp infra_mcp::jwt_signer 
  touch: api-http,app,domain,infra-mcp,ports,server,tests,util,
rag-pipeline
  filters: api_http::inference app::inference app::mcp app::resources app::uploads domain::controls domain::rag server::mcp_wiring 
  touch: api-http,app,domain,server,tests,
mcp-semantic-filter
  filters: app::inference app::mcp domain::controls server::mcp_wiring 
  touch: api-http,app,domain,server,tests,
mcp-interop-tests
  filters: http_mcp http_mcp::sessions infra_mcp infra_mcp::fault_injection infra_mcp::upstream main mcp_interop sandbox_runner sandbox_runner::gateway_stdio 
  touch: api-http,tests,
mcp-openapi-jobs
  filters: app::mcp http_mcp::admin_servers infra_mcp::upstream server::mcp_wiring 
  touch: app,domain,infra-mcp,infra-postgres,ports,server,tests,
  new query! sites: 8
mcp-features
  filters: app::guardrails app::mcp app::subcall domain::mcp http_mcp http_mcp::admin_me http_mcp::admin_servers http_mcp::downstream http_mcp::legacy http_mcp::servers infra_mcp::auth infra_mcp::upstream infra_redis::mcp infra_telemetry::metrics sandbox_runner::gateway_stdio 
  touch: api-http,app,domain,infra-mcp,infra-postgres,infra-redis,infra-telemetry,ports,server,tests,
  new query! sites: 1
mcp-debts
  filters: api_http::openapi_doc app::identity app::mcp app::oauth domain::mcp http_mcp::admin_me http_mcp::admin_servers http_mcp::oauth server::p10_wiring 
  touch: api-http,app,domain,infra-mcp,infra-postgres,ports,server,tests,
  new query! sites: 3
workflows-compliance
  filters: api_http api_http::compliance_routes app::inference app::platform domain domain::compliance http_identity http_identity::admin_identity http_identity::admin_workflows_compliance server::p4_wiring 
  touch: api-http,app,console,domain,infra-postgres,ports,server,tests,
  new query! sites: 4
reqlog-remainders
  filters: api_http::a2a_routes api_http::inference api_http::realtime_routes api_http::request_log_mw app::admin app::guardrails app::inference app::mcp app::request_log console::e2e http_identity::admin_ops http_identity::admin_request_logs infra_postgres::request_log_writer server::config 
  touch: api-http,app,console,infra-postgres,infra-secrets,ports,server,tests,
vector-prompts
  filters: app::admin app::billing app::prompts app::resources http_identity::admin_identity server::p10_wiring server::p9_wiring 
  touch: api-http,app,console,domain,infra-postgres,ports,server,tests,
  new query! sites: 4
console-mcp-pages
  filters: api_http::openapi_doc app::platform console::pages_top console::serving console::supply_chain domain domain::ui_plugin http_identity http_identity::admin_identity http_identity::admin_parity http_identity::admin_ui_plugins infra_http infra_http::ui_plugin p10_closure server::config 
  touch: api-http,app,console,domain,infra-http,infra-postgres,ports,server,tests,
  new query! sites: 9
memory-skills
  filters: app::admin app::platform domain domain::marketplace http_identity http_identity::admin_platform_resources server::p9_wiring 
  touch: api-http,app,console,domain,infra-postgres,ports,server,tests,
  new query! sites: 16
console-routes
  filters: api_http::openapi_doc http_identity http_identity::admin_tenancy http_identity::admin_tenancy_objects http_identity::public_catalog http_identity::public_model_hub server::mcp_wiring 
  touch: api-http,app,console,domain,infra-catalog,infra-postgres,ports,server,tests,
  new query! sites: 8
caches-ext
  filters: app::admin app::cache app::inference infra_cache_object infra_cache_object::azure_blob infra_cache_object::gcs infra_cache_object::s3 infra_cache_semantic infra_cache_semantic::qdrant infra_cache_semantic::redis infra_postgres::snapshot_p3 main server::config xtask::deps_p3 
  touch: api-http,app,domain,infra-cache-object,infra-cache-semantic,ports,server,tests,xtask,
guardrail-logging-only
  filters: app::guardrails infra_postgres::guardrails 
  touch: api-http,app,infra-postgres,ports,server,tests,
  new query! sites: 3
p6-p8-residuals
  filters: api_http api_http::admin_header_auth api_http::guardrail_lists api_http::guardrails app::admin app::alerting app::guardrails app::identity app::inference app::integrations domain::guardrails http_identity::admin_keys http_identity::admin_throttle http_identity::onboarding infra_integrations::gcp_azure infra_integrations::otlp_synth 
  touch: api-http,app,domain,infra-guardrails-cloud,infra-guardrails-local,infra-integrations-core,infra-integrations-sinks,infra-integrations-tracing,infra-postgres,ports,server,tests,
  new query! sites: 1
p3p4-remainder
  filters: app::async_jobs e2e e2e::recorded e2e::replay_all infra_providers::openai_media sdk 
  touch: api-http,app,infra-providers-core,infra-providers-openai,ports,protocol,tests,
provider-wiring
  filters: app::providers infra_postgres::billing infra_postgres::p5_spec_attestations infra_providers infra_providers::appended_specs infra_providers::azure_ai_doc_intelligence infra_providers::bedrock infra_providers::codestral_fim infra_providers::compat infra_providers::p5_assembly infra_providers::p5_spec_loader infra_providers::reducto server::p3_wiring 
  touch: app,infra-postgres,infra-providers-aws,infra-providers-azure-ai,infra-providers-compat,infra-providers-core,infra-providers-native,ports,server,tests,
  new query! sites: 2
```

Lane-specific filters named in the ledgers: `xtask::drill`, `e2e::drills`, `app::jobs_inventory` (p12-drills; also compile `server::` and `e2e::` modules that share p3_wiring); `api_http::rag_routes` and `rag_ingest::http` (rag-pipeline; needs `mod http;` in the rag_ingest test module, check it is present); `app::prompts`, `app::policy`, `app::platform`, `app::sandbox`, `app::agents`, `app::inference::search`, `app::resources`, `app::responses`, `app::admin::routing_admin`, `app::admin::catalog_admin`, `app::identity::onboarding`; `app::resources::vector_stores::`, `app::prompts::service::`, `app::prompts::sources::`.

## F. Mutation candidates (deduplicated; security and billing rules only)

Admission and request controls
- `key_allows` (condition inverted, `Some(allowed)` ignored, `!contains` dropped); `cache_control_name` mapping swapped between ttl and s-maxage; `is_cache_control_name` accepting `namespace`; `KeyAdmission` construction dropping the empty-list filter (empty must stay "none allowed"); `insert_successor` SELECT dropping `allowed_cache_controls`; api-http `status_and_code` arm removed (400 instead of 403).
- `strip_agent_model_prefix` using `replace` or stripping twice.
- `family_segment` patterns; `is_off` in `passthrough::intercept`; `family_of` (prefix stripping); `gate` (membership test).
- Policy: `unresolvable` in `policy/source.rs` (pipeline branch); `check_disabled_providers`; `AliasedSource` retain and clear.

Cache-control injection hook
- `inject_cache_control` budget comparison (`before < budget`, `used >= budget` off by one); reserved slots dropped for the Anthropic dialect or applied to OpenAI; `points_for` stand-down (`client_marks == 0` inverted, external marks ignored); index-over-role precedence swapped; negative index offset; `openai_takes_breakpoint` threshold (5.6) and o-series/ft rejection; `accepts_breakpoint` thinking exclusion; `breakpoint_dialect` host check dropped; `prepare` injecting for any provider; messages `external` missing the top-level cache_control; chat `prompt_cache_options` overwriting the client's value.

Billing, restore gate and drills
- `record_maintenance` (previous/now compare, verified-since-entered); `apply_gate` (maintenance required, admin required, verified row only on success); `revoke_key` (already revoked or expired skipped); `delete_response` (Applied variants); `deployment_version` use in `delete_through_repo`; `remove_resource` state handling.
- `worker_is_gone` (manual resolve allowed only when the previous owner is recorded and gone; first takeover only is recorded).
- Guardrail billing (from the security rules of this merge): `settle_reserved` for guardrail checks, `in_spend` NULL versus explicit value, a metered unit without a price refused at admission, caps refusing and never clamping. These have no ledger-named candidate; add them to the batch.
- Drills: `check_target` (name pattern, confirm compare, attestation database compare, disposable flag); `rto_from_timeline` (stable run reset on a flap, first failure start); `ledger_check` (each finding); `assert_down_window_refuses_billed_calls`; the not-applicable reason length rule.

## G. Owed post-merge tests and DESIGN-GAPs (not blockers)

Not part of the GO gate. Items marked BLOCKED or NOT IMPLEMENTED are known gaps recorded by the lane ledgers; the merge does not close them.

Known gaps carried by the merged lanes:

- `GET /claude-code/marketplace.json`: ledger memory-skills first said not implemented, then implemented with two recorded deviations (allowed lists read from PostgreSQL at request time; access groups carry plugins via A10). Verify the final state in `app::platform` tests.
- Post-merge smart-routing runtime lane: adaptive router flusher, shadow evaluation funnel flush, `/adaptive_router/state`, test_routing, session, availability, benchmarks.
- The tests-admin-ops lane was NOT merged on instruction; its tests are absent.
- The `feature/docs-closeout` branch (cut from main, 6 commits, deletes ledger variants) was NOT merged; it is not a lane.
- Live acceptance (provider credentials, k6 G3 run, DNS TXT, Keycloak, JDK, Ollama) stays in `docs/superpowers/live-acceptance-register.md`.

- `mcp_interop::security_regression_cancel_and_disconnect` (fix-mcp lane): DESIGN-GAP. The cancel half passes (design line 2533: a downstream `notifications/cancelled` is propagated to the upstream request). The disconnect half asserts that a client that drops the connection during a `tools/call` stops the call, but the design only requires that for streaming requests (line 1793: a streaming request cancels the upstream on client disconnect and settles as `PartialEvidence`; a non-streaming request is not cancelled by a disconnect, the call runs to its `Authoritative` settlement and the result is dropped) and says nothing for MCP beyond the upstream-disconnect row (line 2728). The test is left failing until the design owner rules which of the two applies to a `tools/call`; the assertion is not weakened. RESOLVED 2026-12-04 (user ruling A): only streaming requests are cancelled by a disconnect; the test now asserts that a non-streaming `tools/call` (streamable JSON and REST) runs to its answer and that a legacy SSE call is cancelled when its stream drops. `/mcp-rest/tools/call` cancelled its call on disconnect (handler drop guard) and was fixed to run the call in its own task.
- `router_profile.config_json` (fix-ops lane, Terraform provider): ruled Sensitive by the coordinator; the provider marks the attribute sensitive so a plan never prints it. To be listed in the P11 ledger.

Ledger-recorded items (first 230 characters, deduplicated, source ledger in brackets):

- (p7-mcp-sandbox) BLOCKED: the PG-backed test of `ByokServers` and `UpstreamAuthorizer`. `CredentialByok` and `UpstreamConnect` are `pub(crate)` in the binary crate over adapters that are themselves server-private (`UserOAuthAdapter`, `UserActors`)
- (p7-mcp-sandbox) Follow-up rulings (same branch, not compiled): (1) `UserActors`, `CredentialByok` and `UpstreamConnect` moved from the server crate to `app::oauth::adapters` (no copy left); `UserOAuthAdapter` could not move: it wraps `infra_mcp::
- (p7-mcp-sandbox) BLOCKED: legacy SSE half of the elicitation case needs the peer registry and an asking tool in the stub use case (`feature/mcp-features`); `McpSession::call_answering_elicitation` already drives the legacy stream.
- (p7-mcp-sandbox) Task 42 (`tests/test_suite/suite/infra_mcp/fault_injection.rs`, `ServerGroup` and `ServerProcess::{sigkill, pid}` in `src/server.rs`): `sigkill_owner_then_resume_elsewhere`, `sigterm_drain_writes_retry_and_replays`, `three_instanc
- (p7-mcp-sandbox) DESIGN-GAP (recorded in the design, E-JWT-2, E-JWT-3, E-JWT-4): no agent level in `act` (no agent on `McpPrincipal`); no JWKS route for organization servers; no overlap publication of the rotated-out `kid`.
- (p8-integrations-observability) Task 43 residuals: `guardrail_results.cost` done (the sink reads `sum(spend_events.cost)` of the check's attached operation, `kind = 'usage'`, matched by request, guardrail and mode; known limit: it reads the ledger when the consu
- (p8-integrations-observability) Task 21b: delta-metric double count after a crash: noted (E-T21b-6; delta sums are not idempotent: a crash after the destination accepted a batch and before the cursor moved counts it twice; off by default; live debt). Root span o
- (p8-integrations-observability) Rulings applied (coordinator 2026-12-02), not compiled. Task 21b root span: the retry/fallback loop (`drive`) writes one `request_end` outbox event (new `EventKind::RequestEnd`, CHECK extended, consumed by OTLP only) when every at
- (p8-integrations-observability) logging_only consumer (guardrail-logging-only, 2026-12-02, written, no cargo run): new internal consumer `guardrail_logging_only` (`app::guardrails::logging`, registered in p8_wiring beside `guardrail_logging`, content through `St
- (p10-admin-console) access-groups `group_budget`: BLOCKED. Design console page table (line 6624, access-groups row) names only the read `budget-balances?resource_kind=access_group` and no write route; `access_groups` has no limit column, the parity f
- (p10-admin-console) BLOCKED, no contract in the design (not invented):
- (p10-admin-console) Vector stores console page and prompts sync status (vector-prompts lane, 2026-12-02), evidence pass, NO code written, all items BLOCKED. Design sections: 8.11.7 row `vector-stores` (design line 2826: registry CRUD of external inde
- (p10-admin-console) vector-stores.register_create_edit_delete: BLOCKED. (1) `AdminResource` has no `VectorStores` (crates/domain/src/permissions.rs and authz.rs have no vector entry; no matrix rows), so `vector_stores:write` does not exist. (2) "Exte
- (p10-admin-console) vector-stores.rag_ingest: BLOCKED. `POST /v1/rag/ingest` is not implemented (P9 Task 33 deferred: SubCallShape::SamePart unbuilt, see P9 ledger "Task 33 (A): deferred" and the Track A2 line); the admin `ingest` only forwards to it
- (p10-admin-console) vector-stores.retrieval_test: BLOCKED. Design 8.11.7 lists no admin `search` route; search is the data-plane `POST /v1/vector_stores/{id}/search` (design lines 3705, 3726), which is billed and needs a key. The spec path `/admin/v1
- (p10-admin-console) vector-stores.credentials_selector: BLOCKED. `CredentialKind` has no `vector_store` kind and the credentials list has no `kind` filter; design 8.13 names no vector store credential kind.
- (p10-admin-console) prompts.external_source_sync_status: BLOCKED. No `prompts/sync-status` route or schema in design 8.11.7 or 8.23.1; no persisted last-sync time or error (sync_once returns in memory only, the job is not registered until P9 Task 54,
- (p10-admin-console) chat playground vector/MCP attach: BLOCKED, no attach contract in the design (ledger "chat mcp_attach (no attach contract)").
- (p10-admin-console) vector-stores rag_ingest, retrieval_test, credentials_selector: BLOCKED as before (reasons in the entries above); playground vector and MCP attach: BLOCKED (no contract).
- (p10-admin-console) Task 22: `PgSystemRepo::default_partition_rows` (input of the `default_partition_has_rows` warning) read only five ledger tables; it now also reads the DEFAULT partitions of `request_logs`, `request_log_bodies`, `request_rollups`,
- (p11-cli-delivery) Server CLI lane 2026-12-02 (no compile, written not built): Task 1 entry write-back (plan rows E-T1-1 to E-T1-4: P10 names, cli_login issuance gap, resource table), Task 2 `db init` (E-T2-1; infra_postgres::schema_init and server:
- (p12-parity-launch) replay evidence but BLOCKED-LIVE on provider credentials (175 rows, status stays in progress; register `docs/superpowers/live-acceptance-register.md` section 1 G15 and G16): every A.1 row with status 实现中 in the design.
- (p12-parity-launch) Task 19 PARTIAL: positive backlog test written (billing::backlog_check). BLOCKED: seed-async-jobs, because a seeded running job needs a team-DEK sealed provider_job_ref (KEK and DEK machinery), a billing operation in async_pending
- (p12-parity-launch) Task 19 outbox-lag: adr_042 confirmed, lag is collected injector-side (adr_042 Decision, second bullet), not as a bench_sql_checks subcommand; the plan text is updated and the collection stays adr_042's owed debt (bench_sequencer 
- (p12-parity-launch) adr_042 owed work (P8 Task 72 G6c gap) DONE in code, WRITTEN NOT COMPILED: bench_sequencer mixed mode. xtask/src/bench_sequencer.rs: Injection, `--inject-rate`/`--inject-duration`, prefill 0 only with injection, Lag and lag_quanti
- (p12-parity-launch) Task 31 to 35 (P12): suite/e2e/drills/{mod,support,ledger_check,pg_failover,redis_loss,rolling,rollback,backup}.rs. Locally runnable: ledger_check (8 cases), `pg_outage_on_a_case_database_*` (TestDb closed to new connections), `re
- (p12-parity-launch) Task 36 (P12): no new cases. The switch, 503 refusal, readiness `maintenance`, paused recovery, idempotent CLI import and the platform_admin rule are already covered by server::p10_maintenance, app::admin::billing_import and http_
- (p12-parity-launch) 3. Gate record types model_group_deleted, deployment_deleted, search_tool_deleted, agent_deleted through `TenancyRepo::delete_model_group`, `ModelAdminRepo::delete_deployment`, `SearchToolRepo::delete`, `AgentRepo::delete`. Every 
- (p12-parity-launch) Not compiled, not run. Paths are `dir::file::fn` under tests/test_suite/suite. NEW = written in this lane. BLOCKED = no production code or no design contract; nothing invented.
- (p12-parity-launch) humanloop: only the refusal is tested (source_kind_not_supported); DESIGN-GAP for the fetch driver (design lines 4187, 5233 name it, no contract)
- (p12-parity-launch) anthropic_cache_control_hook: DESIGN-GAP (design line 4181 names no config key or semantics)
- (p12-parity-launch) litellm_agent: DESIGN-GAP (`litellm_agent/` prefix versus `a2a/<agent>` contract, design lines 4185, 5745)
- (p12-parity-launch) shadow_eval_logger: BLOCKED (design 8.24.7 offline job, no code)
- (p12-parity-launch) mcp_semantic_filter: app::mcp::settings::* (settings only); tools/list filtering BLOCKED (select_top_k has no caller, headers not emitted)
- (p12-parity-launch) key_management_event_hooks: app::keys::* audit and outbox events; external secret-manager store BLOCKED
- (p12-parity-launch) cache_control_check (DESIGN contract exists, no field or code), prompt_cache_prediction, autorouter_baseline_cache, litellm_skills (no expansion loop): BLOCKED
- (p12-parity-launch) redis: infra_cache::redis::*, app::cache::{l2_value_is_ciphertext, other_team_cannot_open_l2}; batch variant BLOCKED
- (p12-parity-launch) redis-semantic, valkey-semantic, qdrant-semantic, s3, gcs, azure-blob: BLOCKED (infra-cache-semantic and object-store cache absent, no interface in design)
- (p12-parity-launch) auto_router, complexity_router, adaptive_router, quality_router, provider-budget-routing, budget_limiter, savings_baseline, lar1_routing, request_priority, search_api_router, responses_api_deployment: BLOCKED (no routing execution
- (p12-parity-launch) CLI login (authorization server): app::oauth::flows::{admin_scopes_need_a_loopback_redirect_and_make_a_cli_grant, device_flow_polling_slow_down_approval_and_single_redemption, device_denial_and_expiry_and_scope_rules, user_code_gu
- (p12-parity-launch) agent subject enrollment: DESIGN-GAP (design line 4894 defers to 8.23, which defines no enrollment flow; only IdentityChannel::AgentEnrollment exists)
- (p12-parity-launch) ### tests-a3-core addendum 2026-12-02: rows that moved from BLOCKED to bound (tests live on unmerged lanes, read-only; each binding resolves after that lane merges)
- (p12-parity-launch) A3.3 key_management_event_hooks (complete; the earlier BLOCKED entry was wrong, the code is on this branch): app::key_storage::{plaintext_is_written_after_commit_and_never_logged_or_audited, write_failure_keeps_the_issued_key_and_
- (p12-parity-launch) Method: serving code located with codegraph/grep; each implemented row already has behavioural service/pipeline tests (authz, validation, limits, billing) that were never bound in the ledger. No new test files were needed for impl
- (p12-parity-launch) RAG | PARTIAL / BLOCKED | domain::rag (chunk, upload) has domain::rag tests; no ingest/query route or service is served (no `/rag/*` in api-http/app). BLOCKED on production code, design 8.23 RAG contract. |
- (p12-parity-launch) managed files and batches [ENT part] | covered; DESIGN-GAP for the licensed/unlicensed pair | app::resources::files::{upload_stores_the_file_on_every_target_and_answers_with_the_gateway_id, every_file_entry_point_judges_ownership_
- (p12-parity-launch) compression (compression, native compaction) | PARTIAL / BLOCKED | native compaction: app::responses::compact::{compact_without_declared_capability_is_400, compact_is_served_by_the_declaring_deployment_and_billed}. The compression
- (p12-parity-launch) Claude Code plugin marketplace | BLOCKED | no serving code (`claude-code-plugins`, marketplace.json absent from crates). Design 8.23.16. |
- (p12-parity-launch) public catalog | BLOCKED | no serving code (model hub, cost map, skill hub endpoints absent; only skills public index exists, covered by app::platform::skills::private_skill_never_appears_in_the_public_index). Design 8.23.17. |
- (p12-parity-launch) subscription accounts | BLOCKED | no serving code (only a permission name in domain::permissions). Design 8.23.20. |
- (p12-parity-launch) UI plugins | BLOCKED | no serving code (only permission/secret-scope names). Design 8.23.21. |
- (p12-parity-launch) compliance | BLOCKED | no serving code (`domain::compliance` absent, no /admin/v1/compliance route). Design 8.23.22 defines exact checks and golden-input rule, so tests can be written the moment the pure function lands. |
- (p12-parity-launch) Not individually tested (no page-level behavioural test found): Claude Code 插件市场, 工具注册表(tool-policies has cases), guardrail/MCP 提交审批 (guardrail half), 合规检查, policy 模板 enrich/suggest, decisions
- (p12-parity-launch) policy template enrich/suggest (calls an LLM) | policy-a2a | STILL DESIGN-GAP / unbuilt: policy-a2a has no console change (no page entry, no spec) |
- (p12-parity-launch) turn_off_message_logging, no-log, x-litellm-enable-message-redaction | parse + rule covered; EFFECT NOT IMPLEMENTED | parse/legacy header successor: app::inference::request_control_effects (x-litellm-enable-message-redaction -> li
- (p12-parity-launch) litellm-disable-message-redaction header | refusal covered; EFFECT NOT IMPLEMENTED | request_control_rows::capability_controls_are_refused_without_the_grant (logging.redact=false needs RedactionOptOut); domain::controls capability
- (p12-parity-launch) export cleanup: retention of deployment_health_checks, autorouter_baseline_*, smart_router_*_rollups, telemetry_reports (design 8.16 row, A.3.10 #3) | OPEN, DESIGN-GAP for the values: design says 'retention configurable' with no c
- (p12-parity-launch) Anthropic beta header catalog refresh (8.16, 8.23.19) | OPEN, NOT IMPLEMENTED on this base or any lane checked (provider-wiring, policy-a2a, vector-prompts, mcp-openapi-jobs, smart-routing, routing-subscriptions: no diff touches i
- (p12-parity-launch) adaptive router flusher, shadow eval funnel flush | post-merge smart-routing runtime lane. |
- (p12-parity-launch) Redaction (bc99310e94): logging.redact reaches the content store (settle.rs attach_content) and the request log bodies (hook.rs redact_bodies); litellm-disable-message-redaction header = redact:false opt-out, needs Capability reda
- (p12-parity-launch) Rulings written back to the design row: (1) list names keep the legacy spelling no-cache, no-store, ttl, s-maxage (design text only says "each control item"); (2) COORDINATOR RULING 2026-12-02 (fail closed): NULL = unrestricted, a
- (p12-parity-launch) A3.6:responses_api_deployment NOT IMPLEMENTED, proposed 不适用 (no code written): the Python check pins the deployment encoded inside a Responses id (`decode_responses_api_response_id` -> model_id) and is itself deprecated for 
- (p12-parity-launch) A3.6:search_api_router NOT IMPLEMENTED as a router, proposed superseded: design §8.23.9 makes tool names unique per (owner_org, name) (no random.choice), `SearchCaller` (app::inference::search::caller, E-P9T32 parts 2 and 3) reso
- (p12-parity-launch) A3.3:anthropic_cache_control_hook DESIGN-GAP, nothing written: design rows (A.3.3 line 4181 table, A.3.1 Literal list) give "按 `cache_control_injection_points` 注入 ... pre_call 插件（§8.6），作为 model group 配置项
- (p12-parity-launch) A3.3:anthropic_cache_control_hook DONE in code (coordinator ruling 2026-12-02, built against the Python reference `integrations/anthropic_cache_control_hook.py`, every ruling written back to the A.3.3 E-table row and the A.3.1 Lit
- (p12-parity-launch) A3.4:redis batch variant DESIGN-GAP, nothing written, proposed 不适用: the Python `RedisBatch` (caching/redis_batch.py) is one non-transactional pipeline for MGET, Lua and INCRBYFLOAT declared by unrelated callers, with per-ope
- (p12-parity-launch) A3.13:`caching: true` KEPT AS REFUSED (coordinator follow-up 2026-12-02): design line 9845 says refuse ("是否缓存由管理员按 group 决定（§8.5）"). Python `caching: True` only forces the cache handler on; the default_o
- (p12-parity-launch) DESIGN-GAPs: DELETE /policies/name/{name}/all-versions; policy-templates enrich/stream; POST oauth-user-credential (store raw token); well-known root_path form; /mcp/mcp aggregate; submissions list route and withdraw; include_guar
- (p12-parity-launch) A.3.13.5 `include_guardrail_response`: DESIGN-GAP. Design line 9894 names `litellm.include_guardrail_response` and the constraint "only verdict and guardrail name, no detection detail or raw vendor response" and line 1853 puts it 
- (p12-parity-launch) A2-g26 `POST /key/health` | DESIGN-GAP: no `/admin/v1` route, fixture says P8 key guardrail/logging health checks |
- (p12-parity-launch) A2-g28 `/credentials/{name}/jwks` | DESIGN-GAP: design row (A.2 ~8606), no route or contract |
- (p12-parity-launch) A2-g31 test_routing, session, availability [ENT], benchmarks, shadow_eval x4, `/adaptive_router/state` | BLOCKED, smart-routing runtime lane after the merge; `classifier/default_prompt` GET/POST DESIGN-GAP (no contract) |
- (p12-parity-launch) A2-g33 `*/daily/activity/aggregated/{keys,model_top_keys,search}` of agent, customer, end_user, organization, team, user, `/user/daily/activity/aggregated/users`; `/model/metrics`, `/model/metrics/exceptions`, `/model/metrics/slow
- (p12-parity-launch) A2-g04 `GET/POST /v1beta/agents`, `DELETE|GET /v1beta/agents/{name}`, `GET /v1beta/agents/{name}/versions`: DESIGN-GAP. The design names the rows (section 8.11 A.2 Google native) and says a Gemini managed agent is `Unsupported` ex
- (p12-parity-launch) A2-g06 `GET|POST /{provider}/v1/batches[/{id}[/cancel]]`: DESIGN-GAP. The batches family is documented under `/v1/batches` and `/batches` only; the design table row has no disposition for the per-provider alias and no code serves 
- (p12-parity-launch) A2-g08 `POST /v1/evals/{id}`, `POST /v1/evals/{id}/runs`, `POST /v1/evals/{id}/runs/{run}`, `POST /v1/evals/{id}/cancel`: new collection test above (foreign eval id: 404). `POST /v1/evals/{id}/cancel` is not a served route (the ev
- (p12-parity-launch) A2-g11 `azure, azure_ai, bedrock, gigachat, langfuse, milvus, mistral, nvidia_nim, openrouter, typesafe, vllm, watsonx` wildcards, `GET|POST /backend-api/codex/{endpoint}`, `/openai_passthrough/{endpoint}` over HTTP: DESIGN-GAP. U
- (p9-platform-features) 2026-12-02 (track policy-a2a, code written, no compile yet): (1) Task 13/13b/54: production `SnapshotPipelineDryRun` (policy preview, same `GuardrailRunner` as the request path, metered or restoring drivers refused), `SubCallAssis
- (p9-platform-features) 2026-12-02 (track policy-a2a, coordinator fixes, no compile yet): (1) Mounting: the policy previews, template helpers and `policies::bindings_router` (design 8.23.2 write-back, "HTTP ... `/admin/v1/{teams,projects,users}/{id}/poli
- (b/docs/superpowers/live-acceptance-register.md) (1) `cli::login_e2e`（PKCE 登录、device 流程、`whoami`、`logout`、refresh token 复用撤销整个 family、停用用户的 refresh、CLI 令牌不能调用推理）没有在真实网关上跑过：现有的 `cli::login` 
- (b/docs/superpowers/live-acceptance-register.md) BLOCKED-LIVE (cases written, need the environment of user input U4, G7, G8, G14; skipped in `local`, failing in `release`):
- (b/docs/superpowers/live-acceptance-register.md) Task 36 (closed 2026-12-02): lifting the maintenance mode is audited by `PgRestoreGate::record_maintenance`, the restore gate is `litellm-server restore-gate`; cases `lifting_maintenance_writes_an_audit_row` and `restore_never_res

