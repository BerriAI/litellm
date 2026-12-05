# Disaster recovery and release drills

This document is the runbook of the drills of design section 13.1 and ADR-029. The harness is in
`tests/test_suite/suite/e2e/drills/`, the measuring tool is `drill_probe`
(`tests/test_suite/bin/drill_probe.rs`) and the pure rules (target policy, RTO from a timeline) are
`xtask::drill`. A drill result is evidence of kind `drill` only when it was produced with
`LITELLM_TEST_MODE=release` on a source tree whose source tip is valid (decision D10 of the P12 plan).

## Common conventions

Prerequisites (user input U4): a disposable environment per drill. Never the shared test instance.

- A database used by a drill is named `litellm_drill_<suffix>` (lowercase letters, digits, `_`, at most
  40 characters after the prefix). The harness refuses every other name before it connects.
- The attestation is a TOML file next to the drill, written by the person who owns the environment:

  ```toml
  database = "litellm_drill_pg_failover"
  disposable = true
  attested_by = "name of the owner"
  attested_at = "2026-12-02"
  ```

  `database` must equal the name in the URL, `disposable` must be `true`, unknown keys are refused.
- The confirmation is the same database name, passed again in `LITELLM_TEST_DRILL_CONFIRM`.
- Variables of the live drills (all files hold one value, secrets are never passed inline):

  | Variable | Meaning |
  |---|---|
  | `LITELLM_TEST_DRILL_GATEWAY_URL` | Base URL of the drill gateway, for example `http://10.0.0.5:4000/`. |
  | `LITELLM_TEST_DRILL_CANARY_BODY` | File with the JSON body of the billed canary request. |
  | `LITELLM_TEST_DRILL_CANARY_KEY_FILE` | File with the virtual key of the canary. For the Redis drills the key must carry a rate limit, otherwise a Redis switch is invisible and the case fails with "no failed sample". |
  | `LITELLM_TEST_DRILL_DB_URL` | URL of the drill database of the gateway. |
  | `LITELLM_TEST_DRILL_ATTESTATION` | Path of the attestation file. |
  | `LITELLM_TEST_DRILL_CONFIRM` | The database name again. |
  | `LITELLM_TEST_DRILL_GATEWAY_CONFIG` | The bootstrap configuration of the drill gateway, checked with `check-config`. |
  | `LITELLM_TEST_DRILL_LOAD_CMD` | Optional. A command that generates load for the whole window, for example `exec k6 run xtask/bench/mixed.js` with `RATE_FACTOR=0.3`. It must `exec` the tool, the harness ends the load by killing the shell it started. |
  | `LITELLM_TEST_DRILL_RTO_SECS` | Optional. The frozen RTO. Without it the proposal of plan OD-5 is used and the report says "not frozen". |
  | `LITELLM_TEST_DRILL_SETTLE_SECS` | Optional. How long the ledger may take to settle what was in flight (default 60). |

- Stop conditions: stop the drill and keep the environment when the attestation or the target check
  fails, when the gateway was not healthy during the warm-up, when the hook command fails, or when the
  probe does not end. Nothing is retried.
- Evidence files per drill (under `dist/test_suite/<case>/`): the timeline `timeline.tsv`
  (`at_ms`, `/health/ready` status, canary status), the acknowledged request ids `acked.tsv`, the
  output of `drill_probe ledger-check`, and the `/health/backlog` snapshots taken before and after
  (`GET /health/backlog` with the drain token). Attach them to the report of the drill.
- Roll back: the drill environment is destroyed after the drill. A drill never touches production.

`drill_probe` has two commands:

```
drill_probe timeline --gateway <url> --duration <dur> --out <tsv> --canary-body <file> --canary-key-file <file> [--interval 100ms] [--acked-out <tsv>]
drill_probe ledger-check --db-url <url> --attestation <file> --confirm <database> --acked <tsv> [--expected-uncertain <tsv>]
```

`ledger-check` reports, with exit code 1: an acknowledged request without an operation, an acknowledged
request without a settled, uncertain or async-pending operation (or with one that was never settled), an
operation with two usage events, a budget account whose `reserved` differs from its held reservations, a
reservation still held for a settled or cancelled operation, and an uncertain operation that the drill did not
list as expected.

## PostgreSQL failover under load

Case: `e2e::drills::pg_failover::pg_failover_under_load_meets_the_frozen_rto_and_rpo`. Extra variables:
`LITELLM_TEST_PG_FAILOVER_CMD` (the switch of the disposable primary and synchronous standby) and
`LITELLM_TEST_PG_FAILOVER_ADMIN_URL` (passed to the hook).

1. Start the gateway with a configuration that passes the startup rule `lease_ttl > pg_failover_rto`.
2. Run the case. The harness records a 100 ms timeline, runs the hook after 30 s and records on.
3. Expected: RPO 0 (no `ledger-check` finding), no billed call succeeded while `/health/ready` was not 200,
   the RTO is at most the frozen value (proposal 120 s, equal to `billing.pg_failover_rto`), nothing is
   `uncertain` and nothing non-terminal is older than ten minutes once the settle window has passed.
4. The in-flight long stream across a failover is `app::billing::live::pg_failover_long_stream`
   (same hook). Run both in the same drill.
5. The upstream mock of the drill environment must show no call during the refusal window. Attach its
   call counter, the harness does not read it.

The local twin is `e2e::drills::pg_outage_on_a_case_database_refuses_billed_calls_and_recovers_with_the_ledger_intact`.
It closes the case database of a running gateway and terminates its sessions, then reopens it.

## Redis total loss and Cluster failover

Cases: `e2e::drills::redis_loss::redis_total_loss_degrades_per_section_13_1` (local, on a Redis server the case starts
itself, skipped and recorded when `redis-server` is not on `PATH`) and
`e2e::drills::redis_loss::redis_cluster_failover_meets_the_frozen_rto_with_the_ledger_untouched` (live, extra variables
`LITELLM_TEST_REDIS_CLUSTER_URLS` and `LITELLM_TEST_REDIS_FAILOVER_CMD`).

Expected after losing every key: readiness stays 200 (Redis never gates readiness), a rate-limited call
is refused with 503 `ratelimit_unavailable` while `ratelimit.fail_open = false` and never reaches the
upstream, the call in flight is not cancelled, the ledger totals are equal before and after, and every
limiter window starts from zero. The RTO proposal is 30 s (not frozen).

Not covered by a case yet, see the live acceptance register: UI session invalidation, MCP session metadata
and event cache loss, cold cache start, cooldown and affinity rebuild.

## Rolling release and drain

Case: `e2e::drills::rolling_restart_drains_ordinary_calls_within_the_grace` (two gateway processes of the
case over one PostgreSQL and one Redis, `/health/drain` with the drain token). The worst shutdown time is
`2 x shutdown_grace + 5 s`. For each instance in turn the call in flight completes, the draining instance
refuses new work, the other instance keeps serving, the process exits with code 0, every acknowledged call is
settled and nothing is uncertain.

The other connection classes of design section 13 have their own cases (see "Rolling drill classes" below and
`tests/test_suite/suite/e2e/drills/rolling_sessions.rs`). Open: the Responses WebSocket has no local upstream.

## Rollback inside the Rust system

Cases: `e2e::drills::binary_swap_within_one_schema_version_keeps_the_ledger_consistent` (variable
`LITELLM_TEST_PREVIOUS_SERVER_BIN`, the absolute path of the previous release binary) and
`e2e::drills::disabling_one_capability_affects_only_that_capability`.

With one schema hash the previous binary must become ready on the current database and the ledger must stay
consistent. With a different hash it must refuse to start with exit code 3 (`schema_mismatch`) and not run.

Switches that exist in the bootstrap configuration: `request_log.enabled`, `console.enabled`,
`mcp.public_registry.enabled`, `providers.model_info_refresh`, `catalog.refresh_enabled`, and the per-capability
switches of the design (provider families, endpoint families, smart routing, guardrails), described under
"Capability switches" below. Rolling back the configuration as a whole has no contract (only
`POST /admin/v1/catalog-versions/{id}/rollback` exists).

## Backup, restore and PITR

Case: `e2e::drills::dump_restore_into_a_fresh_database_preserves_the_ledger` (needs `pg_dump` and `pg_restore`
on `PATH`). A custom-format dump of a ledger is restored into a new database. Operations, budget accounts,
rollups and the schema hash must be equal and the restored ledger must pass `ledger-check`.

PITR is a runbook:

1. Stop every data-plane instance and every old recovery worker. Confirm they have ended.
2. Keep the original cluster snapshot, every usable WAL segment, the timeline history and the backups. Never
   overwrite them.
3. Restore the original timeline in an isolated environment and check the extent of the damage.
4. Extract the operations, reservations, price versions, tenant ownership, settlements and idempotency
   tombstones between the restore point and the stop of writes, as `billing-import` JSON lines.
5. Start the new database with `billing.maintenance = true`. New billed calls are refused with 503
   `maintenance`, recovery replay is paused and `/health/ready` reports `maintenance`.
6. Import the records with `litellm-server billing-import --file <file> --actor <platform admin email>`. The import
   is idempotent by `operation_id` and `event_id` and only a platform administrator may run it. Evidence that is
   not enough keeps the block.
7. Check budgets, rollups, de-duplication, key revocations, permission narrowing and resource deletions after the
   restore point, then lift the maintenance mode by removing the switch and redeploying.

Maintenance switch cases that already exist (nothing is duplicated under `e2e::drills`):

| Acceptance of plan Task 36 | Test |
|---|---|
| calls refused, recovery paused, ready reports it | `server::p10_maintenance::{maintenance_true_refuses_new_billable_calls_with_503_and_creates_no_operation, ready_endpoint_reports_maintenance_and_not_ready, billing_recovery_replay_is_paused_in_maintenance, leaving_maintenance_resumes_admission}` |
| idempotent import | `server::p10_maintenance::cli_imports_a_file_in_maintenance_and_a_second_run_changes_nothing`, `app::admin::billing_import::import_is_idempotent_by_operation_and_event_id` |
| who may import | `billing_admin` is not enough: only `platform_admin` imports (design 8.11, ruling of 2026-12-01). `server::p10_maintenance::cli_requires_an_active_platform_admin_actor`, `app::admin::billing_import::only_platform_admin_may_import`, `http_identity::admin_billing_import::only_a_platform_admin_imports_over_http` |

Lifting and the gate (design 13.1, write-back under the PITR paragraph):

- Every start compares `billing.maintenance` with the last `maintenance.entered` or `maintenance.lifted` audit row and writes the change (actor `instance:<id>`, previous state, and for a lift whether the restore gate was verified). Case: `e2e::drills::lifting_maintenance_writes_an_audit_row`.
- `litellm-server restore-gate --file <jsonl> --actor <platform admin email>` runs in maintenance mode only and re-applies what the original timeline recorded after the restore point, one JSON line per fact: `{"kind":"key_revoked","key_id":"<ulid>"}` and `{"kind":"response_deleted","response_id":"resp_..."}`. It is idempotent, audits each change and writes `restore_gate.verified` at the end. Extract the facts on the isolated replica of the original timeline, for keys with `SELECT json_build_object('kind', 'key_revoked', 'key_id', target_id) FROM audit_log WHERE action = 'key.revoke' AND at > '<restore point>'` and for responses with `SELECT json_build_object('kind', 'response_deleted', 'response_id', id) FROM responses WHERE deleted_at > '<restore point>'`. Case: `e2e::drills::restore_never_resurrects_revoked_keys_or_deleted_resources`, refusals: `restore_gate_requires_maintenance_mode_and_a_platform_admin`.
- Role and grant narrowing and other resource deletions have no record type yet, see the register.

## KEK loss, catalog rollback and background Responses

- `e2e::drills::kek_loss_without_backup_makes_the_instance_not_ready_and_leaves_the_ledger`: the active KEK in `kek_state` becomes one the instance does not hold. Readiness reports `kek: active_not_loaded` with 503 and the ledger is unchanged. Re-entering credentials and the expiry of stored Responses are runbook steps, not asserted.
- `e2e::drills::config_rollback_through_catalog_version_rollback_restores_the_previous_version`: activate a second price catalog version over HTTP, roll it back, check the first is active again, both writes are audited and a version that is not active cannot be rolled back (409).
- `e2e::drills::rolling_restart_fails_a_background_response_that_outlasts_the_grace`: a background Responses execution past `shutdown_grace` is cancelled and ends as `failed` (`gateway_shutdown`) with a `partial_evidence` settlement, readable from the other instance.

## Capability switches (design 13, "功能开关", design line 7292)

The design asks that a new capability can be switched off alone in the bootstrap configuration. It names no keys and no error, so the following was fixed as a ruling (write-back under design 13). All switches default to on, are checked when the file is loaded and take effect with the next start (bootstrap configuration, no hot reload).

| Capability | Key | What an off switch does |
|---|---|---|
| endpoint family | `[endpoints] disabled = ["chat", "embeddings", ...]`, closed set: chat, completions, messages, embeddings, responses, realtime, files, batches, fine_tuning, images, audio, videos, moderations, rerank, ocr, assistants, search, vector_stores, containers, evals, skills, gemini (the `/v1beta` routes), a2a (agent card, message routes, `/v1/agents`), passthrough (registered endpoints and built-in provider routes, refused inside the passthrough layer because their paths are operator data) | 503 `capability_disabled` before authentication and admission, nothing reserved or billed, no upstream call |
| provider family | `[providers] disabled = ["mistral", ...]` (a provider id or an alias; an unknown name exits with code 2, `providers_disabled_unknown`) | its deployments are left out of the configuration snapshot, a call to a group only it serves is refused before dispatch and nothing is billed |
| guardrails | `[guardrails] enabled = false` | guardrail instances and mounts are left out of the snapshot, calls run without guardrail evaluation. A policy that requires a guardrail is refused 503 `policy_unresolvable` (design 8.23: a guardrail missing from the snapshot never means a silent skip), so detach such policies first if their traffic must flow unguarded |
| smart routing | `[routing] smart_enabled = false` | router profiles are left out of the snapshot; a request that names a smart router group is answered 503 `model_unavailable` as with the switch on, never served by another group |

Cases: `api_http::capability_switch::*` (path to family map, closed set, gate before handler, the served-table coverage test, one refusal test per family added later, `api_http::passthrough_routes::switching_passthrough_off_refuses_registered_and_provider_routes_before_any_upstream_call`), `app::providers::p5_aliases` (the snapshot effects, both load paths and scopes), `e2e::drills::switching_one_endpoint_family_off_refuses_it_before_admission_and_leaves_the_others`, `switching_a_provider_family_off_refuses_its_calls_and_an_unknown_name_refuses_the_start`, `guardrails_switched_off_let_a_request_through_that_the_guardrail_blocks`, `smart_routing_switched_off_refuses_a_request_that_names_a_router_profile`, `app::policy::resolver::{guardrails_switched_off_bind_no_guardrail_to_a_request_that_names_no_policy, guardrails_switched_off_refuse_a_policy_that_requires_a_guardrail, a_pipeline_step_whose_guardrail_is_gone_fails_closed}`, `disabling_one_capability_affects_only_that_capability` (request log). Switches that already existed: `request_log.enabled`, `console.enabled`, `mcp.public_registry.enabled`, `providers.model_info_refresh`, `catalog.refresh_enabled`.

## Restore gate record types

The gate accepts these JSON lines, applied in file order (list the key revocations and member removals first, because a project or team with live keys is refused). Each goes through the resource's own repository, with its cascade, revision bump and audit row, and each is `Reapplied`, `AlreadyApplied` (the row is marked deleted) or `Absent` (no row: never there, or deleted for good for credentials, grants and memberships).

| kind | id field | repository |
|---|---|---|
| `key_revoked` | `key_id` | `KeyRepo::revoke` |
| `response_deleted` | `response_id` | soft delete of the response |
| `team_deleted` | `team_id` | `TenancyRepo::delete_team` (mode `Revoke`) |
| `project_deleted` | `project_id` | `TenancyRepo::delete_project` |
| `credential_deleted` | `credential_id` | `TenancyRepo::delete_credential` |
| `mcp_server_deleted` | `server_id` | `McpServerRepo::delete` |
| `prompt_deleted` | `prompt_id` | `PromptRepo::soft_delete` |
| `grant_revoked` | `grant_id` | `TenancyRepo::revoke_grant` |
| `membership_removed` | `membership_id` | `TenancyRepo::remove_member` |
| `model_group_deleted` | `group_id` | `TenancyRepo::delete_model_group` (its deployments are soft-deleted with it; a global group with grants is refused, so list its `grant_revoked` records first) |
| `deployment_deleted` | `deployment_id` | `ModelAdminRepo::delete_deployment` (the gate reads the live version itself; list it before its group, or after: a group delete already marks it, and the record is then `AlreadyApplied`) |
| `search_tool_deleted` | `search_tool_id` | `SearchToolRepo::delete` (its grants are deleted with it) |
| `agent_deleted` | `agent_id` | `AgentRepo::delete` (its grants and identity go with it) |

Extraction on the isolated replica of the original timeline (`:t` is the restore point). Soft-deleted rows come from their tables, rows deleted for good from the audit log:

```sql
SELECT json_build_object('kind','team_deleted','team_id',id) FROM teams WHERE deleted_at > :t;
SELECT json_build_object('kind','project_deleted','project_id',id) FROM projects WHERE deleted_at > :t;
SELECT json_build_object('kind','mcp_server_deleted','server_id',id) FROM mcp_servers WHERE deleted_at > :t;
SELECT json_build_object('kind','prompt_deleted','prompt_id',id) FROM prompts WHERE deleted_at > :t;
SELECT json_build_object('kind','deployment_deleted','deployment_id',id) FROM deployments WHERE deleted_at > :t;
SELECT json_build_object('kind','model_group_deleted','group_id',id) FROM model_groups WHERE deleted_at > :t;
SELECT json_build_object('kind','search_tool_deleted','search_tool_id',id) FROM search_tools WHERE deleted_at > :t;
SELECT json_build_object('kind','agent_deleted','agent_id',id) FROM agents WHERE deleted_at > :t;
SELECT json_build_object('kind','credential_deleted','credential_id',target_id) FROM audit_log WHERE action='credential.delete' AND at > :t;
SELECT json_build_object('kind','grant_revoked','grant_id',target_id) FROM audit_log WHERE action='grant.revoke' AND at > :t;
SELECT json_build_object('kind','membership_removed','membership_id',target_id) FROM audit_log WHERE action='membership.remove' AND at > :t;
```

Not covered: resources the gate has no record type for yet (add a kind per resource through its repository). Every resource of this table has a delete in its repository, so no DESIGN-GAP is open for them. Cases: `e2e::drills::restore_gate_reapplies_the_deletions_and_narrowing_of_the_other_resources`, `restore_gate_reapplies_the_deletions_of_model_groups_deployments_search_tools_and_agents`.

## Rolling drill classes

| Class | Case |
|---|---|
| ordinary calls | `e2e::drills::rolling_restart_drains_ordinary_calls_within_the_grace` |
| background Responses | `e2e::drills::rolling_restart_fails_a_background_response_that_outlasts_the_grace` |
| WebSocket sessions | `e2e::drills::rolling_restart_ends_a_websocket_session_and_leaves_no_open_operation` (WebSocket passthrough over the local `WsUpstream`) |
| realtime sessions | `e2e::drills::rolling_sessions::rolling_restart_ends_a_realtime_session_and_settles_its_turn_once` (`/v1/realtime` over an OpenAI deployment whose base URL is the local `WsUpstream`; one turn settles, SIGTERM ends the socket, exit 0, one spend event, no reserved or dispatched operation) |
| async jobs | `e2e::drills::rolling_sessions::rolling_restart_keeps_an_async_job_and_finishes_it_once` (an OpenAI video job against a local HTTP fake of `POST /v1/videos` and `GET /v1/videos/{id}`; both original instances are replaced, the replacement finishes the job, one settlement, no further poll after the finish). The hand-over after a lost poller stays in `app::async_jobs::poller::a_job_whose_instance_ended_mid_poll_is_finished_by_another_instance` |
| MCP resumption with `Last-Event-ID` | `e2e::drills::rolling_sessions::rolling_restart_resumes_an_mcp_stream_on_another_instance_without_duplicates` (reuses the stream helpers of `infra_mcp::fault_injection`, now `pub(crate)`). The kill and three-instance variants are in `infra_mcp::fault_injection::{sigterm_drain_writes_retry_and_replays, three_instances_rolling_restart_keeps_sessions, sigkill_owner_then_resume_elsewhere}` (`tests/test_suite/suite/infra_mcp/fault_injection.rs`, with `ServerGroup` and `McpTestClient`); the branch `feature/mcp-interop-tests` is merged into the tree (`989c3bd317`, 2026-12-02), the cases have not run there |
