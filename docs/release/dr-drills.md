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

Case: `e2e::drills::pg_failover_under_load_meets_the_frozen_rto_and_rpo`. Extra variables:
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

Cases: `e2e::drills::redis_total_loss_degrades_per_section_13_1` (local, on a Redis server the case starts
itself, skipped and recorded when `redis-server` is not on `PATH`) and
`e2e::drills::redis_cluster_failover_meets_the_frozen_rto_with_the_ledger_untouched` (live, extra variables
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

The other connection classes of design section 13 (realtime and Responses WebSockets, MCP resumption with
`Last-Event-ID`, background Responses past the grace, async jobs polled by another instance) have app-level
cases and no process-level drill yet, see the register.

## Rollback inside the Rust system

Cases: `e2e::drills::binary_swap_within_one_schema_version_keeps_the_ledger_consistent` (variable
`LITELLM_TEST_PREVIOUS_SERVER_BIN`, the absolute path of the previous release binary) and
`e2e::drills::disabling_one_capability_affects_only_that_capability`.

With one schema hash the previous binary must become ready on the current database and the ledger must stay
consistent. With a different hash it must refuse to start with exit code 3 (`schema_mismatch`) and not run.

Switches that exist in the bootstrap configuration: `request_log.enabled`, `console.enabled`,
`mcp.public_registry.enabled`, `providers.model_info_refresh`, `catalog.refresh_enabled`. The design asks for a
switch per new provider family, endpoint family, smart routing and guardrails. None of those exists, the rows
stay "in progress" and the gap is registered. Rolling back the configuration as a whole has no contract (only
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
