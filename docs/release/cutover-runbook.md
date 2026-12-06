# Cut-over runbook

Status. This is a draft written ahead of the final system. [用户裁定 2026-12-05：ruling 58] The parity freeze is 2026-12-31 and the cut-over day is 2027-01-29 (`T-0`); the dated calendar is in `docs/release/replay-schedule.md`. The maintenance window and the notification channel are not given yet. Times below stay relative (`T-90` means 90 days before the cut-over day) with the calendar date added where the calendar fixes one. Every command that depends on work from a later phase is marked with the phase that delivers it and has not been checked against running code. A step marked "confirm" must be verified against the delivered command before the runbook is accepted. Nothing in this file is a promise that the command exists today.

Principles from design section 13. There is no Python system to fall back to. The cut-over is one way, and after it no Python LiteLLM instance, image, deployment configuration or operations script remains. There is no data migration and no historical data (plan decision D9), so the first production use is the new system. Rollback exists only inside the Rust system (plan decision D8).

## Roles and audit

Every privileged step names the role that performs it and the check that proves it left an audit row. The `master_key` is a break-glass credential only. After the bootstrap it is disabled unless the bootstrap configuration sets `break_glass = true`, every use writes an audit row and raises an alert, and it never calls inference.

| Role | Used for |
|---|---|
| `platform_admin` | organizations, teams, models, credentials, license files, capability switches, configuration versions, resolving uncertain operations |
| `billing_admin` | resolving uncertain operations when explicitly delegated, reading billing operations |
| Operator | deployment, probes, drain, configuration check, KEK rotation (infrastructure access, no admin API role needed) |

The audit check after any admin step is one query by an operator with database access.

```
SELECT at, actor_kind, action, target_kind, target_id FROM audit_log WHERE at >= '<step start>' ORDER BY at;
```

Expected result. One row per privileged action in the step, with `actor_kind` of `user` or `key`. A row with `actor_kind = 'master_key'` during normal steps means break-glass was used and is a finding, not a pass.

## T-90 to T-1, preparation

1. Parity freeze, 2026-12-31 (T-29). Record `D_freeze` and stop taking new upstream capabilities into the gate. Expected result is a dated entry in `docs/superpowers/live-acceptance-register.md` or the release notes (confirm where the team keeps it).
2. Recording window, from 2026-12-31 to 2027-01-21 (`D_cut` 2027-01-29 minus 72 hours minus `T_review` 5 days, rulings 58 and 66; calendar in `docs/release/replay-schedule.md`). Expected result is a dated table in that file (present since 2026-12-05) and every batch inside the window.
2a. Version bump and release candidate freeze, before the first benchmark run and the first drill of items 3 and 4. [用户裁定 2026-12-06：ruling 90] Set `[workspace.package] version` to `1.0.0` (the `litellm-client` crate, the CLI and the server move together, plan decision D11, task 39b) and commit it; that commit is the release candidate source tip. Benchmarks, drills, the rehearsal and the final gate all run on this tip, so their records stay valid (`artifacts_valid`: later commits touch only artifact paths). Any later source change, the bump included, makes them stale and they are run again. Expected result is `version_ga` true in every later gate report.
3. Benchmark environment, verdict by 2027-01-27 (T-2) on the release candidate source tip. Provision the adr_007 topology and run G1 to G9 three times each. Expected result is a `docs/bench/results/<date>/verdict.toml` with every gate `pass` and `environment = "conforming"`.
4. Drills, by 2027-01-27 (T-2), on the release candidate source tip. Run the disaster recovery drills in `docs/release/dr-drills.md` (P12 Part D) and the staging rehearsal in `docs/release/rehearsal-procedure.md`. Expected result is a committed drill record and a committed rehearsal record on the release candidate source tip.
5. Keycloak and Ollama backfill, starting by 2027-01-22 (`D_cut` minus `T_live` 7 days, ruling 66) and every live debt environment in place by 2027-01-25. The user decided these live cases must be verified before cut-over, so "not installed" is not accepted as not applicable. Expected result is those cases green in the strict run.
6. Nightly canary, counted from 2027-01-25 (72-hour families) and 2027-01-21 (7-day families). Expected result is at least the latest canary directory inside the freshness window (72 hours, or 7 days for asynchronous families).
7. Final gate, 2027-01-28 (T-1). Run `xtask release-gate --profile cutover --rc-report <file> --runs <dir>...`. Expected result is exit code 0 and a report under `docs/release/rc/<date>/`. Any non-zero exit postpones the cut-over.

## Setting up the new system

The new system starts empty, so everything below is created through the delivered interfaces. The commands come from the P10 admin API and console, and the P11 CLI and Terraform provider (all marked confirm). This runbook only refers to them.

1. Check the bootstrap configuration without any connection. `litellm-server check-config <file>`. Expected result is exit code 0.
2. Initialize the schema, only on an empty database. The `db init` command is delivered by P11 (confirm). The Helm `db-init` job runs on first install only, and upgrades never run DDL. Expected result is `litellm-server schema-hash` printing the hash the binary was built for, equal to the database.
3. Start the instances and wait for readiness. `GET /health/ready` returns 200 with every check listed as ready on every instance. Expected result is 200 on all instances before any traffic.
4. Bootstrap the first `platform_admin` with `POST /admin/v1/bootstrap` using the `master_key`, then confirm break-glass is off. Expected result is one audit row for the bootstrap and `bootstrap_state` holding one row.
5. As `platform_admin` create the organizations, teams, models, credentials and license file. Expected result is one audit row per created object, checked with the query above.
6. Internal gray period. Internal tenants use only the new system. Expected result is no uncertain operation backlog (see abort criteria) and G9 clean.

## Abort criteria before the point of no return

The cut-over is aborted, with no traffic switched, when any of these holds. This is not a rollback to Python.

- Any stage of `xtask release-gate --profile cutover` fails.
- The staging rehearsal failed or its record is missing or stale.
- The gray period shows an undecided operation backlog, meaning `GET /admin/v1/billing-operations?state=uncertain` returns rows older than the on-call threshold, or any non-terminal operation older than 10 minutes with no fault injected.
- G9 fails on the release candidate.

After an abort, fix the cause, rerun the affected gates on the new source tip and schedule a new window.

## The point of no return

The point of no return is the moment clients are switched to the new entry point (their base URL and keys). Everything before it can be aborted without side effects for clients. Everything after it is handled with the rollbacks below.

## T-0, the window

Each step has one action and one expected result.

1. Announce the window on the notification channel (U9, not given yet). Expected result is a posted message with the window and the on-call contacts.
2. Stop any trial Python LiteLLM instance in this same window. Expected result is no Python LiteLLM process or container running in any environment. The proof is recorded in the cleanup step.
3. Last gate check. `GET /health/ready` on every instance and `GET /health/backlog` as an operator. Expected result is 200 and `in_flight_requests` and `rejected_requests` as expected for an idle new system.
4. Switch clients to the new entry point. This is the point of no return. Expected result is the first real request answered with a 2xx and counted in `litellm_requests_total`.
5. Watch for 30 minutes. Expected result is no alert from the baseline in `docs/parity/alert_baseline.toml` and no uncertain operation older than the on-call threshold.
6. Declare the cut-over done in the notification channel and start the on-call period.

## Rollback inside the Rust system

There are three layers, used in this order.

Capability switch. A newly launched capability (a provider family, an endpoint family, smart routing, guardrails) can be switched off alone in the bootstrap configuration. Use this first when one capability misbehaves. Action is to change the setting and restart or reload as the configuration documents. Expected result is the capability refused with its documented error and every other capability unaffected. Audit check with the query above.

Configuration revert. Configuration and routing policy changes are versioned and audited, so a bad change is reverted to the last known good version through the admin API (confirm the revert route when P10 lands). Expected result is `litellm_config_snapshot_revision` on every instance equal to the reverted revision and `litellm_config_snapshot_age_seconds` small.

Version rollback. Roll back to the previous Rust version. A binary can run against the same schema version as its neighbor, so a rollback inside one schema version is a redeploy. A rollback across a schema change follows the backup, rebuild and restore flow of design section 9 and is a maintenance event of its own. Expected result is `GET /health/ready` 200 on every instance and `litellm-server schema-hash` equal to the database.

Rolling restarts drain by connection type. Plain streams finish within `shutdown_grace` (default 30 seconds). Realtime and Responses WebSocket connections are settled on disconnect and clients reconnect. MCP sessions resume with `Last-Event-ID`. Background Responses keep running within `shutdown_grace` and are then cancelled and settled as partial evidence with the failure reason `gateway_shutdown`. Asynchronous job polling continues on another instance. Use `GET /health/drain` (operator or drain token) before stopping an instance and expect `status` `drained`. A `timeout` status with remaining requests means wait or investigate before the stop.

## After the cut-over

1. On-call mode runs for 14 calendar days. Thresholds in `docs/parity/alert_baseline.toml` switch from `threshold_normal` to `threshold_on_call`, which is half of the normal value, and the implementation team stays on call. Expected result is the on-call handbook in `docs/release/oncall-handbook.md` in use and a dated entry for the start and the end of the period.
2. Rotate the break-glass credential after the cut-over. Action is to replace `master_key` in the secret store and confirm break-glass is still disabled. Expected result is an audit row for the rotation and no `master_key` audit row afterwards.
3. Clean up. No Python LiteLLM instance, image, deployment configuration or operations script may remain anywhere. Record each environment in `docs/release/cleanup-attestation.toml` with the check date and the checker, and attach the output of `xtask zero-python` and of the image scan from P11 (`xtask zero-python --image <tar>`, confirm). Expected result is every environment listed and `xtask post-cutover-check` exiting 0. [用户裁定 2026-12-06：ruling 90] The attestation is not a cutover condition (it can only be written after the Python instances are gone); `xtask post-cutover-check` runs after T-0 and the launch is not closed until it passes.
4. Version. [用户裁定 2026-12-06：ruling 90] Nothing to do here: the bump to `1.0.0` happened before the release candidate tip was frozen (preparation item 2a). Check that the crate, the CLI and the server report the same version string.

## What the release gate computes

`xtask release-gate --profile cutover` computes the fields below, and the go-live checklist refers to them by name.

| Field | Meaning |
|---|---|
| `gates_green` | every gate stage passed |
| `no_open_rows` | no appendix A row is open |
| `artifacts_valid` | every artifact is valid for the source tip |
| `replay_fresh` | every replay cell is within 90 days |
| `bench_conforming` | benchmark verdicts are conforming and pass |
| `drills_recorded` | disaster recovery drills and the rehearsal are recorded |
| `live_debts_cleared` | no live acceptance debt remains |
| `python_free_path` | the zero Python scan passes |
| `version_ga` | the GA version rule holds |

[用户裁定 2026-12-06：ruling 90] `cleanup_attested` is no longer a release-gate field. The cleanup attestation is checked after T-0 by `xtask post-cutover-check`, which fails until `docs/release/cleanup-attestation.toml` is complete and blocks closing the launch.
