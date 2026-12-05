# On-call handbook

Draft. It is written ahead of the final system, so it is checked only against what exists in the tree at the time of writing. Alert type names come from `crates/domain/src/alerting/types.rs`, metric names are the ones registered in the Rust code, and the probe endpoints are the ones in `crates/api-http/src/ops.rs`. Every endpoint, configuration key and metric name below is checked against the code by the test `xtask::release::handbook_names_exist_in_the_code`, and a name that fails the check is deleted from this file rather than kept.

The on-call period lasts 14 calendar days after the cut-over. During it the thresholds in `docs/parity/alert_baseline.toml` use `threshold_on_call`, which is half of `threshold_normal`, and the implementation team stays reachable. There is no Python system to fall back to, so every response below stays inside the Rust system.

Each entry gives the symptom, the first action, when to escalate, what to look at, and the command that verifies the action worked.

## Where to look first

`GET /health/ready` on each instance shows readiness with a list of checks. `GET /health/backlog` (operator access) shows in-flight, admitted and rejected request counters of that instance. `GET /health/shared-status` (operator access) shows whether shared health is enabled, whether Redis is available and which deployments are cooling down. The metrics port exposes the Prometheus metrics named below. The `audit_log` table records every admin action, and a row with `actor_kind = 'master_key'` means break-glass was used and needs an explanation.

## Requests

Symptom. A rise in `litellm_request_failures_total` against `litellm_requests_total`, a slow `litellm_request_duration_seconds` or `litellm_gateway_overhead_seconds`, a slow first token in `litellm_ttft_seconds`, or the `llm_exceptions`, `llm_too_slow`, `llm_requests_hanging` and `cooldown_deployment` alerts.

First action. Find out whether the cause is one upstream or the gateway. `litellm_upstream_failures_total` and `litellm_deployment_cooldowns_total` point to a provider, while a high `litellm_gateway_overhead_seconds` with a healthy upstream points to the gateway or its databases. If one provider family fails, switch that capability off (see "Switching a capability off").

Escalate when the failure ratio stays above the on-call threshold for the baseline window with no single provider to blame, or when overhead grows with the database latency metrics (`litellm_admission_seconds`, `litellm_settlement_seconds`, `litellm_lock_wait_seconds`).

Verify. The failure ratio and the overhead metric return below the threshold, and `GET /health/ready` stays 200.

## Billing

### Uncertain operations, manual verification

Symptom. The `uncertain_backlog` alert, a growing `litellm_billing_operations` for the `uncertain` state, or `litellm_billing_oldest_operation_age_seconds` above the threshold.

First action. List the operations with `GET /admin/v1/billing-operations?state=uncertain`. The list also filters by `org_id`, `request_id`, `from` and `to`. A person with the `billing_admin` role, or a `platform_admin`, compares each one with the provider's own usage evidence for the same operation. Then they decide with `POST /admin/v1/billing-operations/{id}/resolve` (an `Idempotency-Key` header is required), giving either `verified_amount` or `not_executed: true`, and the `evidence`. The decision is written to `billing_resolutions`, and the budget is released by the verified amount. A provider bill alone is evidence of usage, it is not a replacement for the tenant attribution of the local operation.

Escalate when evidence is missing for an operation. Do not assume zero cost, do not release a reservation whose call may have been sent, and keep the operation uncertain.

Verify. `SELECT decision, verified_amount, amount_before, amount_after FROM billing_resolutions WHERE operation_id = '<id>'` returns one row, the operation leaves the `uncertain` list, and an `audit_log` row exists for the resolve.

### One organization with many uncertain operations

Symptom. `503 billing_backlog_exceeded` for one organization on one deployment, with other organizations unaffected.

Explanation. When uncertain operations of one `(organization, deployment)` pass `billing.backlog.org_deployment_threshold` (default 100), each instance blocks admission for only that pair within about 10 seconds. The platform threshold `billing.backlog.platform_deployment_threshold` (default 1000) blocks the whole deployment. This is a safety valve, not a financial limit.

First action. Find the cause on that deployment, often a provider incident or a credential problem, then resolve the uncertain operations as above. The block lifts when the count falls below the threshold.

Verify. `GET /admin/v1/billing-operations?state=uncertain` for that organization shrinks, and a test request is admitted again.

### PostgreSQL failover and the lease TTL

Symptom. Writes fail during a primary failover, `GET /health/ready` goes 503, or requests return errors that name the database.

First action. Failover must go to the synchronous standby that holds every confirmed WAL (design section 13.1). The configured failover budget is `billing.pg_failover_rto` (default 120 seconds), and `billing.lease_ttl` (default 600 seconds) must stay above it, which the server enforces at start. Do not shorten `lease_ttl` during an incident. After the failover, instances reconnect and unfinished operations are taken over by the recovery task.

Escalate when the failover exceeds `billing.pg_failover_rto`, or when no synchronous standby holds the confirmed WAL. Do not promote an asynchronous copy.

Verify. `GET /health/ready` returns 200 on every instance, `litellm_billing_recovery_lag_seconds` falls, and `litellm_billing_oldest_operation_age_seconds` stays below the threshold.

### Missing prices

Symptom. `litellm_price_missing_total` rises (operations settled for the first time with a meter that had no price; each settled at its reservation, WARN `settlement_at_reservation` with `settled_by = price_missing_reserved`), or `litellm_zero_cost_requests_total` rises for a model that should cost money.

First action. Activate or fix the model price version with `POST /admin/v1/catalog-versions/{id}/activate`, or set an override under `/admin/v1/price-overrides`. Usage that settled without a price is repriced by the leader-elected job `price_backfill`, which runs every ten minutes.

Verify. `litellm_price_missing_total` stops rising for new traffic.

## Configuration propagation

Symptom. `litellm_config_snapshot_age_seconds` grows, instances disagree on `litellm_config_snapshot_revision`, `litellm_config_notify_latency_seconds` is high, or `litellm_config_listen_reconnects_total` climbs.

First action. A lost `LISTEN` connection clears caches and the instance refuses new admissions until it has reloaded, so a short burst of reconnects is expected during a database failover. If the revision stays behind on some instances, check their database connectivity first, then restart only those instances.

Escalate when an instance stays not ready for longer than the configured sync deadline.

Verify. `litellm_config_snapshot_revision` is equal on every instance and the snapshot age is small.

## Background jobs

Symptom. A `job_failed` alert, `litellm_job_failures_total` or `litellm_background_loop_failures_total` rising, or `litellm_job_last_success_timestamp_seconds` older than the job interval.

First action. Identify the job from the alert, read the job run record, and look at the leader. Only one instance leads at a time, shown by `litellm_job_leader`. A leader switch is normal after a restart. A job that fails on every run needs a code or data fix, not a restart loop.

Verify. The job's last success timestamp advances and the failure counter stops rising.

## Outbox and destinations

Symptom. `litellm_outbox_depth` or `litellm_event_log_backlog` grows, `litellm_integration_lag_seconds` or `litellm_integration_cursor_lag_seconds` passes the threshold, `litellm_integration_dlq_total` or `litellm_integration_delivery_failures_total` rises, or the `integration_stalled` and `integration_misconfigured` alerts fire.

First action. After a leader change the new leader drains the backlog, so first confirm that a leader exists with `litellm_job_leader`. If the backlog does not fall, check the destination from the alert, fix its configuration or credential, and let delivery retry. Entries in the dead letter queue need a person to decide whether to redrive them.

Escalate when the backlog keeps growing for longer than a leader failover should take to drain.

Verify. `litellm_outbox_depth` and the cursor lag fall, and no new dead letter rows appear.

## Authorization and MCP

Symptom. `litellm_request_control_rejected_total` rises for one control, or alerts for license state (`license_expiring`, `license_grace`, `license_over_limit`, `license_lapsed`, `license_clock_rollback`, `license_feature_blocked`), `scim_change_guard_tripped`, `break_glass_used`, or the MCP alerts `mcp_tool_description_blocked` and `mcp_pinned_tools_changed`.

First action. A rise in one rejected control usually follows a policy or budget change, so check the last audit rows. A license alert needs a new license file from the project owner, imported through `/admin/v1/licenses`. `break_glass_used` means the `master_key` was used, so find out who used it and why, and rotate it if the use was not planned. For MCP, read `litellm_mcp_tool_calls_total`, `litellm_mcp_upstream_latency_seconds`, `litellm_mcp_sessions_active`, `litellm_mcp_stream_handoffs_total`, `litellm_mcp_replay_gap_total` and `litellm_mcp_oauth_refresh_total`, together with the MCP alerts and the audit log.

Verify. The rejected counter stops rising, the license state is back to valid, and the next audit rows show only expected actors.

## Redis loss

Redis holds no financial fact. If all of it is lost, rate limit windows and concurrency permits restart from zero, so limits may be briefly looser and the alert tells you so. Cooldowns and affinity rebuild, caches start cold, admin sessions end and people sign in again, MCP session metadata and event caches are gone so clients rebuild their sessions and `Last-Event-ID` resume does not work, and MCP server push messages are lost while cross-instance forwarding is down. Ledger and budgets are not affected.

First action. Restore Redis and confirm the instances reconnect. Tell MCP users to reconnect.

Verify. `GET /health/shared-status` shows `redis_available` true, and `GET /health/ready` is 200.

## KEK rotation

Rotate the key encryption key only when every instance has already loaded the new key. A rotation that starts earlier leaves some instances unable to unwrap credentials. The `kek_rotation_blocked` alert means the rotation found a reason to stop. The `kek_state` table holds the active and the target key ids. A lost KEK with no backup makes the credentials, stored Responses bodies and caches it wrapped unrecoverable (credentials must be entered again and Responses are treated as expired), and the ledger is not affected.

Verify. Every instance is ready with the new key id loaded, `kek_state` shows the target as active, and an `audit_log` row records the rotation.

## Switching a capability off

Use this when one new capability (a provider family, an endpoint family, smart routing, guardrails) misbehaves and the rest is healthy.

1. Change the capability's switch in the bootstrap configuration and validate the file with `litellm-server check-config <file>`. Expected result is exit code 0.
2. Roll the change out by restarting the instances one at a time, draining each first (see "Draining an instance"). The bootstrap configuration is read at start, in the `bootstrap_config` startup step.
3. Verify. Requests for that capability are refused with the documented error and other capabilities are unaffected. The change appears in `audit_log`. Switching guardrails off while a policy requires a guardrail refuses that policy's requests with 503 `policy_unresolvable`; detach the policy first if its traffic has to flow without the guardrail.

## Reverting a price catalog change

Catalog versions are versioned and audited. No other configuration revert route exists yet, so a bad bootstrap configuration is fixed in the file and rolled out as described above.

1. Find the last known good catalog version with `GET /admin/v1/catalog-versions`.
2. Revert with `POST /admin/v1/catalog-versions/{id}/rollback`.
3. Verify. `GET /health/ready` is 200 on every instance and an `audit_log` row records the rollback.

## Draining an instance

Before stopping an instance for a deploy or a restart, call `GET /health/drain` with operator access or the `x-drain-token` header. The instance stops taking new inference work and waits for work in flight. The expected response is `{"status": "drained", "drained_requests": <n>}`. A `timeout` status reports `remaining_requests`, so wait or find the stuck request before stopping. Plain streams finish within `shutdown_grace` (default 30 seconds), WebSocket connections are settled when they disconnect, and background Responses that are still running when the grace ends are cancelled and settled as partial evidence with the reason `gateway_shutdown`.

Verify. `GET /health/backlog` shows zero in-flight requests before the stop, and the other instances stay ready.
