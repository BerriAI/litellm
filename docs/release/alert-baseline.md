# Alert baseline

The baseline is `docs/parity/alert_baseline.toml`, one `[[rule]]` per alert of design section 8.9. This page is the human reading of it. The tests `release::baseline::*` keep the two honest: every metric of the file is in the code and every `startup` metric is in the scrape of a fresh server, every one of the six categories of section 8.9 has a rule, and no on-call threshold is looser than its normal value.

## How a rule reads

Every rule alerts when the compared value is above its threshold. `threshold_normal` is the threshold of normal operation. `threshold_on_call` is the threshold during the 14 calendar days after the cut-over (decision OD-8) and is half of the normal value. Ratios are 0 to 1, times are seconds, counts are per `window`. For a timestamp metric the compared value is now minus the metric.

`exposure` is `startup` when a fresh server with no traffic already exposes the metric. It is `on_first_event` for a labelled family or a per-destination reading: the Prometheus client leaves a family out of the scrape until it has a series, so these metrics are absent until their first event. An alert on such a metric must treat an absent series as zero, never as a fault of the scrape. The first response of every rule is the entry of the same category in `docs/release/oncall-handbook.md`.

## Rules

| Rule | Category | Metric | Exposure | Normal | On call | Window | Severity |
|---|---|---|---|---|---|---|---|
| `request_failure_ratio` | request | `litellm_request_failures_total` | on_first_event | 0.02 | 0.01 | 5m | high |
| `upstream_failure_ratio` | request | `litellm_upstream_failures_total` | on_first_event | 0.05 | 0.025 | 5m | medium |
| `gateway_overhead_p99` | request | `litellm_gateway_overhead_seconds` | on_first_event | 0.1 | 0.05 | 5m | medium |
| `uncertain_operations` | billing | `litellm_billing_operations` | startup | 20 | 10 | 5m | high |
| `oldest_uncertain_operation_age` | billing | `litellm_billing_oldest_operation_age_seconds` | startup | 600 | 300 | 5m | high |
| `billing_recovery_lag` | billing | `litellm_billing_recovery_lag_seconds` | startup | 120 | 60 | 5m | high |
| `price_missing_events` | billing | `litellm_price_missing_total` | startup | 10 | 5 | 15m | medium |
| `admission_p99` | billing | `litellm_admission_seconds` | startup | 0.05 | 0.025 | 5m | medium |
| `lock_wait_p99` | billing | `litellm_lock_wait_seconds` | startup | 0.1 | 0.05 | 5m | medium |
| `config_snapshot_age` | config_propagation | `litellm_config_snapshot_age_seconds` | startup | 90 | 45 | 5m | high |
| `config_notify_latency` | config_propagation | `litellm_config_notify_latency_seconds` | startup | 5 | 2.5 | 5m | medium |
| `config_listen_reconnects` | config_propagation | `litellm_config_listen_reconnects_total` | startup | 4 | 2 | 15m | medium |
| `job_failures` | background_jobs | `litellm_job_failures_total` | startup | 4 | 2 | 15m | high |
| `background_loop_failures` | background_jobs | `litellm_background_loop_failures_total` | on_first_event | 4 | 2 | 15m | high |
| `job_success_age` | background_jobs | `litellm_job_last_success_timestamp_seconds` | startup | 900 | 450 | 5m | medium |
| `outbox_depth` | outbox_destinations | `litellm_outbox_depth` | startup | 150000 | 75000 | 5m | high |
| `event_log_backlog` | outbox_destinations | `litellm_event_log_backlog` | startup | 150000 | 75000 | 5m | high |
| `integration_lag` | outbox_destinations | `litellm_integration_lag_seconds` | on_first_event | 60 | 30 | 5m | medium |
| `integration_cursor_lag` | outbox_destinations | `litellm_integration_cursor_lag_seconds` | on_first_event | 60 | 30 | 5m | medium |
| `integration_dead_letters` | outbox_destinations | `litellm_integration_dlq_total` | on_first_event | 10 | 5 | 15m | medium |
| `request_log_dropped` | outbox_destinations | `litellm_request_log_dropped_total` | on_first_event | 10 | 5 | 15m | medium |
| `request_controls_rejected` | authz_mcp | `litellm_request_control_rejected_total` | on_first_event | 100 | 50 | 5m | medium |
| `continuity_provenance_invalid` | authz_mcp | `litellm_continuity_provenance_invalid_total` | on_first_event | 4 | 2 | 15m | high |

## Categories and the first response

| Category (section 8.9) | Handbook entry for the first response |
|---|---|
| `request` | Requests |
| `billing` | Billing |
| `config_propagation` | Configuration propagation |
| `background_jobs` | Background jobs |
| `outbox_destinations` | Outbox and destinations (the request log drop counter is in this category: a dropped log record never changes what was billed) |
| `authz_mcp` | Authorization and MCP |

## Metric names

`litellm_request_log_dropped_total{reason}` is the name of design section 8.26.3 and the name the code emits (`crates/infra-telemetry/src/service.rs`). The Rust method behind it, `request_log_dropped`, is only a function name.
