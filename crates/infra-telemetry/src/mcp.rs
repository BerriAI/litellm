//! The MCP gateway and sandbox families (design §8.10.18, §8.9): labels are a server name (a
//! global server's, or `org_private`) and closed sets, so no tenant string becomes a label value.

use std::time::Duration;

use litellm_ports::telemetry::McpMetrics;
use prometheus::{CounterVec, Gauge, GaugeVec, HistogramOpts, HistogramVec, Opts, Registry};
use rust_decimal::prelude::ToPrimitive;

use crate::metrics::MetricsRegistry;

const LATENCY_BUCKETS: [f64; 12] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
];

pub(crate) struct McpFamilies {
    tool_calls: CounterVec,
    upstream_latency: HistogramVec,
    sessions_active: Gauge,
    stream_handoffs: prometheus::Counter,
    replay_gaps: prometheus::Counter,
    oauth_refreshes: CounterVec,
    sandbox_instances: GaugeVec,
}

fn register<C: prometheus::core::Collector + Clone + 'static>(
    registry: &Registry,
    collector: C,
) -> Result<C, prometheus::Error> {
    registry.register(Box::new(collector.clone()))?;
    Ok(collector)
}

impl McpFamilies {
    pub(crate) fn new(registry: &Registry) -> Result<McpFamilies, prometheus::Error> {
        Ok(McpFamilies {
            tool_calls: register(
                registry,
                CounterVec::new(
                    Opts::new(
                        "litellm_mcp_tool_calls_total",
                        "Tool calls by server and the outcome the model sees.",
                    ),
                    &["server", "outcome"],
                )?,
            )?,
            upstream_latency: register(
                registry,
                HistogramVec::new(
                    HistogramOpts::new(
                        "litellm_mcp_upstream_latency_seconds",
                        "Time a tool call spent with its upstream server.",
                    )
                    .buckets(LATENCY_BUCKETS.to_vec()),
                    &["server"],
                )?,
            )?,
            sessions_active: register(
                registry,
                Gauge::with_opts(Opts::new(
                    "litellm_mcp_sessions_active",
                    "Downstream MCP sessions this instance has opened and not yet closed.",
                ))?,
            )?,
            stream_handoffs: register(
                registry,
                prometheus::Counter::with_opts(Opts::new(
                    "litellm_mcp_stream_handoffs_total",
                    "Server-to-client streams that moved to another instance.",
                ))?,
            )?,
            replay_gaps: register(
                registry,
                prometheus::Counter::with_opts(Opts::new(
                    "litellm_mcp_replay_gap_total",
                    "Replays that could not return the events a client missed.",
                ))?,
            )?,
            oauth_refreshes: register(
                registry,
                CounterVec::new(
                    Opts::new(
                        "litellm_mcp_oauth_refresh_total",
                        "Upstream OAuth token refreshes by result.",
                    ),
                    &["result"],
                )?,
            )?,
            sandbox_instances: register(
                registry,
                GaugeVec::new(
                    Opts::new(
                        "litellm_sandbox_instances",
                        "Sandbox instances the runner reports, by state.",
                    ),
                    &["state"],
                )?,
            )?,
        })
    }
}

impl McpMetrics for MetricsRegistry {
    fn tool_call(&self, server: &str, outcome: &'static str) {
        self.mcp
            .tool_calls
            .with_label_values(&[server, outcome])
            .inc();
    }

    fn upstream_latency(&self, server: &str, took: Duration) {
        self.mcp
            .upstream_latency
            .with_label_values(&[server])
            .observe(took.as_secs_f64());
    }

    fn session_opened(&self) {
        self.mcp.sessions_active.inc();
    }

    fn session_closed(&self) {
        self.mcp.sessions_active.dec();
    }

    fn stream_handoff(&self) {
        self.mcp.stream_handoffs.inc();
    }

    fn replay_gap(&self) {
        self.mcp.replay_gaps.inc();
    }

    fn oauth_refresh(&self, result: &'static str) {
        self.mcp.oauth_refreshes.with_label_values(&[result]).inc();
    }

    fn sandbox_instances(&self, state: &'static str, count: u64) {
        self.mcp
            .sandbox_instances
            .with_label_values(&[state])
            .set(count.to_f64().unwrap_or(f64::MAX));
    }
}
