//! The ledger transaction and configuration propagation families (design §8.9): none of them
//! carries a label, so no tenant or request string can become a label value.

use std::time::Duration;

use litellm_ports::telemetry::PlatformMetrics;
use prometheus::{Counter, Gauge, Histogram, HistogramOpts, Opts, Registry};
use rust_decimal::prelude::ToPrimitive;

use crate::metrics::MetricsRegistry;
use crate::service::plain_counter;

const LEDGER_BUCKETS: [f64; 12] = [
    0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5,
];
const PROPAGATION_BUCKETS: [f64; 12] = [
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
];

fn plain_histogram(
    registry: &Registry,
    name: &str,
    help: &str,
    buckets: &[f64],
) -> Result<Histogram, prometheus::Error> {
    let histogram = Histogram::with_opts(HistogramOpts::new(name, help).buckets(buckets.to_vec()))?;
    registry.register(Box::new(histogram.clone()))?;
    Ok(histogram)
}

pub(crate) struct PlatformFamilies {
    outbox_depth: Gauge,
    price_missing: Counter,
    admission: Histogram,
    settlement: Histogram,
    lock_wait: Histogram,
    config_notify_latency: Histogram,
    config_listen_reconnects: Counter,
}

impl PlatformFamilies {
    pub(crate) fn new(registry: &Registry) -> Result<PlatformFamilies, prometheus::Error> {
        let outbox_depth = Gauge::with_opts(Opts::new(
            "litellm_outbox_depth",
            "Events in the outbox that the sequencer has not moved to the event log yet.",
        ))?;
        registry.register(Box::new(outbox_depth.clone()))?;
        Ok(PlatformFamilies {
            outbox_depth,
            price_missing: plain_counter(
                registry,
                "litellm_price_missing_total",
                "Operations settled for the first time with a meter that had no price, at their reservation.",
            )?,
            admission: plain_histogram(
                registry,
                "litellm_admission_seconds",
                "Time of the admission transaction of the ledger.",
                &LEDGER_BUCKETS,
            )?,
            settlement: plain_histogram(
                registry,
                "litellm_settlement_seconds",
                "Time of the settlement transaction of the ledger.",
                &LEDGER_BUCKETS,
            )?,
            lock_wait: plain_histogram(
                registry,
                "litellm_lock_wait_seconds",
                "Time a ledger transaction waited for the row locks of its budget accounts.",
                &LEDGER_BUCKETS,
            )?,
            config_notify_latency: plain_histogram(
                registry,
                "litellm_config_notify_latency_seconds",
                "Time from a configuration revision being written to its notification reaching \
                 this instance.",
                &PROPAGATION_BUCKETS,
            )?,
            config_listen_reconnects: plain_counter(
                registry,
                "litellm_config_listen_reconnects_total",
                "Times the configuration LISTEN session was established again after a loss.",
            )?,
        })
    }

    pub(crate) fn set_outbox_depth(&self, depth: u64) {
        self.outbox_depth.set(depth.to_f64().unwrap_or(f64::MAX));
    }
}

impl PlatformMetrics for MetricsRegistry {
    fn price_missing(&self, count: u64) {
        self.platform
            .price_missing
            .inc_by(count.to_f64().unwrap_or(0.0));
    }

    fn admission_took(&self, took: Duration) {
        self.platform.admission.observe(took.as_secs_f64());
    }

    fn settlement_took(&self, took: Duration) {
        self.platform.settlement.observe(took.as_secs_f64());
    }

    fn lock_wait(&self, took: Duration) {
        self.platform.lock_wait.observe(took.as_secs_f64());
    }

    fn config_notify_latency(&self, took: Duration) {
        self.platform
            .config_notify_latency
            .observe(took.as_secs_f64());
    }

    fn config_listen_reconnect(&self) {
        self.platform.config_listen_reconnects.inc();
    }
}
