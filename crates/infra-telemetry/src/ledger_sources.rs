//! Gauges of the billing ledger and the event pipeline (design §8.9), read at scrape time and
//! reused for [`LEDGER_TTL`]. Every label value comes from a closed set: the open ledger states
//! and the destination kinds the gateway ships. A value the database holds outside those sets is
//! dropped, never exported, so no tenant string reaches a label.

use std::str::FromStr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_domain::integrations::IntegrationKind;
use litellm_ports::telemetry::{GaugeSample, LedgerSnapshot, LedgerStats, ScrapeSource};
use rust_decimal::prelude::ToPrimitive;

/// How long one reading of the ledger is reused before the next scrape reads it again.
pub const LEDGER_TTL: Duration = Duration::from_secs(60);

const OPEN_STATES: [&str; 4] = ["reserved", "dispatched", "async_pending", "uncertain"];

/// `litellm_billing_operations`, `litellm_billing_oldest_operation_age_seconds`,
/// `litellm_billing_recovery_lag_seconds`, `litellm_event_log_backlog` and
/// `litellm_integration_cursor_lag_seconds`. A reading that fails leaves the source out of that
/// scrape: the error goes to the log, and no sample, stale or partial, is exported.
pub struct LedgerSource {
    stats: Arc<dyn LedgerStats>,
    ttl: Duration,
    cached: Mutex<Option<(Instant, Arc<LedgerSnapshot>)>>,
}

impl LedgerSource {
    pub fn new(stats: Arc<dyn LedgerStats>, ttl: Duration) -> LedgerSource {
        LedgerSource {
            stats,
            ttl,
            cached: Mutex::new(None),
        }
    }

    async fn reading(&self) -> Option<Arc<LedgerSnapshot>> {
        let cached = self
            .cached
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        if let Some((read_at, snapshot)) = cached
            && read_at.elapsed() < self.ttl
        {
            return Some(snapshot);
        }
        match self.stats.snapshot().await {
            Ok(snapshot) => {
                let snapshot = Arc::new(snapshot);
                *self.cached.lock().unwrap_or_else(PoisonError::into_inner) =
                    Some((Instant::now(), Arc::clone(&snapshot)));
                Some(snapshot)
            }
            Err(error) => {
                *self.cached.lock().unwrap_or_else(PoisonError::into_inner) = None;
                tracing::warn!(%error, "ledger_scrape_failed");
                None
            }
        }
    }
}

fn gauge(name: &'static str, value: f64) -> GaugeSample {
    GaugeSample {
        name,
        labels: Vec::new(),
        value,
    }
}

fn labelled(
    name: &'static str,
    label: &'static str,
    value: impl Into<String>,
    sample: f64,
) -> GaugeSample {
    GaugeSample {
        name,
        labels: vec![(label, value.into())],
        value: sample,
    }
}

fn operation_samples(snapshot: &LedgerSnapshot) -> impl Iterator<Item = GaugeSample> + '_ {
    OPEN_STATES.into_iter().flat_map(|state| {
        let row = snapshot.operations.iter().find(|row| row.state == state);
        let count = row.map_or(0.0, |row| row.count.to_f64().unwrap_or(f64::MAX));
        let age = row.and_then(|row| row.oldest_age_seconds).unwrap_or(0.0);
        [
            labelled("litellm_billing_operations", "state", state, count),
            labelled(
                "litellm_billing_oldest_operation_age_seconds",
                "state",
                state,
                age.max(0.0),
            ),
        ]
    })
}

fn cursor_lag_samples(snapshot: &LedgerSnapshot) -> Vec<GaugeSample> {
    let mut lag: Vec<(&'static str, f64)> = Vec::new();
    for row in &snapshot.cursor_lag {
        let Ok(kind) = IntegrationKind::from_str(&row.kind) else {
            continue;
        };
        match lag.iter_mut().find(|(known, _)| *known == kind.id()) {
            Some((_, seconds)) => *seconds = seconds.max(row.seconds),
            None => lag.push((kind.id(), row.seconds)),
        }
    }
    lag.into_iter()
        .map(|(kind, seconds)| {
            labelled(
                "litellm_integration_cursor_lag_seconds",
                "integration_kind",
                kind,
                seconds.max(0.0),
            )
        })
        .collect()
}

impl ScrapeSource for LedgerSource {
    fn collect(&self) -> BoxFuture<'_, Vec<GaugeSample>> {
        Box::pin(async move {
            let Some(snapshot) = self.reading().await else {
                return Vec::new();
            };
            let mut samples: Vec<GaugeSample> = operation_samples(&snapshot).collect();
            samples.push(gauge(
                "litellm_billing_recovery_lag_seconds",
                snapshot.recovery_lag_seconds.max(0.0),
            ));
            samples.push(gauge(
                "litellm_event_log_backlog",
                snapshot.event_log_backlog.to_f64().unwrap_or(f64::MAX),
            ));
            samples.extend(cursor_lag_samples(&snapshot));
            samples
        })
    }
}
