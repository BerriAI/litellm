//! Controlled integrations while the license does not cover them (design §8.17.13, plan D17):
//! the event log keeps filling whatever the license says, an unlicensed destination is parked
//! on its cursor without failures or dead letters, the hourly sweeper gives up on the oldest
//! events once the deferral limits are exceeded, and a reload that restores the license puts
//! the parked destinations back in line.

use std::sync::Arc;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::alerting::AlertType;
use litellm_domain::integrations::binding::scope_owner;
use litellm_domain::integrations::{IntegrationKind, IntegrationScope};
use litellm_ports::alerting::{OpsAlert, OpsAlertWriter};
use litellm_ports::clock::Clock;
use litellm_ports::integration::{
    CursorError, CursorRepo, DeferredBacklogRepo, DeferredEviction, DeferredLimits,
    DeliveryEntitlement,
};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::telemetry::ServiceMetrics;
use serde_json::json;

use crate::jobs::{Job, Schedule};

const ENTITLEMENT_SWEEPER: JobName = JobName("entitlement_sweeper");

const SWEEP_EVERY: Duration = Duration::from_secs(3600);

/// How long an unlicensed destination waits before it is looked at again.
pub const DEFERRED_RECHECK: Duration = Duration::from_secs(30);

/// The gate key of a destination: its organization, or `global` for a platform destination.
pub(super) fn scope_key(scope: &IntegrationScope) -> String {
    scope_owner(scope).map_or_else(|| "global".to_owned(), |org| org.to_string())
}

/// Whether `kind` may deliver now. Core kinds never reach the gate.
pub(super) fn permits(gate: &dyn DeliveryEntitlement, kind: IntegrationKind, key: &str) -> bool {
    kind.feature_of()
        .is_none_or(|feature| gate.entitled(feature, key))
}

/// When an unlicensed destination is due again.
pub(super) fn recheck_at(now: Timestamp) -> Timestamp {
    now.checked_add(DEFERRED_RECHECK).unwrap_or(Timestamp::MAX)
}

/// Runs hourly on the instance leading it (admin roles only).
pub struct EntitlementSweeper<R> {
    repo: R,
    ops: Arc<dyn OpsAlertWriter>,
    metrics: Arc<dyn ServiceMetrics>,
    clock: Arc<dyn Clock>,
    limits: DeferredLimits,
}

impl<R: DeferredBacklogRepo> EntitlementSweeper<R> {
    /// `limits` is `[integrations] deferred_retention` and `deferred_capacity`.
    pub fn new(
        repo: R,
        ops: Arc<dyn OpsAlertWriter>,
        metrics: Arc<dyn ServiceMetrics>,
        clock: Arc<dyn Clock>,
        limits: DeferredLimits,
    ) -> Self {
        Self {
            repo,
            ops,
            metrics,
            clock,
            limits,
        }
    }

    async fn report(&self, eviction: &DeferredEviction) {
        let kind = eviction.kind.id();
        self.metrics.license_deferred_events(kind, eviction.events);
        tracing::warn!(
            event = "deferred_events_evicted",
            integration = %eviction.integration_id,
            kind,
            from_seq = eviction.from_seq,
            to_seq = eviction.to_seq,
            events = eviction.events
        );
        let alert = OpsAlert {
            alert_type: AlertType::LicenseFeatureBlocked,
            level: AlertType::LicenseFeatureBlocked.default_level(),
            org: eviction.org,
            summary: format!(
                "integration {} ({kind}) is not licensed and dropped the oldest deferred events",
                eviction.integration_id
            ),
            detail: json!({
                "integration_id": eviction.integration_id.to_string(),
                "kind": kind,
                "from_seq": eviction.from_seq,
                "to_seq": eviction.to_seq,
                "events": eviction.events,
            }),
        };
        if let Err(error) = self.ops.emit(&alert).await {
            tracing::warn!(integration = %eviction.integration_id, %error, "deferred eviction alert was not written");
        }
    }
}

impl<R: DeferredBacklogRepo> Job for EntitlementSweeper<R> {
    fn name(&self) -> JobName {
        ENTITLEMENT_SWEEPER
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(SWEEP_EVERY)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let evictions = self
            .repo
            .evict(lease, self.clock.now(), self.limits)
            .await?;
        for eviction in &evictions {
            self.report(eviction).await;
        }
        Ok(())
    }
}

/// Called after a configuration reload: puts the parked destinations whose feature the license
/// covers again back in line, due now. Parked destinations of kinds that are still unlicensed
/// stay parked. Returns how many destinations moved.
pub async fn resume_entitled<C: CursorRepo>(
    cursors: &C,
    gate: &dyn DeliveryEntitlement,
    now: Timestamp,
) -> Result<u64, CursorError> {
    let kinds: Vec<IntegrationKind> = IntegrationKind::CONTROLLED
        .into_iter()
        .filter(|kind| permits(gate, *kind, "reload"))
        .collect();
    if kinds.is_empty() {
        return Ok(0);
    }
    cursors.resume_deferred(&kinds, now).await
}
