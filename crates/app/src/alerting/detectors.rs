//! The data-plane detectors (design §8.22.2): outage, region outage, slow request and hanging
//! request alerts. The first three read the per-minute window counters the data plane feeds;
//! hanging requests are read from `billing_operations`, the truth about what is in flight. Each
//! runs on the instance leading its job and alerts through the ops writer, whose dedup key
//! (type, subject and the type's dedup window) keeps one alert per subject and window.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use litellm_domain::alerting::{AlertType, Level, Tier, hanging_cutoff, outage_tier};
use litellm_ports::alerting::{
    AlertWindows, HangingRepo, OpsAlert, OpsAlertWriter, WindowCell, WindowKind,
};
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use serde_json::json;

use crate::config::SnapshotHandle;
use crate::jobs::{Job, Schedule};

pub const OUTAGE_JOB: JobName = JobName("alert_detector_outage");
pub const SLOW_JOB: JobName = JobName("alert_detector_slow");
pub const HANGING_JOB: JobName = JobName("alert_detector_hanging");

const HANGING_BATCH: usize = 500;

/// Periods and thresholds of the detectors; the defaults are the designed ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DetectorSettings {
    pub outage_every: Duration,
    pub slow_every: Duration,
    pub hanging_every: Duration,
    pub hanging_after: Duration,
}

impl Default for DetectorSettings {
    fn default() -> DetectorSettings {
        DetectorSettings {
            outage_every: Duration::from_secs(15),
            slow_every: Duration::from_secs(60),
            hanging_every: Duration::from_secs(30),
            hanging_after: Duration::from_secs(300),
        }
    }
}

fn minute_of(clock: &dyn Clock) -> i64 {
    clock.now().as_second().div_euclid(60)
}

fn deployments(snapshot: &SnapshotHandle) -> Vec<DeploymentRow> {
    let snapshot = snapshot.load();
    snapshot
        .global
        .deployments
        .iter()
        .chain(snapshot.orgs.values().flat_map(|org| &org.deployments))
        .cloned()
        .collect()
}

fn total(cells: &[(i64, WindowCell)]) -> u64 {
    cells
        .iter()
        .fold(0u64, |sum, (_, cell)| sum.saturating_add(cell.count))
}

fn tier_level(tier: Tier) -> Level {
    match tier {
        Tier::Minor => Level::Medium,
        Tier::Major => Level::High,
    }
}

fn tier_name(tier: Tier) -> &'static str {
    match tier {
        Tier::Minor => "minor",
        Tier::Major => "major",
    }
}

pub(super) async fn emit(ops: &dyn OpsAlertWriter, alert: OpsAlert) {
    if let Err(error) = ops.emit(&alert).await {
        tracing::warn!(%error, alert_type = alert.alert_type.name(), "detector alert was not written");
    }
}

/// `outage_alerts` and `region_outage_alerts`: errors of the last 60 seconds, 5 is a minor and
/// 10 a major outage.
pub struct OutageDetector {
    windows: Arc<dyn AlertWindows>,
    snapshot: SnapshotHandle,
    ops: Arc<dyn OpsAlertWriter>,
    clock: Arc<dyn Clock>,
    every: Duration,
}

impl OutageDetector {
    pub fn new(
        windows: Arc<dyn AlertWindows>,
        snapshot: SnapshotHandle,
        ops: Arc<dyn OpsAlertWriter>,
        clock: Arc<dyn Clock>,
        settings: &DetectorSettings,
    ) -> OutageDetector {
        OutageDetector {
            windows,
            snapshot,
            ops,
            clock,
            every: settings.outage_every,
        }
    }

    async fn recent(&self, kind: WindowKind, subject: &str) -> Vec<(i64, WindowCell)> {
        let now = minute_of(self.clock.as_ref());
        match self.windows.read(kind, subject, now - 1, now).await {
            Ok(cells) => cells,
            Err(error) => {
                tracing::warn!(%error, subject, "outage window could not be read");
                Vec::new()
            }
        }
    }

    pub async fn detect(&self) {
        let rows = deployments(&self.snapshot);
        let mut regions: BTreeMap<String, Vec<(String, u64)>> = BTreeMap::new();
        for row in &rows {
            let subject = row.id.to_string();
            let count = total(&self.recent(WindowKind::Err5xx, &subject).await);
            if let Some(tier) = u32::try_from(count).ok().and_then(outage_tier) {
                emit(
                    self.ops.as_ref(),
                    OpsAlert {
                        alert_type: AlertType::OutageAlerts,
                        level: tier_level(tier),
                        org: row.owner_org,
                        summary: format!("deployment {subject} {} outage", tier_name(tier)),
                        detail: json!({
                            "deployment": subject,
                            "provider": row.provider,
                            "errors": count,
                        }),
                    },
                )
                .await;
            }
            if let Some(region) = &row.region {
                regions
                    .entry(format!("{}:{region}", row.provider))
                    .or_default()
                    .push((subject, count));
            }
        }
        for (subject, members) in regions {
            let count = total(&self.recent(WindowKind::RegionErr, &subject).await);
            let Some(tier) = u32::try_from(count).ok().and_then(outage_tier) else {
                continue;
            };
            let affected: Vec<&str> = members
                .iter()
                .filter(|(_, errors)| *errors > 0)
                .map(|(id, _)| id.as_str())
                .collect();
            emit(
                self.ops.as_ref(),
                OpsAlert {
                    alert_type: AlertType::RegionOutageAlerts,
                    level: tier_level(tier),
                    org: None,
                    summary: format!("region {subject} {} outage", tier_name(tier)),
                    detail: json!({ "region": subject, "errors": count, "deployments": affected }),
                },
            )
            .await;
        }
    }
}

impl Job for OutageDetector {
    fn name(&self) -> JobName {
        OUTAGE_JOB
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(self.every)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        self.detect().await;
        Ok(())
    }
}

/// `llm_too_slow`: one alert per deployment and minute that counted slow attempts.
pub struct SlowDetector {
    windows: Arc<dyn AlertWindows>,
    snapshot: SnapshotHandle,
    ops: Arc<dyn OpsAlertWriter>,
    clock: Arc<dyn Clock>,
    every: Duration,
}

impl SlowDetector {
    pub fn new(
        windows: Arc<dyn AlertWindows>,
        snapshot: SnapshotHandle,
        ops: Arc<dyn OpsAlertWriter>,
        clock: Arc<dyn Clock>,
        settings: &DetectorSettings,
    ) -> SlowDetector {
        SlowDetector {
            windows,
            snapshot,
            ops,
            clock,
            every: settings.slow_every,
        }
    }

    pub async fn detect(&self) {
        let closed = minute_of(self.clock.as_ref()) - 1;
        for row in deployments(&self.snapshot) {
            let subject = row.id.to_string();
            let cells = match self
                .windows
                .read(WindowKind::Slow, &subject, closed, closed)
                .await
            {
                Ok(cells) => cells,
                Err(error) => {
                    tracing::warn!(%error, subject, "slow window could not be read");
                    continue;
                }
            };
            let count = total(&cells);
            if count == 0 {
                continue;
            }
            let slowest = cells.iter().map(|(_, cell)| cell.max).max().unwrap_or(0);
            emit(
                self.ops.as_ref(),
                OpsAlert {
                    alert_type: AlertType::LlmTooSlow,
                    level: Level::Low,
                    org: row.owner_org,
                    summary: format!("deployment {subject} slow requests, minute {closed}"),
                    detail: json!({
                        "deployment": subject,
                        "provider": row.provider,
                        "slow_requests": count,
                        "max_ms": slowest,
                    }),
                },
            )
            .await;
        }
    }
}

impl Job for SlowDetector {
    fn name(&self) -> JobName {
        SLOW_JOB
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(self.every)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        self.detect().await;
        Ok(())
    }
}

/// `llm_requests_hanging`: one alert for each operation still dispatched after the threshold.
pub struct HangingDetector<R> {
    repo: R,
    ops: Arc<dyn OpsAlertWriter>,
    clock: Arc<dyn Clock>,
    every: Duration,
    after: Duration,
}

impl<R: HangingRepo> HangingDetector<R> {
    pub fn new(
        repo: R,
        ops: Arc<dyn OpsAlertWriter>,
        clock: Arc<dyn Clock>,
        settings: &DetectorSettings,
    ) -> HangingDetector<R> {
        HangingDetector {
            repo,
            ops,
            clock,
            every: settings.hanging_every,
            after: settings.hanging_after,
        }
    }

    pub async fn detect(&self) -> Result<(), JobError> {
        let cutoff = hanging_cutoff(self.clock.now(), self.after);
        let hanging = self
            .repo
            .hanging(cutoff, HANGING_BATCH)
            .await
            .map_err(|error| JobError::Job(error.to_string()))?;
        for op in hanging {
            emit(
                self.ops.as_ref(),
                OpsAlert {
                    alert_type: AlertType::LlmRequestsHanging,
                    level: Level::Medium,
                    org: Some(op.org),
                    summary: format!("operation {} is hanging", op.operation),
                    detail: json!({
                        "operation": op.operation.to_string(),
                        "deployment": op.deployment.map(|d| d.to_string()),
                        "request_id": op.request_id,
                        "dispatched_at": op.dispatched_at.to_string(),
                    }),
                },
            )
            .await;
        }
        Ok(())
    }
}

impl<R: HangingRepo> Job for HangingDetector<R> {
    fn name(&self) -> JobName {
        HANGING_JOB
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(self.every)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        self.detect().await
    }
}
