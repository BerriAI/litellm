//! The spend and report detectors (design §8.22.2): per-user thresholds and anomalies, weekly and
//! monthly spend reports, the fallback report, deprecation warnings, the projected budget limit
//! and the `failed_tracking_spend` sources. Each is a job on the instance leading it; alerts go
//! through the ops writer, whose dedup key (type, summary and the type's window) keeps one alert
//! per subject and period, so a rerun after a failover repeats nothing.

use std::sync::Arc;
use std::time::Duration;

use jiff::civil::{Date, Time, Weekday};
use jiff::{Span, Timestamp, tz::TimeZone};
use litellm_domain::alerting::{
    AlertType, Level, deprecation_tier, projected_limit_exceeded, spend_anomaly,
};
use litellm_ports::alerting::{
    DeploymentDay, OpsAlert, OpsAlertWriter, RankBy, SpendAlertSource, SpendRank,
};
use litellm_ports::clock::Clock;
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::detectors::emit;
use crate::config::SnapshotHandle;
use crate::jobs::{Job, Schedule};

pub const USER_SPEND_JOB: JobName = JobName("alert_detector_user_spend");
pub const REPORTS_JOB: JobName = JobName("alert_detector_reports");
pub const FALLBACK_JOB: JobName = JobName("alert_detector_fallback_report");
pub const DAILY_REPORT_JOB: JobName = JobName("alert_detector_daily_report");
pub const DEPRECATION_JOB: JobName = JobName("alert_detector_deprecation");
pub const PROJECTION_JOB: JobName = JobName("alert_detector_projected_limit");
pub const TRACKING_JOB: JobName = JobName("alert_detector_failed_tracking");

const RANK_ALL: usize = 10_000;
/// The `daily_reports` window (design §8.22.2): twelve hours, the cadence of the job.
const DAILY_REPORT_WINDOW: Duration = Duration::from_secs(12 * 3600);

/// Thresholds and times of the spend detectors; the defaults are the designed ones. A user
/// threshold left `None` switches that rule off.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpendSettings {
    pub daily_user_threshold: Option<Decimal>,
    pub monthly_user_threshold: Option<Decimal>,
    pub anomaly_multiplier: Decimal,
    pub anomaly_baseline_days: u32,
    pub anomaly_min_spend: Decimal,
    pub user_every: Duration,
    pub report_top: usize,
    pub weekly_report_day: Weekday,
    pub reports_at: Time,
    pub daily_report_every: Duration,
    pub daily_report_top: usize,
    pub fallback_report_at: Time,
    pub deprecation_at: Time,
    pub projection_at: Time,
    pub tracking_every: Duration,
}

impl Default for SpendSettings {
    fn default() -> SpendSettings {
        SpendSettings {
            daily_user_threshold: None,
            monthly_user_threshold: None,
            anomaly_multiplier: Decimal::new(30, 1),
            anomaly_baseline_days: 7,
            anomaly_min_spend: Decimal::from(10),
            user_every: Duration::from_secs(3600),
            report_top: 10,
            weekly_report_day: Weekday::Monday,
            reports_at: Time::constant(8, 0, 0, 0),
            daily_report_every: DAILY_REPORT_WINDOW,
            daily_report_top: 5,
            fallback_report_at: Time::constant(9, 0, 0, 0),
            deprecation_at: Time::constant(6, 0, 0, 0),
            projection_at: Time::constant(7, 0, 0, 0),
            tracking_every: Duration::from_secs(3600),
        }
    }
}

fn utc_day(at: Timestamp) -> Date {
    at.to_zoned(TimeZone::UTC).date()
}

fn days_before(day: Date, days: i64) -> Option<Date> {
    day.checked_sub(Span::new().try_days(days).ok()?).ok()
}

fn ranks(ranks: &[SpendRank], top: usize) -> Value {
    Value::Array(
        ranks
            .iter()
            .take(top)
            .map(|rank| json!({ "id": rank.id, "cost": rank.cost.to_string() }))
            .collect(),
    )
}

fn failed(error: impl std::fmt::Display) -> JobError {
    JobError::Job(error.to_string())
}

/// `user_spend_thresholds` and `user_spend_anomalies`, once per user and day (or month).
pub struct UserSpendDetector {
    source: Arc<dyn SpendAlertSource>,
    ops: Arc<dyn OpsAlertWriter>,
    clock: Arc<dyn Clock>,
    settings: SpendSettings,
}

impl UserSpendDetector {
    pub fn new(
        source: Arc<dyn SpendAlertSource>,
        ops: Arc<dyn OpsAlertWriter>,
        clock: Arc<dyn Clock>,
        settings: SpendSettings,
    ) -> UserSpendDetector {
        UserSpendDetector {
            source,
            ops,
            clock,
            settings,
        }
    }

    pub async fn detect(&self) -> Result<(), JobError> {
        let today = utc_day(self.clock.now());
        let spends = self
            .source
            .user_spend(today, self.settings.anomaly_baseline_days)
            .await
            .map_err(failed)?;
        for spend in spends {
            let user = spend.user;
            let over = |threshold: Option<Decimal>, spent: Decimal| {
                threshold.filter(|limit| spent >= *limit)
            };
            if let Some(limit) = over(self.settings.daily_user_threshold, spend.day) {
                emit(
                    self.ops.as_ref(),
                    OpsAlert {
                        alert_type: AlertType::UserSpendThresholds,
                        level: Level::Medium,
                        org: Some(spend.org),
                        summary: format!("user {user} passed the daily spend threshold on {today}"),
                        detail: json!({
                            "user": user.to_string(),
                            "period": "day",
                            "spend": spend.day.to_string(),
                            "threshold": limit.to_string(),
                        }),
                    },
                )
                .await;
            }
            if let Some(limit) = over(self.settings.monthly_user_threshold, spend.month) {
                emit(
                    self.ops.as_ref(),
                    OpsAlert {
                        alert_type: AlertType::UserSpendThresholds,
                        level: Level::Medium,
                        org: Some(spend.org),
                        summary: format!(
                            "user {user} passed the monthly spend threshold in {}-{:02}",
                            today.year(),
                            today.month()
                        ),
                        detail: json!({
                            "user": user.to_string(),
                            "period": "month",
                            "spend": spend.month.to_string(),
                            "threshold": limit.to_string(),
                        }),
                    },
                )
                .await;
            }
            if spend_anomaly(
                spend.day,
                spend.baseline_daily,
                self.settings.anomaly_multiplier,
                self.settings.anomaly_min_spend,
            ) {
                emit(
                    self.ops.as_ref(),
                    OpsAlert {
                        alert_type: AlertType::UserSpendAnomalies,
                        level: Level::Medium,
                        org: Some(spend.org),
                        summary: format!("user {user} spend anomaly on {today}"),
                        detail: json!({
                            "user": user.to_string(),
                            "spend": spend.day.to_string(),
                            "baseline_daily": spend.baseline_daily.to_string(),
                            "multiplier": self.settings.anomaly_multiplier.to_string(),
                        }),
                    },
                )
                .await;
            }
        }
        Ok(())
    }
}

impl Job for UserSpendDetector {
    fn name(&self) -> JobName {
        USER_SPEND_JOB
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(self.settings.user_every)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        self.detect().await
    }
}

/// `spend_reports`: the weekly report on the configured weekday and the monthly one on the 1st,
/// each keyed by its period start so a rerun sends nothing new.
pub struct SpendReports {
    source: Arc<dyn SpendAlertSource>,
    ops: Arc<dyn OpsAlertWriter>,
    clock: Arc<dyn Clock>,
    settings: SpendSettings,
}

impl SpendReports {
    pub fn new(
        source: Arc<dyn SpendAlertSource>,
        ops: Arc<dyn OpsAlertWriter>,
        clock: Arc<dyn Clock>,
        settings: SpendSettings,
    ) -> SpendReports {
        SpendReports {
            source,
            ops,
            clock,
            settings,
        }
    }

    async fn report(&self, label: &str, from: Date, to: Date) -> Result<(), JobError> {
        let teams = self
            .source
            .top_spend(from, to, RankBy::Team, RANK_ALL)
            .await
            .map_err(failed)?;
        let keys = self
            .source
            .top_spend(from, to, RankBy::Key, self.settings.report_top)
            .await
            .map_err(failed)?;
        let groups = self
            .source
            .top_spend(from, to, RankBy::ModelGroup, self.settings.report_top)
            .await
            .map_err(failed)?;
        let total: Decimal = teams.iter().map(|rank| rank.cost).sum();
        emit(
            self.ops.as_ref(),
            OpsAlert {
                alert_type: AlertType::SpendReports,
                level: Level::Low,
                org: None,
                summary: format!("{label} spend report starting {from}"),
                detail: json!({
                    "from": from.to_string(),
                    "to": to.to_string(),
                    "total": total.to_string(),
                    "teams": ranks(&teams, self.settings.report_top),
                    "keys": ranks(&keys, self.settings.report_top),
                    "model_groups": ranks(&groups, self.settings.report_top),
                }),
            },
        )
        .await;
        Ok(())
    }

    pub async fn detect(&self) -> Result<(), JobError> {
        let today = utc_day(self.clock.now());
        let yesterday = days_before(today, 1).ok_or_else(|| failed("date out of range"))?;
        if today.weekday() == self.settings.weekly_report_day {
            let from = days_before(today, 7).ok_or_else(|| failed("date out of range"))?;
            self.report("weekly", from, yesterday).await?;
        }
        if today.day() == 1 {
            let from = days_before(today, 1)
                .map(|last| last.first_of_month())
                .ok_or_else(|| failed("date out of range"))?;
            self.report("monthly", from, yesterday).await?;
        }
        Ok(())
    }
}

impl Job for SpendReports {
    fn name(&self) -> JobName {
        REPORTS_JOB
    }

    fn schedule(&self) -> Schedule {
        Schedule::DailyAt(self.settings.reports_at)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        self.detect().await
    }
}

/// `daily_reports`: every 12 hours the deployments with the most failed requests and those with
/// the highest latency per output token (design §8.22.2, read from `request_rollups` of the UTC
/// day the window ends in; rollups are daily, so the noon report covers the day so far). The
/// alert is keyed by the window end, so a rerun inside the window and a failover repeat nothing.
pub struct DailyReport {
    source: Arc<dyn SpendAlertSource>,
    ops: Arc<dyn OpsAlertWriter>,
    clock: Arc<dyn Clock>,
    every: Duration,
    top: usize,
}

impl DailyReport {
    pub fn new(
        source: Arc<dyn SpendAlertSource>,
        ops: Arc<dyn OpsAlertWriter>,
        clock: Arc<dyn Clock>,
        settings: &SpendSettings,
    ) -> DailyReport {
        DailyReport {
            source,
            ops,
            clock,
            every: settings.daily_report_every,
            top: settings.daily_report_top,
        }
    }

    pub async fn detect(&self) -> Result<(), JobError> {
        let every = i64::try_from(self.every.as_secs())
            .ok()
            .filter(|secs| *secs > 0)
            .ok_or_else(|| failed("the daily report window is empty"))?;
        let end = self.clock.now().as_second().div_euclid(every) * every;
        let at = |second: i64| Timestamp::from_second(second).map_err(failed);
        let (window_start, window_end) = (at(end - every)?, at(end)?);
        let day = utc_day(at(end - 1)?);
        let days = self.source.deployment_days(day).await.map_err(failed)?;
        let mut failures: Vec<&DeploymentDay> = days.iter().filter(|d| d.errors > 0).collect();
        failures.sort_by(|a, b| {
            (b.errors, a.deployment.to_string()).cmp(&(a.errors, b.deployment.to_string()))
        });
        let mut slowest: Vec<(&DeploymentDay, Decimal)> = days
            .iter()
            .filter(|d| d.output_tokens > 0)
            .map(|d| {
                let seconds = Decimal::from(d.duration_ms_sum) / Decimal::from(1000);
                (d, (seconds / Decimal::from(d.output_tokens)).round_dp(6))
            })
            .collect();
        slowest.sort_by(|a, b| {
            (b.1, a.0.deployment.to_string()).cmp(&(a.1, b.0.deployment.to_string()))
        });
        if failures.is_empty() && slowest.is_empty() {
            return Ok(());
        }
        emit(
            self.ops.as_ref(),
            OpsAlert {
                alert_type: AlertType::DailyReports,
                level: Level::Low,
                org: None,
                summary: format!("daily report for the window ending {window_end}"),
                detail: json!({
                    "window_start": window_start.to_string(),
                    "window_end": window_end.to_string(),
                    "day": day.to_string(),
                    "top_failures": failures.iter().take(self.top).map(|d| json!({
                        "deployment": d.deployment.to_string(),
                        "errors": d.errors,
                        "requests": d.requests,
                    })).collect::<Vec<_>>(),
                    "slowest_seconds_per_output_token": slowest.iter().take(self.top).map(|(d, rate)| json!({
                        "deployment": d.deployment.to_string(),
                        "seconds_per_output_token": rate.normalize().to_string(),
                        "output_tokens": d.output_tokens,
                    })).collect::<Vec<_>>(),
                }),
            },
        )
        .await;
        Ok(())
    }
}

impl Job for DailyReport {
    fn name(&self) -> JobName {
        DAILY_REPORT_JOB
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

/// `fallback_reports`: how many requests of the day were served by another model group than
/// the one they asked for, counted from `spend_events` and not from an external Prometheus.
pub struct FallbackReport {
    source: Arc<dyn SpendAlertSource>,
    ops: Arc<dyn OpsAlertWriter>,
    clock: Arc<dyn Clock>,
    at: Time,
}

impl FallbackReport {
    pub fn new(
        source: Arc<dyn SpendAlertSource>,
        ops: Arc<dyn OpsAlertWriter>,
        clock: Arc<dyn Clock>,
        settings: &SpendSettings,
    ) -> FallbackReport {
        FallbackReport {
            source,
            ops,
            clock,
            at: settings.fallback_report_at,
        }
    }

    pub async fn detect(&self) -> Result<(), JobError> {
        let yesterday =
            days_before(utc_day(self.clock.now()), 1).ok_or_else(|| failed("date out of range"))?;
        let stats = self.source.fallbacks(yesterday).await.map_err(failed)?;
        if stats.is_empty() {
            return Ok(());
        }
        let total: u64 = stats.iter().map(|stat| stat.requests).sum();
        emit(
            self.ops.as_ref(),
            OpsAlert {
                alert_type: AlertType::FallbackReports,
                level: Level::Low,
                org: None,
                summary: format!("fallback report for {yesterday}"),
                detail: json!({
                    "day": yesterday.to_string(),
                    "fallbacks": total,
                    "routes": stats.iter().map(|stat| json!({
                        "requested": stat.requested.to_string(),
                        "served": stat.served.to_string(),
                        "requests": stat.requests,
                    })).collect::<Vec<_>>(),
                }),
            },
        )
        .await;
        Ok(())
    }
}

impl Job for FallbackReport {
    fn name(&self) -> JobName {
        FALLBACK_JOB
    }

    fn schedule(&self) -> Schedule {
        Schedule::DailyAt(self.at)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        self.detect().await
    }
}

/// `model_deprecation_warnings`: the model groups whose deployments use a model the price
/// catalog marks deprecated (High), deprecating within 30 days (Medium) or later.
pub struct DeprecationDetector {
    snapshot: SnapshotHandle,
    ops: Arc<dyn OpsAlertWriter>,
    clock: Arc<dyn Clock>,
    at: Time,
}

impl DeprecationDetector {
    pub fn new(
        snapshot: SnapshotHandle,
        ops: Arc<dyn OpsAlertWriter>,
        clock: Arc<dyn Clock>,
        settings: &SpendSettings,
    ) -> DeprecationDetector {
        DeprecationDetector {
            snapshot,
            ops,
            clock,
            at: settings.deprecation_at,
        }
    }

    pub async fn detect(&self) -> Result<(), JobError> {
        let today = utc_day(self.clock.now());
        let snapshot = self.snapshot.load();
        let Some(catalog) = snapshot.catalog.as_ref() else {
            return Ok(());
        };
        let groups: Vec<_> = snapshot
            .global
            .model_groups
            .iter()
            .chain(snapshot.orgs.values().flat_map(|org| &org.model_groups))
            .collect();
        let deployments = snapshot
            .global
            .deployments
            .iter()
            .chain(snapshot.orgs.values().flat_map(|org| &org.deployments));
        let mut deprecated = std::collections::BTreeSet::new();
        let mut upcoming = std::collections::BTreeSet::new();
        let mut later = std::collections::BTreeSet::new();
        for deployment in deployments {
            let Some(date) = catalog
                .entry(&deployment.upstream_model)
                .and_then(|entry| entry.capabilities.deprecation_date)
            else {
                continue;
            };
            let Some(group) = groups.iter().find(|g| g.id == deployment.model_group_id) else {
                continue;
            };
            let entry = format!("{} ({date})", group.name);
            match deprecation_tier(today, date) {
                Some(Level::High) => deprecated.insert(entry),
                Some(_) => upcoming.insert(entry),
                None => later.insert(entry),
            };
        }
        if deprecated.is_empty() && upcoming.is_empty() {
            return Ok(());
        }
        let level = if deprecated.is_empty() {
            Level::Medium
        } else {
            Level::High
        };
        emit(
            self.ops.as_ref(),
            OpsAlert {
                alert_type: AlertType::ModelDeprecationWarnings,
                level,
                org: None,
                summary: format!("model deprecation warnings for {today}"),
                detail: json!({
                    "deprecated": deprecated,
                    "upcoming": upcoming,
                    "later": later,
                }),
            },
        )
        .await;
        Ok(())
    }
}

impl Job for DeprecationDetector {
    fn name(&self) -> JobName {
        DEPRECATION_JOB
    }

    fn schedule(&self) -> Schedule {
        Schedule::DailyAt(self.at)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        self.detect().await
    }
}

/// `projected_limit_exceeded`, folded into `budget_alerts`: a week or month whose average daily
/// spend would reach its hard limit before the period ends.
pub struct ProjectedLimitDetector {
    source: Arc<dyn SpendAlertSource>,
    ops: Arc<dyn OpsAlertWriter>,
    clock: Arc<dyn Clock>,
    at: Time,
}

impl ProjectedLimitDetector {
    pub fn new(
        source: Arc<dyn SpendAlertSource>,
        ops: Arc<dyn OpsAlertWriter>,
        clock: Arc<dyn Clock>,
        settings: &SpendSettings,
    ) -> ProjectedLimitDetector {
        ProjectedLimitDetector {
            source,
            ops,
            clock,
            at: settings.projection_at,
        }
    }

    pub async fn detect(&self) -> Result<(), JobError> {
        let today = utc_day(self.clock.now());
        let accounts = self
            .source
            .accounts_with_hard_limit(today)
            .await
            .map_err(failed)?;
        for account in accounts {
            let days_in_period: u32 = match account.period_type.as_str() {
                "week" => 7,
                "month" => u32::try_from(account.period_start.days_in_month()).unwrap_or(31),
                _ => continue,
            };
            let elapsed = today
                .since(account.period_start)
                .map_or(0, |span| span.get_days());
            if elapsed < 0 || elapsed >= i32::try_from(days_in_period).unwrap_or(i32::MAX) {
                continue;
            }
            let days_elapsed = u32::try_from(elapsed + 1).unwrap_or(1);
            let Some(date) = projected_limit_exceeded(
                account.period_start,
                account.settled,
                days_elapsed,
                days_in_period,
                account.hard_limit,
            ) else {
                continue;
            };
            emit(
                self.ops.as_ref(),
                OpsAlert {
                    alert_type: AlertType::BudgetAlerts,
                    level: Level::High,
                    org: account.org,
                    summary: format!(
                        "projected to exceed the {} budget of {} {} starting {}",
                        account.period_type,
                        account.scope_kind,
                        account.scope_id,
                        account.period_start
                    ),
                    detail: json!({
                        "event": "projected_limit_exceeded",
                        "scope_kind": account.scope_kind,
                        "scope_id": account.scope_id,
                        "period_type": account.period_type,
                        "period_start": account.period_start.to_string(),
                        "settled": account.settled.to_string(),
                        "hard_limit": account.hard_limit.to_string(),
                        "projected_date": date.to_string(),
                    }),
                },
            )
            .await;
        }
        Ok(())
    }
}

impl Job for ProjectedLimitDetector {
    fn name(&self) -> JobName {
        PROJECTION_JOB
    }

    fn schedule(&self) -> Schedule {
        Schedule::DailyAt(self.at)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, _lease: &LeaderLease) -> Result<(), JobError> {
        self.detect().await
    }
}

/// The detection sources of `failed_tracking_spend` this task owns: events without a price and
/// rows in the DEFAULT partition, one alert per reason and hour.
pub struct TrackingDetector {
    source: Arc<dyn SpendAlertSource>,
    ops: Arc<dyn OpsAlertWriter>,
    clock: Arc<dyn Clock>,
    every: Duration,
}

impl TrackingDetector {
    pub fn new(
        source: Arc<dyn SpendAlertSource>,
        ops: Arc<dyn OpsAlertWriter>,
        clock: Arc<dyn Clock>,
        settings: &SpendSettings,
    ) -> TrackingDetector {
        TrackingDetector {
            source,
            ops,
            clock,
            every: settings.tracking_every,
        }
    }

    async fn alert(&self, reason: &str, affected: u64) {
        emit(
            self.ops.as_ref(),
            OpsAlert {
                alert_type: AlertType::FailedTrackingSpend,
                level: Level::High,
                org: None,
                summary: format!("failed tracking spend: {reason}"),
                detail: json!({ "reason": reason, "affected": affected }),
            },
        )
        .await;
    }

    pub async fn detect(&self) -> Result<(), JobError> {
        let since = self.clock.now().checked_sub(self.every).map_err(failed)?;
        let unpriced = self
            .source
            .price_missing_since(since)
            .await
            .map_err(failed)?;
        if unpriced > 0 {
            self.alert("price_missing", unpriced).await;
        }
        let stray = self.source.default_partition_rows().await.map_err(failed)?;
        if stray > 0 {
            self.alert("default_partition", stray).await;
        }
        Ok(())
    }
}

impl Job for TrackingDetector {
    fn name(&self) -> JobName {
        TRACKING_JOB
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
