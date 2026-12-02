//! The spend and report detectors (plan Task 67, design §8.22.2): thresholds, anomalies, reports,
//! fallbacks, deprecations, the projected limit and the `failed_tracking_spend` sources, written
//! through the real ops writer so its dedup keys decide how often a rerun alerts.

use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use jiff::civil::{Date, Weekday};
use litellm_app::alerting::{
    DailyReport, DeprecationDetector, FallbackReport, ProjectedLimitDetector, SpendReports,
    SpendSettings, TrackingDetector, UserSpendDetector,
};
use litellm_app::jobs::{Job, Schedule};
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId, UserId};
use litellm_domain::router::policy::RoutingPolicy;
use litellm_infra_postgres::integrations::PgOpsAlertWriter;
use litellm_ports::alerting::{
    DeploymentDay, FallbackStat, ProjectedAccount, RankBy, SpendAlertSource, SpendRank, UserSpend,
};
use litellm_ports::clock::Clock;
use litellm_ports::integration::RepoError;
use rust_decimal::Decimal;
use serde_json::Value;
use ulid::Ulid;

use crate::app::router::fixture::World;
use crate::infra_alerting::basic::Db;
use crate::support::bounded;

fn dec(text: &str) -> Decimal {
    text.parse().unwrap()
}

struct At(Timestamp);

impl Clock for At {
    fn now(&self) -> Timestamp {
        self.0
    }
}

fn at(text: &str) -> Arc<dyn Clock> {
    Arc::new(At(text.parse().unwrap()))
}

#[derive(Default)]
struct Fake {
    users: Vec<UserSpend>,
    ranks: Vec<SpendRank>,
    fallbacks: Vec<FallbackStat>,
    deployments: Vec<DeploymentDay>,
    deployment_day_calls: Mutex<Vec<Date>>,
    accounts: Vec<ProjectedAccount>,
    unpriced: u64,
    stray: u64,
    top_calls: Mutex<Vec<(Date, Date, RankBy)>>,
}

impl SpendAlertSource for Fake {
    fn user_spend(
        &self,
        _day: Date,
        _baseline_days: u32,
    ) -> BoxFuture<'_, Result<Vec<UserSpend>, RepoError>> {
        Box::pin(async move { Ok(self.users.clone()) })
    }

    fn top_spend(
        &self,
        from: Date,
        to: Date,
        by: RankBy,
        limit: usize,
    ) -> BoxFuture<'_, Result<Vec<SpendRank>, RepoError>> {
        Box::pin(async move {
            self.top_calls
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((from, to, by));
            Ok(self.ranks.iter().take(limit).cloned().collect())
        })
    }

    fn fallbacks(&self, _day: Date) -> BoxFuture<'_, Result<Vec<FallbackStat>, RepoError>> {
        Box::pin(async move { Ok(self.fallbacks.clone()) })
    }

    fn deployment_days(&self, day: Date) -> BoxFuture<'_, Result<Vec<DeploymentDay>, RepoError>> {
        Box::pin(async move {
            self.deployment_day_calls
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(day);
            Ok(self.deployments.clone())
        })
    }

    fn price_missing_since(&self, _since: Timestamp) -> BoxFuture<'_, Result<u64, RepoError>> {
        Box::pin(async move { Ok(self.unpriced) })
    }

    fn default_partition_rows(&self) -> BoxFuture<'_, Result<u64, RepoError>> {
        Box::pin(async move { Ok(self.stray) })
    }

    fn accounts_with_hard_limit(
        &self,
        _today: Date,
    ) -> BoxFuture<'_, Result<Vec<ProjectedAccount>, RepoError>> {
        Box::pin(async move { Ok(self.accounts.clone()) })
    }

    fn captured(&self, _day: Date, _provider: &str) -> BoxFuture<'_, Result<Decimal, RepoError>> {
        Box::pin(async move { Ok(Decimal::ZERO) })
    }

    fn record_capture<'a>(
        &'a self,
        _day: Date,
        _provider: &'a str,
        _captured: Decimal,
        _billed: Decimal,
        _ratio: Option<Decimal>,
    ) -> BoxFuture<'a, Result<(), RepoError>> {
        Box::pin(async { Ok(()) })
    }
}

async fn alerts(db: &Db, alert_type: &str) -> Vec<Value> {
    sqlx::query_scalar!(
        r#"SELECT metadata AS "metadata!" FROM event_outbox
            WHERE kind = 'ops' AND metadata->>'alert_type' = $1 ORDER BY created_seq"#,
        alert_type
    )
    .fetch_all(&db.pool)
    .await
    .unwrap()
}

fn ops(db: &Db, clock: &Arc<dyn Clock>) -> Arc<PgOpsAlertWriter> {
    Arc::new(PgOpsAlertWriter::new(&db.pools, clock.clone()))
}

fn user(spend: &str, baseline: &str, month: &str) -> UserSpend {
    UserSpend {
        user: UserId::new(Ulid::new()),
        org: OrgId::new(Ulid::new()),
        day: dec(spend),
        month: dec(month),
        baseline_daily: dec(baseline),
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn user_threshold_and_anomaly_once_per_user_and_period() {
    bounded(async {
        let db = Db::open("detectors_user_spend").await;
        let clock = at("2026-11-21T10:00:00Z");
        let heavy = user("120", "0", "600");
        let tripled = user("31", "10", "40");
        let at_limit = user("30", "10", "40");
        let small = user("9", "0", "9");
        let fake = Arc::new(Fake {
            users: vec![heavy.clone(), tripled.clone(), at_limit, small],
            ..Fake::default()
        });
        let settings = SpendSettings {
            daily_user_threshold: Some(dec("100")),
            monthly_user_threshold: Some(dec("500")),
            ..SpendSettings::default()
        };
        let detector = UserSpendDetector::new(fake, ops(&db, &clock), clock, settings);
        detector.detect().await.unwrap();
        detector.detect().await.unwrap();
        let thresholds = alerts(&db, "user_spend_thresholds").await;
        let periods: Vec<&str> = thresholds
            .iter()
            .map(|row| row["detail"]["period"].as_str().unwrap())
            .collect();
        assert_eq!(periods, ["day", "month"]);
        assert!(
            thresholds
                .iter()
                .all(|row| row["detail"]["user"] == heavy.user.to_string())
        );
        let anomalies = alerts(&db, "user_spend_anomalies").await;
        let users: Vec<&str> = anomalies
            .iter()
            .map(|row| row["detail"]["user"].as_str().unwrap())
            .collect();
        assert_eq!(users, [heavy.user.to_string(), tripled.user.to_string()]);
        db.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn user_thresholds_left_unset_never_alert() {
    bounded(async {
        let db = Db::open("detectors_user_unset").await;
        let clock = at("2026-11-21T10:00:00Z");
        let fake = Arc::new(Fake {
            users: vec![user("5", "5", "1000000")],
            ..Fake::default()
        });
        UserSpendDetector::new(fake, ops(&db, &clock), clock, SpendSettings::default())
            .detect()
            .await
            .unwrap();
        assert!(alerts(&db, "user_spend_thresholds").await.is_empty());
        assert!(alerts(&db, "user_spend_anomalies").await.is_empty());
        db.close().await;
    })
    .await;
}

fn ranked() -> Vec<SpendRank> {
    ["team-a", "team-b", "team-c"]
        .iter()
        .zip(["5", "3", "2"])
        .map(|(id, cost)| SpendRank {
            id: (*id).to_owned(),
            cost: dec(cost),
        })
        .collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn weekly_and_monthly_reports_dedup_by_period_start() {
    bounded(async {
        let db = Db::open("detectors_reports").await;
        let monday = at("2026-11-23T08:00:00Z");
        let fake = Arc::new(Fake {
            ranks: ranked(),
            ..Fake::default()
        });
        let weekly = SpendReports::new(
            fake.clone(),
            ops(&db, &monday),
            monday,
            SpendSettings::default(),
        );
        weekly.detect().await.unwrap();
        weekly.detect().await.unwrap();
        let rows = alerts(&db, "spend_reports").await;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["detail"]["from"], "2026-11-16");
        assert_eq!(rows[0]["detail"]["to"], "2026-11-22");
        assert_eq!(rows[0]["detail"]["total"], "10");
        assert_eq!(rows[0]["detail"]["teams"][0]["id"], "team-a");
        let calls = fake.top_calls.lock().unwrap().clone();
        assert!(calls.iter().all(
            |(from, to, _)| from.to_string() == "2026-11-16" && to.to_string() == "2026-11-22"
        ));

        let first = at("2026-12-01T08:00:00Z");
        let monthly = SpendReports::new(fake, ops(&db, &first), first, SpendSettings::default());
        monthly.detect().await.unwrap();
        monthly.detect().await.unwrap();
        let rows = alerts(&db, "spend_reports").await;
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1]["detail"]["from"], "2026-11-01");
        assert_eq!(rows[1]["detail"]["to"], "2026-11-30");
        let tuesday = at("2026-11-24T08:00:00Z");
        SpendReports::new(
            Arc::new(Fake::default()),
            ops(&db, &tuesday),
            tuesday,
            SpendSettings {
                weekly_report_day: Weekday::Monday,
                ..SpendSettings::default()
            },
        )
        .detect()
        .await
        .unwrap();
        assert_eq!(alerts(&db, "spend_reports").await.len(), 2);
        db.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn fallback_report_counts_requested_vs_served_without_prometheus() {
    bounded(async {
        let db = Db::open("detectors_fallback").await;
        let clock = at("2026-11-21T09:00:00Z");
        let (a, b) = (
            ModelGroupId::new(Ulid::new()),
            ModelGroupId::new(Ulid::new()),
        );
        let fake = Arc::new(Fake {
            fallbacks: vec![
                FallbackStat {
                    requested: a,
                    served: b,
                    requests: 7,
                },
                FallbackStat {
                    requested: b,
                    served: a,
                    requests: 2,
                },
            ],
            ..Fake::default()
        });
        let report = FallbackReport::new(
            fake,
            ops(&db, &clock),
            clock.clone(),
            &SpendSettings::default(),
        );
        report.detect().await.unwrap();
        report.detect().await.unwrap();
        let rows = alerts(&db, "fallback_reports").await;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["detail"]["fallbacks"], 9);
        assert_eq!(rows[0]["detail"]["day"], "2026-11-20");
        let none = FallbackReport::new(
            Arc::new(Fake::default()),
            ops(&db, &clock),
            at("2026-11-25T09:00:00Z"),
            &SpendSettings::default(),
        );
        none.detect().await.unwrap();
        assert_eq!(alerts(&db, "fallback_reports").await.len(), 1);
        db.close().await;
    })
    .await;
}

const CATALOG: &str = r#"{
    "retired": {"litellm_provider": "openai", "mode": "chat", "deprecation_date": "2026-11-01"},
    "retiring": {"litellm_provider": "openai", "mode": "chat", "deprecation_date": "2026-12-10"},
    "future": {"litellm_provider": "openai", "mode": "chat", "deprecation_date": "2027-06-01"},
    "stable": {"litellm_provider": "openai", "mode": "chat"}
}"#;

async fn deprecation_world(models: &[(&str, &str)]) -> litellm_app::config::SnapshotHandle {
    let mut world = World::new();
    world.catalog = Some(CATALOG.as_bytes().to_vec());
    for (group, model) in models {
        let id = world.group(group, RoutingPolicy::default());
        world.deployment_with(id, "openai", |row| row.upstream_model = (*model).to_owned());
    }
    world.publish().await
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn deprecation_warnings_split_deprecated_and_upcoming() {
    bounded(async {
        let db = Db::open("detectors_deprecation").await;
        let clock = at("2026-11-21T06:00:00Z");
        let snapshot = deprecation_world(&[
            ("g-retired", "retired"),
            ("g-retiring", "retiring"),
            ("g-future", "future"),
            ("g-stable", "stable"),
        ])
        .await;
        let detector = DeprecationDetector::new(
            snapshot,
            ops(&db, &clock),
            clock.clone(),
            &SpendSettings::default(),
        );
        detector.detect().await.unwrap();
        detector.detect().await.unwrap();
        let rows = alerts(&db, "model_deprecation_warnings").await;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["level"], "high");
        assert_eq!(rows[0]["detail"]["deprecated"][0], "g-retired (2026-11-01)");
        assert_eq!(rows[0]["detail"]["upcoming"][0], "g-retiring (2026-12-10)");
        assert_eq!(rows[0]["detail"]["later"][0], "g-future (2027-06-01)");

        let upcoming_only =
            deprecation_world(&[("g-retiring", "retiring"), ("g-stable", "stable")]).await;
        let next_day = at("2026-11-22T06:00:00Z");
        DeprecationDetector::new(
            upcoming_only,
            ops(&db, &next_day),
            next_day.clone(),
            &SpendSettings::default(),
        )
        .detect()
        .await
        .unwrap();
        let rows = alerts(&db, "model_deprecation_warnings").await;
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1]["level"], "medium");

        let quiet = deprecation_world(&[("g-future", "future")]).await;
        let later_day = at("2026-11-23T06:00:00Z");
        DeprecationDetector::new(
            quiet,
            ops(&db, &later_day),
            later_day,
            &SpendSettings::default(),
        )
        .detect()
        .await
        .unwrap();
        assert_eq!(alerts(&db, "model_deprecation_warnings").await.len(), 2);
        db.close().await;
    })
    .await;
}

fn account(settled: &str, limit: &str, period: &str, start: &str) -> ProjectedAccount {
    ProjectedAccount {
        scope_kind: "team".to_owned(),
        scope_id: "team-1".to_owned(),
        period_type: period.to_owned(),
        period_start: start.parse().unwrap(),
        org: Some(OrgId::new(Ulid::new())),
        settled: dec(settled),
        hard_limit: dec(limit),
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn projected_limit_alert_extrapolates_current_period() {
    bounded(async {
        let db = Db::open("detectors_projection").await;
        let clock = at("2026-11-10T07:00:00Z");
        let fake = Arc::new(Fake {
            accounts: vec![
                account("100", "200", "month", "2026-11-01"),
                account("10", "200", "month", "2026-11-01"),
                account("250", "200", "month", "2026-11-01"),
                account("100", "200", "month", "2026-10-01"),
                account("100", "200", "total", "2026-11-01"),
            ],
            ..Fake::default()
        });
        let detector =
            ProjectedLimitDetector::new(fake, ops(&db, &clock), clock, &SpendSettings::default());
        detector.detect().await.unwrap();
        detector.detect().await.unwrap();
        let rows = alerts(&db, "budget_alerts").await;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["detail"]["event"], "projected_limit_exceeded");
        assert_eq!(rows[0]["detail"]["projected_date"], "2026-11-20");
        assert_eq!(rows[0]["detail"]["settled"], "100");
        db.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn price_missing_and_default_partition_sources_emit_failed_tracking_spend_hourly() {
    bounded(async {
        let db = Db::open("detectors_tracking").await;
        let clock = at("2026-11-21T10:05:00Z");
        let both = Arc::new(Fake {
            unpriced: 3,
            stray: 1,
            ..Fake::default()
        });
        let detector =
            TrackingDetector::new(both, ops(&db, &clock), clock, &SpendSettings::default());
        detector.detect().await.unwrap();
        detector.detect().await.unwrap();
        let rows = alerts(&db, "failed_tracking_spend").await;
        let reasons: Vec<&str> = rows
            .iter()
            .map(|row| row["detail"]["reason"].as_str().unwrap())
            .collect();
        assert_eq!(reasons, ["price_missing", "default_partition"]);
        let next_hour = at("2026-11-21T11:05:00Z");
        TrackingDetector::new(
            Arc::new(Fake {
                unpriced: 1,
                ..Fake::default()
            }),
            ops(&db, &next_hour),
            next_hour,
            &SpendSettings::default(),
        )
        .detect()
        .await
        .unwrap();
        assert_eq!(alerts(&db, "failed_tracking_spend").await.len(), 3);
        let healthy_clock = at("2026-11-21T12:05:00Z");
        TrackingDetector::new(
            Arc::new(Fake::default()),
            ops(&db, &healthy_clock),
            healthy_clock,
            &SpendSettings::default(),
        )
        .detect()
        .await
        .unwrap();
        assert_eq!(alerts(&db, "failed_tracking_spend").await.len(), 3);
        db.close().await;
    })
    .await;
}

fn deployment_day(
    deployment: DeploymentId,
    requests: u64,
    errors: u64,
    duration_ms_sum: u64,
    output_tokens: u64,
) -> DeploymentDay {
    DeploymentDay {
        deployment,
        requests,
        errors,
        duration_ms_sum,
        output_tokens,
    }
}

/// Seven deployments: the first six fail 1 to 6 times and take 0.1 to 0.6 seconds per output
/// token; the seventh never failed and produced no output tokens.
fn busy_world() -> (Vec<DeploymentId>, Vec<DeploymentDay>) {
    let ids: Vec<DeploymentId> = (0..7).map(|_| DeploymentId::new(Ulid::new())).collect();
    let mut days: Vec<DeploymentDay> = (0..6)
        .map(|i| {
            let n = u64::try_from(i + 1).unwrap();
            deployment_day(ids[i], 100, n, n * 10_000, 100)
        })
        .collect();
    days.push(deployment_day(ids[6], 50, 0, 5_000, 0));
    (ids, days)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_daily_report_ranks_the_top_five_failures_and_the_five_slowest_per_output_token() {
    bounded(async {
        let db = Db::open("detectors_daily_report").await;
        let (ids, days) = busy_world();
        let fake = Arc::new(Fake {
            deployments: days,
            ..Fake::default()
        });
        let noon = at("2026-12-02T12:07:00Z");
        let job = DailyReport::new(fake, ops(&db, &noon), noon, &SpendSettings::default());
        assert_eq!(job.name().0, "alert_detector_daily_report");
        assert!(matches!(job.schedule(), Schedule::Every(d) if d.as_secs() == 12 * 3600));
        assert!(
            job.admin_only(),
            "a leader task of the admin roles, fenced by the scheduler"
        );
        job.detect().await.unwrap();
        let rows = alerts(&db, "daily_reports").await;
        assert_eq!(rows.len(), 1);
        let detail = &rows[0]["detail"];
        assert_eq!(detail["window_start"], "2026-12-02T00:00:00Z");
        assert_eq!(detail["window_end"], "2026-12-02T12:00:00Z");
        assert_eq!(
            detail["day"], "2026-12-02",
            "the noon report covers the day so far"
        );
        let failures: Vec<String> = detail["top_failures"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["deployment"].as_str().unwrap().to_owned())
            .collect();
        let expected: Vec<String> = ids[1..6].iter().rev().map(ToString::to_string).collect();
        assert_eq!(
            failures, expected,
            "the five with the most errors, worst first"
        );
        let slowest = detail["slowest_seconds_per_output_token"]
            .as_array()
            .unwrap();
        assert_eq!(slowest.len(), 5);
        assert_eq!(slowest[0]["deployment"], ids[5].to_string());
        assert_eq!(slowest[0]["seconds_per_output_token"], "0.6");
        assert_eq!(slowest[4]["deployment"], ids[1].to_string());
        assert!(
            slowest
                .iter()
                .all(|s| s["deployment"] != ids[6].to_string()),
            "a deployment with no output tokens has no rate"
        );
        db.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_midnight_daily_report_covers_the_previous_day_and_a_rerun_in_the_window_repeats_nothing()
 {
    bounded(async {
        let db = Db::open("detectors_daily_window").await;
        let (_, days) = busy_world();
        let fake = Arc::new(Fake {
            deployments: days,
            ..Fake::default()
        });
        let midnight = at("2026-12-02T00:03:00Z");
        let job = DailyReport::new(
            fake.clone(),
            ops(&db, &midnight),
            midnight,
            &SpendSettings::default(),
        );
        job.detect().await.unwrap();
        job.detect().await.unwrap();
        let rows = alerts(&db, "daily_reports").await;
        assert_eq!(rows.len(), 1, "keyed by the window end");
        assert_eq!(rows[0]["detail"]["day"], "2026-12-01");
        assert_eq!(rows[0]["detail"]["window_end"], "2026-12-02T00:00:00Z");
        let asked = fake.deployment_day_calls.lock().unwrap().clone();
        assert!(asked.iter().all(|d| d.to_string() == "2026-12-01"));
        let noon = at("2026-12-02T12:00:00Z");
        DailyReport::new(fake, ops(&db, &noon), noon, &SpendSettings::default())
            .detect()
            .await
            .unwrap();
        assert_eq!(
            alerts(&db, "daily_reports").await.len(),
            2,
            "the next window reports again"
        );
        db.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_window_without_failures_or_output_tokens_sends_no_daily_report() {
    bounded(async {
        let db = Db::open("detectors_daily_empty").await;
        let id = DeploymentId::new(Ulid::new());
        let quiet = Arc::new(Fake {
            deployments: vec![deployment_day(id, 10, 0, 1_000, 0)],
            ..Fake::default()
        });
        let noon = at("2026-12-02T12:00:00Z");
        for source in [quiet, Arc::new(Fake::default())] {
            DailyReport::new(
                source,
                ops(&db, &noon),
                noon.clone(),
                &SpendSettings::default(),
            )
            .detect()
            .await
            .unwrap();
        }
        assert!(alerts(&db, "daily_reports").await.is_empty());
        db.close().await;
    })
    .await;
}
