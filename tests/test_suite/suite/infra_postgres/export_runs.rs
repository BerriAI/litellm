use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use litellm_domain::ids::{InstanceId, IntegrationId, OrgId};
use litellm_domain::integrations::export::DayWindow;
use litellm_domain::integrations::policy::ContentMode;
use litellm_domain::integrations::{IntegrationKind, IntegrationScope};
use litellm_infra_integrations_finops::focus::rows_of;
use litellm_infra_postgres::export_runs::PgExports;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::integrations::PgIntegrations;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::integration::{
    ExportOutcome, ExportRequestStore, ExportRequested, ExportRowSource, ExportRunStore,
    ExportStoreError, IntegrationRecord, IntegrationRepo,
};
use litellm_ports::jobs::{JobError, JobName, LeaderEpoch, LeaderLease};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::json;
use sqlx::PgPool;
use tokio::task::JoinSet;
use ulid::Ulid;
use uuid::Uuid;

use super::bounded;

const JOB: JobName = JobName("finops_export");

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    exports: Arc<PgExports>,
}

async fn harness(case: &str) -> Harness {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-export-runs".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let exports = Arc::new(PgExports::new(&pools));
    Harness {
        _db: db,
        pool,
        pools,
        exports,
    }
}

impl Harness {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    async fn destination(&self) -> IntegrationId {
        let rec = IntegrationRecord {
            id: IntegrationId::new(Ulid::new()),
            kind: IntegrationKind::Focus,
            scope: IntegrationScope::Global,
            name: format!("export-{}", Ulid::new()),
            enabled: true,
            config: json!({ "endpoint": "https://storage.example.test" }),
            credential_id: None,
            event_kinds: vec![],
            suppress_inherited: false,
            content: ContentMode::None,
            version: 1,
            created_by: "tests".to_owned(),
        };
        PgIntegrations::new(&self.pools).create(&rec).await.unwrap();
        rec.id
    }

    async fn elect(&self, epoch: i64) -> LeaderLease {
        sqlx::query!(
            "INSERT INTO job_runs (job_name, leader_epoch) VALUES ($1, $2)
             ON CONFLICT (job_name) DO UPDATE SET leader_epoch = EXCLUDED.leader_epoch",
            JOB.0,
            epoch
        )
        .execute(&self.pool)
        .await
        .unwrap();
        LeaderLease {
            job: JOB,
            epoch: LeaderEpoch(u64::try_from(epoch).unwrap()),
            instance: InstanceId::new(Ulid::new()),
            last_started: None,
        }
    }

    async fn rollup(
        &self,
        scope_type: &str,
        scope_id: &str,
        period_type: &str,
        day: &str,
        cost: &str,
        metered: &str,
    ) {
        self.rollup_counts(
            scope_type,
            scope_id,
            period_type,
            day,
            cost,
            metered,
            (10, 5, 2),
        )
        .await;
    }

    #[allow(clippy::too_many_arguments)]
    async fn rollup_counts(
        &self,
        scope_type: &str,
        scope_id: &str,
        period_type: &str,
        day: &str,
        cost: &str,
        metered: &str,
        (input, output, requests): (i64, i64, i64),
    ) {
        sqlx::query!(
            "INSERT INTO spend_rollups (scope_type, scope_id, period_type, period_start,
                                        resource_kind, resource_id, provider, cost,
                                        metered_only_cost, input_tokens, output_tokens, requests)
             VALUES ($1, $2, $3, $4::text::date, 'model_group', $5, 'openai', $6::text::numeric,
                     $7::text::numeric, $8, $9, $10)",
            scope_type,
            scope_id,
            period_type,
            day,
            Uuid::from_u128(7),
            cost,
            metered,
            input,
            output,
            requests,
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }
}

fn window(day: &str) -> DayWindow {
    let start: Timestamp = format!("{day}T00:00:00Z").parse().unwrap();
    DayWindow {
        start,
        end: start.checked_add(SignedDuration::from_hours(24)).unwrap(),
    }
}

fn at(text: &str) -> Timestamp {
    text.parse().unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claims_are_exclusive_and_done_windows_are_not_taken_again() {
    bounded(async {
        let h = harness("export_claims").await;
        let id = h.destination().await;
        let lease = h.elect(1).await;
        let w = window("2026-11-08");
        let now = at("2026-11-09T10:00:00Z");
        assert!(h.exports.claim(&lease, id, w, false, now).await.unwrap());
        assert!(
            !h.exports.claim(&lease, id, w, false, now).await.unwrap(),
            "a running window is not taken twice"
        );
        h.exports
            .finish(&lease, id, w, ExportOutcome::Done { rows: 3 }, now)
            .await
            .unwrap();
        assert!(!h.exports.claim(&lease, id, w, false, now).await.unwrap());
        assert!(
            h.exports.claim(&lease, id, w, true, now).await.unwrap(),
            "a refresh takes a done window again"
        );
        h.exports
            .finish(&lease, id, w, ExportOutcome::Failed, now)
            .await
            .unwrap();
        assert!(
            h.exports.claim(&lease, id, w, false, now).await.unwrap(),
            "a failed window is retried"
        );
        let rows = sqlx::query_scalar!(
            "SELECT count(*) AS \"n!\" FROM export_runs WHERE integration_id = $1",
            to_uuid(id.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(rows, 1, "one row per window under all of it");
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn two_instances_run_one_window_once() {
    bounded(async {
        let h = harness("export_race").await;
        let id = h.destination().await;
        let lease = h.elect(1).await;
        let w = window("2026-11-08");
        let now = at("2026-11-09T10:00:00Z");
        let mut racers = JoinSet::new();
        for _ in 0..8 {
            let exports = Arc::clone(&h.exports);
            racers.spawn(async move { exports.claim(&lease, id, w, false, now).await.unwrap() });
        }
        let mut winners = 0;
        while let Some(done) = racers.join_next().await {
            winners += usize::from(done.unwrap());
        }
        assert_eq!(winners, 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_stale_running_claim_is_taken_over() {
    bounded(async {
        let h = harness("export_stale").await;
        let id = h.destination().await;
        let lease = h.elect(1).await;
        let w = window("2026-11-08");
        let started = at("2026-11-09T10:00:00Z");
        assert!(
            h.exports
                .claim(&lease, id, w, false, started)
                .await
                .unwrap()
        );
        assert!(
            !h.exports
                .claim(&lease, id, w, false, at("2026-11-09T10:14:00Z"))
                .await
                .unwrap(),
            "a claim of 14 minutes is still held"
        );
        assert!(
            h.exports
                .claim(&lease, id, w, false, at("2026-11-09T10:16:00Z"))
                .await
                .unwrap(),
            "a claim of 16 minutes is taken over"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn last_done_is_the_latest_done_run_only() {
    bounded(async {
        let h = harness("export_last_done").await;
        let id = h.destination().await;
        let lease = h.elect(1).await;
        assert_eq!(h.exports.last_done(id).await.unwrap(), None);
        for (day, outcome, finished) in [
            (
                "2026-11-05",
                Some(ExportOutcome::Done { rows: 1 }),
                "2026-11-06T00:30:00Z",
            ),
            (
                "2026-11-06",
                Some(ExportOutcome::Done { rows: 1 }),
                "2026-11-07T00:30:00Z",
            ),
            (
                "2026-11-07",
                Some(ExportOutcome::Failed),
                "2026-11-08T00:30:00Z",
            ),
            ("2026-11-08", None, "2026-11-09T00:30:00Z"),
        ] {
            let w = window(day);
            assert!(
                h.exports
                    .claim(&lease, id, w, false, at(finished))
                    .await
                    .unwrap()
            );
            if let Some(outcome) = outcome {
                h.exports
                    .finish(&lease, id, w, outcome, at(finished))
                    .await
                    .unwrap();
            }
        }
        let last = h.exports.last_done(id).await.unwrap().unwrap();
        assert_eq!(
            last.window,
            window("2026-11-06"),
            "failed and running runs do not count"
        );
        assert_eq!(last.finished_at, at("2026-11-07T00:30:00Z"));
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_deposed_leader_claims_and_finishes_nothing() {
    bounded(async {
        let h = harness("export_fence").await;
        let id = h.destination().await;
        let old = h.elect(1).await;
        let _new = h.elect(2).await;
        let w = window("2026-11-08");
        let now = at("2026-11-09T10:00:00Z");
        let claimed = h.exports.claim(&old, id, w, false, now).await;
        assert!(matches!(
            claimed,
            Err(ExportStoreError::Fenced(JobError::Fenced { .. }))
        ));
        let rows = sqlx::query_scalar!(
            "SELECT count(*) AS \"n!\" FROM export_runs WHERE integration_id = $1",
            to_uuid(id.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(rows, 0);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn rows_sum_to_the_rollup_total() {
    bounded(async {
        let h = harness("export_rows").await;
        let org_a = OrgId::new(Ulid::from_parts(1, 1));
        let org_b = OrgId::new(Ulid::from_parts(2, 2));
        let (a, b) = (org_a.ulid().to_string(), org_b.ulid().to_string());
        h.rollup("org", &a, "day", "2026-11-08", "1.25", "0.50")
            .await;
        h.rollup("org", &b, "day", "2026-11-08", "2.50", "0.25")
            .await;
        h.rollup("org", &a, "day", "2026-11-09", "9.00", "9.00")
            .await;
        h.rollup("org", &a, "month", "2026-11-01", "99.00", "99.00")
            .await;
        h.rollup("team", &a, "day", "2026-11-08", "1.25", "0.50")
            .await;
        h.rollup("key", &a, "day", "2026-11-08", "1.25", "0.50")
            .await;
        let w = window("2026-11-08");

        let rows = h.exports.org_rows(w, None).await.unwrap();
        let focus = rows_of(&rows, "USD").unwrap();
        let billed: Decimal = focus.iter().map(|row| row.billed_cost).sum();
        let metered: Decimal = focus.iter().map(|row| row.metered_only_cost).sum();
        let want = sqlx::query!(
            "SELECT sum(cost) AS \"cost!\", sum(metered_only_cost) AS \"metered!\"
               FROM spend_rollups
              WHERE scope_type = 'org' AND period_type = 'day' AND period_start = '2026-11-08'"
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!((rows.len(), billed, metered), (2, want.cost, want.metered));
        assert_eq!(billed, Decimal::new(375, 2));
        assert_eq!(
            metered,
            Decimal::new(75, 2),
            "metered-only cost is exported as its own column"
        );

        let only_a = BTreeSet::from([org_a]);
        let narrowed = h.exports.org_rows(w, Some(&only_a)).await.unwrap();
        assert_eq!(narrowed.len(), 1);
        assert_eq!(narrowed[0].values["org_id"], a);

        let again = h.exports.org_rows(w, None).await.unwrap();
        let ids: Vec<_> = rows.iter().map(|row| row.event_id).collect();
        assert_eq!(
            ids,
            again.iter().map(|row| row.event_id).collect::<Vec<_>>(),
            "a row has the same id in every run"
        );
        assert_ne!(ids[0], ids[1]);
        assert!(
            h.exports
                .org_rows(window("2026-11-07"), None)
                .await
                .unwrap()
                .is_empty()
        );
        h.close().await;
    })
    .await;
}

fn sums(rows: &[litellm_ports::integration::ExportRow]) -> (Decimal, Decimal) {
    let focus = rows_of(rows, "USD").unwrap();
    (
        focus.iter().map(|row| row.billed_cost).sum(),
        focus.iter().map(|row| row.metered_only_cost).sum(),
    )
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn org_team_rows_carry_the_team_and_still_sum_to_the_org_total() {
    bounded(async {
        let h = harness("export_org_team").await;
        let org_a = OrgId::new(Ulid::from_parts(1, 1));
        let org_b = OrgId::new(Ulid::from_parts(2, 2));
        let (a, b) = (org_a.ulid().to_string(), org_b.ulid().to_string());
        let (t1, t2, t3) = (
            Ulid::from_parts(3, 3).to_string(),
            Ulid::from_parts(4, 4).to_string(),
            Ulid::from_parts(5, 5).to_string(),
        );

        h.rollup("org", &a, "day", "2026-11-08", "1.25", "0.50")
            .await;
        h.rollup_counts(
            "org_team",
            &format!("{a}:{t1}"),
            "day",
            "2026-11-08",
            "0.75",
            "0.30",
            (6, 3, 1),
        )
        .await;
        h.rollup_counts(
            "org_team",
            &format!("{a}:{t2}"),
            "day",
            "2026-11-08",
            "0.50",
            "0.20",
            (4, 2, 1),
        )
        .await;
        h.rollup("org", &b, "day", "2026-11-08", "2.50", "0.25")
            .await;
        h.rollup(
            "org_team",
            &format!("{b}:{t3}"),
            "day",
            "2026-11-08",
            "2.50",
            "0.25",
        )
        .await;

        h.rollup("org", &a, "day", "2026-11-07", "4.00", "1.00")
            .await;

        h.rollup("org", &a, "day", "2026-11-06", "3.00", "0.90")
            .await;
        h.rollup(
            "org_team",
            &format!("{a}:{t1}"),
            "day",
            "2026-11-06",
            "1.00",
            "0.40",
        )
        .await;

        let full = h
            .exports
            .org_rows(window("2026-11-08"), None)
            .await
            .unwrap();
        let teams: Vec<(String, String)> = full
            .iter()
            .map(|row| {
                (
                    row.values["org_id"].as_str().unwrap().to_owned(),
                    row.values["team_id"].as_str().unwrap().to_owned(),
                )
            })
            .collect();
        assert_eq!(
            teams,
            vec![
                (a.clone(), t1.clone()),
                (a.clone(), t2.clone()),
                (b.clone(), t3.clone())
            ]
        );
        assert_eq!(sums(&full), (Decimal::new(375, 2), Decimal::new(75, 2)));

        let legacy = h
            .exports
            .org_rows(window("2026-11-07"), None)
            .await
            .unwrap();
        assert_eq!(legacy.len(), 1);
        assert_eq!(
            legacy[0].values["team_id"], "",
            "a day with no org_team rows has no team"
        );
        assert_eq!(sums(&legacy), (Decimal::new(400, 2), Decimal::new(100, 2)));

        let partial = h
            .exports
            .org_rows(window("2026-11-06"), None)
            .await
            .unwrap();
        let teams: BTreeSet<String> = partial
            .iter()
            .map(|row| row.values["team_id"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(teams, BTreeSet::from([String::new(), t1.clone()]));
        assert_eq!(
            sums(&partial),
            (Decimal::new(300, 2), Decimal::new(90, 2)),
            "what the org row has beyond its team rows is exported without a team"
        );

        let only_b = BTreeSet::from([org_b]);
        let narrowed = h
            .exports
            .org_rows(window("2026-11-08"), Some(&only_b))
            .await
            .unwrap();
        assert_eq!(narrowed.len(), 1);
        assert_eq!(narrowed[0].values["team_id"], t3);

        let ids: Vec<_> = full.iter().map(|row| row.event_id).collect();
        let again = h
            .exports
            .org_rows(window("2026-11-08"), None)
            .await
            .unwrap();
        assert_eq!(
            ids,
            again.iter().map(|row| row.event_id).collect::<Vec<_>>()
        );
        assert_eq!(
            ids.iter().collect::<BTreeSet<_>>().len(),
            3,
            "every team row has its own id"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn manual_requests_are_queued_once_taken_once_and_refused_while_a_run_is_active() {
    bounded(async {
        let h = harness("export_requests").await;
        let id = h.destination().await;
        let other = h.destination().await;
        let lease = h.elect(1).await;
        let now = at("2026-11-09T10:00:00Z");

        assert_eq!(
            h.exports.request(id, now).await,
            Ok(ExportRequested::Queued)
        );
        assert_eq!(
            h.exports.request(id, now).await,
            Ok(ExportRequested::Queued),
            "asking twice is one request"
        );
        assert_eq!(
            h.exports.request(other, now).await,
            Ok(ExportRequested::Queued)
        );
        let taken: BTreeSet<IntegrationId> =
            h.exports.take(&lease).await.unwrap().into_iter().collect();
        assert_eq!(taken, BTreeSet::from([id, other]));
        assert!(h.exports.take(&lease).await.unwrap().is_empty());

        assert!(
            h.exports
                .claim(&lease, id, window("2026-11-09"), false, now)
                .await
                .unwrap()
        );
        assert_eq!(
            h.exports
                .request(id, now + SignedDuration::from_secs(60))
                .await,
            Ok(ExportRequested::Running)
        );
        assert_eq!(
            h.exports
                .request(id, now + SignedDuration::from_secs(3600))
                .await,
            Ok(ExportRequested::Queued),
            "a claim nobody finished for a long time does not block a request"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_deposed_leader_takes_no_requests() {
    bounded(async {
        let h = harness("export_requests_fence").await;
        let id = h.destination().await;
        let old = h.elect(1).await;
        let _new = h.elect(2).await;
        h.exports
            .request(id, at("2026-11-09T10:00:00Z"))
            .await
            .unwrap();
        assert!(matches!(
            h.exports.take(&old).await,
            Err(ExportStoreError::Fenced(JobError::Fenced { .. }))
        ));
        let queued = sqlx::query_scalar!("SELECT count(*) AS \"n!\" FROM export_requests")
            .fetch_one(&h.pool)
            .await
            .unwrap();
        assert_eq!(queued, 1);
        h.close().await;
    })
    .await;
}
