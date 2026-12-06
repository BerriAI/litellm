//! The retention job of the smart router and telemetry tables (design §8.16, §8.24.7, §8.23.12) over
//! real PostgreSQL: it removes the expired baseline observations, comparisons, folded-event markers
//! and telemetry reports and nothing else, and a deposed leader removes nothing.

use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use litellm_app::jobs::{Job, PlatformRetention, PlatformRetentionDays};
use litellm_domain::ids::{ApiKeyId, InstanceId, ModelGroupId, TeamId};
use litellm_infra_postgres::autorouter_baseline::PgAutorouterBaselineStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::smart_rollups::PgSmartRollupStore;
use litellm_infra_postgres::telemetry_reports::PgTelemetryReportStore;
use litellm_ports::autorouter_baseline::{AutorouterBaselineStore, NewObservation};
use litellm_ports::clock::Clock;
use litellm_ports::jobs::{JobError, JobName, LeaderEpoch, LeaderLease};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;
use uuid::Uuid;

use crate::support::bounded;

const JOB: JobName = JobName("platform_retention");
const DAYS: PlatformRetentionDays = PlatformRetentionDays {
    autorouter_baseline: 30,
    smart_rollup_events: 30,
    telemetry_reports: 30,
};

struct FixedClock(Timestamp);

impl Clock for FixedClock {
    fn now(&self) -> Timestamp {
        self.0
    }
}

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    ids: FixtureIds,
    group: ModelGroupId,
    now: Timestamp,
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
        application_name: "litellm-test-platform-retention".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let ids = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let group = Ulid::new();
    sqlx::query!(
        "INSERT INTO model_groups (id, owner_org, name) VALUES ($1, NULL, 'fast')",
        to_uuid(group),
    )
    .execute(&pool)
    .await
    .unwrap();
    Harness {
        _db: db,
        pool,
        pools,
        ids,
        group: ModelGroupId::new(group),
        now: Timestamp::now(),
    }
}

impl Harness {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    fn days_ago(&self, days: i64) -> Timestamp {
        self.now
            .checked_sub(SignedDuration::from_hours(24 * days))
            .unwrap()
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

    /// An observation of `scope` that started `days` days ago; the comparison is last touched then.
    async fn observe(&self, scope: &str, days: i64) {
        let store = PgAutorouterBaselineStore::new(&self.pools);
        let started_at = self.days_ago(days);
        store
            .record_observation(&NewObservation {
                request_id: Ulid::new(),
                scope: scope.to_owned(),
                team: TeamId::new(self.ids.team),
                key: Some(ApiKeyId::new(self.ids.key)),
                router_group: self.group,
                session_hash: scope.to_owned(),
                initial_equivalent: false,
                started_at,
                data: "digest-and-counts".to_owned(),
            })
            .await
            .unwrap();
        sqlx::query!(
            "UPDATE autorouter_baseline_comparisons
                SET updated_at = timestamptz 'epoch' + $2::bigint * interval '1 second'
              WHERE scope = $1",
            scope,
            started_at.as_second(),
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    async fn fold(&self, days: i64) -> Uuid {
        let event = to_uuid(Ulid::new());
        let at = self.days_ago(days).as_second();
        sqlx::query!(
            "INSERT INTO smart_router_rollup_events (event_id, event_at, applied_at)
             VALUES ($1, timestamptz 'epoch' + $2::bigint * interval '1 second',
                     timestamptz 'epoch' + $2::bigint * interval '1 second')",
            event,
            at,
        )
        .execute(&self.pool)
        .await
        .unwrap();
        event
    }

    /// A telemetry report created `days` days ago over a window that ended then.
    async fn report(&self, days: i64) -> Uuid {
        let id = to_uuid(Ulid::new());
        let at = self.days_ago(days).as_second();
        sqlx::query!(
            "INSERT INTO telemetry_reports (id, window_start, window_end, report, created_at)
             VALUES ($1, timestamptz 'epoch' + $2::bigint * interval '1 second' - interval '300 seconds',
                     timestamptz 'epoch' + $2::bigint * interval '1 second',
                     '{\"schema_version\": 1}'::jsonb,
                     timestamptz 'epoch' + $2::bigint * interval '1 second')",
            id,
            at,
        )
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    async fn reports(&self) -> Vec<Uuid> {
        sqlx::query_scalar!(r#"SELECT id AS "id!" FROM telemetry_reports ORDER BY id"#)
            .fetch_all(&self.pool)
            .await
            .unwrap()
    }

    fn job(
        &self,
    ) -> PlatformRetention<
        PgAutorouterBaselineStore,
        PgSmartRollupStore,
        PgTelemetryReportStore,
        FixedClock,
    > {
        PlatformRetention {
            baseline: PgAutorouterBaselineStore::new(&self.pools),
            rollups: PgSmartRollupStore::new(&self.pools),
            telemetry: PgTelemetryReportStore::new(&self.pools),
            clock: FixedClock(self.now),
            days: DAYS,
        }
    }

    async fn observed_scopes(&self) -> Vec<String> {
        sqlx::query_scalar!(
            r#"SELECT scope AS "scope!" FROM autorouter_baseline_observations ORDER BY scope"#
        )
        .fetch_all(&self.pool)
        .await
        .unwrap()
    }

    async fn compared_scopes(&self) -> Vec<String> {
        sqlx::query_scalar!(
            r#"SELECT scope AS "scope!" FROM autorouter_baseline_comparisons ORDER BY scope"#
        )
        .fetch_all(&self.pool)
        .await
        .unwrap()
    }

    async fn markers(&self) -> Vec<Uuid> {
        sqlx::query_scalar!(
            r#"SELECT event_id AS "event_id!" FROM smart_router_rollup_events ORDER BY event_id"#
        )
        .fetch_all(&self.pool)
        .await
        .unwrap()
    }
}

#[tokio::test]
async fn retention_job_deletes_expired_baseline_rows_only() {
    bounded(async {
        let h = harness("platform_retention_expired").await;
        h.observe("autorouter-baseline:v3:old", 60).await;
        h.observe("autorouter-baseline:v3:fresh", 1).await;
        let old_marker = h.fold(60).await;
        let fresh_marker = h.fold(1).await;
        let lease = h.elect(1).await;

        h.job().run_once(&lease).await.unwrap();

        assert_eq!(
            h.observed_scopes().await,
            vec!["autorouter-baseline:v3:fresh".to_owned()],
            "the observation past its retention is gone, the fresh one stays"
        );
        assert_eq!(
            h.compared_scopes().await,
            vec!["autorouter-baseline:v3:fresh".to_owned()],
            "the comparison left without observations goes with them"
        );
        assert_eq!(
            h.markers().await,
            vec![fresh_marker],
            "only the marker past its retention is forgotten, not {old_marker}"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn retention_job_keeps_a_comparison_that_still_has_observations() {
    bounded(async {
        let h = harness("platform_retention_comparison").await;
        h.observe("autorouter-baseline:v3:session", 1).await;
        h.observe("autorouter-baseline:v3:session", 60).await;
        sqlx::query!(
            "UPDATE autorouter_baseline_comparisons SET updated_at = now() - interval '60 days'"
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let lease = h.elect(1).await;

        h.job().run_once(&lease).await.unwrap();

        assert_eq!(h.observed_scopes().await.len(), 1);
        assert_eq!(
            h.compared_scopes().await,
            vec!["autorouter-baseline:v3:session".to_owned()]
        );
        h.close().await;
    })
    .await;
}

/// Design A.3.10 #3 and §8.23.12 (Telemetry): the table `telemetry_reports` (id,
/// window_start, window_end, report JSONB, created_at) is cleaned by its retention in the same
/// daily "导出产物清理" job as the baseline rows (ruling 130: `[retention] telemetry_report_days`,
/// by `created_at`).
#[tokio::test]
async fn retention_job_deletes_telemetry_reports_past_their_retention_and_keeps_fresh_ones() {
    bounded(async {
        let h = harness("platform_retention_telemetry").await;
        let old = h.report(60).await;
        let fresh = h.report(1).await;
        let lease = h.elect(1).await;

        h.job().run_once(&lease).await.unwrap();

        assert_eq!(
            h.reports().await,
            vec![fresh],
            "the report past its retention is gone, the fresh one stays, not {old}"
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_deposed_leader_removes_nothing() {
    bounded(async {
        let h = harness("platform_retention_fenced").await;
        h.observe("autorouter-baseline:v3:old", 60).await;
        let marker = h.fold(60).await;
        let deposed = h.elect(1).await;
        h.elect(2).await;

        let refused = h.job().run_once(&deposed).await.unwrap_err();

        assert!(matches!(refused, JobError::Fenced { .. }), "{refused:?}");
        assert_eq!(h.observed_scopes().await.len(), 1);
        assert_eq!(h.compared_scopes().await.len(), 1);
        assert_eq!(h.markers().await, vec![marker]);
        h.close().await;
    })
    .await;
}
