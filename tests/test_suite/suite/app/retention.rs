use std::sync::Arc;
use std::time::Duration;

use litellm_app::UlidGen;
use litellm_app::SystemClock;
use litellm_app::cache::retention::{RetentionDefaults, SnapshotRetention};
use litellm_app::config::{ReloadConfig, Reloader, SnapshotHandle};
use litellm_domain::cache::cache_ttl;
use litellm_domain::cost::catalog::parse_document;
use litellm_domain::ids::{OrgId, TeamId};
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_ports::cache::{RetentionError, RetentionSource};
use litellm_ports::catalog::{CatalogStore, DocKind};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;

const DAY: u64 = 86_400;

const DEFAULTS: RetentionDefaults = RetentionDefaults {
    request_log_days: 30,
    body_days: 7,
};

struct Env {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    ids: FixtureIds,
}

async fn env(case: &str) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let ids = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(30),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-retention".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    Env {
        _db: db,
        pool,
        pools,
        ids,
    }
}

impl Env {
    async fn set_days(&self, org_days: Option<i32>, team_days: Option<i32>) {
        sqlx::query!(
            "UPDATE organizations SET request_log_retention_days = $2 WHERE id = $1",
            to_uuid(self.ids.org),
            org_days
        )
        .execute(&self.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE teams SET body_retention_days = $2 WHERE id = $1",
            to_uuid(self.ids.team),
            team_days
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    async fn snapshot(&self) -> SnapshotHandle {
        let source = PgSnapshotSource::new(
            &self.pools,
            SecretValue::new(self._db.url()),
            format!("litellm-test-retention-listen-{}", Ulid::new()),
        );
        let catalog = PgCatalogStore::new(&self.pools, Arc::new(UlidGen));
        let document = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
        catalog
            .upsert_embedded(
                DocKind::PriceCatalog,
                EMBEDDED_PRICE_CATALOG,
                &document,
                &[],
            )
            .await
            .unwrap();
        let (mut reloader, handle) = Reloader::new(
            source,
            catalog,
            SystemClock,
            ReloadConfig {
                check_interval: Duration::from_secs(3600),
                deadline: Duration::from_secs(120),
            },
        );
        reloader.start().await.unwrap();
        handle
    }

    fn org(&self) -> OrgId {
        OrgId::new(self.ids.org)
    }

    fn team(&self) -> TeamId {
        TeamId::new(self.ids.team)
    }
}

#[tokio::test]
async fn retention_source_reads_org_and_team_columns_in_seconds() {
    let e = env("p9_retention_columns").await;
    e.set_days(Some(2), Some(3)).await;
    let source = SnapshotRetention::new(e.snapshot().await, DEFAULTS);
    let limits = source.limits(e.org(), e.team()).await.unwrap();
    assert_eq!(limits.org, Some(Duration::from_secs(2 * DAY)));
    assert_eq!(limits.team, Some(Duration::from_secs(3 * DAY)));
}

#[tokio::test]
async fn null_columns_use_the_platform_default() {
    let e = env("p9_retention_default").await;
    let source = SnapshotRetention::new(e.snapshot().await, DEFAULTS);
    let limits = source.limits(e.org(), e.team()).await.unwrap();
    assert_eq!(limits.org, Some(Duration::from_secs(30 * DAY)));
    assert_eq!(limits.team, Some(Duration::from_secs(7 * DAY)));
    e.set_days(Some(1), None).await;
    let mixed = SnapshotRetention::new(e.snapshot().await, DEFAULTS)
        .limits(e.org(), e.team())
        .await
        .unwrap();
    assert_eq!(mixed.org, Some(Duration::from_secs(DAY)));
    assert_eq!(mixed.team, Some(Duration::from_secs(7 * DAY)));
}

#[tokio::test]
async fn zero_days_yields_a_zero_limit_that_cache_ttl_turns_into_none() {
    let e = env("p9_retention_zero").await;
    for (org_days, team_days) in [(Some(0), None), (None, Some(0)), (Some(0), Some(0))] {
        e.set_days(org_days, team_days).await;
        let limits = SnapshotRetention::new(e.snapshot().await, DEFAULTS)
            .limits(e.org(), e.team())
            .await
            .unwrap();
        assert_eq!(
            cache_ttl(Duration::from_secs(600), &limits),
            None,
            "{org_days:?} {team_days:?}"
        );
    }
    e.set_days(Some(1), Some(1)).await;
    let limits = SnapshotRetention::new(e.snapshot().await, DEFAULTS)
        .limits(e.org(), e.team())
        .await
        .unwrap();
    assert_eq!(
        cache_ttl(Duration::from_secs(600), &limits),
        Some(Duration::from_secs(600))
    );
}

#[tokio::test]
async fn unreadable_snapshot_returns_unavailable() {
    let e = env("p9_retention_unavailable").await;
    let source = SnapshotRetention::new(e.snapshot().await, DEFAULTS);
    let other = TeamId::new(Ulid::new());
    assert_eq!(
        source.limits(e.org(), other).await,
        Err(RetentionError::Unavailable)
    );
    assert_eq!(
        source.limits(OrgId::new(Ulid::new()), e.team()).await,
        Err(RetentionError::Unavailable)
    );
}

#[test]
fn startup_no_longer_injects_retention_not_recorded() {
    let startup = std::fs::read_to_string(
        litellm_test_suite::workspace_root().join("crates/server/src/startup.rs"),
    )
    .unwrap();
    assert!(!startup.contains("RetentionNotRecorded"));
    assert!(startup.contains("SnapshotRetention::new"));
}
