use std::time::{Duration, Instant};

use litellm_infra_postgres::durability::{self, Durability, DurabilityStatus};
use litellm_infra_postgres::error::PoolError;
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;

use super::bounded;

fn config(db: &TestDb) -> PoolsConfig {
    PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-pools".to_owned(),
        close_timeout: Duration::from_secs(30),
    }
}

async fn sleep_half_second(pool: &PgPool) -> Result<i32, sqlx::Error> {
    sqlx::query_scalar!(r#"SELECT 1 AS "one!" FROM pg_sleep(0.5)"#)
        .fetch_one(pool)
        .await
}

async fn setting(pool: &PgPool, name: &str) -> String {
    sqlx::query_scalar!(r#"SELECT current_setting($1) AS "value!""#, name)
        .fetch_one(pool)
        .await
        .unwrap()
}

#[test]
fn test_pool_sizes_stay_within_budget() {
    let s = test_pool_sizes();
    assert!(s.auth + s.admission + s.admin + s.jobs + s.analytics <= 6);
}

#[test]
fn default_pool_sizes_match_the_design() {
    let s = PoolSizes::default();
    assert_eq!(
        (s.auth, s.admission, s.admin, s.jobs, s.analytics),
        (8, 32, 8, 4, 4)
    );
}

#[tokio::test]
async fn pools_are_isolated() {
    bounded(async {
        let db = TestDb::fresh("pools_are_isolated").unwrap();
        let mut cfg = config(&db);
        cfg.sizes.admin = 1;
        cfg.acquire_timeout = Duration::from_millis(300);
        let pools = PgPools::connect(&cfg).await.unwrap();

        let held = pools.admin().acquire().await.unwrap();
        let started = Instant::now();
        let err = pools.admin().acquire().await.unwrap_err();
        assert!(matches!(err, sqlx::Error::PoolTimedOut), "{err:?}");
        assert!(started.elapsed() >= Duration::from_millis(250));

        let admission = pools.admission().acquire().await.unwrap();
        drop(admission);
        drop(held);
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn analytics_pool_applies_statement_timeout() {
    bounded(async {
        let db = TestDb::fresh("analytics_statement_timeout").unwrap();
        let mut cfg = config(&db);
        cfg.analytics_statement_timeout = Duration::from_millis(200);
        let pools = PgPools::connect(&cfg).await.unwrap();

        let err = sleep_half_second(pools.analytics()).await.unwrap_err();
        let sqlx::Error::Database(db_err) = err else {
            panic!("expected a database error, got {err:?}");
        };
        assert_eq!(db_err.code().as_deref(), Some("57014"));
        assert_eq!(sleep_half_second(pools.admission()).await.unwrap(), 1);
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn admission_pool_applies_its_own_statement_timeout() {
    bounded(async {
        let db = TestDb::fresh("admission_statement_timeout").unwrap();
        let mut cfg = config(&db);
        cfg.admission_statement_timeout = Duration::from_millis(200);
        let pools = PgPools::connect(&cfg).await.unwrap();

        let err = sleep_half_second(pools.admission()).await.unwrap_err();
        let sqlx::Error::Database(db_err) = err else {
            panic!("expected a database error, got {err:?}");
        };
        assert_eq!(db_err.code().as_deref(), Some("57014"));
        assert_eq!(
            setting(pools.admission(), "statement_timeout").await,
            "200ms"
        );
        for other in [pools.auth(), pools.admin(), pools.jobs()] {
            assert_eq!(sleep_half_second(other).await.unwrap(), 1);
        }
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn pooled_sessions_never_lower_synchronous_commit() {
    bounded(async {
        let db = TestDb::fresh("pools_synchronous_commit").unwrap();
        let pools = PgPools::connect(&config(&db)).await.unwrap();
        for pool in [
            pools.auth(),
            pools.admission(),
            pools.admin(),
            pools.jobs(),
            pools.analytics(),
        ] {
            assert_eq!(setting(pool, "synchronous_commit").await, "on");
        }
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn sync_replicated_on_single_node_is_unavailable() {
    bounded(async {
        let db = TestDb::fresh("durability_sync_replicated").unwrap();
        let pool = db.pool().await.unwrap();
        let status = durability::check(&pool, Durability::SyncReplicated)
            .await
            .unwrap();
        let DurabilityStatus::SyncReplicationUnavailable { reason } = status else {
            panic!("expected SyncReplicationUnavailable, got {status:?}");
        };
        assert!(reason.contains("synchronous_standby_names"), "{reason}");
    })
    .await;
}

#[tokio::test]
async fn single_node_dev_is_reported() {
    bounded(async {
        let db = TestDb::fresh("durability_single_node").unwrap();
        let pool = db.pool().await.unwrap();
        let status = durability::check(&pool, Durability::SingleNodeDev)
            .await
            .unwrap();
        assert_eq!(status, DurabilityStatus::SingleNodeDev);
    })
    .await;
}

#[tokio::test]
async fn persist_probe_commits_a_write_transaction() {
    bounded(async {
        let db = TestDb::fresh("persist_probe").unwrap();
        let pool = db.pool().await.unwrap();
        let xid = durability::persist_probe(&pool, Duration::from_secs(2))
            .await
            .unwrap();
        let status = sqlx::query_scalar!(
            r#"SELECT pg_xact_status($1::text::xid8) AS "status""#,
            xid.to_string()
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(status.as_deref(), Some("committed"));
    })
    .await;
}

#[tokio::test]
async fn close_is_bounded_when_a_connection_is_leaked() {
    bounded(async {
        let db = TestDb::fresh("pools_close_bounded").unwrap();
        let mut cfg = config(&db);
        cfg.close_timeout = Duration::from_secs(1);
        let pools = PgPools::connect(&cfg).await.unwrap();

        let leaked = pools.admission().acquire().await.unwrap();
        let started = Instant::now();
        let err = pools.close().await.unwrap_err();
        assert!(
            matches!(err, PoolError::CloseTimeout { pool: "admission" }),
            "{err:?}"
        );
        assert!(started.elapsed() < Duration::from_secs(5));
        drop(leaked);
    })
    .await;
}

#[tokio::test]
async fn zero_timeouts_are_rejected() {
    bounded(async {
        let db = TestDb::fresh("pools_zero_timeouts").unwrap();
        let mut cfg = config(&db);
        cfg.close_timeout = Duration::ZERO;
        let err = PgPools::connect(&cfg).await.unwrap_err();
        assert!(matches!(err, PoolError::Config(_)), "{err:?}");

        let mut cfg = config(&db);
        cfg.analytics_statement_timeout = Duration::ZERO;
        let err = PgPools::connect(&cfg).await.unwrap_err();
        assert!(matches!(err, PoolError::Config(_)), "{err:?}");

        let mut cfg = config(&db);
        cfg.admission_statement_timeout = Duration::ZERO;
        let err = PgPools::connect(&cfg).await.unwrap_err();
        assert!(matches!(err, PoolError::Config(_)), "{err:?}");
    })
    .await;
}

#[tokio::test]
async fn single_node_has_no_sync_standby() {
    bounded(async {
        let db = TestDb::fresh("durability_no_standby").unwrap();
        let pool = db.pool().await.unwrap();
        assert!(!durability::has_sync_standby(&pool).await.unwrap());
    })
    .await;
}
