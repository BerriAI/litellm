//! P2 background jobs (plan Task 16 Step 4b, R3; D28).

use std::time::Duration;

use litellm_app::jobs::{IdempotencyCleanup, Job, Schedule};
use litellm_domain::ids::InstanceId;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::jobs::PgJobLock;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::jobs::{JobError, JobLock};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use ulid::Ulid;

use crate::support::bounded;

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn idempotency_records_expire() {
    bounded(async {
        let db = TestDb::fresh("jobs_p2_idempotency_expire").unwrap();
        let pool = db.pool().await.unwrap();
        let cfg = PoolsConfig {
            url: SecretValue::new(db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(5),
            analytics_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-jobs-p2".to_owned(),
            close_timeout: Duration::from_secs(30),
        };
        let pools = PgPools::connect(&cfg).await.unwrap();
        sqlx::query!(
            "INSERT INTO idempotency_keys (principal_id, key, request_sha256, completed,
                                           resource_id, expires_at)
             SELECT 'user:01J0000000000000000000000', k, repeat('a', 64), true, 'x', at
               FROM (VALUES ('expired', now() - interval '1 second'),
                            ('live', now() + interval '1 hour')) AS v(k, at)"
        )
        .execute(&pool)
        .await
        .unwrap();
        let job = IdempotencyCleanup {
            repo: PgIdempotencyRepo::new(&pools),
        };
        assert_eq!(job.name().0, "idempotency_cleanup");
        assert_eq!(job.schedule(), Schedule::Every(Duration::from_secs(3600)));
        assert!(job.admin_only());

        let lock = PgJobLock::connect(
            &SecretValue::new(db.url()),
            InstanceId::new(Ulid::new()),
            &pools,
            Duration::from_secs(5),
        )
        .await
        .unwrap();
        let stale = lock.try_acquire(job.name()).await.unwrap().unwrap();
        lock.release(&stale).await.unwrap();
        let lease = lock.try_acquire(job.name()).await.unwrap().unwrap();
        let fenced = job.run_once(&stale).await;
        assert!(matches!(fenced, Err(JobError::Fenced { .. })), "{fenced:?}");
        let keys = |pool: sqlx::PgPool| async move {
            sqlx::query_scalar!("SELECT key FROM idempotency_keys ORDER BY key")
                .fetch_all(&pool)
                .await
                .unwrap()
        };
        assert_eq!(keys(pool.clone()).await, ["expired", "live"]);

        job.run_once(&lease).await.unwrap();
        assert_eq!(keys(pool.clone()).await, ["live"]);
        lock.release(&lease).await.unwrap();
        lock.close().await;
        pools.close().await.unwrap();
    })
    .await;
}
