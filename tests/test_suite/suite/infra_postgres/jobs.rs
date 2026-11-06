use std::time::Duration;

use litellm_domain::ids::InstanceId;
use litellm_infra_postgres::ids::{to_uuid, ts_from_micros};
use litellm_infra_postgres::jobs::{PgJobLock, PgJobRunRepo, fence, job_lock_key};
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::jobs::{JobError, JobLock, JobName, JobRunRepo, LeaderEpoch, LeaderLease};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sha2::{Digest, Sha256};
use sqlx::PgPool;
use ulid::Ulid;

use super::bounded;
use crate::support::wait_for_lock_waiters;

const JOB: JobName = JobName("infra_jobs_test");

/// Production default (the scheduler's 5 s election interval).
const ELECTION_TIMEOUT: Duration = Duration::from_secs(5);

struct Harness {
    _db: TestDb,
    url: SecretValue,
    pool: PgPool,
    pools: PgPools,
}

async fn harness(case: &str) -> Harness {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let cfg = PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-jobs-pools".to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    let pools = PgPools::connect(&cfg).await.unwrap();
    Harness {
        url: SecretValue::new(db.url()),
        _db: db,
        pool,
        pools,
    }
}

impl Harness {
    async fn lock(&self) -> (InstanceId, PgJobLock) {
        self.lock_with(ELECTION_TIMEOUT).await
    }

    async fn lock_with(&self, election_timeout: Duration) -> (InstanceId, PgJobLock) {
        let instance = InstanceId::new(Ulid::new());
        let lock = PgJobLock::connect(&self.url, instance, &self.pools, election_timeout)
            .await
            .unwrap();
        (instance, lock)
    }

    async fn sessions_named(&self, application_name: &str) -> i64 {
        sqlx::query_scalar!(
            "SELECT count(*) AS \"n!\" FROM pg_stat_activity \
             WHERE datname = current_database() AND application_name = $1",
            application_name
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    async fn terminate(&self, application_name: &str) {
        let killed = sqlx::query_scalar!(
            "SELECT pg_terminate_backend(pid) AS \"killed!\" FROM pg_stat_activity \
             WHERE datname = current_database() AND application_name = $1",
            application_name
        )
        .fetch_all(&self.pool)
        .await
        .unwrap();
        assert_eq!(killed, vec![true]);
    }

    async fn close(self, locks: Vec<PgJobLock>) {
        for lock in locks {
            lock.close().await;
        }
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }
}

/// Retries `try_acquire` until it wins: a terminated backend releases its locks only once it
/// has exited, shortly after `pg_terminate_backend` returns.
async fn acquire_eventually(lock: &PgJobLock) -> LeaderLease {
    for _ in 0..50 {
        if let Some(lease) = lock.try_acquire(JOB).await.unwrap() {
            return lease;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("lock was never acquired");
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn lock_connections_have_per_instance_application_names() {
    bounded(async {
        let h = harness("jobs_app_names").await;
        let (id_a, lock_a) = h.lock().await;
        let (id_b, lock_b) = h.lock().await;
        let expected_a = format!("litellm_jobs_{}", id_a.ulid().to_string().to_lowercase());
        let expected_b = format!("litellm_jobs_{}", id_b.ulid().to_string().to_lowercase());
        assert_eq!(lock_a.application_name(), expected_a);
        assert_eq!(lock_b.application_name(), expected_b);
        assert_ne!(lock_a.application_name(), lock_b.application_name());
        assert_eq!(h.sessions_named(lock_a.application_name()).await, 1);
        assert_eq!(h.sessions_named(lock_b.application_name()).await, 1);
        h.close(vec![lock_a, lock_b]).await;
    })
    .await;
}

#[test]
#[serial_test::serial(pg_heavy)]
fn job_lock_key_is_stable() {
    let digest = Sha256::digest(b"litellm-job:heartbeat_cleanup");
    let mut prefix = [0u8; 8];
    prefix.copy_from_slice(&digest[..8]);
    assert_eq!(
        job_lock_key("heartbeat_cleanup"),
        i64::from_be_bytes(prefix)
    );
    assert_ne!(job_lock_key("heartbeat_cleanup"), job_lock_key("other"));
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn only_one_instance_wins_the_lock() {
    bounded(async {
        let h = harness("jobs_one_winner").await;
        let (id_a, lock_a) = h.lock().await;
        let (_, lock_b) = h.lock().await;
        let lease = lock_a.try_acquire(JOB).await.unwrap().unwrap();
        assert_eq!(lease.job, JOB);
        assert_eq!(lease.instance, id_a);
        assert_eq!(lease.epoch, LeaderEpoch(1));
        assert_eq!(lease.last_started, None);
        assert_eq!(lock_b.try_acquire(JOB).await.unwrap(), None);
        h.close(vec![lock_a, lock_b]).await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn each_election_increments_leader_epoch() {
    bounded(async {
        let h = harness("jobs_epoch_increments").await;
        let (_, lock_a) = h.lock().await;
        let (id_b, lock_b) = h.lock().await;
        let lease_a = lock_a.try_acquire(JOB).await.unwrap().unwrap();
        assert_eq!(lease_a.epoch, LeaderEpoch(1));
        PgJobRunRepo::new(&h.pools)
            .record_start(&lease_a)
            .await
            .unwrap();
        lock_a.release(&lease_a).await.unwrap();
        let lease_b = lock_b.try_acquire(JOB).await.unwrap().unwrap();
        assert_eq!(lease_b.epoch, LeaderEpoch(2));
        let row = sqlx::query!(
            "SELECT leader_epoch, leader_instance_id, \
             (extract(epoch from elected_at) * 1000000)::bigint AS \"elected_us?\" \
             , (extract(epoch from last_started_at) * 1000000)::bigint AS \"started_us?\" \
             FROM job_runs WHERE job_name = $1",
            JOB.0
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(row.leader_epoch, 2);
        assert_eq!(row.leader_instance_id, Some(to_uuid(id_b.ulid())));
        assert!(row.elected_us.is_some());
        let started = ts_from_micros(row.started_us.unwrap()).unwrap();
        assert_eq!(lease_b.last_started, Some(started));
        h.close(vec![lock_a, lock_b]).await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn old_leader_transaction_is_rejected_after_takeover() {
    bounded(async {
        let h = harness("jobs_takeover").await;
        let (_, lock_a) = h.lock().await;
        let (_, lock_b) = h.lock().await;
        let lease_a = lock_a.try_acquire(JOB).await.unwrap().unwrap();
        assert_eq!(lease_a.epoch, LeaderEpoch(1));
        let mut lost_a = lock_a.lost();
        assert!(!*lost_a.borrow());

        h.terminate(lock_a.application_name()).await;
        assert_eq!(h.sessions_named(lock_b.application_name()).await, 1);
        tokio::time::timeout(Duration::from_secs(5), lost_a.wait_for(|lost| *lost))
            .await
            .unwrap()
            .unwrap();

        let lease_b = acquire_eventually(&lock_b).await;
        assert_eq!(lease_b.epoch, LeaderEpoch(2));
        assert_eq!(h.sessions_named(lock_b.application_name()).await, 1);

        let mut tx = h.pools.jobs().begin().await.unwrap();
        assert_eq!(
            fence(&mut tx, &lease_a).await,
            Err(JobError::Fenced {
                mine: LeaderEpoch(1),
                current: LeaderEpoch(2)
            })
        );
        sqlx::query!(
            "UPDATE job_runs SET last_error = 'a' WHERE job_name = $1",
            JOB.0
        )
        .execute(&mut *tx)
        .await
        .unwrap();
        tx.rollback().await.unwrap();
        let last_error =
            sqlx::query_scalar!("SELECT last_error FROM job_runs WHERE job_name = $1", JOB.0)
                .fetch_one(&h.pool)
                .await
                .unwrap();
        assert_eq!(last_error, None);

        let mut tx = h.pools.jobs().begin().await.unwrap();
        fence(&mut tx, &lease_b).await.unwrap();
        tx.rollback().await.unwrap();
        h.close(vec![lock_a, lock_b]).await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn epoch_bump_waits_for_in_flight_fenced_tx() {
    bounded(async {
        let h = harness("jobs_bump_waits").await;
        let (_, lock_a) = h.lock().await;
        let (_, lock_b) = h.lock().await;
        let lease_a = lock_a.try_acquire(JOB).await.unwrap().unwrap();

        let mut tx_a = h.pool.begin().await.unwrap();
        fence(&mut tx_a, &lease_a).await.unwrap();
        lock_a.release(&lease_a).await.unwrap();

        let contender = lock_b.clone();
        let election = tokio::spawn(async move { contender.try_acquire(JOB).await });
        wait_for_lock_waiters(&h.pool, 1).await;
        assert!(!election.is_finished(), "epoch bump did not wait");

        tx_a.commit().await.unwrap();
        let lease_b = tokio::time::timeout(Duration::from_secs(5), election)
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(lease_b.epoch, LeaderEpoch(2));

        let mut tx_a = h.pool.begin().await.unwrap();
        assert_eq!(
            fence(&mut tx_a, &lease_a).await,
            Err(JobError::Fenced {
                mine: LeaderEpoch(1),
                current: LeaderEpoch(2)
            })
        );
        tx_a.rollback().await.unwrap();
        h.close(vec![lock_a, lock_b]).await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn election_gives_up_after_lock_timeout() {
    bounded(async {
        let h = harness("jobs_election_timeout").await;
        let (_, lock_a) = h.lock().await;
        let (_, lock_b) = h.lock_with(Duration::from_millis(300)).await;
        let lease_a = lock_a.try_acquire(JOB).await.unwrap().unwrap();

        // A frozen leader: a fenced transaction that never ends on its own.
        let mut frozen = h.pool.begin().await.unwrap();
        fence(&mut frozen, &lease_a).await.unwrap();
        lock_a.release(&lease_a).await.unwrap();

        let started = tokio::time::Instant::now();
        let blocked = tokio::time::timeout(Duration::from_secs(3), lock_b.try_acquire(JOB)).await;
        let waited = started.elapsed();
        frozen.commit().await.unwrap();
        assert!(
            matches!(blocked, Ok(Err(JobError::Db(_)))),
            "election did not give up: {blocked:?}"
        );
        assert!(
            waited < Duration::from_secs(2),
            "election waited {waited:?}"
        );

        // The failed election released its lock and left the epoch unchanged.
        let lease_b = lock_b.try_acquire(JOB).await.unwrap().unwrap();
        assert_eq!(lease_b.epoch, LeaderEpoch(2));
        h.close(vec![lock_a, lock_b]).await;
    })
    .await;
}
