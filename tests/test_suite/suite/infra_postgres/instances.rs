use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use litellm_domain::ids::{InstanceId, OrgId};
use litellm_infra_postgres::instances::PgInstanceRegistry;
use litellm_infra_postgres::jobs::PgJobLock;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::config::RevisionVector;
use litellm_ports::jobs::{JobError, JobLock, JobName};
use litellm_ports::ops::{InstanceHeartbeat, InstanceRegistry, RegistryError, Role};
use litellm_ports::secrets::{KekId, KekStore};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;

use super::bounded;
use crate::support::backdate_heartbeat;

const CLEANUP: JobName = JobName("heartbeat_cleanup");
const TTL: Duration = Duration::from_secs(60);

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    lock: PgJobLock,
    registry: PgInstanceRegistry,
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
        application_name: "litellm-test-instances-pools".to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    let pools = PgPools::connect(&cfg).await.unwrap();
    let lock = PgJobLock::connect(
        &SecretValue::new(db.url()),
        InstanceId::new(Ulid::new()),
        &pools,
        Duration::from_secs(5),
    )
    .await
    .unwrap();
    // Registration checks the loaded KEKs against `kek_state` (active `k1`, no data keys).
    PgKekStore::new(&pools)
        .initialize(&KekId("k1".to_owned()))
        .await
        .unwrap();
    let registry = PgInstanceRegistry::new(&pools);
    Harness {
        _db: db,
        pool,
        pools,
        lock,
        registry,
    }
}

impl Harness {
    async fn close(self) {
        self.lock.close().await;
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }
}

fn keks(ids: &[&str]) -> BTreeSet<KekId> {
    ids.iter().map(|id| KekId((*id).to_owned())).collect()
}

/// `now` truncated to whole microseconds, the precision `timestamptz` stores.
fn micros_ago(ago: Duration) -> jiff::Timestamp {
    let now = jiff::Timestamp::now().as_microsecond();
    let ago = i64::try_from(ago.as_micros()).unwrap();
    jiff::Timestamp::from_microsecond(now - ago).unwrap()
}

fn heartbeat() -> InstanceHeartbeat {
    InstanceHeartbeat {
        instance: InstanceId::new(Ulid::new()),
        role: Role::DataPlane,
        binary_version: "0.1.0-test".to_owned(),
        schema_sha256: "ab".repeat(32),
        kek_ids: keks(&["k1"]),
        applied_revisions: RevisionVector::default(),
        ready: true,
        started_at: micros_ago(Duration::from_secs(3600)),
        last_seen_at: micros_ago(Duration::ZERO),
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn heartbeat_round_trips_timestamps_and_revisions() {
    bounded(async {
        let h = harness("instances_round_trip").await;
        let org = OrgId::new(Ulid::new());
        let mut hb = heartbeat();
        // `register` ignores the client's `last_seen_at` and writes the database's `now()`.
        hb.last_seen_at = micros_ago(Duration::from_secs(600));
        hb.role = Role::Admin;
        hb.kek_ids = keks(&["k1", "k2"]);
        hb.applied_revisions = RevisionVector {
            global: 7,
            orgs: BTreeMap::from([(org, 3)]),
        };
        hb.ready = false;
        h.registry.register(&hb).await.unwrap();

        let live = h.registry.live_instances(TTL).await.unwrap();
        assert_eq!(live.len(), 1);
        let got = &live[0];
        assert_eq!(
            got.started_at.as_microsecond(),
            hb.started_at.as_microsecond()
        );
        let skew = jiff::Timestamp::now()
            .duration_since(got.last_seen_at)
            .abs();
        assert!(skew < jiff::SignedDuration::from_secs(5), "{skew:?}");
        assert_eq!(
            got,
            &InstanceHeartbeat {
                last_seen_at: got.last_seen_at,
                ..hb.clone()
            }
        );

        // A beat refreshes the reported state and moves `last_seen_at` to the database clock.
        let revisions = RevisionVector {
            global: 9,
            orgs: BTreeMap::from([(org, 4)]),
        };
        h.registry
            .beat(hb.instance, &keks(&["k2"]), &revisions, true)
            .await
            .unwrap();
        let live = h.registry.live_instances(TTL).await.unwrap();
        assert_eq!(live.len(), 1);
        let beaten = &live[0];
        assert_eq!(beaten.kek_ids, keks(&["k2"]));
        assert_eq!(beaten.applied_revisions, revisions);
        assert!(beaten.ready);
        assert_eq!(beaten.started_at, hb.started_at);
        assert!(beaten.last_seen_at >= got.last_seen_at);

        let unknown = InstanceId::new(Ulid::new());
        assert_eq!(
            h.registry
                .beat(unknown, &keks(&["k1"]), &revisions, true)
                .await,
            Err(RegistryError::NotRegistered(unknown))
        );
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn heartbeat_cleanup_deletes_only_expired() {
    bounded(async {
        let h = harness("instances_cleanup").await;
        let fresh = heartbeat();
        let recent = heartbeat();
        let expired = heartbeat();
        for hb in [&fresh, &recent, &expired] {
            h.registry.register(hb).await.unwrap();
        }
        backdate_heartbeat(&h.pool, recent.instance, Duration::from_secs(59)).await;
        backdate_heartbeat(&h.pool, expired.instance, Duration::from_secs(61)).await;

        // A deposed leader's cleanup is fenced and deletes nothing.
        let stale = h.lock.try_acquire(CLEANUP).await.unwrap().unwrap();
        h.lock.release(&stale).await.unwrap();
        let lease = h.lock.try_acquire(CLEANUP).await.unwrap().unwrap();
        assert!(matches!(
            h.registry.delete_expired(&stale, TTL).await,
            Err(RegistryError::Fenced(JobError::Fenced { .. }))
        ));
        let all = h
            .registry
            .live_instances(Duration::from_secs(3600))
            .await
            .unwrap();
        assert_eq!(all.len(), 3);

        assert_eq!(h.registry.delete_expired(&lease, TTL).await.unwrap(), 1);
        let left: BTreeSet<InstanceId> = h
            .registry
            .live_instances(Duration::from_secs(3600))
            .await
            .unwrap()
            .into_iter()
            .map(|hb| hb.instance)
            .collect();
        assert_eq!(left, BTreeSet::from([fresh.instance, recent.instance]));
        let live: BTreeSet<InstanceId> = h
            .registry
            .live_instances(TTL)
            .await
            .unwrap()
            .into_iter()
            .map(|hb| hb.instance)
            .collect();
        assert_eq!(live, left);
        h.lock.release(&lease).await.unwrap();
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn register_requires_kek_state() {
    bounded(async {
        let h = harness("instances_no_kek_state").await;
        sqlx::query!("DELETE FROM kek_state")
            .execute(&h.pool)
            .await
            .unwrap();
        let hb = heartbeat();
        assert!(matches!(
            h.registry.register(&hb).await,
            Err(RegistryError::Db(reason)) if reason.contains("kek_state is not initialized")
        ));
        assert!(h.registry.live_instances(TTL).await.unwrap().is_empty());
        h.close().await;
    })
    .await;
}
