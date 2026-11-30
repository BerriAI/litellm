use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use base64::Engine;
use litellm_app::SystemClock;
use litellm_app::UlidGen;
use litellm_app::config::{ReloadConfig, Reloader, SnapshotHandle};
use litellm_app::jobs::{Job, Schedule};
use litellm_app::ops::{
    HeartbeatCleanupJob, HeartbeatLoop, Readiness, ReadinessConfig, ReadinessHandle,
    ReadinessWriter, ReadyStatus,
};
use litellm_app::secrets::kek::KekRewrapJob;
use litellm_app::secrets::{CredentialService, CredentialServiceError, PlaintextCache};
use litellm_domain::credential::{CredentialKind, credential_aad};
use litellm_domain::ids::{CredentialId, InstanceId};
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::ids::{from_uuid, to_uuid};
use litellm_infra_postgres::instances::PgInstanceRegistry;
use litellm_infra_postgres::jobs::PgJobLock;
use litellm_infra_postgres::kek::{PgKekStore, PgWrappedDekRepo};
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::revision::bump;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_secrets::KeyRing;
use litellm_ports::config::{ConfigScope, RevisionVector};
use litellm_ports::credentials::CredentialRepoError;
use litellm_ports::jobs::{JobError, JobLock, JobName, LeaderLease};
use litellm_ports::ops::{InstanceHeartbeat, InstanceRegistry, RegistryError, Role};
use litellm_ports::secrets::{
    ActivateOutcome, DekRepoError, DekRowId, Envelope, FinishOutcome, KekId, KekReadinessError,
    KekState, KekStore, KekStoreError, RewrapPhase, SealedRecord, WrappedDekRepo, check_loaded,
};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use sqlx::PgPool;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use zeroize::Zeroizing;

use crate::support::{LogBuf, backdate_heartbeat, bounded, capture_logs, wait_for_lock_waiters};

const REWRAP: JobName = JobName("kek_rewrap");
const TTL: Duration = Duration::from_secs(60);
const CREDENTIALS: usize = 20;
const TEAM_DEKS: usize = 3;
const ORG_DEKS: usize = 2;

fn k1() -> KekId {
    KekId("k1".to_owned())
}

fn k2() -> KekId {
    KekId("k2".to_owned())
}

fn keks(ids: &[KekId]) -> BTreeSet<KekId> {
    ids.iter().cloned().collect()
}

/// Random KEK material (base64 of 32 bytes), shared by every ring built for one test.
struct Material {
    k1: Zeroizing<String>,
    k2: Zeroizing<String>,
}

impl Material {
    fn random() -> Material {
        let encode = || {
            let mut raw = Zeroizing::new([0u8; 32]);
            OsRng.fill_bytes(&mut *raw);
            Zeroizing::new(base64::engine::general_purpose::STANDARD.encode(*raw))
        };
        Material {
            k1: encode(),
            k2: encode(),
        }
    }

    fn ring(&self, ids: &[KekId]) -> KeyRing {
        let mut ring: Option<KeyRing> = None;
        for id in ids {
            let material = if *id == k1() { &self.k1 } else { &self.k2 };
            let one =
                KeyRing::from_material(id.clone(), SecretValue::new(material.to_string())).unwrap();
            ring = Some(match ring {
                None => one,
                Some(ring) => ring.merge(one).unwrap(),
            });
        }
        ring.unwrap()
    }
}

type Rewrap = KekRewrapJob<PgKekStore, PgWrappedDekRepo, PgInstanceRegistry, KeyRing>;

struct Env {
    db: TestDb,
    pool: PgPool,
    pools: PgPools,
    lock: PgJobLock,
    store: PgKekStore,
    deks: PgWrappedDekRepo,
    registry: PgInstanceRegistry,
    service: CredentialService<PgCredentialRepo, KeyRing>,
    material: Material,
}

async fn env(case: &str) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let cfg = PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-kek-rotation-pools".to_owned(),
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
    let material = Material::random();
    let service = CredentialService::new(
        PgCredentialRepo::new(&pools),
        material.ring(&[k1(), k2()]),
        Arc::new(PlaintextCache::new(Duration::from_secs(300), 1_000)),
    );
    Env {
        store: PgKekStore::new(&pools),
        deks: PgWrappedDekRepo::new(&pools),
        registry: PgInstanceRegistry::new(&pools),
        db,
        pool,
        pools,
        lock,
        service,
        material,
    }
}

/// One stored credential as read straight from the table.
#[derive(Debug, Clone, PartialEq, Eq)]
struct StoredCredential {
    id: CredentialId,
    sealed: SealedRecord,
    version: i64,
}

impl Env {
    async fn close(self) {
        self.lock.close().await;
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    fn job(&self, batch: u32) -> Rewrap {
        KekRewrapJob {
            store: self.store.clone(),
            deks: self.deks.clone(),
            registry: self.registry.clone(),
            envelope: self.material.ring(&[k1(), k2()]),
            ttl: TTL,
            batch,
            blocked_alerts: None,
        }
    }

    async fn lease(&self) -> LeaderLease {
        self.lock.try_acquire(REWRAP).await.unwrap().unwrap()
    }

    /// A lease that was valid once and then superseded, plus the current one.
    async fn stale_and_current_lease(&self) -> (LeaderLease, LeaderLease) {
        let stale = self.lease().await;
        self.lock.release(&stale).await.unwrap();
        (stale, self.lease().await)
    }

    /// `kek_state` at k1, 20 credentials, 3 team DEKs and 2 org DEKs all wrapped by k1.
    async fn seed(&self) -> Vec<CredentialId> {
        self.store.initialize(&k1()).await.unwrap();
        let mut ids = Vec::new();
        for n in 0..CREDENTIALS {
            let id = self
                .service
                .create(
                    ConfigScope::Global,
                    None,
                    &format!("cred-{n}"),
                    CredentialKind::ApiKey,
                    api_key_json(&format!("sk-{n}")).as_bytes(),
                    Vec::new(),
                    &k1(),
                )
                .await
                .unwrap();
            ids.push(id);
        }
        let org = Ulid::new();
        sqlx::query!(
            "INSERT INTO organizations (id, name) VALUES ($1, 'kek-org')",
            to_uuid(org)
        )
        .execute(&self.pool)
        .await
        .unwrap();
        let ring = self.material.ring(&[k1()]);
        for n in 0..TEAM_DEKS {
            let team = Ulid::new();
            sqlx::query!(
                "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, $3)",
                to_uuid(team),
                to_uuid(org),
                format!("team-{n}")
            )
            .execute(&self.pool)
            .await
            .unwrap();
            let wrapped = ring.seal(&k1(), b"team-dek", b"").unwrap().wrapped_dek;
            sqlx::query!(
                "INSERT INTO team_deks (team_id, wrapped_dek, kek_id) VALUES ($1, $2, $3)",
                to_uuid(team),
                wrapped,
                k1().0
            )
            .execute(&self.pool)
            .await
            .unwrap();
        }
        for n in 0..ORG_DEKS {
            let org_dek_org = if n == 0 { org } else { Ulid::new() };
            if n > 0 {
                sqlx::query!(
                    "INSERT INTO organizations (id, name) VALUES ($1, $2)",
                    to_uuid(org_dek_org),
                    format!("kek-org-{n}")
                )
                .execute(&self.pool)
                .await
                .unwrap();
            }
            let wrapped = ring.seal(&k1(), b"org-dek", b"").unwrap().wrapped_dek;
            sqlx::query!(
                "INSERT INTO org_deks (org_id, wrapped_dek, kek_id) VALUES ($1, $2, $3)",
                to_uuid(org_dek_org),
                wrapped,
                k1().0
            )
            .execute(&self.pool)
            .await
            .unwrap();
        }
        ids
    }

    /// Registers a heartbeat last seen `last_seen_ago` before the database's `now()`.
    async fn heartbeat(
        &self,
        kek_ids: &[KekId],
        ready: bool,
        last_seen_ago: Duration,
    ) -> InstanceId {
        let hb = heartbeat_template(kek_ids, ready);
        self.registry.register(&hb).await.unwrap();
        if !last_seen_ago.is_zero() {
            backdate_heartbeat(&self.pool, hb.instance, last_seen_ago).await;
        }
        hb.instance
    }

    async fn heartbeat_row(&self, instance: InstanceId) -> Option<InstanceHeartbeat> {
        self.registry
            .live_instances(TTL)
            .await
            .unwrap()
            .into_iter()
            .find(|hb| hb.instance == instance)
    }

    async fn credential_count(&self) -> i64 {
        sqlx::query_scalar!("SELECT count(*) AS \"n!\" FROM credentials")
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    async fn beat(&self, instance: InstanceId, kek_ids: &[KekId], ready: bool) {
        self.registry
            .beat(instance, &keks(kek_ids), &RevisionVector::default(), ready)
            .await
            .unwrap();
    }

    async fn credentials(&self) -> Vec<StoredCredential> {
        read_credentials(&self.pool).await
    }

    /// The KEK id of every wrapped data key (credentials, team DEKs and org DEKs).
    async fn kek_ids(&self) -> Vec<String> {
        sqlx::query_scalar!(
            "SELECT kek_id AS \"kek_id!\" FROM credentials \
             UNION ALL SELECT kek_id AS \"kek_id!\" FROM team_deks \
             UNION ALL SELECT kek_id AS \"kek_id!\" FROM org_deks"
        )
        .fetch_all(&self.pool)
        .await
        .unwrap()
    }

    async fn assert_all_wrapped_by(&self, kek: &KekId) {
        let ids = self.kek_ids().await;
        assert_eq!(ids.len(), CREDENTIALS + TEAM_DEKS + ORG_DEKS);
        assert!(ids.iter().all(|id| *id == kek.0), "kek ids: {ids:?}");
    }

    /// Every credential opens and every team DEK unwraps with `ring`.
    async fn assert_ring_opens_everything(&self, ring: &KeyRing, kek: &KekId) {
        for stored in self.credentials().await {
            ring.open(&stored.sealed, &credential_aad(stored.id))
                .unwrap();
        }
        let teams = sqlx::query!("SELECT kek_id, wrapped_dek FROM team_deks")
            .fetch_all(&self.pool)
            .await
            .unwrap();
        assert_eq!(teams.len(), TEAM_DEKS);
        for team in teams {
            // Rewrapping into the same KEK succeeds only when the DEK unwraps.
            ring.rewrap(&KekId(team.kek_id), &team.wrapped_dek, kek)
                .unwrap();
        }
        let orgs = sqlx::query!("SELECT kek_id, wrapped_dek FROM org_deks")
            .fetch_all(&self.pool)
            .await
            .unwrap();
        assert_eq!(orgs.len(), ORG_DEKS);
        for org in orgs {
            ring.rewrap(&KekId(org.kek_id), &org.wrapped_dek, kek)
                .unwrap();
        }
    }

    async fn global_revision(&self) -> i64 {
        sqlx::query_scalar!("SELECT revision FROM config_revision WHERE org_id IS NULL")
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }
}

async fn read_credentials(pool: &PgPool) -> Vec<StoredCredential> {
    sqlx::query!("SELECT id, kek_id, wrapped_dek, ciphertext, version FROM credentials ORDER BY id")
        .fetch_all(pool)
        .await
        .unwrap()
        .into_iter()
        .map(|r| StoredCredential {
            id: CredentialId::new(from_uuid(r.id)),
            sealed: SealedRecord {
                kek_id: KekId(r.kek_id),
                wrapped_dek: r.wrapped_dek,
                ciphertext: r.ciphertext,
            },
            version: r.version,
        })
        .collect()
}

fn heartbeat_template(kek_ids: &[KekId], ready: bool) -> InstanceHeartbeat {
    let now = jiff::Timestamp::now();
    InstanceHeartbeat {
        instance: InstanceId::new(Ulid::new()),
        role: Role::All,
        binary_version: "0.1.0-test".to_owned(),
        schema_sha256: "cd".repeat(32),
        kek_ids: keks(kek_ids),
        applied_revisions: RevisionVector::default(),
        ready,
        started_at: now,
        last_seen_at: now,
    }
}

fn activated(active: &KekId) -> ActivateOutcome {
    ActivateOutcome::Activated(KekState {
        active: active.clone(),
        target: Some(active.clone()),
        phase: RewrapPhase::Rewrapping,
    })
}

fn assert_invalid<T: std::fmt::Debug>(r: Result<T, KekStoreError>) {
    assert!(
        matches!(r, Err(KekStoreError::InvalidTransition(_))),
        "{r:?}"
    );
}

fn api_key_json(api_key: &str) -> String {
    format!(r#"{{"api_key":"{api_key}"}}"#)
}

fn idle_at(active: &KekId) -> KekState {
    KekState {
        active: active.clone(),
        target: None,
        phase: RewrapPhase::Idle,
    }
}

fn waiting_for(active: &KekId, target: &KekId) -> KekState {
    KekState {
        active: active.clone(),
        target: Some(target.clone()),
        phase: RewrapPhase::WaitingForInstances,
    }
}

/// Opens every credential with a k1+k2 ring until `stop`; returns (passes, failures).
fn spawn_open_checker(
    pool: PgPool,
    ring: KeyRing,
    stop: Arc<AtomicBool>,
) -> tokio::task::JoinHandle<(usize, usize)> {
    tokio::spawn(async move {
        let (mut passes, mut failures) = (0, 0);
        while !stop.load(Ordering::SeqCst) {
            for stored in read_credentials(&pool).await {
                match ring.open(&stored.sealed, &credential_aad(stored.id)) {
                    Ok(_) => passes += 1,
                    Err(_) => failures += 1,
                }
            }
            tokio::task::yield_now().await;
        }
        (passes, failures)
    })
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn rotation_waits_until_every_live_instance_has_new_kek() {
    bounded(async {
        let e = env("kek_rotation_gate").await;
        e.seed().await;
        e.heartbeat(&[k1(), k2()], true, Duration::ZERO).await;
        let b = e.heartbeat(&[k1()], true, Duration::ZERO).await;
        assert_eq!(
            e.store.request_rotation(&k2()).await.unwrap(),
            waiting_for(&k1(), &k2())
        );
        let revision_before = e.global_revision().await;
        let lease = e.lease().await;

        e.job(500).run_once(&lease).await.unwrap();
        assert_eq!(e.store.state().await.unwrap(), waiting_for(&k1(), &k2()));
        e.assert_all_wrapped_by(&k1()).await;
        assert_eq!(e.global_revision().await, revision_before);

        e.beat(b, &[k1(), k2()], true).await;
        // Small batches, so the checker observes the table between many committed batches.
        let stop = Arc::new(AtomicBool::new(false));
        let checker =
            spawn_open_checker(e.pool.clone(), e.material.ring(&[k1(), k2()]), stop.clone());
        e.job(4).run_once(&lease).await.unwrap();
        stop.store(true, Ordering::SeqCst);
        let (passes, failures) = checker.await.unwrap();
        assert!(passes > 0);
        assert_eq!(failures, 0);

        assert_eq!(e.store.state().await.unwrap(), idle_at(&k2()));
        e.assert_all_wrapped_by(&k2()).await;
        e.assert_ring_opens_everything(&e.material.ring(&[k2()]), &k2())
            .await;
        // `activate` and `finish` each bumped the global revision once.
        assert_eq!(e.global_revision().await, revision_before + 2);
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stale_instances_are_ignored_by_gate() {
    bounded(async {
        let e = env("kek_rotation_stale").await;
        e.seed().await;
        e.heartbeat(&[k1(), k2()], true, Duration::ZERO).await;
        e.heartbeat(&[k1()], true, TTL + Duration::from_secs(5))
            .await;
        e.store.request_rotation(&k2()).await.unwrap();
        let lease = e.lease().await;

        e.job(500).run_once(&lease).await.unwrap();
        assert_eq!(e.store.state().await.unwrap(), idle_at(&k2()));
        e.assert_all_wrapped_by(&k2()).await;
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn not_ready_live_instances_still_block_the_gate() {
    bounded(async {
        let e = env("kek_rotation_not_ready").await;
        e.seed().await;
        e.heartbeat(&[k1(), k2()], true, Duration::ZERO).await;
        let b = e.heartbeat(&[k1()], false, Duration::ZERO).await;
        e.store.request_rotation(&k2()).await.unwrap();
        let lease = e.lease().await;

        e.job(500).run_once(&lease).await.unwrap();
        assert_eq!(e.store.state().await.unwrap(), waiting_for(&k1(), &k2()));
        e.assert_all_wrapped_by(&k1()).await;

        e.beat(b, &[k1(), k2()], false).await;
        e.job(500).run_once(&lease).await.unwrap();
        assert_eq!(e.store.state().await.unwrap(), idle_at(&k2()));
        e.assert_all_wrapped_by(&k2()).await;
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn rewrap_is_fenced() {
    bounded(async {
        let e = env("kek_rotation_fenced").await;
        e.seed().await;
        e.heartbeat(&[k1(), k2()], true, Duration::ZERO).await;
        e.store.request_rotation(&k2()).await.unwrap();
        let (stale, lease) = e.stale_and_current_lease().await;

        // Waiting: the stale leader cannot activate.
        assert!(matches!(
            e.job(500).run_once(&stale).await,
            Err(JobError::Fenced { .. })
        ));
        assert_eq!(e.store.state().await.unwrap(), waiting_for(&k1(), &k2()));
        e.assert_all_wrapped_by(&k1()).await;

        // Rewrapping: the stale leader can neither read a batch, replace a row nor finish.
        assert_eq!(
            e.store.activate(&lease, &k2(), TTL).await.unwrap(),
            activated(&k2())
        );
        let before = e.credentials().await;
        assert!(matches!(
            e.job(500).run_once(&stale).await,
            Err(JobError::Fenced { .. })
        ));
        let row = e.deks.next_batch(&lease, &k2(), 1).await.unwrap().remove(0);
        let rewrapped = e
            .material
            .ring(&[k1(), k2()])
            .rewrap(&row.kek_id, &row.wrapped_dek, &k2())
            .unwrap();
        assert!(matches!(
            e.deks.replace(&stale, &row, &k2(), &rewrapped).await,
            Err(DekRepoError::Fenced(JobError::Fenced { .. }))
        ));
        assert!(matches!(
            e.store.finish(&stale).await,
            Err(KekStoreError::Fenced(JobError::Fenced { .. }))
        ));
        assert_eq!(e.credentials().await, before);
        e.assert_all_wrapped_by(&k1()).await;
        assert_eq!(
            e.store.state().await.unwrap().phase,
            RewrapPhase::Rewrapping
        );
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn rewrap_cas_skips_rows_updated_concurrently() {
    bounded(async {
        let e = env("kek_rotation_cas").await;
        let ids = e.seed().await;
        e.heartbeat(&[k1(), k2()], true, Duration::ZERO).await;
        e.store.request_rotation(&k2()).await.unwrap();
        let lease = e.lease().await;
        assert_eq!(
            e.store.activate(&lease, &k2(), TTL).await.unwrap(),
            activated(&k2())
        );
        let before = e.credentials().await;
        let revision_before = e.global_revision().await;

        let batch = e.deks.next_batch(&lease, &k2(), 500).await.unwrap();
        assert_eq!(batch.len(), CREDENTIALS + TEAM_DEKS + ORG_DEKS);
        // A payload update (sealed under the active KEK, D42) lands between reading the batch
        // and replacing its rows.
        let updated = ids[3];
        let version = e
            .service
            .update_payload(
                updated,
                1,
                CredentialKind::ApiKey,
                ConfigScope::Global,
                None,
                api_key_json("sk-rotated").as_bytes(),
                &k2(),
            )
            .await
            .unwrap();
        assert_eq!(version, 2);
        let revision_after_update = e.global_revision().await;
        assert_eq!(revision_after_update, revision_before + 1);

        let ring = e.material.ring(&[k1(), k2()]);
        let mut skipped = Vec::new();
        for row in &batch {
            let rewrapped = ring.rewrap(&row.kek_id, &row.wrapped_dek, &k2()).unwrap();
            if !e
                .deks
                .replace(&lease, row, &k2(), &rewrapped)
                .await
                .unwrap()
            {
                skipped.push(row.id);
            }
        }
        assert_eq!(skipped, vec![DekRowId::Credential(updated)]);
        // `replace` changes neither ciphertext nor version, and bumps no revision.
        assert_eq!(e.global_revision().await, revision_after_update);
        for (old, new) in before.iter().zip(e.credentials().await) {
            if old.id == updated {
                continue;
            }
            assert_eq!(new.sealed.ciphertext, old.sealed.ciphertext);
            assert_eq!(new.version, old.version);
            assert_eq!(new.sealed.kek_id, k2());
            assert_ne!(new.sealed.wrapped_dek, old.sealed.wrapped_dek);
        }

        // The update's own record (under k2) was kept, not overwritten by the stale rewrap.
        assert!(
            e.deks
                .next_batch(&lease, &k2(), 500)
                .await
                .unwrap()
                .is_empty()
        );
        let current = e
            .credentials()
            .await
            .into_iter()
            .find(|c| c.id == updated)
            .unwrap();
        assert_eq!(current.version, 2);
        assert_eq!(current.sealed.kek_id, k2());
        assert_ne!(
            current.sealed.ciphertext,
            before
                .iter()
                .find(|c| c.id == updated)
                .unwrap()
                .sealed
                .ciphertext
        );

        e.job(500).run_once(&lease).await.unwrap();
        assert_eq!(e.store.state().await.unwrap(), idle_at(&k2()));
        e.assert_all_wrapped_by(&k2()).await;
        let k2_only = e.material.ring(&[k2()]);
        e.assert_ring_opens_everything(&k2_only, &k2()).await;
        let current = e
            .credentials()
            .await
            .into_iter()
            .find(|c| c.id == updated)
            .unwrap();
        let plaintext = k2_only
            .open(&current.sealed, &credential_aad(updated))
            .unwrap();
        assert_eq!(plaintext.as_slice(), api_key_json("sk-rotated").as_bytes());
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn finish_waits_for_rows_written_under_an_old_kek() {
    bounded(async {
        let e = env("kek_rotation_finish_guard").await;
        e.seed().await;
        e.store.request_rotation(&k2()).await.unwrap();
        let lease = e.lease().await;
        assert_eq!(
            e.store.activate(&lease, &k2(), TTL).await.unwrap(),
            activated(&k2())
        );
        assert_eq!(
            e.store.finish(&lease).await.unwrap(),
            FinishOutcome::DeksRemaining
        );
        assert_eq!(
            e.store.state().await.unwrap().phase,
            RewrapPhase::Rewrapping
        );
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn kek_rewrap_covers_org_deks() {
    bounded(async {
        let e = env("kek_rotation_org_deks").await;
        e.seed().await;
        e.heartbeat(&[k1(), k2()], true, Duration::ZERO).await;
        e.store.request_rotation(&k2()).await.unwrap();
        let lease = e.lease().await;
        e.job(500).run_once(&lease).await.unwrap();
        let org_keks = sqlx::query_scalar!("SELECT kek_id FROM org_deks")
            .fetch_all(&e.pool)
            .await
            .unwrap();
        assert_eq!(org_keks, vec![k2().0; ORG_DEKS]);
        e.assert_ring_opens_everything(&e.material.ring(&[k2()]), &k2())
            .await;
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn kek_retirement_waits_for_org_deks() {
    bounded(async {
        let e = env("kek_rotation_org_finish_guard").await;
        e.seed().await;
        e.store.request_rotation(&k2()).await.unwrap();
        let lease = e.lease().await;
        assert_eq!(
            e.store.activate(&lease, &k2(), TTL).await.unwrap(),
            activated(&k2())
        );
        let ring = e.material.ring(&[k1(), k2()]);
        let batch = e.deks.next_batch(&lease, &k2(), 500).await.unwrap();
        let (org_rows, others): (Vec<_>, Vec<_>) = batch
            .into_iter()
            .partition(|row| matches!(row.id, DekRowId::OrgDek(_)));
        assert_eq!(org_rows.len(), ORG_DEKS);
        for row in &others {
            let rewrapped = ring.rewrap(&row.kek_id, &row.wrapped_dek, &k2()).unwrap();
            assert!(
                e.deks
                    .replace(&lease, row, &k2(), &rewrapped)
                    .await
                    .unwrap()
            );
        }
        assert_eq!(
            e.store.finish(&lease).await.unwrap(),
            FinishOutcome::DeksRemaining
        );
        for row in &org_rows {
            let rewrapped = ring.rewrap(&row.kek_id, &row.wrapped_dek, &k2()).unwrap();
            assert!(
                e.deks
                    .replace(&lease, row, &k2(), &rewrapped)
                    .await
                    .unwrap()
            );
        }
        assert_eq!(
            e.store.finish(&lease).await.unwrap(),
            FinishOutcome::Completed
        );
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn check_loaded_rules() {
    let active_k2 = k2();
    assert_eq!(
        check_loaded(&active_k2, &keks(&[k1()]), &keks(&[k1()])),
        Err(KekReadinessError::ActiveNotLoaded(k2()))
    );
    assert_eq!(
        check_loaded(&active_k2, &keks(&[k2()]), &keks(&[k1(), k2()])),
        Err(KekReadinessError::InUseNotLoaded(keks(&[k1()])))
    );
    assert_eq!(
        check_loaded(&active_k2, &keks(&[k1(), k2()]), &keks(&[k1(), k2()])),
        Ok(())
    );
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn kek_state_initializes_once() {
    bounded(async {
        let e = env("kek_state_init").await;
        assert_eq!(e.store.state().await, Err(KekStoreError::NotInitialized));
        assert_eq!(e.store.initialize(&k1()).await.unwrap(), idle_at(&k1()));
        assert_eq!(e.store.initialize(&k1()).await.unwrap(), idle_at(&k1()));
        let k9 = KekId("k9".to_owned());
        assert_eq!(e.store.initialize(&k9).await.unwrap(), idle_at(&k1()));
        assert_eq!(e.store.state().await.unwrap(), idle_at(&k1()));
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn kek_transitions_are_guarded() {
    bounded(async {
        let e = env("kek_state_transitions").await;
        e.store.initialize(&k1()).await.unwrap();
        let lease = e.lease().await;
        // Idle: only `request_rotation` to another KEK.
        assert_invalid(e.store.request_rotation(&k1()).await);
        assert_invalid(e.store.activate(&lease, &k2(), TTL).await);
        assert_invalid(e.store.finish(&lease).await);
        e.store.request_rotation(&k2()).await.unwrap();

        // Waiting: no second request; `activate` only with the requested target.
        assert_invalid(e.store.request_rotation(&k2()).await);
        assert_invalid(e.store.activate(&lease, &KekId("k9".to_owned()), TTL).await);
        assert_invalid(e.store.finish(&lease).await);
        assert_eq!(e.store.state().await.unwrap(), waiting_for(&k1(), &k2()));

        // Rewrapping: no request, no second activation.
        assert_eq!(
            e.store.activate(&lease, &k2(), TTL).await.unwrap(),
            activated(&k2())
        );
        assert_invalid(e.store.request_rotation(&k1()).await);
        assert_invalid(e.store.activate(&lease, &k2(), TTL).await);
        assert_eq!(
            e.store.finish(&lease).await.unwrap(),
            FinishOutcome::Completed
        );
        assert_eq!(e.store.state().await.unwrap(), idle_at(&k2()));
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn heartbeat_loop_publishes_ready_from_watch() {
    bounded(async {
        let e = env("kek_heartbeat_loop").await;
        e.store.initialize(&k1()).await.unwrap();
        let mut tx = e.pool.begin().await.unwrap();
        bump(&mut tx, &ConfigScope::Global).await.unwrap();
        bump(&mut tx, &ConfigScope::Global).await.unwrap();
        tx.commit().await.unwrap();
        let source = PgSnapshotSource::new(
            &e.pools,
            SecretValue::new(e.db.url()),
            format!("litellm-test-heartbeat-listen-{}", Ulid::new()),
        );
        let (mut reloader, snapshot) = Reloader::new(
            source,
            PgCatalogStore::new(&e.pools, Arc::new(UlidGen)),
            SystemClock,
            ReloadConfig::default(),
        );
        reloader.start().await.unwrap();
        let revisions = snapshot.load().revisions.clone();
        assert_eq!(revisions.global, 2);

        let template = heartbeat_template(&[k1(), k2()], false);
        let instance = template.instance;
        e.registry
            .register(&InstanceHeartbeat {
                kek_ids: keks(&[k1()]),
                ..template.clone()
            })
            .await
            .unwrap();
        let (ready_tx, ready_rx) = watch::channel(false);
        let shutdown = CancellationToken::new();
        let task = tokio::spawn(HeartbeatLoop::run(
            e.registry.clone(),
            template,
            snapshot.clone(),
            ready_rx,
            readiness_pair(&snapshot, &[k1(), k2()]).0,
            Duration::from_millis(100),
            shutdown.clone(),
        ));

        // The first beat replaces the registered KEKs with the template's.
        let mut hb = e.heartbeat_row(instance).await.unwrap();
        for _ in 0..50 {
            if hb.kek_ids == keks(&[k1(), k2()]) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
            hb = e.heartbeat_row(instance).await.unwrap();
        }
        assert!(!hb.ready);
        assert_eq!(hb.applied_revisions, revisions);
        assert_eq!(hb.kek_ids, keks(&[k1(), k2()]));

        ready_tx.send(true).unwrap();
        let mut published = false;
        for _ in 0..10 {
            tokio::time::sleep(Duration::from_millis(50)).await;
            if e.heartbeat_row(instance).await.unwrap().ready {
                published = true;
                break;
            }
        }
        assert!(published, "ready = true was not published within 500ms");

        // Cleanup removed the row while the instance was alive: the loop registers again.
        sqlx::query!(
            "DELETE FROM instance_heartbeats WHERE instance_id = $1",
            to_uuid(instance.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        let mut back = None;
        for _ in 0..10 {
            tokio::time::sleep(Duration::from_millis(20)).await;
            back = e.heartbeat_row(instance).await;
            if back.is_some() {
                break;
            }
        }
        let back = back.expect("row was not re-registered within 2 intervals");
        assert!(back.ready);
        assert_eq!(back.applied_revisions, revisions);
        assert_eq!(back.kek_ids, keks(&[k1(), k2()]));

        shutdown.cancel();
        task.await.unwrap();
        drop(reloader);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn heartbeat_cleanup_job_deletes_expired_heartbeats() {
    bounded(async {
        let e = env("kek_heartbeat_cleanup_job").await;
        e.store.initialize(&k1()).await.unwrap();
        let live = e.heartbeat(&[k1()], true, Duration::ZERO).await;
        e.heartbeat(&[k1()], true, TTL + Duration::from_secs(1))
            .await;
        let job = HeartbeatCleanupJob {
            registry: e.registry.clone(),
            ttl: TTL,
        };
        assert_eq!(job.name(), JobName("heartbeat_cleanup"));
        assert_eq!(job.schedule(), Schedule::Every(Duration::from_secs(60)));
        assert!(job.admin_only());
        let lease = e.lock.try_acquire(job.name()).await.unwrap().unwrap();
        job.run_once(&lease).await.unwrap();
        let left: Vec<InstanceId> = e
            .registry
            .live_instances(Duration::from_secs(3600))
            .await
            .unwrap()
            .into_iter()
            .map(|hb| hb.instance)
            .collect();
        assert_eq!(left, vec![live]);
        // Nothing expired: a quiet success. A deposed leader deletes nothing.
        job.run_once(&lease).await.unwrap();
        e.lock.release(&lease).await.unwrap();
        let current = e.lock.try_acquire(job.name()).await.unwrap().unwrap();
        e.heartbeat(&[k1()], true, TTL + Duration::from_secs(1))
            .await;
        let fenced = job.run_once(&lease).await;
        assert!(matches!(fenced, Err(JobError::Fenced { .. })), "{fenced:?}");
        assert_eq!(
            e.registry
                .live_instances(Duration::from_secs(3600))
                .await
                .unwrap()
                .len(),
            2
        );

        let rewrap = e.job(500);
        assert_eq!(rewrap.name(), REWRAP);
        assert_eq!(rewrap.schedule(), Schedule::Every(Duration::from_secs(30)));
        assert!(rewrap.admin_only());
        e.lock.release(&current).await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn credential_writes_require_the_active_kek() {
    bounded(async {
        let e = env("kek_rotation_stale_writer").await;
        // No `kek_state` row: nothing can be written.
        assert_eq!(
            e.service
                .create(
                    ConfigScope::Global,
                    None,
                    "early",
                    CredentialKind::ApiKey,
                    api_key_json("sk-early").as_bytes(),
                    Vec::new(),
                    &k1(),
                )
                .await,
            Err(CredentialServiceError::Repo(CredentialRepoError::StaleKek))
        );
        let ids = e.seed().await;
        e.store.request_rotation(&k2()).await.unwrap();
        let lease = e.lease().await;
        assert_eq!(
            e.store.activate(&lease, &k2(), TTL).await.unwrap(),
            activated(&k2())
        );
        let before = e.credentials().await;
        let revision = e.global_revision().await;

        // A writer whose snapshot still names k1 is turned away; nothing is written.
        assert_eq!(
            e.service
                .create(
                    ConfigScope::Global,
                    None,
                    "late",
                    CredentialKind::ApiKey,
                    api_key_json("sk-late").as_bytes(),
                    Vec::new(),
                    &k1(),
                )
                .await,
            Err(CredentialServiceError::Repo(CredentialRepoError::StaleKek))
        );
        assert_eq!(
            e.service
                .update_payload(
                    ids[0],
                    1,
                    CredentialKind::ApiKey,
                    ConfigScope::Global,
                    None,
                    api_key_json("sk-late").as_bytes(),
                    &k1(),
                )
                .await,
            Err(CredentialServiceError::Repo(CredentialRepoError::StaleKek))
        );
        assert_eq!(e.credentials().await, before);
        assert_eq!(e.global_revision().await, revision);

        // Sealed under the active KEK, both succeed.
        e.service
            .create(
                ConfigScope::Global,
                None,
                "late",
                CredentialKind::ApiKey,
                api_key_json("sk-late").as_bytes(),
                Vec::new(),
                &k2(),
            )
            .await
            .unwrap();
        assert_eq!(
            e.service
                .update_payload(
                    ids[0],
                    1,
                    CredentialKind::ApiKey,
                    ConfigScope::Global,
                    None,
                    api_key_json("sk-late").as_bytes(),
                    &k2(),
                )
                .await,
            Ok(2)
        );
        assert_eq!(
            e.credential_count().await,
            i64::try_from(CREDENTIALS).unwrap() + 1
        );
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn finish_waits_for_an_in_flight_writer_and_sees_its_row() {
    bounded(async {
        let e = env("kek_rotation_finish_order").await;
        e.store.initialize(&k1()).await.unwrap();
        e.store.request_rotation(&k2()).await.unwrap();
        let lease = e.lease().await;
        assert_eq!(
            e.store.activate(&lease, &k2(), TTL).await.unwrap(),
            activated(&k2())
        );

        // A writer holds `kek_state` FOR SHARE (as the credential repository does) and writes a
        // row under the old KEK.
        let mut writer = e.pool.begin().await.unwrap();
        sqlx::query_scalar!("SELECT active_kek_id FROM kek_state WHERE id = 1 FOR SHARE")
            .fetch_one(&mut *writer)
            .await
            .unwrap();
        let id = CredentialId::new(Ulid::new());
        let sealed = e
            .material
            .ring(&[k1()])
            .seal(
                &k1(),
                &credential_aad(id),
                api_key_json("sk-old").as_bytes(),
            )
            .unwrap();
        sqlx::query!(
            "INSERT INTO credentials (id, name, credential_kind, ciphertext, wrapped_dek, kek_id) \
             VALUES ($1, 'in-flight', 'api_key', $2, $3, $4)",
            to_uuid(id.ulid()),
            sealed.ciphertext,
            sealed.wrapped_dek,
            sealed.kek_id.0
        )
        .execute(&mut *writer)
        .await
        .unwrap();

        let store = e.store.clone();
        let finish = tokio::spawn(async move { store.finish(&lease).await });
        wait_for_lock_waiters(&e.pool, 1).await;
        assert!(!finish.is_finished(), "finish did not wait for the writer");
        writer.commit().await.unwrap();
        assert_eq!(finish.await.unwrap().unwrap(), FinishOutcome::DeksRemaining);
        assert_eq!(
            e.store.state().await.unwrap().phase,
            RewrapPhase::Rewrapping
        );

        // The next run rewraps the row and completes.
        e.job(500).run_once(&lease).await.unwrap();
        assert_eq!(e.store.state().await.unwrap(), idle_at(&k2()));
        let stored = e.credentials().await;
        assert_eq!(stored.len(), 1);
        assert_eq!(stored[0].sealed.kek_id, k2());
        e.material
            .ring(&[k2()])
            .open(&stored[0].sealed, &credential_aad(id))
            .unwrap();
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn activate_rechecks_live_instances_under_the_lock() {
    bounded(async {
        let e = env("kek_rotation_activate_gate").await;
        e.store.initialize(&k1()).await.unwrap();
        e.store.request_rotation(&k2()).await.unwrap();
        e.heartbeat(&[k1(), k2()], true, Duration::ZERO).await;
        let lease = e.lease().await;
        let revision = e.global_revision().await;

        // An instance without k2 registered after the job's own gate read.
        let late = e.heartbeat(&[k1()], false, Duration::ZERO).await;
        assert_eq!(
            e.store.activate(&lease, &k2(), TTL).await.unwrap(),
            ActivateOutcome::InstancesMissing
        );
        assert_eq!(e.store.state().await.unwrap(), waiting_for(&k1(), &k2()));
        assert_eq!(e.global_revision().await, revision);

        backdate_heartbeat(&e.pool, late, TTL + Duration::from_secs(5)).await;
        assert_eq!(
            e.store.activate(&lease, &k2(), TTL).await.unwrap(),
            activated(&k2())
        );
        assert_eq!(e.global_revision().await, revision + 1);
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn registration_requires_the_active_and_in_use_keks() {
    bounded(async {
        let e = env("kek_register_guard").await;
        e.seed().await;
        let refused = |error| Err(RegistryError::KekNotLoaded(error));

        // Active k1 is missing.
        let k2_only = heartbeat_template(&[k2()], true);
        assert_eq!(
            e.registry.register(&k2_only).await,
            refused(KekReadinessError::ActiveNotLoaded(k1()))
        );
        assert!(e.heartbeat_row(k2_only.instance).await.is_none());

        // k2 is active while k1 still wraps every data key.
        e.store.request_rotation(&k2()).await.unwrap();
        let lease = e.lease().await;
        assert_eq!(
            e.store.activate(&lease, &k2(), TTL).await.unwrap(),
            activated(&k2())
        );
        assert_eq!(
            e.registry.register(&k2_only).await,
            refused(KekReadinessError::InUseNotLoaded(keks(&[k1()])))
        );
        assert!(e.heartbeat_row(k2_only.instance).await.is_none());
        let both = e.heartbeat(&[k1(), k2()], true, Duration::ZERO).await;
        assert!(e.heartbeat_row(both).await.is_some());
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn activation_waits_for_a_registration_and_sees_its_row() {
    bounded(async {
        let e = env("kek_register_before_activate").await;
        e.store.initialize(&k1()).await.unwrap();
        e.store.request_rotation(&k2()).await.unwrap();
        let lease = e.lease().await;
        let late = heartbeat_template(&[k1()], true);

        // An uncommitted row with the same id stalls the registration after its KEK check,
        // while it holds `kek_state` FOR SHARE.
        let mut blocker = e.pool.begin().await.unwrap();
        sqlx::query!(
            "INSERT INTO instance_heartbeats (instance_id, role, binary_version, schema_sha256, \
             kek_ids, applied_revisions, ready, started_at, last_seen_at) \
             VALUES ($1, 'all', 'blocker', 'blocker', '{}', '{}'::jsonb, false, now(), now())",
            to_uuid(late.instance.ulid())
        )
        .execute(&mut *blocker)
        .await
        .unwrap();
        let registry = e.registry.clone();
        let hb = late.clone();
        let registration = tokio::spawn(async move { registry.register(&hb).await });
        wait_for_lock_waiters(&e.pool, 1).await;
        let store = e.store.clone();
        let activation = tokio::spawn(async move { store.activate(&lease, &k2(), TTL).await });
        wait_for_lock_waiters(&e.pool, 2).await;

        blocker.rollback().await.unwrap();
        registration.await.unwrap().unwrap();
        assert_eq!(
            activation.await.unwrap().unwrap(),
            ActivateOutcome::InstancesMissing
        );
        assert_eq!(e.store.state().await.unwrap(), waiting_for(&k1(), &k2()));
        assert!(e.heartbeat_row(late.instance).await.is_some());
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn registration_after_an_activation_sees_the_new_active_kek() {
    bounded(async {
        let e = env("kek_register_after_activate").await;
        e.store.initialize(&k1()).await.unwrap();
        e.store.request_rotation(&k2()).await.unwrap();
        let lease = e.lease().await;

        // A lock on the global revision row stalls the activation at its revision bump, after
        // it changed `kek_state` under FOR UPDATE.
        let mut blocker = e.pool.begin().await.unwrap();
        sqlx::query_scalar!("SELECT revision FROM config_revision WHERE org_id IS NULL FOR UPDATE")
            .fetch_one(&mut *blocker)
            .await
            .unwrap();
        let store = e.store.clone();
        let activation = tokio::spawn(async move { store.activate(&lease, &k2(), TTL).await });
        wait_for_lock_waiters(&e.pool, 1).await;
        let k1_only = heartbeat_template(&[k1()], true);
        let registry = e.registry.clone();
        let hb = k1_only.clone();
        let registration = tokio::spawn(async move { registry.register(&hb).await });
        wait_for_lock_waiters(&e.pool, 2).await;

        blocker.rollback().await.unwrap();
        assert_eq!(activation.await.unwrap().unwrap(), activated(&k2()));
        assert_eq!(
            registration.await.unwrap(),
            Err(RegistryError::KekNotLoaded(
                KekReadinessError::ActiveNotLoaded(k2())
            ))
        );
        assert!(e.heartbeat_row(k1_only.instance).await.is_none());
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn heartbeat_loop_refused_reregistration_is_not_ready_until_it_succeeds() {
    bounded(async {
        let logs = LogBuf::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::DEBUG)
            .finish();
        let _guard = litellm_test_suite::spans::set_thread_default(subscriber);

        // k2 is active while k1 still wraps every data key.
        let e = env("kek_heartbeat_refused").await;
        e.seed().await;
        e.store.request_rotation(&k2()).await.unwrap();
        let lease = e.lease().await;
        assert_eq!(
            e.store.activate(&lease, &k2(), TTL).await.unwrap(),
            activated(&k2())
        );
        let source = PgSnapshotSource::new(
            &e.pools,
            SecretValue::new(e.db.url()),
            format!("litellm-test-heartbeat-refused-{}", Ulid::new()),
        );
        let (mut reloader, snapshot) = Reloader::new(
            source,
            PgCatalogStore::new(&e.pools, Arc::new(UlidGen)),
            SystemClock,
            ReloadConfig::default(),
        );
        reloader.start().await.unwrap();

        // The row of an instance holding only k2 expired: the loop registers again and is
        // refused because k1 is still in use.
        let template = heartbeat_template(&[k2()], true);
        let instance = template.instance;
        let (writer, handle) = readiness_pair(&snapshot, &[k2()]);
        writer.set_started();
        let (_ready_tx, ready_rx) = watch::channel(true);
        let shutdown = CancellationToken::new();
        let task = tokio::spawn(HeartbeatLoop::run(
            e.registry.clone(),
            template,
            snapshot,
            ready_rx,
            Arc::clone(&writer),
            Duration::from_millis(50),
            shutdown.clone(),
        ));
        let refusal_lines = || {
            logs.text()
                .lines()
                .filter(|line| line.contains("heartbeat_reregister_refused"))
                .map(str::to_owned)
                .collect::<Vec<_>>()
        };
        for _ in 0..100 {
            if refusal_lines().len() >= 3 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let lines = refusal_lines();
        assert!(lines.len() >= 3, "{}", logs.text());
        // ERROR when the refusal begins, DEBUG on every later tick.
        assert!(lines[0].contains("ERROR"), "{}", lines[0]);
        assert!(
            lines[0].contains("keks in use are not loaded: k1"),
            "{}",
            lines[0]
        );
        assert!(
            lines[1..].iter().all(|line| line.contains("DEBUG")),
            "{lines:?}"
        );
        let report = handle.report();
        assert_eq!(report.checks["kek"], "registration_refused");
        assert_eq!(report.status, ReadyStatus::NotReady);
        assert!(e.heartbeat_row(instance).await.is_none());

        // Once every data key is rewrapped under k2 the registration succeeds and the mark
        // clears.
        e.job(500).run_once(&lease).await.unwrap();
        assert_eq!(e.store.state().await.unwrap(), idle_at(&k2()));
        let mut kek_check = "";
        for _ in 0..100 {
            kek_check = handle.report().checks["kek"];
            if kek_check == "ok" && e.heartbeat_row(instance).await.is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(kek_check, "ok", "{}", logs.text());
        assert!(e.heartbeat_row(instance).await.is_some());
        assert!(logs.text().contains("heartbeat_reregistered"));

        shutdown.cancel();
        task.await.unwrap();
        drop(reloader);
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}

/// Readiness of an instance holding `loaded`, on `snapshot`.
fn readiness_pair(
    snapshot: &SnapshotHandle,
    loaded: &[KekId],
) -> (Arc<ReadinessWriter>, ReadinessHandle) {
    let (writer, handle) = Readiness::new(
        ReadinessConfig {
            config_deadline: Duration::from_secs(120),
            probe_max_age: Duration::from_secs(15),
            loaded_keks: keks(loaded),
        },
        Arc::new(SystemClock),
        snapshot.clone(),
    );
    (Arc::new(writer), handle)
}

/// The rewrap job's edge paths (§8.13, D16): nothing to do while idle; a waiting gate names the
/// instances that lack the target; a row this instance cannot unwrap fails the run naming only
/// the KEK; a row written under the old KEK while the finish waits for the state lock keeps the
/// rotation open, and the next run completes it.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn rewrap_job_edge_paths() {
    bounded(async {
        let e = env("kek_rotation_edges").await;
        e.seed().await;
        let lease = e.lease().await;
        e.job(500).run_once(&lease).await.unwrap();
        assert_eq!(e.store.state().await.unwrap(), idle_at(&k1()));

        let (logs, _guard) = capture_logs();
        let lagging = e.heartbeat(&[k1()], true, Duration::ZERO).await;
        e.store.request_rotation(&k2()).await.unwrap();
        e.job(500).run_once(&lease).await.unwrap();
        let text = logs.text();
        assert!(
            text.contains("kek_rotation_waiting") && text.contains(&lagging.to_string()),
            "{text}"
        );
        assert_eq!(e.store.state().await.unwrap(), waiting_for(&k1(), &k2()));

        // A leader whose ring lacks k1 activates k2, then cannot unwrap the first k1 row.
        e.beat(lagging, &[k1(), k2()], true).await;
        let blind = KekRewrapJob {
            envelope: e.material.ring(&[k2()]),
            ..e.job(500)
        };
        let failed = blind.run_once(&lease).await;
        assert!(
            matches!(&failed, Err(JobError::Job(reason))
                if reason.starts_with("kek_rewrap_failed: rewrap from kek `k1`")),
            "{failed:?}"
        );
        assert_eq!(
            e.store.state().await.unwrap().phase,
            RewrapPhase::Rewrapping
        );

        // A team data key wrapped by k1 commits while the finish waits on the state lock.
        let mut holder = e.pool.begin().await.unwrap();
        sqlx::query!("SELECT phase FROM kek_state WHERE id = 1 FOR UPDATE")
            .fetch_one(&mut *holder)
            .await
            .unwrap();
        let job = e.job(500);
        let (finished, ()) = tokio::join!(job.run_once(&lease), async {
            wait_for_lock_waiters(&e.pool, 1).await;
            let (org, team) = (Ulid::new(), Ulid::new());
            sqlx::query!(
                "INSERT INTO organizations (id, name) VALUES ($1, 'kek-late-org')",
                to_uuid(org)
            )
            .execute(&mut *holder)
            .await
            .unwrap();
            sqlx::query!(
                "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, 'kek-late-team')",
                to_uuid(team),
                to_uuid(org)
            )
            .execute(&mut *holder)
            .await
            .unwrap();
            let wrapped = e
                .material
                .ring(&[k1()])
                .seal(&k1(), b"late-dek", b"")
                .unwrap()
                .wrapped_dek;
            sqlx::query!(
                "INSERT INTO team_deks (team_id, wrapped_dek, kek_id) VALUES ($1, $2, 'k1')",
                to_uuid(team),
                wrapped
            )
            .execute(&mut *holder)
            .await
            .unwrap();
            holder.commit().await.unwrap();
        });
        finished.unwrap();
        assert!(logs.text().contains("kek_rotation_rows_remaining"));
        assert_eq!(
            e.store.state().await.unwrap().phase,
            RewrapPhase::Rewrapping
        );
        e.job(500).run_once(&lease).await.unwrap();
        assert_eq!(e.store.state().await.unwrap(), idle_at(&k2()));
        assert!(e.kek_ids().await.iter().all(|id| *id == k2().0));
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}

#[derive(Default)]
struct BlockedAlerts(std::sync::Mutex<Vec<litellm_ports::alerting::OpsAlert>>);

impl litellm_ports::alerting::OpsAlertWriter for BlockedAlerts {
    fn emit<'a>(
        &'a self,
        alert: &'a litellm_ports::alerting::OpsAlert,
    ) -> futures_util::future::BoxFuture<'a, Result<(), litellm_ports::alerting::AlertWriteError>>
    {
        Box::pin(async move {
            self.0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(alert.clone());
            Ok(())
        })
    }
}

/// A rotation that waits for an instance without the target raises `kek_rotation_blocked`; once
/// every instance holds it the rotation proceeds and nothing more is raised.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn kek_rotation_blocked_emits_on_refusal() {
    bounded(async {
        let e = env("kek_rotation_blocked_alert").await;
        e.seed().await;
        e.heartbeat(&[k1(), k2()], true, Duration::ZERO).await;
        let lagging = e.heartbeat(&[k1()], true, Duration::ZERO).await;
        e.store.request_rotation(&k2()).await.unwrap();
        let lease = e.lease().await;
        let alerts = Arc::new(BlockedAlerts::default());
        let job = KekRewrapJob {
            blocked_alerts: Some(alerts.clone()),
            ..e.job(500)
        };

        job.run_once(&lease).await.unwrap();
        let raised = alerts.0.lock().unwrap().clone();
        assert_eq!(raised.len(), 1);
        assert_eq!(
            raised[0].alert_type,
            litellm_domain::alerting::AlertType::KekRotationBlocked
        );
        assert!(raised[0].summary.contains("k2"), "{}", raised[0].summary);

        e.beat(lagging, &[k1(), k2()], true).await;
        job.run_once(&lease).await.unwrap();
        assert_eq!(alerts.0.lock().unwrap().len(), 1, "no alert once unblocked");
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}
