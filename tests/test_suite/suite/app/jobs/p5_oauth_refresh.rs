//! The provider OAuth refresh job and the token vault of plan P5 Task 16, over PostgreSQL, Redis
//! and a loopback token endpoint whose replies are written here. Payload token endpoints must be
//! https, so the exchanger under test sends the request to the loopback server in their place.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use base64::Engine;
use litellm_app::SystemClock;
use litellm_app::jobs::{DynJob, JobScheduler, OauthRefreshJob};
use litellm_app::secrets::{
    CredentialService, OAUTH_REFRESH_WINDOW, OauthTokenError, OauthTokenVault, PlaintextCache,
    oauth_token_ttl,
};
use litellm_domain::credential::{CredentialKind, CredentialPayload};
use litellm_domain::ids::{CredentialId, InstanceId};
use litellm_domain::secret_ref::SecretField;
use litellm_infra_cloud_auth::device_flow::{CopilotTokenExchange, OauthTokenExchange};
use litellm_infra_cloud_auth::token_http::TokenEgress;
use litellm_infra_http::Egress;
use litellm_infra_postgres::credentials::{PgCredentialRepo, PgOauthCredentialRepo};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::jobs::{PgJobLock, PgJobRunRepo};
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_redis::{KeySpace, RedisClient, RedisOauthTokens};
use litellm_infra_secrets::KeyRing;
use litellm_ports::config::{ConfigScope, CredentialRow};
use litellm_ports::credentials::{
    OauthCredentialRepo, OauthExchangeRequest, OauthExchanger, OauthRepoError, OauthTokenStore,
};
use litellm_ports::jobs::{JobError, JobLock, JobName, LeaderLease};
use litellm_ports::ops::Role;
use litellm_ports::secrets::{KekId, KekStore, SealedRecord};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::recording_server::{RecordingServer, Reply};
use litellm_test_suite::redis::TestRedis;
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serde_json::json;
use sqlx::PgPool;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;
use zeroize::Zeroizing;

use crate::infra_providers::wire::{http as clients, loopback};
use crate::support::bounded;

const JOB: JobName = JobName("oauth_refresh");
const ACCESS: &str = "at-0123456789abcdef";

fn k1() -> KekId {
    KekId("k1".to_owned())
}

struct Reroute {
    inner: OauthTokenExchange,
    base: Url,
}

impl OauthExchanger for Reroute {
    async fn exchange(
        &self,
        request: &OauthExchangeRequest,
    ) -> Result<
        litellm_ports::credentials::OauthExchange,
        litellm_ports::credentials::OauthExchangeError,
    > {
        let mut moved = request.clone();
        moved.token_endpoint = self.base.join(request.token_endpoint.path()).unwrap();
        self.inner.exchange(&moved).await
    }
}

struct Flaky {
    inner: PgOauthCredentialRepo,
    rotate_failures: AtomicUsize,
}

impl OauthCredentialRepo for Flaky {
    async fn ensure_leader(&self, lease: &LeaderLease) -> Result<(), OauthRepoError> {
        self.inner.ensure_leader(lease).await
    }

    async fn refreshable(&self) -> Result<Vec<CredentialRow>, OauthRepoError> {
        self.inner.refreshable().await
    }

    async fn rotate(
        &self,
        lease: &LeaderLease,
        id: CredentialId,
        expected_version: u64,
        sealed: &SealedRecord,
    ) -> Result<u64, OauthRepoError> {
        let left = self.rotate_failures.load(Ordering::SeqCst);
        if left > 0 {
            self.rotate_failures.store(left - 1, Ordering::SeqCst);
            return Err(OauthRepoError::Db("injected".to_owned()));
        }
        self.inner.rotate(lease, id, expected_version, sealed).await
    }

    async fn require_reauth(
        &self,
        lease: &LeaderLease,
        id: CredentialId,
        expected_version: u64,
    ) -> Result<bool, OauthRepoError> {
        self.inner.require_reauth(lease, id, expected_version).await
    }
}

struct Dethroned {
    inner: PgOauthCredentialRepo,
    lock: PgJobLock,
}

impl OauthCredentialRepo for Dethroned {
    async fn ensure_leader(&self, lease: &LeaderLease) -> Result<(), OauthRepoError> {
        self.inner.ensure_leader(lease).await?;
        self.lock.release(lease).await.unwrap();
        self.lock.try_acquire(JOB).await.unwrap().unwrap();
        Ok(())
    }

    async fn refreshable(&self) -> Result<Vec<CredentialRow>, OauthRepoError> {
        self.inner.refreshable().await
    }

    async fn rotate(
        &self,
        lease: &LeaderLease,
        id: CredentialId,
        expected_version: u64,
        sealed: &SealedRecord,
    ) -> Result<u64, OauthRepoError> {
        self.inner.rotate(lease, id, expected_version, sealed).await
    }

    async fn require_reauth(
        &self,
        lease: &LeaderLease,
        id: CredentialId,
        expected_version: u64,
    ) -> Result<bool, OauthRepoError> {
        self.inner.require_reauth(lease, id, expected_version).await
    }
}

type Vault = OauthTokenVault<RedisOauthTokens, Arc<KeyRing>>;
type TestJob<R> =
    OauthRefreshJob<R, Reroute, RedisOauthTokens, Arc<KeyRing>, PgKekStore, SystemClock>;

struct Env {
    db: TestDb,
    pool: PgPool,
    pools: PgPools,
    lock: PgJobLock,
    upstream: RecordingServer,
    copilot: RecordingServer,
    ring: Arc<KeyRing>,
    service: CredentialService<PgCredentialRepo, Arc<KeyRing>>,
    client: RedisClient,
    keys: KeySpace,
}

fn pools_config(db: &TestDb) -> PoolsConfig {
    PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-oauth-refresh".to_owned(),
        close_timeout: Duration::from_secs(30),
    }
}

async fn env(case: &str) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&pools_config(&db)).await.unwrap();
    let lock = PgJobLock::connect(
        &SecretValue::new(db.url()),
        InstanceId::new(Ulid::new()),
        &pools,
        Duration::from_secs(5),
    )
    .await
    .unwrap();
    let mut raw = Zeroizing::new([0u8; 32]);
    OsRng.fill_bytes(&mut *raw);
    let ring = Arc::new(
        KeyRing::from_material(
            k1(),
            SecretValue::new(base64::engine::general_purpose::STANDARD.encode(*raw)),
        )
        .unwrap(),
    );
    PgKekStore::new(&pools).initialize(&k1()).await.unwrap();
    let redis = TestRedis::new(case).unwrap();
    let client = crate::infra_redis::limiter::connect(&redis).await;
    Env {
        service: CredentialService::new(
            PgCredentialRepo::new(&pools),
            Arc::clone(&ring),
            Arc::new(PlaintextCache::new(Duration::from_secs(300), 1_000)),
        ),
        upstream: RecordingServer::start().await.unwrap(),
        copilot: RecordingServer::start().await.unwrap(),
        keys: KeySpace::new(redis.prefix()),
        client,
        ring,
        lock,
        pools,
        pool,
        db,
    }
}

fn payload_json(refresh_token: &str) -> String {
    json!({
        "client_id": "client-1",
        "token_endpoint": "https://login.acme.test/token",
        "refresh_token": refresh_token,
        "scopes": ["read"],
    })
    .to_string()
}

fn token_reply(access: &str, rotated: Option<&str>) -> Reply {
    let mut body = json!({ "access_token": access, "expires_in": 3600 });
    if let Some(rotated) = rotated {
        body["refresh_token"] = json!(rotated);
    }
    Reply::json(200, &body)
}

impl Env {
    async fn close(self) {
        self.lock.close().await;
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    async fn credential(&self, refresh_token: &str) -> CredentialId {
        self.service
            .create(
                ConfigScope::Global,
                None,
                &format!("oauth-{}", Ulid::new()),
                CredentialKind::OauthDevice,
                payload_json(refresh_token).as_bytes(),
                Vec::new(),
                &k1(),
            )
            .await
            .unwrap()
    }

    fn vault(&self) -> Vault {
        OauthTokenVault::new(
            RedisOauthTokens::new(self.client.clone(), self.keys.clone()),
            Arc::clone(&self.ring),
        )
    }

    fn egress(&self) -> TokenEgress {
        TokenEgress::new(clients(), loopback(), Egress::Direct)
    }

    fn exchanger(&self) -> Reroute {
        let copilot = CopilotTokenExchange::new(
            self.egress(),
            Url::parse(&format!("{}/copilot", self.copilot.base_url())).unwrap(),
        )
        .unwrap();
        Reroute {
            inner: OauthTokenExchange::new(self.egress(), copilot),
            base: Url::parse(&self.upstream.base_url()).unwrap(),
        }
    }

    fn job<R: OauthCredentialRepo>(&self, repo: R) -> TestJob<R> {
        OauthRefreshJob::new(
            repo,
            self.exchanger(),
            self.vault(),
            Arc::clone(&self.ring),
            PgKekStore::new(&self.pools),
            SystemClock,
        )
    }

    fn repo(&self) -> PgOauthCredentialRepo {
        PgOauthCredentialRepo::new(&self.pools)
    }

    async fn lease(&self) -> LeaderLease {
        self.lock.try_acquire(JOB).await.unwrap().unwrap()
    }

    async fn row(&self, id: CredentialId) -> CredentialRow {
        self.repo()
            .refreshable()
            .await
            .unwrap()
            .into_iter()
            .find(|row| row.id == id)
            .unwrap()
    }

    async fn stored(&self, id: CredentialId) -> (i64, bool) {
        let row = sqlx::query!(
            "SELECT version, reauth_required FROM credentials WHERE id = $1",
            to_uuid(id.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        (row.version, row.reauth_required)
    }

    async fn refresh_token_of(&self, row: &CredentialRow) -> String {
        match self.service.open(row).await.unwrap() {
            CredentialPayload::OauthDevice(payload) => match payload.refresh_token {
                SecretField::Inline(token) => token.expose().to_owned(),
                SecretField::Reference(_) => panic!("reference"),
            },
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn a_token_is_kept_until_the_refresh_window_opens() {
    assert_eq!(
        oauth_token_ttl(Duration::from_secs(3600)),
        Duration::from_secs(3300)
    );
    assert_eq!(
        oauth_token_ttl(Duration::from_secs(700)),
        Duration::from_secs(400)
    );
    assert_eq!(
        oauth_token_ttl(Duration::from_secs(400)),
        Duration::from_secs(200)
    );
}

#[tokio::test]
async fn access_token_is_read_from_redis_and_never_refreshed_on_the_request_path() {
    bounded(async {
        let e = env("p5_oauth_request_path").await;
        let id = e.credential("rt-old").await;
        e.upstream.queue(token_reply(ACCESS, None));
        let vault = e.vault();
        let row = e.row(id).await;

        let before = vault.load(&row).await;
        assert_eq!(before.unwrap_err(), OauthTokenError::NotStored);
        assert!(e.upstream.requests().is_empty());

        let lease = e.lease().await;
        e.job(e.repo()).run_once(&lease).await.unwrap();

        for _ in 0..3 {
            assert_eq!(vault.load(&row).await.unwrap().expose(), ACCESS);
        }
        assert_eq!(e.upstream.requests().len(), 1);
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_stored_token_is_ciphertext_bound_to_its_credential_version() {
    bounded(async {
        let e = env("p5_oauth_sealed").await;
        let id = e.credential("rt-old").await;
        e.upstream.queue(token_reply(ACCESS, None));
        let lease = e.lease().await;
        e.job(e.repo()).run_once(&lease).await.unwrap();
        let row = e.row(id).await;
        let store = RedisOauthTokens::new(e.client.clone(), e.keys.clone());

        let sealed = store.get(id, row.version).await.unwrap().unwrap().sealed;

        assert!(
            !sealed
                .windows(ACCESS.len())
                .any(|window| window == ACCESS.as_bytes())
        );
        store
            .put(id, row.version + 1, &sealed, Duration::from_secs(60))
            .await
            .unwrap();
        let mut moved = row.clone();
        moved.version += 1;
        assert!(matches!(
            e.vault().load(&moved).await,
            Err(OauthTokenError::Envelope(_))
        ));
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn credential_version_increments_on_rotation() {
    bounded(async {
        let e = env("p5_oauth_rotation").await;
        let id = e.credential("rt-old").await;
        e.upstream.queue(token_reply(ACCESS, Some("rt-new")));
        let old = e.row(id).await;
        let lease = e.lease().await;

        e.job(e.repo()).run_once(&lease).await.unwrap();

        assert_eq!(e.stored(id).await, (2, false));
        let rotated = e.row(id).await;
        assert_eq!(e.refresh_token_of(&rotated).await, "rt-new");
        assert_eq!(e.vault().load(&rotated).await.unwrap().expose(), ACCESS);
        assert_eq!(
            e.vault().load(&old).await.unwrap_err(),
            OauthTokenError::NotStored
        );
        let sent = e.upstream.requests();
        assert_eq!(sent.len(), 1);
        assert!(sent[0].text().contains("refresh_token=rt-old"));
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn refresh_token_rotation_failure_keeps_old_value() {
    bounded(async {
        let e = env("p5_oauth_rotation_failure").await;
        let id = e.credential("rt-old").await;
        e.upstream.queue(token_reply(ACCESS, Some("rt-new")));
        let job = e.job(Flaky {
            inner: e.repo(),
            rotate_failures: AtomicUsize::new(1),
        });
        let lease = e.lease().await;

        let first = job.run_once(&lease).await;

        assert!(first.is_err());
        let still = e.row(id).await;
        assert_eq!(still.version, 1);
        assert_eq!(e.refresh_token_of(&still).await, "rt-old");
        assert_eq!(
            e.vault().load(&still).await.unwrap_err(),
            OauthTokenError::NotStored
        );

        job.run_once(&lease).await.unwrap();

        assert_eq!(e.upstream.requests().len(), 1);
        let rotated = e.row(id).await;
        assert_eq!(rotated.version, 2);
        assert_eq!(e.refresh_token_of(&rotated).await, "rt-new");
        assert_eq!(e.vault().load(&rotated).await.unwrap().expose(), ACCESS);
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn crash_between_exchange_and_persist_marks_reauth_required_and_fails_closed() {
    bounded(async {
        let e = env("p5_oauth_crash").await;
        let id = e.credential("rt-old").await;
        e.upstream.queue(token_reply(ACCESS, Some("rt-new")));
        e.upstream
            .queue(Reply::json(400, &json!({ "error": "invalid_grant" })));
        let lease = e.lease().await;
        let dying = e.job(Flaky {
            inner: e.repo(),
            rotate_failures: AtomicUsize::new(1),
        });
        assert!(dying.run_once(&lease).await.is_err());
        drop(dying);
        let row = e.row(id).await;

        let successor = e.job(e.repo());
        successor.run_once(&lease).await.unwrap();

        assert_eq!(e.stored(id).await, (1, true));
        assert_eq!(
            e.vault().load(&row).await.unwrap_err(),
            OauthTokenError::NotStored
        );
        assert!(e.repo().refreshable().await.unwrap().is_empty());
        successor.run_once(&lease).await.unwrap();
        assert_eq!(e.upstream.requests().len(), 2);
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn revoked_refresh_token_fails_closed() {
    bounded(async {
        let e = env("p5_oauth_revoked").await;
        let id = e.credential("rt-old").await;
        let row = e.row(id).await;
        e.vault()
            .put(
                id,
                row.version,
                &row.sealed,
                &SecretValue::new(ACCESS),
                Duration::from_secs(30),
            )
            .await
            .unwrap();
        assert_eq!(e.vault().load(&row).await.unwrap().expose(), ACCESS);
        e.upstream
            .queue(Reply::json(400, &json!({ "error": "invalid_grant" })));
        let lease = e.lease().await;

        e.job(e.repo()).run_once(&lease).await.unwrap();

        assert_eq!(e.stored(id).await, (1, true));
        assert_eq!(
            e.vault().load(&row).await.unwrap_err(),
            OauthTokenError::NotStored
        );
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_transient_provider_failure_keeps_the_credential_and_fails_the_run() {
    bounded(async {
        let e = env("p5_oauth_transient").await;
        let id = e.credential("rt-old").await;
        e.upstream.queue(Reply::json(503, &json!({})));
        e.upstream.queue(token_reply(ACCESS, None));
        let job = e.job(e.repo());
        let lease = e.lease().await;

        assert!(job.run_once(&lease).await.is_err());
        assert_eq!(e.stored(id).await, (1, false));

        job.run_once(&lease).await.unwrap();
        let row = e.row(id).await;
        assert_eq!(e.vault().load(&row).await.unwrap().expose(), ACCESS);
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_token_outside_the_refresh_window_is_left_alone_and_one_inside_is_renewed() {
    bounded(async {
        let e = env("p5_oauth_window").await;
        let id = e.credential("rt-old").await;
        let row = e.row(id).await;
        let put = |ttl: Duration| {
            let vault = e.vault();
            let row = row.clone();
            async move {
                vault
                    .put(
                        id,
                        row.version,
                        &row.sealed,
                        &SecretValue::new("stored"),
                        ttl,
                    )
                    .await
                    .unwrap();
            }
        };
        let lease = e.lease().await;
        let job = e.job(e.repo());

        put(OAUTH_REFRESH_WINDOW * 2).await;
        job.run_once(&lease).await.unwrap();
        assert!(e.upstream.requests().is_empty());
        assert_eq!(e.vault().load(&row).await.unwrap().expose(), "stored");

        put(OAUTH_REFRESH_WINDOW - Duration::from_secs(60)).await;
        e.upstream.queue(token_reply(ACCESS, None));
        job.run_once(&lease).await.unwrap();
        assert_eq!(e.upstream.requests().len(), 1);
        assert_eq!(e.vault().load(&row).await.unwrap().expose(), ACCESS);
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn refresh_job_is_fenced_by_leader_epoch() {
    bounded(async {
        let e = env("p5_oauth_fenced").await;
        let id = e.credential("rt-old").await;
        e.upstream.queue(token_reply(ACCESS, Some("rt-new")));
        let stale = e.lease().await;
        e.lock.release(&stale).await.unwrap();
        let current = e.lease().await;
        let job = e.job(e.repo());

        let outcome = job.run_once(&stale).await;

        assert!(matches!(outcome, Err(JobError::Fenced { .. })));
        assert!(e.upstream.requests().is_empty());
        assert_eq!(e.stored(id).await, (1, false));
        let row = e.row(id).await;
        assert_eq!(
            e.vault().load(&row).await.unwrap_err(),
            OauthTokenError::NotStored
        );

        job.run_once(&current).await.unwrap();
        assert_eq!(e.stored(id).await, (2, false));
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_credential_waiting_for_reauthorization_is_not_refreshed_until_it_is_replaced() {
    bounded(async {
        let e = env("p5_oauth_reauth").await;
        let id = e.credential("rt-old").await;
        e.upstream
            .queue(Reply::json(400, &json!({ "error": "invalid_grant" })));
        let lease = e.lease().await;
        let job = e.job(e.repo());
        job.run_once(&lease).await.unwrap();
        assert_eq!(e.stored(id).await, (1, true));
        job.run_once(&lease).await.unwrap();
        assert_eq!(e.upstream.requests().len(), 1);

        e.service
            .update_payload(
                id,
                1,
                CredentialKind::OauthDevice,
                ConfigScope::Global,
                None,
                payload_json("rt-reauthorized").as_bytes(),
                &k1(),
            )
            .await
            .unwrap();

        assert_eq!(e.stored(id).await, (2, false));
        e.upstream.queue(token_reply(ACCESS, None));
        job.run_once(&lease).await.unwrap();
        let row = e.row(id).await;
        assert_eq!(e.vault().load(&row).await.unwrap().expose(), ACCESS);
        assert!(
            e.upstream.requests()[1]
                .text()
                .contains("refresh_token=rt-reauthorized")
        );
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_github_copilot_credential_exchanges_its_token_and_is_never_rotated() {
    bounded(async {
        let e = env("p5_oauth_copilot").await;
        let id = e.credential("gho_github_token").await;
        sqlx::query!(
            "UPDATE credentials SET allowed_provider = 'github_copilot' WHERE id = $1",
            to_uuid(id.ulid())
        )
        .execute(&e.pool)
        .await
        .unwrap();
        e.copilot.queue(Reply::json(
            200,
            &json!({ "token": "tid=copilot", "expires_at": jiff::Timestamp::now().as_second() + 1800 }),
        ));
        let lease = e.lease().await;

        e.job(e.repo()).run_once(&lease).await.unwrap();

        assert!(e.upstream.requests().is_empty());
        assert_eq!(
            e.copilot.requests()[0].header("authorization"),
            Some("token gho_github_token")
        );
        assert_eq!(e.stored(id).await, (1, false));
        let row = e.row(id).await;
        assert_eq!(e.vault().load(&row).await.unwrap().expose(), "tid=copilot");
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn two_instances_never_refresh_the_same_credential_concurrently() {
    bounded(async {
        let e = env("p5_oauth_two_instances").await;
        let id = e.credential("rt-old").await;
        e.upstream.queue(token_reply(ACCESS, None));
        let mut stops = Vec::new();
        let mut tasks = Vec::new();
        let mut spare = Vec::new();
        for _ in 0..2 {
            let pools = PgPools::connect(&pools_config(&e.db)).await.unwrap();
            let lock = PgJobLock::connect(
                &SecretValue::new(e.db.url()),
                InstanceId::new(Ulid::new()),
                &pools,
                Duration::from_millis(100),
            )
            .await
            .unwrap();
            let mut scheduler = JobScheduler::new(
                lock.clone(),
                PgJobRunRepo::new(&pools),
                SystemClock,
                Role::All,
                Duration::from_millis(100),
            );
            scheduler
                .register(Box::new(e.job(PgOauthCredentialRepo::new(&pools))) as Box<dyn DynJob>);
            let stop = CancellationToken::new();
            tasks.push(tokio::spawn(scheduler.run(stop.clone())));
            stops.push(stop);
            spare.push((lock, pools));
        }
        let row = e.row(id).await;
        while e.vault().load(&row).await.is_err() {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        tokio::time::sleep(Duration::from_millis(600)).await;

        assert_eq!(e.upstream.requests().len(), 1);

        for stop in &stops {
            stop.cancel();
        }
        for task in tasks {
            task.await.unwrap();
        }
        for (lock, pools) in spare {
            lock.close().await;
            pools.close().await.unwrap();
        }
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_leader_that_loses_the_lease_during_the_exchange_cannot_persist_the_rotation() {
    bounded(async {
        let e = env("p5_oauth_dethroned").await;
        let id = e.credential("rt-old").await;
        e.upstream.queue(token_reply(ACCESS, Some("rt-new")));
        let job = e.job(Dethroned {
            inner: e.repo(),
            lock: e.lock.clone(),
        });
        let lease = e.lease().await;

        let outcome = job.run_once(&lease).await;

        assert!(matches!(outcome, Err(JobError::Fenced { .. })));
        let row = e.row(id).await;
        assert_eq!(row.version, 1);
        assert_eq!(e.refresh_token_of(&row).await, "rt-old");
        assert_eq!(
            e.vault().load(&row).await.unwrap_err(),
            OauthTokenError::NotStored
        );
        e.close().await;
    })
    .await;
}
