use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use bytes::Bytes;
use futures_util::stream;
use ipnet::IpNet;
use litellm_app::SystemClock;
use litellm_app::catalog::CatalogRefreshJob;
use litellm_app::config::{ReloadConfig, Reloader, SnapshotHandle};
use litellm_app::jobs::{DynJob, Job, JobScheduler};
use litellm_domain::cost::catalog::{
    IntegrityLimits, check_integrity, content_sha256, parse_document,
};
use litellm_domain::ids::InstanceId;
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_infra_catalog::remote::{
    DEFAULT_CATALOG_URL, RefreshSourceConfig, RemoteCatalogSource, RetryPolicy,
};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::jobs::{PgJobLock, PgJobRunRepo};
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_ports::catalog::{
    CatalogOrigin, CatalogSource, CatalogSourceError, CatalogStore, CatalogStoreError, DocKind,
};
use litellm_ports::config::SnapshotSource;
use litellm_ports::jobs::{JobError, JobLock, JobName, LeaderLease};
use litellm_ports::ops::Role;
use litellm_test_suite::live;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value};
use sqlx::PgPool;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::support::bounded;

const JOB: JobName = JobName("catalog_refresh");
const ELECTION_INTERVAL: Duration = Duration::from_millis(200);

/// What the loopback server answers to `/catalog.json`.
struct Served {
    body: Bytes,
    /// The first `fail_first` requests get a 503.
    fail_first: usize,
    /// Status of the requests that are not failed.
    status: StatusCode,
    /// Serve the body as a chunked stream without a Content-Length.
    chunked: bool,
    requests: AtomicUsize,
}

async fn serve_catalog(State(served): State<Arc<Served>>) -> Response {
    let n = served.requests.fetch_add(1, Ordering::SeqCst);
    if n < served.fail_first {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    if served.status != StatusCode::OK {
        return served.status.into_response();
    }
    if served.chunked {
        let chunks: Vec<Result<Bytes, Infallible>> = served
            .body
            .chunks(512)
            .map(|c| Ok(Bytes::copy_from_slice(c)))
            .collect();
        return Body::from_stream(stream::iter(chunks)).into_response();
    }
    served.body.clone().into_response()
}

struct Server {
    addr: SocketAddr,
    served: Arc<Served>,
    task: tokio::task::JoinHandle<()>,
}

impl Server {
    async fn start(body: &[u8], fail_first: usize) -> Server {
        Server::start_with(body, fail_first, StatusCode::OK, false).await
    }

    async fn start_with(
        body: &[u8],
        fail_first: usize,
        status: StatusCode,
        chunked: bool,
    ) -> Server {
        let served = Arc::new(Served {
            body: Bytes::copy_from_slice(body),
            fail_first,
            status,
            chunked,
            requests: AtomicUsize::new(0),
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = Router::new()
            .route("/catalog.json", get(serve_catalog))
            .with_state(Arc::clone(&served));
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Server { addr, served, task }
    }

    fn url(&self) -> url::Url {
        format!("http://{}/catalog.json", self.addr)
            .parse()
            .unwrap()
    }

    fn requests(&self) -> usize {
        self.served.requests.load(Ordering::SeqCst)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn loopback() -> Vec<IpNet> {
    vec!["127.0.0.0/8".parse().unwrap()]
}

/// A retry policy that keeps the tests fast: 3 attempts, 10 ms backoff, no jitter.
fn fast_retry() -> RetryPolicy {
    RetryPolicy {
        backoff_base_seconds: 0.01,
        jitter_max_seconds: 0.0,
        max_wait: Duration::from_millis(100),
        ..RetryPolicy::default()
    }
}

fn source_config(url: url::Url) -> RefreshSourceConfig {
    RefreshSourceConfig {
        url,
        expected_sha256: None,
        pinned_commit: None,
        allow_private: loopback(),
        max_bytes: 64 * 1024 * 1024,
        retry: fast_retry(),
    }
}

fn http() -> HttpClients {
    HttpClients::new(HttpConfig::default()).unwrap()
}

fn remote(server: &Server, tweak: impl FnOnce(&mut RefreshSourceConfig)) -> RemoteCatalogSource {
    let mut cfg = source_config(server.url());
    tweak(&mut cfg);
    RemoteCatalogSource::new(&http(), cfg).unwrap()
}

fn embedded_entries() -> Map<String, Value> {
    serde_json::from_slice(EMBEDDED_PRICE_CATALOG).unwrap()
}

/// The embedded catalog with one price changed.
fn catalog_with_changed_price() -> Vec<u8> {
    let mut entries = embedded_entries();
    let entry = entries.get_mut("gpt-4o").unwrap().as_object_mut().unwrap();
    entry.insert(
        "input_cost_per_token".to_owned(),
        serde_json::json!(0.000123),
    );
    serde_json::to_vec(&entries).unwrap()
}

/// The first 40 entries of the embedded catalog.
fn catalog_truncated_to_40() -> Vec<u8> {
    let entries: Map<String, Value> = embedded_entries().into_iter().take(40).collect();
    serde_json::to_vec(&entries).unwrap()
}

type RefreshJob = CatalogRefreshJob<RemoteCatalogSource, PgCatalogStore>;

struct Env {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    source: PgSnapshotSource,
    store: PgCatalogStore,
    lock: PgJobLock,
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
        application_name: "litellm-test-catalog-refresh-pools".to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    let pools = PgPools::connect(&cfg).await.unwrap();
    let source = PgSnapshotSource::new(
        &pools,
        SecretValue::new(db.url()),
        format!("litellm-test-catalog-refresh-listen-{}", Ulid::new()),
    );
    let store = PgCatalogStore::new(&pools);
    let lock = PgJobLock::connect(
        &SecretValue::new(db.url()),
        InstanceId::new(Ulid::new()),
        &pools,
        ELECTION_INTERVAL,
    )
    .await
    .unwrap();
    // The embedded snapshot is the active version, as after a first start.
    let embedded = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
    store
        .upsert_embedded(DocKind::PriceCatalog, EMBEDDED_PRICE_CATALOG, &embedded)
        .await
        .unwrap();
    Env {
        _db: db,
        pool,
        pools,
        source,
        store,
        lock,
    }
}

impl Env {
    async fn close(self) {
        self.lock.close().await;
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    fn job(&self, source: RemoteCatalogSource) -> RefreshJob {
        CatalogRefreshJob {
            source,
            store: self.store.clone(),
            limits: IntegrityLimits::default(),
            interval: Duration::from_secs(3600),
        }
    }

    async fn lease(&self) -> LeaderLease {
        self.lock.try_acquire(JOB).await.unwrap().unwrap()
    }

    async fn global_revision(&self) -> u64 {
        self.source.read_revisions().await.unwrap().global
    }

    async fn version_count(&self) -> i64 {
        sqlx::query_scalar!("SELECT count(*) AS \"n!\" FROM catalog_versions")
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    async fn active_sha(&self) -> String {
        self.store
            .active(DocKind::PriceCatalog)
            .await
            .unwrap()
            .unwrap()
            .content_sha256
    }
}

async fn wait_for_catalog(handle: &SnapshotHandle, sha256: &str) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let current = handle
            .load()
            .catalog
            .as_ref()
            .map(|c| c.content_sha256.clone());
        if current.as_deref() == Some(sha256) {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "snapshot never showed catalog {sha256}: {current:?}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[test]
#[serial_test::serial(pg_heavy)]
fn retry_policy_defaults_match_reference() {
    let policy = RetryPolicy::default();
    assert_eq!(policy.max_attempts, 3);
    assert_eq!(policy.timeout, Duration::from_secs(5));
    assert_eq!(policy.backoff_base_seconds, 2.0);
    assert_eq!(policy.max_wait, Duration::from_secs(30));
    assert_eq!(policy.jitter_min_seconds, 0.0);
    assert_eq!(policy.jitter_max_seconds, 1.0);
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn transient_failures_are_retried_up_to_max_attempts() {
    bounded(async {
        let server = Server::start(EMBEDDED_PRICE_CATALOG, 2).await;
        let fetched = remote(&server, |_| {}).fetch().await.unwrap();
        assert_eq!(fetched.bytes.as_ref(), EMBEDDED_PRICE_CATALOG);
        assert_eq!(fetched.url, server.url().to_string());
        assert_eq!(server.requests(), 3);

        let down = Server::start(EMBEDDED_PRICE_CATALOG, usize::MAX).await;
        let err = remote(&down, |_| {}).fetch().await.unwrap_err();
        assert_eq!(err, CatalogSourceError::Status(503));
        assert_eq!(down.requests(), 3);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn refresh_activates_new_version_and_bumps_global_revision() {
    bounded(async {
        let e = env("refresh_activates").await;
        let changed = catalog_with_changed_price();
        let changed_sha = content_sha256(&changed);
        let server = Server::start(&changed, 0).await;

        let (mut reloader, handle) = Reloader::new(
            e.source.clone(),
            e.store.clone(),
            SystemClock,
            ReloadConfig {
                check_interval: Duration::from_secs(3600),
                deadline: Duration::from_secs(120),
            },
        );
        reloader.start().await.unwrap();
        let embedded_sha = content_sha256(EMBEDDED_PRICE_CATALOG);
        assert_eq!(
            handle.load().catalog.as_ref().unwrap().content_sha256,
            embedded_sha
        );
        let token = CancellationToken::new();
        let task = tokio::spawn(reloader.run(token.clone()));

        let before = e.global_revision().await;
        let lease = e.lease().await;
        let job = e.job(remote(&server, |_| {}));
        Job::run_once(&job, &lease).await.unwrap();

        assert_eq!(e.global_revision().await, before + 1);
        assert_eq!(e.active_sha().await, changed_sha);
        assert_eq!(e.version_count().await, 2);
        let active = e
            .store
            .active(DocKind::PriceCatalog)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            active.source,
            CatalogOrigin::Remote {
                url: server.url().to_string()
            }
        );
        wait_for_catalog(&handle, &changed_sha).await;

        token.cancel();
        task.await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn identical_content_is_no_change() {
    bounded(async {
        let e = env("refresh_identical").await;
        let server = Server::start(EMBEDDED_PRICE_CATALOG, 0).await;
        let before = e.global_revision().await;
        let lease = e.lease().await;
        let job = e.job(remote(&server, |_| {}));
        Job::run_once(&job, &lease).await.unwrap();

        assert_eq!(server.requests(), 1);
        assert_eq!(e.version_count().await, 1);
        assert_eq!(e.global_revision().await, before);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn integrity_failure_keeps_last_good() {
    bounded(async {
        let e = env("refresh_integrity").await;
        let server = Server::start(&catalog_truncated_to_40(), 0).await;
        let before = e.global_revision().await;
        let good = e.active_sha().await;

        let mut job = e.job(remote(&server, |_| {}));
        job.interval = ELECTION_INTERVAL;
        let mut scheduler = JobScheduler::new(
            e.lock.clone(),
            PgJobRunRepo::new(&e.pools),
            SystemClock,
            Role::Admin,
            ELECTION_INTERVAL,
        );
        scheduler.register(Box::new(job) as Box<dyn DynJob>);
        let shutdown = CancellationToken::new();
        let task = tokio::spawn(scheduler.run(shutdown.clone()));

        let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
        let last_error = loop {
            let row =
                sqlx::query_scalar!("SELECT last_error FROM job_runs WHERE job_name = $1", JOB.0)
                    .fetch_optional(&e.pool)
                    .await
                    .unwrap()
                    .flatten();
            if let Some(error) = row {
                break error;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "job_runs.last_error was never recorded"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        };
        shutdown.cancel();
        task.await.unwrap();

        assert!(
            last_error.starts_with("catalog_refresh_failed: "),
            "{last_error}"
        );
        assert!(!last_error.contains("127.0.0.1"), "{last_error}");
        assert_eq!(e.active_sha().await, good);
        assert_eq!(e.version_count().await, 1);
        assert_eq!(e.global_revision().await, before);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn expected_sha256_mismatch_is_rejected() {
    bounded(async {
        let server = Server::start(EMBEDDED_PRICE_CATALOG, 0).await;
        let actual = content_sha256(EMBEDDED_PRICE_CATALOG);
        let expected = "0".repeat(64);
        let source = remote(&server, |cfg| cfg.expected_sha256 = Some(expected.clone()));
        assert_eq!(
            source.fetch().await.unwrap_err(),
            CatalogSourceError::ChecksumMismatch {
                expected,
                actual: actual.clone()
            }
        );
        // The matching digest is accepted, in either letter case.
        let source = remote(&server, |cfg| {
            cfg.expected_sha256 = Some(actual.to_ascii_uppercase());
        });
        assert_eq!(
            source.fetch().await.unwrap().bytes.as_ref(),
            EMBEDDED_PRICE_CATALOG
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn oversized_document_is_rejected() {
    bounded(async {
        let server = Server::start(EMBEDDED_PRICE_CATALOG, 0).await;
        let source = remote(&server, |cfg| cfg.max_bytes = 1024);
        assert_eq!(
            source.fetch().await.unwrap_err(),
            CatalogSourceError::TooLarge
        );
        assert_eq!(server.requests(), 1, "too large is not retried");

        // Without a Content-Length only the streamed size check can catch it.
        let chunked = Server::start_with(EMBEDDED_PRICE_CATALOG, 0, StatusCode::OK, true).await;
        let source = remote(&chunked, |cfg| cfg.max_bytes = 1024);
        assert_eq!(
            source.fetch().await.unwrap_err(),
            CatalogSourceError::TooLarge
        );
        assert_eq!(chunked.requests(), 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn pinned_commit_must_match_url() {
    let commit = "0123456789abcdef0123456789abcdef01234567";
    let other = "fedcba9876543210fedcba9876543210fedcba98";
    let github = |commit: &str| -> url::Url {
        format!(
            "https://raw.githubusercontent.com/BerriAI/litellm/{commit}/model_prices_and_context_window.json"
        )
        .parse()
        .unwrap()
    };
    let build = |url: url::Url, pinned: &str| {
        let mut cfg = source_config(url);
        cfg.allow_private = Vec::new();
        cfg.pinned_commit = Some(pinned.to_owned());
        RemoteCatalogSource::new(&http(), cfg)
    };
    assert!(build(github(commit), commit).is_ok());
    assert!(matches!(
        build(github(other), commit),
        Err(CatalogSourceError::Config(_))
    ));
    assert!(matches!(
        build(DEFAULT_CATALOG_URL.parse().unwrap(), commit),
        Err(CatalogSourceError::Config(_))
    ));
    let foreign: url::Url = format!("https://example.com/BerriAI/litellm/{commit}/m.json")
        .parse()
        .unwrap();
    assert!(matches!(
        build(foreign, commit),
        Err(CatalogSourceError::Config(_))
    ));
    assert!(matches!(
        build(github(commit), "main"),
        Err(CatalogSourceError::Config(_))
    ));
    let empty_owner: url::Url =
        format!("https://raw.githubusercontent.com//litellm/{commit}/m.json")
            .parse()
            .unwrap();
    assert!(matches!(
        build(empty_owner, commit),
        Err(CatalogSourceError::Config(_))
    ));
    let empty_repo: url::Url =
        format!("https://raw.githubusercontent.com/BerriAI//{commit}/m.json")
            .parse()
            .unwrap();
    assert!(matches!(
        build(empty_repo, commit),
        Err(CatalogSourceError::Config(_))
    ));
    let mut cfg = source_config(github(commit));
    cfg.allow_private = Vec::new();
    cfg.max_bytes = 0;
    assert!(matches!(
        RemoteCatalogSource::new(&http(), cfg),
        Err(CatalogSourceError::Config(_))
    ));
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn refresh_is_fenced() {
    bounded(async {
        let e = env("refresh_fenced").await;
        let stale = e.lease().await;
        e.lock.release(&stale).await.unwrap();
        let current = e.lease().await;
        assert!(current.epoch > stale.epoch);

        let changed = catalog_with_changed_price();
        let doc = parse_document(&changed).unwrap();
        let url = "http://127.0.0.1/catalog.json";
        let before = e.global_revision().await;
        let err = e
            .store
            .insert_and_activate(&stale, DocKind::PriceCatalog, &changed, &doc, url)
            .await
            .unwrap_err();
        assert!(
            matches!(err, CatalogStoreError::Fenced(JobError::Fenced { .. })),
            "{err:?}"
        );
        assert_eq!(e.version_count().await, 1);
        assert_eq!(e.global_revision().await, before);

        // The current lease writes.
        e.store
            .insert_and_activate(&current, DocKind::PriceCatalog, &changed, &doc, url)
            .await
            .unwrap();
        assert_eq!(e.version_count().await, 2);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn official_source_is_reachable_and_valid() {
    let test = "app::catalog_refresh::official_source_is_reachable_and_valid";
    if live::require(test, &["LITELLM_TEST_NETWORK"])
        .unwrap()
        .is_none()
    {
        return;
    }
    let cfg = RefreshSourceConfig {
        allow_private: Vec::new(),
        retry: RetryPolicy::default(),
        ..source_config(DEFAULT_CATALOG_URL.parse().unwrap())
    };
    let source = RemoteCatalogSource::new(&http(), cfg).unwrap();
    let fetched = tokio::time::timeout(Duration::from_secs(60), source.fetch())
        .await
        .unwrap()
        .unwrap();
    let doc = parse_document(&fetched.bytes).unwrap();
    let embedded = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
    check_integrity(&doc, Some(embedded.loaded()), &IntegrityLimits::default()).unwrap();
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn urls_carrying_secrets_are_rejected() {
    for bad in [
        "https://mirror.example.com/c.json?token=s3cr3t-token",
        "https://mirror.example.com/c.json#s3cr3t-token",
        "https://user:s3cr3t-token@mirror.example.com/c.json",
        "https://s3cr3t-token@mirror.example.com/c.json",
    ] {
        let cfg = RefreshSourceConfig {
            allow_private: Vec::new(),
            ..source_config(bad.parse().unwrap())
        };
        let err = RemoteCatalogSource::new(&http(), cfg).unwrap_err();
        assert!(matches!(err, CatalogSourceError::Config(_)), "{bad}");
        assert!(!err.to_string().contains("s3cr3t-token"), "{err}");
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn not_found_is_not_retried() {
    bounded(async {
        let server = Server::start_with(b"", 0, StatusCode::NOT_FOUND, false).await;
        let err = remote(&server, |_| {}).fetch().await.unwrap_err();
        assert_eq!(err, CatalogSourceError::Status(404));
        assert_eq!(server.requests(), 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn inactive_version_is_reused_by_hash() {
    bounded(async {
        let e = env("refresh_reuse").await;
        let changed = catalog_with_changed_price();
        let lease = e.lease().await;
        let to_changed = Server::start(&changed, 0).await;
        Job::run_once(&e.job(remote(&to_changed, |_| {})), &lease)
            .await
            .unwrap();
        assert_eq!(e.active_sha().await, content_sha256(&changed));
        let before = e.global_revision().await;

        let back = Server::start(EMBEDDED_PRICE_CATALOG, 0).await;
        Job::run_once(&e.job(remote(&back, |_| {})), &lease)
            .await
            .unwrap();
        assert_eq!(e.version_count().await, 2);
        assert_eq!(e.active_sha().await, content_sha256(EMBEDDED_PRICE_CATALOG));
        assert_eq!(e.global_revision().await, before + 1);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn repeated_activation_of_the_same_document_changes_nothing() {
    bounded(async {
        let e = env("refresh_twice").await;
        let lease = e.lease().await;
        let changed = catalog_with_changed_price();
        let doc = parse_document(&changed).unwrap();
        let url = "http://127.0.0.1/catalog.json";
        let first = e
            .store
            .insert_and_activate(&lease, DocKind::PriceCatalog, &changed, &doc, url)
            .await
            .unwrap();
        let (revision, versions) = (e.global_revision().await, e.version_count().await);
        let second = e
            .store
            .insert_and_activate(&lease, DocKind::PriceCatalog, &changed, &doc, url)
            .await
            .unwrap();
        assert_eq!(first, second);
        assert_eq!(e.global_revision().await, revision);
        assert_eq!(e.version_count().await, versions);
        e.close().await;
    })
    .await;
}
