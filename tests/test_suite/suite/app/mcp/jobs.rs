//! The leader-elected jobs of the MCP side (design §8.16): health check, upstream OAuth
//! discovery retry, OAuth record cleanup and OpenAPI document refresh. The probe, the discovery
//! and the store are scripted where the case is about the job's decisions; the cleanup, the
//! fence and the revision case run over PostgreSQL.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::http::{StatusCode, header};
use axum::routing::get;
use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_app::SystemClock;
use litellm_app::jobs::Job;
use litellm_app::mcp::jobs::{
    DISCOVERY_BACKOFF_CAP, DiscoveryOutcome, HEALTH_BATCH, McpDiscoveryRetry, McpHealthCheck,
    McpServerSource, OauthDiscovery, OauthRecordCleanup, OpenApiSpecRefresh, discovery_backoff,
};
use litellm_app::mcp::server_ops::{ProbeFailure, ProbeTarget, ServerProbe};
use litellm_domain::ids::{InstanceId, McpOpenapiSpecId, McpServerId};
use litellm_domain::mcp::auth::{DcrMode, DiscoveryMode, IdentityBinding, UpstreamAuth};
use litellm_domain::mcp::filter::ServerFilter;
use litellm_domain::mcp::pin::ToolDef;
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, UpstreamTransport, Visibility,
};
use litellm_infra_http::{HttpClients, HttpConfig, HttpDocumentFetcher, UrlPolicy};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::jobs::PgJobLock;
use litellm_infra_postgres::mcp::McpRepo;
use litellm_infra_postgres::mcp_jobs::PgMcpJobStore;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::clock::Clock;
use litellm_ports::config::McpServerRow;
use litellm_ports::jobs::{JobError, JobLock, JobName, LeaderEpoch, LeaderLease};
use litellm_ports::mcp_server_ops::{
    HealthErrorClass, HealthStatus, McpJobStore, McpJobStoreError, OauthPurge, StoredOpenApiSpec,
};
use litellm_test_suite::mcp_fixture::ServedRouter;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sha2::{Digest, Sha256};
use ulid::Ulid;
use url::Url;

use crate::support::bounded;

fn server(name: &str, transport: UpstreamTransport, auth: UpstreamAuth) -> McpServerRow {
    McpServerRow {
        id: McpServerId::new(Ulid::new()),
        def: McpServerDef {
            owner_org: None,
            name: name.to_owned(),
            alias: None,
            short_prefix: None,
            transport,
            url: (transport != UpstreamTransport::Stdio)
                .then(|| Url::parse("https://mcp.example.test/rpc").unwrap()),
            protocol: ProtocolPin::Auto,
            stdio_spec: None,
            openapi_spec: None,
            auth,
            static_headers: BTreeMap::new(),
            forward_headers: Vec::new(),
            visibility: Visibility::AllKeys,
            network_exposure: NetworkExposure::Public,
            approval_status: ApprovalStatus::Active,
        },
        credential_id: None,
        variables_credential_id: None,
        oauth_client: None,
        variables: Vec::new(),
        allow_caller_credential_override: false,
        filter: ServerFilter::default(),
        prompts_enabled: true,
        resources_enabled: true,
        timeout: Duration::from_secs(5),
        rpm: None,
        max_concurrent_requests: None,
        version: 1,
        default_price: Some(litellm_domain::money::Money::ZERO),
        features: Default::default(),
    }
}

struct Servers(Vec<McpServerRow>);

impl McpServerSource for Servers {
    fn servers(&self) -> Vec<McpServerRow> {
        self.0.clone()
    }
}

fn lease(epoch: u64) -> LeaderLease {
    LeaderLease {
        job: JobName("test_job"),
        epoch: LeaderEpoch(epoch),
        instance: InstanceId::new(Ulid::new()),
        last_started: None,
    }
}

/// A store in memory whose writes check the lease against the epoch it currently honors.
#[derive(Default)]
struct Inner {
    current_epoch: AtomicUsize,
    health: Mutex<Vec<(McpServerId, HealthStatus, Option<HealthErrorClass>)>>,
    specs: Mutex<Vec<StoredOpenApiSpec>>,
    refreshed: Mutex<Vec<(McpOpenapiSpecId, [u8; 32], u64)>>,
}

/// Cloning shares the state, so a test keeps a handle to what its job wrote.
#[derive(Clone, Default)]
struct MemoryStore(Arc<Inner>);

impl std::ops::Deref for MemoryStore {
    type Target = Inner;

    fn deref(&self) -> &Inner {
        &self.0
    }
}

impl MemoryStore {
    fn honoring(epoch: usize) -> MemoryStore {
        let store = MemoryStore::default();
        store.current_epoch.store(epoch, Ordering::SeqCst);
        store
    }

    fn fence(&self, lease: &LeaderLease) -> Result<(), McpJobStoreError> {
        let current = self.current_epoch.load(Ordering::SeqCst) as u64;
        if lease.epoch.0 == current {
            Ok(())
        } else {
            Err(McpJobStoreError::Fenced(JobError::Fenced {
                mine: lease.epoch,
                current: LeaderEpoch(current),
            }))
        }
    }
}

impl McpJobStore for MemoryStore {
    async fn record_health(
        &self,
        lease: &LeaderLease,
        server: McpServerId,
        status: HealthStatus,
        error_class: Option<HealthErrorClass>,
        _: &str,
    ) -> Result<(), McpJobStoreError> {
        self.fence(lease)?;
        self.health
            .lock()
            .unwrap()
            .push((server, status, error_class));
        Ok(())
    }

    async fn refreshable_specs(&self) -> Result<Vec<StoredOpenApiSpec>, McpJobStoreError> {
        Ok(self.specs.lock().unwrap().clone())
    }

    async fn refresh_spec(
        &self,
        lease: &LeaderLease,
        id: McpOpenapiSpecId,
        _: &str,
        sha: [u8; 32],
        _: Timestamp,
        expected_version: u64,
    ) -> Result<bool, McpJobStoreError> {
        self.fence(lease)?;
        self.refreshed
            .lock()
            .unwrap()
            .push((id, sha, expected_version));
        Ok(true)
    }

    async fn purge_oauth(
        &self,
        lease: &LeaderLease,
        _: Timestamp,
        _: Timestamp,
    ) -> Result<OauthPurge, McpJobStoreError> {
        self.fence(lease)?;
        Ok(OauthPurge::default())
    }
}

/// A probe that fails the servers named `failing` and counts what it is asked.
#[derive(Default)]
struct ScriptedProbe {
    failing: Vec<String>,
    list_calls: AtomicUsize,
    runner_calls: AtomicUsize,
    running: AtomicUsize,
    peak: AtomicUsize,
    names: Mutex<BTreeMap<McpServerId, String>>,
}

impl ServerProbe for ScriptedProbe {
    fn list_tools<'a>(
        &'a self,
        target: ProbeTarget<'a>,
    ) -> BoxFuture<'a, Result<Vec<ToolDef>, ProbeFailure>> {
        Box::pin(async move {
            let ProbeTarget::Service(row) = target else {
                return Err(ProbeFailure::Class(HealthErrorClass::Internal));
            };
            self.list_calls.fetch_add(1, Ordering::SeqCst);
            let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(now, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(40)).await;
            self.running.fetch_sub(1, Ordering::SeqCst);
            self.names
                .lock()
                .unwrap()
                .insert(row.id, row.def.name.clone());
            if self.failing.contains(&row.def.name) {
                Err(ProbeFailure::Class(HealthErrorClass::Timeout))
            } else {
                Ok(Vec::new())
            }
        })
    }

    fn runner_reachable(&self) -> BoxFuture<'_, bool> {
        Box::pin(async move {
            self.runner_calls.fetch_add(1, Ordering::SeqCst);
            true
        })
    }
}

#[tokio::test]
async fn health_job_probes_in_batches_of_10_and_writes_class_only() {
    let rows: Vec<McpServerRow> = (0..25)
        .map(|n| {
            server(
                &format!("srv{n}"),
                UpstreamTransport::Http,
                UpstreamAuth::None,
            )
        })
        .collect();
    let probe = Arc::new(ScriptedProbe {
        failing: vec!["srv3".to_owned(), "srv17".to_owned()],
        ..ScriptedProbe::default()
    });
    let store = MemoryStore::honoring(1);
    let job = McpHealthCheck {
        servers: Arc::new(Servers(rows.clone())),
        probe: Arc::clone(&probe) as Arc<dyn ServerProbe>,
        store: store.clone(),
        instance: "inst-1".to_owned(),
        period: Duration::from_secs(300),
    };
    Job::run_once(&job, &lease(1)).await.unwrap();
    assert_eq!(probe.list_calls.load(Ordering::SeqCst), 25);
    assert_eq!(
        probe.peak.load(Ordering::SeqCst),
        HEALTH_BATCH,
        "ten at once, never more"
    );
    let written = store.health.lock().unwrap().clone();
    assert_eq!(written.len(), 25);
    let names = probe.names.lock().unwrap().clone();
    for (id, status, class) in written {
        let name = &names[&id];
        if name == "srv3" || name == "srv17" {
            assert_eq!(
                (status, class),
                (HealthStatus::Unhealthy, Some(HealthErrorClass::Timeout))
            );
        } else {
            assert_eq!((status, class), (HealthStatus::Healthy, None));
        }
    }
}

#[tokio::test]
async fn health_job_marks_per_user_servers_unknown_and_does_not_start_stdio_processes() {
    let rows = vec![
        server(
            "byok",
            UpstreamTransport::Http,
            UpstreamAuth::Byok {
                scheme: litellm_domain::mcp::auth::StaticScheme::Bearer,
            },
        ),
        server(
            "passthrough",
            UpstreamTransport::Http,
            UpstreamAuth::TruePassthrough,
        ),
        server(
            "oauth_passthrough",
            UpstreamTransport::Sse,
            UpstreamAuth::OauthPassthrough,
        ),
        server("spec", UpstreamTransport::Openapi, UpstreamAuth::None),
        server("runner", UpstreamTransport::Stdio, UpstreamAuth::None),
    ];
    let probe = Arc::new(ScriptedProbe::default());
    let store = MemoryStore::honoring(1);
    let job = McpHealthCheck {
        servers: Arc::new(Servers(rows.clone())),
        probe: Arc::clone(&probe) as Arc<dyn ServerProbe>,
        store: store.clone(),
        instance: "inst-1".to_owned(),
        period: Duration::from_secs(300),
    };
    Job::run_once(&job, &lease(1)).await.unwrap();
    assert_eq!(
        probe.list_calls.load(Ordering::SeqCst),
        0,
        "no upstream was contacted"
    );
    assert_eq!(
        probe.runner_calls.load(Ordering::SeqCst),
        1,
        "the stdio server asks the runner only"
    );
    let written = store.health.lock().unwrap().clone();
    let status_of = |name: &str| {
        let id = rows.iter().find(|r| r.def.name == name).unwrap().id;
        written.iter().find(|(s, ..)| *s == id).unwrap().1
    };
    for unknown in ["byok", "passthrough", "oauth_passthrough", "spec"] {
        assert_eq!(status_of(unknown), HealthStatus::Unknown, "{unknown}");
    }
    assert_eq!(status_of("runner"), HealthStatus::Reachable);
}

struct TestClock(Mutex<Timestamp>);

impl TestClock {
    fn at(start: Timestamp) -> Arc<TestClock> {
        Arc::new(TestClock(Mutex::new(start)))
    }

    fn advance(&self, by: Duration) {
        let mut now = self.0.lock().unwrap();
        *now = now
            .checked_add(jiff::SignedDuration::try_from(by).unwrap())
            .unwrap();
    }
}

impl Clock for TestClock {
    fn now(&self) -> Timestamp {
        *self.0.lock().unwrap()
    }
}

struct ScriptedDiscovery {
    script: Mutex<Vec<DiscoveryOutcome>>,
    attempts: AtomicUsize,
}

impl OauthDiscovery for ScriptedDiscovery {
    fn discover<'a>(&'a self, _: &'a McpServerRow) -> BoxFuture<'a, DiscoveryOutcome> {
        Box::pin(async move {
            self.attempts.fetch_add(1, Ordering::SeqCst);
            let mut script = self.script.lock().unwrap();
            if script.is_empty() {
                DiscoveryOutcome::Found
            } else {
                script.remove(0)
            }
        })
    }
}

#[test]
fn discovery_backoff_doubles_from_one_minute_up_to_the_cap() {
    assert_eq!(discovery_backoff(1), Duration::from_secs(60));
    assert_eq!(discovery_backoff(2), Duration::from_secs(120));
    assert_eq!(discovery_backoff(3), Duration::from_secs(240));
    assert_eq!(discovery_backoff(6), Duration::from_secs(1800));
    assert_eq!(discovery_backoff(u32::MAX), DISCOVERY_BACKOFF_CAP);
}

#[tokio::test]
async fn discovery_retry_backs_off_exponentially_and_stops_after_success() {
    let oauth = UpstreamAuth::Oauth2AuthorizationCode {
        discovery: DiscoveryMode::PerServer,
        dcr: DcrMode::Bridge,
        identity_binding: IdentityBinding::default(),
        token_validation: Vec::new(),
    };
    let rows = vec![
        server("oauth", UpstreamTransport::Http, oauth),
        server("plain", UpstreamTransport::Http, UpstreamAuth::None),
    ];
    let discovery = Arc::new(ScriptedDiscovery {
        script: Mutex::new(vec![
            DiscoveryOutcome::Failed,
            DiscoveryOutcome::Failed,
            DiscoveryOutcome::Failed,
            DiscoveryOutcome::Found,
        ]),
        attempts: AtomicUsize::new(0),
    });
    let clock = TestClock::at(Timestamp::from_second(1_800_000_000).unwrap());
    let job = McpDiscoveryRetry::new(
        Arc::new(Servers(rows)),
        Arc::clone(&discovery) as Arc<dyn OauthDiscovery>,
        Arc::clone(&clock) as Arc<dyn Clock>,
    );
    let run = || async { Job::run_once(&job, &lease(1)).await.unwrap() };
    let attempts = || discovery.attempts.load(Ordering::SeqCst);

    run().await;
    assert_eq!(
        attempts(),
        1,
        "first sight is an attempt; the plain server is never asked"
    );
    clock.advance(Duration::from_secs(30));
    run().await;
    assert_eq!(attempts(), 1, "inside the first wait");
    clock.advance(Duration::from_secs(30));
    run().await;
    assert_eq!(attempts(), 2);
    clock.advance(Duration::from_secs(119));
    run().await;
    assert_eq!(attempts(), 2, "the second wait is two minutes");
    clock.advance(Duration::from_secs(1));
    run().await;
    assert_eq!(attempts(), 3);
    clock.advance(Duration::from_secs(239));
    run().await;
    assert_eq!(attempts(), 3, "the third wait is four minutes");
    clock.advance(Duration::from_secs(1));
    run().await;
    assert_eq!(attempts(), 4, "found");
    clock.advance(Duration::from_secs(24 * 3600));
    run().await;
    run().await;
    assert_eq!(attempts(), 4, "a found server is left alone");
}

// ---------------------------------------------------------------------------------------------
// OpenAPI document refresh.
// ---------------------------------------------------------------------------------------------

const DOCUMENT: &str = "openapi: 3.0.0\npaths:\n  /a:\n    get:\n      operationId: a\n";

fn stored_spec(url: &str, content: &str) -> StoredOpenApiSpec {
    StoredOpenApiSpec {
        id: McpOpenapiSpecId::new(Ulid::new()),
        owner_org: None,
        name: "spec".to_owned(),
        source_url: Some(url.to_owned()),
        content: content.to_owned(),
        content_sha256: Sha256::digest(content.as_bytes()).into(),
        fetched_at: None,
        version: 3,
    }
}

fn fetcher(policy: UrlPolicy) -> HttpDocumentFetcher {
    HttpDocumentFetcher::new(
        Arc::new(HttpClients::new(HttpConfig::default()).unwrap()),
        policy,
    )
}

fn loopback_policy() -> UrlPolicy {
    UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse().unwrap()])
}

async fn serving(body: &'static str) -> (ServedRouter, Arc<AtomicUsize>) {
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&hits);
    let router = Router::new().route(
        "/spec.yaml",
        get(move || {
            let counter = Arc::clone(&counter);
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, "application/yaml")],
                    body,
                )
            }
        }),
    );
    (ServedRouter::start(router).await.unwrap(), hits)
}

fn refresh_job(
    store: &MemoryStore,
    policy: UrlPolicy,
    max_bytes: u64,
) -> OpenApiSpecRefresh<MemoryStore, HttpDocumentFetcher, SystemClock> {
    OpenApiSpecRefresh {
        store: store.clone(),
        fetcher: fetcher(policy),
        clock: SystemClock,
        max_bytes,
        period: Duration::from_secs(3600),
    }
}

const CHANGED: &str = "openapi: 3.0.0\npaths:\n  /a:\n    get:\n      operationId: a\n  /b:\n    get:\n      operationId: b\n";
const BIG: &str = "openapi: 3.0.0\npaths:\n  /a:\n    get:\n      operationId: a\n      description: xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\n";

#[tokio::test]
async fn openapi_refresh_respects_size_cap_and_url_policy() {
    bounded(async {
        // The refresh replaces a changed document, versioned against the one it read.
        let (upstream, hits) = serving(CHANGED).await;
        let url = upstream.url("/spec.yaml").unwrap().to_string();
        let store = MemoryStore::honoring(1);
        let spec = stored_spec(&url, DOCUMENT);
        store.specs.lock().unwrap().push(spec.clone());
        refresh_job(&store, loopback_policy(), 4096)
            .run_once(&lease(1))
            .await
            .unwrap();
        let replaced = store.refreshed.lock().unwrap().clone();
        assert_eq!(replaced.len(), 1);
        assert_eq!(replaced[0].0, spec.id);
        assert_eq!(
            replaced[0].1,
            <[u8; 32]>::from(Sha256::digest(CHANGED.as_bytes()))
        );
        assert_eq!(replaced[0].2, 3);
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        // An unchanged document is not written.
        let (same, _) = serving(DOCUMENT).await;
        let store = MemoryStore::honoring(1);
        store.specs.lock().unwrap().push(stored_spec(
            same.url("/spec.yaml").unwrap().as_ref(),
            DOCUMENT,
        ));
        refresh_job(&store, loopback_policy(), 4096)
            .run_once(&lease(1))
            .await
            .unwrap();
        assert!(store.refreshed.lock().unwrap().is_empty());

        // A document over the cap is refused and the stored one stays.
        let (big, _) = serving(BIG).await;
        let store = MemoryStore::honoring(1);
        store.specs.lock().unwrap().push(stored_spec(
            big.url("/spec.yaml").unwrap().as_ref(),
            DOCUMENT,
        ));
        let error = refresh_job(&store, loopback_policy(), 128)
            .run_once(&lease(1))
            .await
            .unwrap_err();
        assert!(matches!(error, JobError::Job(_)), "{error:?}");
        assert!(store.refreshed.lock().unwrap().is_empty());

        // The platform policy of a default deployment refuses a loopback address: nothing is
        // fetched, nothing is written.
        let (refused, refused_hits) = serving(CHANGED).await;
        let store = MemoryStore::honoring(1);
        store.specs.lock().unwrap().push(stored_spec(
            refused.url("/spec.yaml").unwrap().as_ref(),
            DOCUMENT,
        ));
        let error = refresh_job(&store, UrlPolicy::public_only(), 4096)
            .run_once(&lease(1))
            .await
            .unwrap_err();
        assert!(matches!(error, JobError::Job(_)), "{error:?}");
        assert_eq!(refused_hits.load(Ordering::SeqCst), 0);
        assert!(store.refreshed.lock().unwrap().is_empty());
    })
    .await;
}

#[tokio::test]
async fn jobs_fence_stale_leader_writes_in_the_store() {
    // A write under the lease of a deposed leader fails, for every job that writes.
    let rows = vec![server("srv", UpstreamTransport::Http, UpstreamAuth::None)];
    let store = MemoryStore::honoring(2);
    let health = McpHealthCheck {
        servers: Arc::new(Servers(rows)),
        probe: Arc::new(ScriptedProbe::default()) as Arc<dyn ServerProbe>,
        store: store.clone(),
        instance: "inst-1".to_owned(),
        period: Duration::from_secs(300),
    };
    let error = Job::run_once(&health, &lease(1)).await.unwrap_err();
    assert!(matches!(error, JobError::Fenced { .. }), "{error:?}");
    assert!(store.health.lock().unwrap().is_empty());
    let cleanup = OauthRecordCleanup {
        store: store.clone(),
        clock: SystemClock,
    };
    let error = Job::run_once(&cleanup, &lease(1)).await.unwrap_err();
    assert!(matches!(error, JobError::Fenced { .. }), "{error:?}");
}

// ---------------------------------------------------------------------------------------------
// Over PostgreSQL: the elected leader, the fence and the cleanup.
// ---------------------------------------------------------------------------------------------

struct Pg {
    db: TestDb,
    pool: sqlx::PgPool,
    pools: PgPools,
}

async fn pg(case: &str) -> Pg {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-mcp-jobs".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    Pg { db, pool, pools }
}

impl Pg {
    async fn lock(&self) -> PgJobLock {
        PgJobLock::connect(
            &SecretValue::new(self.db.url()),
            InstanceId::new(Ulid::new()),
            &self.pools,
            Duration::from_secs(5),
        )
        .await
        .unwrap()
    }

    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }
}

const JOB: JobName = JobName("mcp_health_check");

#[tokio::test]
async fn jobs_run_on_exactly_one_leader_and_fence_stale_leader_writes() {
    bounded(async {
        let pg = pg("mcp_jobs_fence").await;
        let (first, second) = (pg.lock().await, pg.lock().await);
        let leader = first.try_acquire(JOB).await.unwrap();
        let rival = second.try_acquire(JOB).await.unwrap();
        assert!(
            leader.is_some() ^ rival.is_some(),
            "exactly one instance leads"
        );
        let (holder, other, lease) = match leader {
            Some(lease) => (&first, &second, lease),
            None => (&second, &first, rival.unwrap()),
        };
        let store = PgMcpJobStore::new(&pg.pools);
        let repo = McpRepo::new(&pg.pools);
        let id = McpServerId::new(Ulid::new());
        repo.insert_server(
            id,
            &server("srv", UpstreamTransport::Http, UpstreamAuth::None).def,
            litellm_domain::money::Money::ZERO,
            None,
        )
        .await
        .unwrap();
        store
            .record_health(&lease, id, HealthStatus::Healthy, None, "inst-1")
            .await
            .unwrap();
        // The leader gives the lock up and the other instance takes over: the old lease is stale.
        holder.release(&lease).await.unwrap();
        let successor = other.try_acquire(JOB).await.unwrap().unwrap();
        assert!(successor.epoch > lease.epoch);
        let error = store
            .record_health(
                &lease,
                id,
                HealthStatus::Unhealthy,
                Some(HealthErrorClass::Timeout),
                "inst-1",
            )
            .await
            .unwrap_err();
        assert!(
            matches!(error, McpJobStoreError::Fenced(JobError::Fenced { .. })),
            "{error:?}"
        );
        let row = sqlx::query!(
            "SELECT status FROM mcp_server_health WHERE server_id = $1",
            to_uuid(id.ulid())
        )
        .fetch_one(&pg.pool)
        .await
        .unwrap();
        assert_eq!(row.status, "healthy", "the stale write changed nothing");
        first.close().await;
        second.close().await;
        pg.close().await;
    })
    .await;
}

#[tokio::test]
async fn health_write_does_not_bump_config_revision() {
    bounded(async {
        let pg = pg("mcp_jobs_revision").await;
        let lock = pg.lock().await;
        let lease = lock.try_acquire(JOB).await.unwrap().unwrap();
        let repo = McpRepo::new(&pg.pools);
        let id = McpServerId::new(Ulid::new());
        repo.insert_server(
            id,
            &server("srv", UpstreamTransport::Http, UpstreamAuth::None).def,
            litellm_domain::money::Money::ZERO,
            None,
        )
        .await
        .unwrap();
        let revisions = || async {
            sqlx::query_scalar!("SELECT revision FROM config_revision ORDER BY org_id NULLS FIRST")
                .fetch_all(&pg.pool)
                .await
                .unwrap()
        };
        let before = revisions().await;
        let store = PgMcpJobStore::new(&pg.pools);
        for (status, class) in [
            (HealthStatus::Healthy, None),
            (HealthStatus::Unhealthy, Some(HealthErrorClass::Unreachable)),
        ] {
            store
                .record_health(&lease, id, status, class, "inst-1")
                .await
                .unwrap();
        }
        assert_eq!(revisions().await, before);
        let row = sqlx::query!(
            "SELECT status, error_class FROM mcp_server_health WHERE server_id = $1",
            to_uuid(id.ulid())
        )
        .fetch_one(&pg.pool)
        .await
        .unwrap();
        assert_eq!(
            (row.status.as_str(), row.error_class.as_deref()),
            ("unhealthy", Some("unreachable"))
        );
        lock.close().await;
        pg.close().await;
    })
    .await;
}

async fn client(pool: &sqlx::PgPool, id: &str, last_used: &str, created: &str) {
    sqlx::query!(
        "INSERT INTO oauth_clients (client_id, redirect_uris, created_at, last_used_at)
         VALUES ($1, ARRAY['https://app.example.test/cb'],
                 now() - $3::text::interval,
                 CASE WHEN $2::text = 'never' THEN NULL ELSE now() - $2::text::interval END)",
        id,
        last_used,
        created
    )
    .execute(pool)
    .await
    .unwrap();
}

async fn grant(pool: &sqlx::PgPool, client_id: &str, user: Ulid, expires: &str) {
    sqlx::query!(
        "INSERT INTO oauth_grants (id, family_id, client_id, user_id, kind, scopes, resource,
                                   refresh_token_sha256, expires_at)
         VALUES ($1, $1, $2, $3, 'mcp', ARRAY['mcp'], 'https://gw.example.test/mcp',
                 sha256(convert_to(($1::uuid)::text, 'UTF8')), now() + $4::text::interval)",
        to_uuid(Ulid::new()),
        client_id,
        to_uuid(user),
        expires
    )
    .execute(pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn oauth_cleanup_removes_expired_grants_and_unused_clients_but_keeps_active_ones() {
    bounded(async {
        let pg = pg("mcp_jobs_oauth_cleanup").await;
        let lock = pg.lock().await;
        let lease = lock
            .try_acquire(JobName("oauth_record_cleanup"))
            .await
            .unwrap()
            .unwrap();
        let user = Ulid::new();
        sqlx::query!(
            "INSERT INTO users (id, email) VALUES ($1, 'u@example.test')",
            to_uuid(user)
        )
        .execute(&pg.pool)
        .await
        .unwrap();
        // The 30 day boundary, with a margin of ten minutes on each side.
        client(&pg.pool, "idle_past", "30 days 10 minutes", "60 days").await;
        client(
            &pg.pool,
            "idle_inside",
            "29 days 23 hours 50 minutes",
            "60 days",
        )
        .await;
        client(&pg.pool, "never_used_old", "never", "40 days").await;
        client(&pg.pool, "never_used_new", "never", "1 day").await;
        client(&pg.pool, "old_with_active_grant", "45 days", "60 days").await;
        client(&pg.pool, "old_with_expired_grant", "45 days", "60 days").await;
        grant(&pg.pool, "old_with_active_grant", user, "1 hour").await;
        grant(&pg.pool, "old_with_expired_grant", user, "-1 hour").await;

        let job = OauthRecordCleanup {
            store: PgMcpJobStore::new(&pg.pools),
            clock: SystemClock,
        };
        job.run_once(&lease).await.unwrap();

        let clients: Vec<String> =
            sqlx::query_scalar!("SELECT client_id FROM oauth_clients ORDER BY client_id")
                .fetch_all(&pg.pool)
                .await
                .unwrap();
        assert_eq!(
            clients,
            ["idle_inside", "never_used_new", "old_with_active_grant"],
            "idle for more than 30 days and unreferenced are removed"
        );
        let grants: Vec<String> =
            sqlx::query_scalar!("SELECT client_id FROM oauth_grants ORDER BY client_id")
                .fetch_all(&pg.pool)
                .await
                .unwrap();
        assert_eq!(
            grants,
            ["old_with_active_grant"],
            "the expired grant is gone, the active one stays"
        );
        lock.close().await;
        pg.close().await;
    })
    .await;
}

async fn credential(pool: &sqlx::PgPool, name: &str) -> Ulid {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO credentials (id, name, credential_kind, ciphertext, wrapped_dek, kek_id)
         VALUES ($1, $2, 'oauth_client_credentials', decode('00', 'hex'), decode('00', 'hex'), 'k1')",
        to_uuid(id),
        name
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn upstream_client(
    pool: &sqlx::PgPool,
    server: McpServerId,
    credential: Ulid,
    expires: &str,
) -> Ulid {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO mcp_oauth_clients (id, server_id, issuer, client_id, credential_id, expires_at)
         VALUES ($1, $2, 'https://issuer.example.test', 'dcr-client', $3,
                 now() + $4::text::interval)",
        to_uuid(id),
        to_uuid(server.ulid()),
        to_uuid(credential),
        expires
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

#[tokio::test]
async fn oauth_cleanup_deletes_the_sealed_credentials_of_expired_upstream_clients() {
    bounded(async {
        let pg = pg("mcp_jobs_dcr_cleanup").await;
        let lock = pg.lock().await;
        let lease = lock
            .try_acquire(JobName("oauth_record_cleanup"))
            .await
            .unwrap()
            .unwrap();
        let repo = McpRepo::new(&pg.pools);
        let mut servers = Vec::new();
        for name in ["one", "two", "three", "four"] {
            let id = McpServerId::new(Ulid::new());
            repo.insert_server(
                id,
                &server(name, UpstreamTransport::Http, UpstreamAuth::None).def,
                litellm_domain::money::Money::ZERO,
                None,
            )
            .await
            .unwrap();
            servers.push(id);
        }
        // One: expired, its credential is referenced by nothing else. Two: expired, but a live
        // server (three) still uses the credential. Four: not expired.
        let (unshared, shared, live) = (
            credential(&pg.pool, "unshared").await,
            credential(&pg.pool, "shared").await,
            credential(&pg.pool, "live").await,
        );
        upstream_client(&pg.pool, servers[0], unshared, "-1 hour").await;
        upstream_client(&pg.pool, servers[1], shared, "-1 hour").await;
        let current = upstream_client(&pg.pool, servers[3], live, "1 hour").await;
        sqlx::query!(
            "UPDATE mcp_servers SET credential_id = $1 WHERE id = $2",
            to_uuid(shared),
            to_uuid(servers[2].ulid())
        )
        .execute(&pg.pool)
        .await
        .unwrap();

        let job = OauthRecordCleanup {
            store: PgMcpJobStore::new(&pg.pools),
            clock: SystemClock,
        };
        job.run_once(&lease).await.unwrap();

        let clients: Vec<uuid::Uuid> =
            sqlx::query_scalar!("SELECT id FROM mcp_oauth_clients ORDER BY id")
                .fetch_all(&pg.pool)
                .await
                .unwrap();
        assert_eq!(clients, [to_uuid(current)], "both expired clients are gone");
        let credentials: Vec<String> =
            sqlx::query_scalar!("SELECT name FROM credentials ORDER BY name")
                .fetch_all(&pg.pool)
                .await
                .unwrap();
        assert_eq!(
            credentials,
            ["live", "shared"],
            "the unreferenced credential is deleted; the one a live server uses stays"
        );
        let audited: Vec<String> = sqlx::query_scalar!(
            "SELECT target_id FROM audit_log WHERE action = 'mcp_oauth_client.expire'"
        )
        .fetch_all(&pg.pool)
        .await
        .unwrap();
        assert_eq!(audited, [unshared.to_string()]);
        lock.close().await;
        pg.close().await;
    })
    .await;
}
