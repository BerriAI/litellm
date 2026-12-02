//! The Anthropic beta header catalog (plan P9 Task 51; design §8.23.19) over real PostgreSQL, the
//! embedded document and a loopback server: the refresh job, the management API, and how an
//! activation reaches the snapshot and the adapters' placement.

use std::sync::Arc;
use std::time::Duration;

use ipnet::IpNet;
use litellm_app::admin::failure::AdminFailure;
use litellm_app::catalog::SnapshotBetaPlacements;
use litellm_app::config::{ReloadConfig, Reloader, SnapshotHandle};
use litellm_app::jobs::Job;
use litellm_app::platform::beta_headers::{
    BetaHeaderAdmin, BetaHeaderLimits, BetaHeadersRefreshJob, MAX_INTERVAL_HOURS, ReloadOutcome,
    summary_of,
};
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::catalog::beta_headers::{MAX_BETA_CATALOG_BYTES, Placement, parse};
use litellm_domain::cost::catalog::{content_sha256, parse_document};
use litellm_domain::ids::{InstanceId, OrgId, UserId};
use litellm_infra_catalog::embedded::{EMBEDDED_BETA_HEADERS, EMBEDDED_PRICE_CATALOG};
use litellm_infra_catalog::remote::{RefreshSourceConfig, RemoteCatalogSource, RetryPolicy};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_postgres::admin_pricing::PgCatalogAdminRepo;
use litellm_infra_postgres::beta_headers::PgBetaHeaderRepo;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::jobs::PgJobLock;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_ports::catalog::{BetaHeaderRepo, CatalogStore, DocKind};
use litellm_ports::jobs::{JobLock, JobName, LeaderLease};
use litellm_ports::pricing_admin::CatalogAdminRepo;
use litellm_ports::provider::BetaPlacements;
use litellm_ports::tenancy::Actor;
use litellm_test_suite::catalog_fixture::Server;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sqlx::PgPool;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::support::bounded;

const JOB: JobName = JobName("beta_headers_refresh");
const LIMITS: BetaHeaderLimits = BetaHeaderLimits {
    min_retained_permille: 500,
};
const RENAMED: &str = "renamed-for-bedrock-1";
const BEDROCK_BETA: &str = "advanced-tool-use-2025-11-20";

type Admin = BetaHeaderAdmin<PgBetaHeaderRepo, PgCatalogStore, RemoteCatalogSource, UlidGen>;
type RefreshJob =
    BetaHeadersRefreshJob<RemoteCatalogSource, PgCatalogStore, PgBetaHeaderRepo, SystemClock>;

struct Env {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    lock: PgJobLock,
}

async fn env(case: &str) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-beta-headers".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let lock = PgJobLock::connect(
        &SecretValue::new(db.url()),
        InstanceId::new(Ulid::new()),
        &pools,
        Duration::from_millis(200),
    )
    .await
    .unwrap();
    let env = Env {
        _db: db,
        pool,
        pools,
        lock,
    };
    // Both embedded documents are the active versions, as after a first start.
    let price = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
    env.store()
        .upsert_embedded(DocKind::PriceCatalog, EMBEDDED_PRICE_CATALOG, &price, &[])
        .await
        .unwrap();
    let beta = parse(EMBEDDED_BETA_HEADERS).unwrap();
    env.store()
        .upsert_embedded_raw(
            DocKind::BetaHeaders,
            EMBEDDED_BETA_HEADERS,
            &summary_of(&beta),
        )
        .await
        .unwrap();
    env
}

impl Env {
    fn store(&self) -> PgCatalogStore {
        PgCatalogStore::new(&self.pools, Arc::new(UlidGen))
    }

    fn repo(&self) -> PgBetaHeaderRepo {
        PgBetaHeaderRepo::new(&self.pools, Arc::new(UlidGen))
    }

    fn admin(&self, source: Option<RemoteCatalogSource>) -> Admin {
        BetaHeaderAdmin::new(self.repo(), self.store(), source, LIMITS, UlidGen)
    }

    fn job(&self, source: RemoteCatalogSource) -> RefreshJob {
        BetaHeadersRefreshJob {
            source,
            store: self.store(),
            repo: self.repo(),
            clock: SystemClock,
            poll: Duration::from_secs(60),
            limits: LIMITS,
        }
    }

    async fn lease(&self) -> LeaderLease {
        self.lock.try_acquire(JOB).await.unwrap().unwrap()
    }

    async fn active_sha(&self, kind: DocKind) -> String {
        self.store()
            .active(kind)
            .await
            .unwrap()
            .unwrap()
            .content_sha256
    }

    async fn versions(&self, kind: &str) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM catalog_versions WHERE doc_kind = $1"#,
            kind
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    async fn global_revision(&self) -> i64 {
        sqlx::query_scalar!("SELECT revision FROM config_revision WHERE org_id IS NULL")
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    async fn close(self) {
        self.lock.close().await;
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }
}

fn loopback() -> Vec<IpNet> {
    vec!["127.0.0.0/8".parse().unwrap()]
}

fn remote(server: &Server, allow_private: Vec<IpNet>, max_bytes: usize) -> RemoteCatalogSource {
    RemoteCatalogSource::new(
        &HttpClients::new(HttpConfig::default()).unwrap(),
        RefreshSourceConfig {
            url: server.url(),
            expected_sha256: None,
            pinned_commit: None,
            allow_private,
            max_bytes,
            retry: RetryPolicy {
                max_attempts: 1,
                ..RetryPolicy::default()
            },
        },
    )
    .unwrap()
}

fn grants(role: Role, scope: RoleScope) -> Actor {
    let user = UserId::new(Ulid::new());
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant { role, scope }],
        },
        audit_id: user.to_string(),
    }
}

fn platform_admin() -> Actor {
    grants(Role::PlatformAdmin, RoleScope::Platform)
}

fn platform_viewer() -> Actor {
    grants(Role::PlatformViewer, RoleScope::Platform)
}

fn org_admin() -> Actor {
    grants(Role::OrgAdmin, RoleScope::Org(OrgId::new(Ulid::new())))
}

fn embedded_json() -> Value {
    serde_json::from_slice(EMBEDDED_BETA_HEADERS).unwrap()
}

/// The embedded document with the Bedrock name of `BEDROCK_BETA` changed.
fn renamed_document() -> Vec<u8> {
    let mut doc = embedded_json();
    doc["bedrock"][BEDROCK_BETA] = json!(RENAMED);
    serde_json::to_vec(&doc).unwrap()
}

/// A document that parses but lists three betas, far below the shrink guard.
fn shrunk_document() -> Vec<u8> {
    serde_json::to_vec(&json!({"anthropic": {"a-1": "a-1", "a-2": "a-2", "a-3": "a-3"}})).unwrap()
}

async fn wait_for_beta_catalog(handle: &SnapshotHandle, sha256: &str) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let current = handle
            .load()
            .beta_headers
            .as_ref()
            .map(|catalog| catalog.content_sha256().to_owned());
        if current.as_deref() == Some(sha256) {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "snapshot never showed beta catalog {sha256}: {current:?}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn integrity_failure_keeps_the_last_good_version() {
    bounded(async {
        let e = env("beta_integrity").await;
        let good = e.active_sha(DocKind::BetaHeaders).await;
        let versions = e.versions("beta_headers").await;
        let revision = e.global_revision().await;
        for (name, body) in [
            ("shrunk", shrunk_document()),
            ("not json", b"{".to_vec()),
            ("no provider", b"{\"description\": \"x\"}".to_vec()),
        ] {
            e.repo().set_schedule(&audit(), 1).await.unwrap();
            let server = Server::start(&body, 0).await.unwrap();
            let job = e.job(remote(&server, loopback(), MAX_BETA_CATALOG_BYTES));
            let lease = e.lease().await;
            let error = job.run_once(&lease).await.unwrap_err();
            assert!(
                error.to_string().contains("beta_headers_refresh_failed"),
                "{name}: {error}"
            );
            assert_eq!(e.active_sha(DocKind::BetaHeaders).await, good, "{name}");
            assert_eq!(e.versions("beta_headers").await, versions, "{name}");
            assert_eq!(e.global_revision().await, revision, "{name}");
            let schedule = e.repo().schedule().await.unwrap().unwrap();
            assert!(
                schedule.last_run_at.is_some(),
                "{name}: the attempt is recorded"
            );
            assert!(
                schedule.last_error.is_some(),
                "{name}: and so is its failure"
            );
            e.lock.release(&lease).await.unwrap();
        }
        e.close().await;
    })
    .await;
}

fn audit() -> litellm_ports::tenancy::AuditEntry {
    litellm_ports::tenancy::AuditEntry {
        id: litellm_domain::ids::EventId::new(Ulid::new()),
        actor_kind: litellm_ports::tenancy::AuditActorKind::System,
        actor_id: "test".to_owned(),
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unchanged_hash_does_not_activate_a_new_version() {
    bounded(async {
        let e = env("beta_unchanged").await;
        let versions = e.versions("beta_headers").await;
        let revision = e.global_revision().await;
        e.repo().set_schedule(&audit(), 1).await.unwrap();
        let server = Server::start(EMBEDDED_BETA_HEADERS, 0).await.unwrap();
        let job = e.job(remote(&server, loopback(), MAX_BETA_CATALOG_BYTES));
        let lease = e.lease().await;
        job.run_once(&lease).await.unwrap();
        assert_eq!(server.requests(), 1);
        assert_eq!(e.versions("beta_headers").await, versions);
        assert_eq!(e.global_revision().await, revision);
        let admin = e.admin(Some(remote(&server, loopback(), MAX_BETA_CATALOG_BYTES)));
        assert_eq!(
            admin.reload(&platform_admin()).await.unwrap(),
            ReloadOutcome::Unchanged
        );
        assert_eq!(e.versions("beta_headers").await, versions);
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn price_catalog_and_beta_catalog_have_independent_active_versions() {
    bounded(async {
        let e = env("beta_independent").await;
        let price = e.active_sha(DocKind::PriceCatalog).await;
        let renamed = renamed_document();
        let server = Server::start(&renamed, 0).await.unwrap();
        let admin = e.admin(Some(remote(&server, loopback(), MAX_BETA_CATALOG_BYTES)));
        let ReloadOutcome::Activated(id) = admin.reload(&platform_admin()).await.unwrap() else {
            panic!("a changed document is activated");
        };
        assert_eq!(
            e.active_sha(DocKind::BetaHeaders).await,
            content_sha256(&renamed)
        );
        assert_eq!(e.active_sha(DocKind::PriceCatalog).await, price);
        let active = e
            .store()
            .active(DocKind::BetaHeaders)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(active.id, id);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn activation_reaches_all_instances_via_config_revision_without_force_reload_polling() {
    bounded(async {
        let e = env("beta_propagation").await;
        let renamed = renamed_document();
        let renamed_sha = content_sha256(&renamed);
        let server = Server::start(&renamed, 0).await.unwrap();

        // Two instances, each with its own snapshot and its own subscription.
        let mut handles = Vec::new();
        let mut tasks = Vec::new();
        let token = CancellationToken::new();
        for n in 0..2 {
            let source = PgSnapshotSource::new(
                &e.pools,
                SecretValue::new(e._db.url()),
                format!("litellm-test-beta-listen-{n}-{}", Ulid::new()),
            );
            let (mut reloader, handle) = Reloader::new(
                source,
                e.store(),
                SystemClock,
                ReloadConfig {
                    check_interval: Duration::from_secs(3600),
                    deadline: Duration::from_secs(120),
                },
            );
            reloader.start().await.unwrap();
            handles.push(handle);
            tasks.push(tokio::spawn(reloader.run(token.clone())));
        }
        let embedded_sha = content_sha256(EMBEDDED_BETA_HEADERS);
        for handle in &handles {
            assert_eq!(
                handle
                    .load()
                    .beta_headers
                    .as_ref()
                    .unwrap()
                    .content_sha256(),
                embedded_sha
            );
            let placements = SnapshotBetaPlacements::new(handle.clone());
            assert_eq!(
                placements.placement("bedrock", BEDROCK_BETA),
                Placement::Mapped("tool-search-tool-2025-10-19".to_owned())
            );
        }

        let admin = e.admin(Some(remote(&server, loopback(), MAX_BETA_CATALOG_BYTES)));
        let before = e.global_revision().await;
        admin.reload(&platform_admin()).await.unwrap();
        assert_eq!(e.global_revision().await, before + 1);

        for handle in &handles {
            wait_for_beta_catalog(handle, &renamed_sha).await;
            // The adapters read the snapshot at call time: no restart, no cache to clear.
            let placements = SnapshotBetaPlacements::new(handle.clone());
            assert_eq!(
                placements.placement("bedrock", BEDROCK_BETA),
                Placement::Mapped(RENAMED.to_owned())
            );
        }
        token.cancel();
        for task in tasks {
            task.await.unwrap();
        }
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_version_that_does_not_load_keeps_the_last_good_catalog_in_the_snapshot() {
    bounded(async {
        let e = env("beta_snapshot_last_good").await;
        let source = PgSnapshotSource::new(
            &e.pools,
            SecretValue::new(e._db.url()),
            format!("litellm-test-beta-last-good-{}", Ulid::new()),
        );
        let (mut reloader, handle) = Reloader::new(
            source,
            e.store(),
            SystemClock,
            ReloadConfig {
                check_interval: Duration::from_secs(3600),
                deadline: Duration::from_secs(120),
            },
        );
        reloader.start().await.unwrap();
        let token = CancellationToken::new();
        let task = tokio::spawn(reloader.run(token.clone()));
        let good = content_sha256(EMBEDDED_BETA_HEADERS);

        // A stored version whose bytes are not a catalog, made active behind the job's back.
        let broken = b"{\"description\": \"no provider\"}";
        let summary = litellm_ports::catalog::DocumentSummary {
            content_sha256: content_sha256(broken),
            entry_count: 0,
            load_report: json!({}),
        };
        let stored = e
            .store()
            .upsert_embedded_raw(DocKind::BetaHeaders, broken, &summary)
            .await
            .unwrap();
        assert!(!stored.activated);
        PgCatalogAdminRepo::new(&e.pools, Arc::new(UlidGen))
            .activate(&audit(), stored.id, DocKind::BetaHeaders)
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(
            handle
                .load()
                .beta_headers
                .as_ref()
                .unwrap()
                .content_sha256(),
            good,
            "the catalog held before stays in service"
        );
        token.cancel();
        task.await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn status_last_and_next_run_are_global_and_agree_across_instances() {
    bounded(async {
        let e = env("beta_status").await;
        let server = Server::start(EMBEDDED_BETA_HEADERS, 0).await.unwrap();
        let first = e.admin(Some(remote(&server, loopback(), MAX_BETA_CATALOG_BYTES)));
        let second = e.admin(Some(remote(&server, loopback(), MAX_BETA_CATALOG_BYTES)));
        let admin = platform_admin();

        let status = first.status(&platform_viewer()).await.unwrap();
        assert!(!status.scheduled);
        assert_eq!(status.next_run, None);

        first.set_schedule(&admin, 6).await.unwrap();
        let seen_by_first = first.status(&admin).await.unwrap();
        let seen_by_second = second.status(&platform_viewer()).await.unwrap();
        assert_eq!(seen_by_first, seen_by_second);
        assert_eq!(seen_by_first.interval_hours, Some(6));
        assert_eq!(seen_by_first.last_run, None);

        let job = e.job(remote(&server, loopback(), MAX_BETA_CATALOG_BYTES));
        let lease = e.lease().await;
        job.run_once(&lease).await.unwrap();
        let ran = second.status(&admin).await.unwrap();
        let last = ran.last_run.expect("the attempt is recorded");
        assert_eq!(
            ran.next_run,
            Some(
                last.checked_add(jiff::SignedDuration::from_hours(6))
                    .unwrap()
            )
        );
        assert_eq!(first.status(&admin).await.unwrap(), ran);

        // Not due for another six hours: the poll fetches nothing.
        let requests = server.requests();
        job.run_once(&lease).await.unwrap();
        assert_eq!(server.requests(), requests);
        e.lock.release(&lease).await.unwrap();

        let cleared = second.clear_schedule(&admin).await.unwrap();
        assert!(!cleared.scheduled);
        assert!(!first.status(&admin).await.unwrap().scheduled);
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unconfigured_schedule_never_runs_the_job() {
    bounded(async {
        let e = env("beta_unscheduled").await;
        let server = Server::start(&renamed_document(), 0).await.unwrap();
        let job = e.job(remote(&server, loopback(), MAX_BETA_CATALOG_BYTES));
        let lease = e.lease().await;
        let before = e.active_sha(DocKind::BetaHeaders).await;
        job.run_once(&lease).await.unwrap();
        job.run_once(&lease).await.unwrap();
        assert_eq!(server.requests(), 0);
        assert_eq!(e.active_sha(DocKind::BetaHeaders).await, before);

        // Once scheduled it fetches, and activates the changed document.
        e.repo().set_schedule(&audit(), 1).await.unwrap();
        job.run_once(&lease).await.unwrap();
        assert_eq!(server.requests(), 1);
        assert_ne!(e.active_sha(DocKind::BetaHeaders).await, before);

        // Clearing the schedule stops it again.
        e.repo().clear_schedule(&audit()).await.unwrap();
        job.run_once(&lease).await.unwrap();
        assert_eq!(server.requests(), 1);
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn remote_fetch_goes_through_url_policy_with_a_size_limit() {
    bounded(async {
        let e = env("beta_fetch_policy").await;
        let before = e.active_sha(DocKind::BetaHeaders).await;
        let renamed = renamed_document();
        let server = Server::start(&renamed, 0).await.unwrap();

        // The loopback source is refused by the URL policy unless it is allowed explicitly.
        let refused = e.admin(Some(remote(&server, Vec::new(), MAX_BETA_CATALOG_BYTES)));
        assert!(matches!(
            refused.reload(&platform_admin()).await,
            Err(AdminFailure::UpstreamUnavailable)
        ));
        assert_eq!(server.requests(), 0, "no request left the policy");

        // A body over the cap is refused, not truncated.
        let tight = e.admin(Some(remote(&server, loopback(), renamed.len() - 1)));
        assert!(matches!(
            tight.reload(&platform_admin()).await,
            Err(AdminFailure::UpstreamUnavailable)
        ));
        assert_eq!(e.active_sha(DocKind::BetaHeaders).await, before);

        let fits = e.admin(Some(remote(&server, loopback(), renamed.len())));
        assert!(matches!(
            fits.reload(&platform_admin()).await,
            Ok(ReloadOutcome::Activated(_))
        ));
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn reload_requires_platform_admin_and_status_allows_viewer() {
    bounded(async {
        let e = env("beta_rbac").await;
        let server = Server::start(&renamed_document(), 0).await.unwrap();
        let admin = e.admin(Some(remote(&server, loopback(), MAX_BETA_CATALOG_BYTES)));
        let before = e.active_sha(DocKind::BetaHeaders).await;

        for actor in [platform_viewer(), org_admin()] {
            assert!(matches!(
                admin.reload(&actor).await,
                Err(AdminFailure::Forbidden)
            ));
            assert!(matches!(
                admin.set_schedule(&actor, 6).await,
                Err(AdminFailure::Forbidden)
            ));
            assert!(matches!(
                admin.clear_schedule(&actor).await,
                Err(AdminFailure::Forbidden)
            ));
        }
        assert!(matches!(
            admin.status(&org_admin()).await,
            Err(AdminFailure::Forbidden)
        ));
        assert!(admin.status(&platform_viewer()).await.is_ok());
        assert_eq!(server.requests(), 0, "a refused caller reaches no source");
        assert_eq!(e.active_sha(DocKind::BetaHeaders).await, before);
        assert!(e.repo().schedule().await.unwrap().is_none());

        assert!(admin.reload(&platform_admin()).await.is_ok());
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn schedule_needs_a_source_and_a_sane_interval() {
    bounded(async {
        let e = env("beta_schedule_bounds").await;
        let server = Server::start(EMBEDDED_BETA_HEADERS, 0).await.unwrap();
        let admin = e.admin(Some(remote(&server, loopback(), MAX_BETA_CATALOG_BYTES)));
        let platform = platform_admin();
        for hours in [0, MAX_INTERVAL_HOURS + 1] {
            assert!(
                matches!(
                    admin.set_schedule(&platform, hours).await,
                    Err(AdminFailure::Validation { .. })
                ),
                "{hours}"
            );
        }
        assert!(
            admin
                .set_schedule(&platform, MAX_INTERVAL_HOURS)
                .await
                .is_ok()
        );

        let local_only = e.admin(None);
        assert!(matches!(
            local_only.reload(&platform).await,
            Err(AdminFailure::InvalidRequest { .. })
        ));
        assert!(matches!(
            local_only.set_schedule(&platform, 6).await,
            Err(AdminFailure::InvalidRequest { .. })
        ));
        e.close().await;
    })
    .await;
}

/// A clock the test moves by hand, so "one interval has passed" needs no sleeping.
#[derive(Clone)]
struct SteppedClock(Arc<std::sync::atomic::AtomicI64>);

impl SteppedClock {
    fn at(timestamp: jiff::Timestamp) -> Self {
        Self(Arc::new(std::sync::atomic::AtomicI64::new(
            timestamp.as_second(),
        )))
    }

    fn set(&self, timestamp: jiff::Timestamp) {
        self.0
            .store(timestamp.as_second(), std::sync::atomic::Ordering::SeqCst);
    }
}

impl litellm_ports::clock::Clock for SteppedClock {
    fn now(&self) -> jiff::Timestamp {
        jiff::Timestamp::from_second(self.0.load(std::sync::atomic::Ordering::SeqCst)).unwrap()
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn refresh_fetches_only_once_the_interval_has_elapsed_and_keeps_the_old_version_on_failure() {
    bounded(async {
        let e = env("beta_interval").await;
        let hours = |n: i64| jiff::SignedDuration::from_hours(n);
        let first_at = jiff::Timestamp::now()
            .checked_add(hours(1))
            .unwrap()
            .round(jiff::Unit::Second)
            .unwrap();
        let clock = SteppedClock::at(first_at);
        let job = |server: &Server| BetaHeadersRefreshJob {
            source: remote(server, loopback(), MAX_BETA_CATALOG_BYTES),
            store: e.store(),
            repo: e.repo(),
            clock: clock.clone(),
            poll: Duration::from_secs(60),
            limits: LIMITS,
        };
        e.repo().set_schedule(&audit(), 6).await.unwrap();
        let embedded = e.active_sha(DocKind::BetaHeaders).await;
        let lease = e.lease().await;

        // No attempt yet since the schedule was set: due at once. The upstream equals the active
        // document, so the attempt is recorded and nothing is activated.
        let same = Server::start(EMBEDDED_BETA_HEADERS, 0).await.unwrap();
        job(&same).run_once(&lease).await.unwrap();
        assert_eq!(same.requests(), 1);
        assert_eq!(e.active_sha(DocKind::BetaHeaders).await, embedded);
        let schedule = e.repo().schedule().await.unwrap().unwrap();
        assert_eq!(schedule.last_run_at, Some(first_at));
        assert_eq!(schedule.last_error, None);

        // Not due: one minute short of the interval fetches nothing and activates nothing.
        let renamed = Server::start(&renamed_document(), 0).await.unwrap();
        clock.set(
            first_at
                .checked_add(hours(6))
                .unwrap()
                .checked_sub(jiff::SignedDuration::from_mins(1))
                .unwrap(),
        );
        job(&renamed).run_once(&lease).await.unwrap();
        assert_eq!(renamed.requests(), 0, "not due: no fetch");
        assert_eq!(e.active_sha(DocKind::BetaHeaders).await, embedded);
        assert_eq!(
            e.repo().schedule().await.unwrap().unwrap().last_run_at,
            Some(first_at),
            "a poll that is not due records no attempt"
        );

        // Elapsed: the changed document is fetched and becomes the active version.
        let second_at = first_at.checked_add(hours(6)).unwrap();
        clock.set(second_at);
        let versions = e.versions("beta_headers").await;
        job(&renamed).run_once(&lease).await.unwrap();
        assert_eq!(renamed.requests(), 1);
        let activated = e.active_sha(DocKind::BetaHeaders).await;
        assert_ne!(activated, embedded);
        assert_eq!(
            activated,
            parse(&renamed_document()).unwrap().content_sha256()
        );
        assert_eq!(e.versions("beta_headers").await, versions + 1);
        assert_eq!(
            e.repo().schedule().await.unwrap().unwrap().last_run_at,
            Some(second_at)
        );

        // Elapsed again but the upstream fails: the attempt and the error are recorded, the
        // version activated before stays active and no version is added.
        let broken =
            Server::start_with(b"", 0, axum::http::StatusCode::INTERNAL_SERVER_ERROR, false)
                .await
                .unwrap();
        let third_at = second_at.checked_add(hours(6)).unwrap();
        clock.set(third_at);
        let versions = e.versions("beta_headers").await;
        let error = job(&broken).run_once(&lease).await.unwrap_err();
        assert!(
            error.to_string().contains("beta_headers_refresh_failed"),
            "{error}"
        );
        assert_eq!(broken.requests(), 1);
        assert_eq!(e.active_sha(DocKind::BetaHeaders).await, activated);
        assert_eq!(e.versions("beta_headers").await, versions);
        let schedule = e.repo().schedule().await.unwrap().unwrap();
        assert_eq!(schedule.last_run_at, Some(third_at));
        assert!(schedule.last_error.is_some());
        e.lock.release(&lease).await.unwrap();
        e.close().await;
    })
    .await;
}
