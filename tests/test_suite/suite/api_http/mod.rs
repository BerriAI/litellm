use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::body::{Body, Bytes, to_bytes};
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode, header};
use axum::routing::{get, post};
use futures_util::StreamExt;
use futures_util::stream;
use litellm_api_http::inbound::{InboundConfig, Plane, apply};
use litellm_api_http::ops::router;
use litellm_app::SystemClock;
use litellm_app::UlidGen;
use litellm_app::config::{ReloadConfig, Reloader, SnapshotHandle};
use litellm_app::ops::readiness::run_publisher;
use litellm_app::ops::{
    PostgresHealth, Readiness, ReadinessConfig, ReadinessHandle, ReadinessWriter, ReadyStatus,
    RedisHealth,
};
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::revision::bump;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_ports::clock::Clock;
use litellm_ports::config::{ConfigScope, SubscriptionEvent};
use litellm_ports::secrets::KekId;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;
use ulid::Ulid;

use crate::support::{LogBuf, bounded};

mod a2a_routes;
mod admin_header_auth;
mod admission_http;
mod agents_list_routes;
pub(crate) mod alerting;
mod apply_guardrail;
mod capability_switch;
mod claude_code_gateway;
mod compliance_routes;
mod decisions;
mod error;
mod files_routes;
mod gateway_headers;
mod gemini_routes;
mod guardrail_errors;
pub(crate) mod guardrail_lists;
pub(crate) mod guardrails;
mod harness;
mod inference;
pub(crate) mod integrations;
mod legacy_route_parity;
mod media_routes;
mod memory_routes;
mod openapi_doc;
mod ops;
mod passthrough_routes;
mod passthrough_ws_routes;
mod platform_errors;
mod rag_routes;
mod realtime_routes;
mod request_log_mw;
mod resources_routes;
mod responses_routes;
mod search_routes;
mod session_summary;
mod skills_routes;
mod traces_routes;
mod workflows_routes;

type TestReloader = Reloader<PgSnapshotSource, PgCatalogStore, SystemClock>;

const CONFIG_DEADLINE: Duration = Duration::from_secs(120);
const PROBE_MAX_AGE: Duration = Duration::from_secs(15);

/// Real time shifted by a settable offset.
#[derive(Clone, Default)]
struct TestClock {
    offset_ms: Arc<AtomicI64>,
}

impl TestClock {
    fn advance(&self, by: Duration) {
        let ms = i64::try_from(by.as_millis()).unwrap();
        self.offset_ms.fetch_add(ms, Ordering::SeqCst);
    }
}

impl Clock for TestClock {
    fn now(&self) -> jiff::Timestamp {
        let shift = jiff::SignedDuration::from_millis(self.offset_ms.load(Ordering::SeqCst));
        jiff::Timestamp::now().checked_add(shift).unwrap()
    }
}

struct Env {
    db: TestDb,
    pool: PgPool,
    pools: PgPools,
    reloader: TestReloader,
    snapshot: SnapshotHandle,
    clock: TestClock,
    listen_name: String,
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
        application_name: "litellm-test-ready-pools".to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    let pools = PgPools::connect(&cfg).await.unwrap();
    let listen_name = format!("litellm-test-ready-listen-{}", Ulid::new());
    let source = PgSnapshotSource::new(&pools, SecretValue::new(db.url()), listen_name.clone());
    let (reloader, snapshot) = Reloader::new(
        source,
        PgCatalogStore::new(&pools, Arc::new(UlidGen)),
        SystemClock,
        ReloadConfig {
            check_interval: Duration::from_secs(3600),
            deadline: CONFIG_DEADLINE,
        },
    );
    Env {
        db,
        pool,
        pools,
        reloader,
        snapshot,
        clock: TestClock::default(),
        listen_name,
    }
}

impl Env {
    fn readiness(&self, loaded: &[&str]) -> (ReadinessWriter, ReadinessHandle) {
        Readiness::new(
            ReadinessConfig {
                config_deadline: CONFIG_DEADLINE,
                probe_max_age: PROBE_MAX_AGE,
                loaded_keks: loaded.iter().map(|k| KekId((*k).to_owned())).collect(),
            },
            Arc::new(self.clock.clone()),
            self.snapshot.clone(),
        )
    }

    /// Brings the instance to a state in which every readiness condition holds.
    async fn make_ready(&mut self, writer: &ReadinessWriter) {
        self.reloader.start().await.unwrap();
        writer.set_started();
        writer.set_postgres(PostgresHealth::Ok, self.clock.now());
        writer.set_redis(RedisHealth::Up);
    }

    async fn set_active_kek(&self, id: &str) {
        let mut tx = self.pool.begin().await.unwrap();
        sqlx::query!(
            "INSERT INTO kek_state (id, active_kek_id) VALUES (1, $1) \
             ON CONFLICT (id) DO UPDATE SET active_kek_id = EXCLUDED.active_kek_id",
            id
        )
        .execute(&mut *tx)
        .await
        .unwrap();
        bump(&mut tx, &ConfigScope::Global).await.unwrap();
        tx.commit().await.unwrap();
    }

    async fn terminate_listener(&self) -> usize {
        sqlx::query_scalar!(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity \
             WHERE datname = current_database() AND application_name = $1",
            self.listen_name
        )
        .fetch_all(&self.pool)
        .await
        .unwrap()
        .len()
    }

    async fn close(self) {
        drop(self.reloader);
        self.pool.close().await;
        self.pools.close().await.unwrap();
        drop(self.db);
    }
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, HeaderMap, Bytes) {
    let resp = app.clone().oneshot(req).await.unwrap();
    let (parts, body) = resp.into_parts();
    (
        parts.status,
        parts.headers,
        to_bytes(body, usize::MAX).await.unwrap(),
    )
}

async fn call(app: &Router, method: &str, path: &str) -> (StatusCode, HeaderMap, Bytes) {
    let req = Request::builder()
        .method(method)
        .uri(path)
        .body(Body::empty())
        .unwrap();
    send(app, req).await
}

async fn get_json(app: &Router, path: &str) -> (StatusCode, serde_json::Value) {
    let (status, _, body) = call(app, "GET", path).await;
    (status, serde_json::from_slice(&body).unwrap())
}

fn checks(body: &serde_json::Value) -> Vec<(String, String)> {
    body["checks"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_owned()))
        .collect()
}

fn check(body: &serde_json::Value, name: &str) -> String {
    body["checks"][name].as_str().unwrap().to_owned()
}

/// Waits until the captured log contains `needle` and returns the whole log.
async fn wait_log(logs: &LogBuf, needle: &str, within: Duration) -> String {
    let deadline = tokio::time::Instant::now() + within;
    loop {
        let text = logs.text();
        if text.contains(needle) {
            return text;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "`{needle}` not logged within {within:?}; log was: {text}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn wait_watch(rx: &mut tokio::sync::watch::Receiver<bool>, want: bool, within: Duration) {
    tokio::time::timeout(within, rx.wait_for(|v| *v == want))
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn missing_active_kek_makes_instance_not_ready() {
    bounded(async {
        let logs = LogBuf::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .finish();
        let _guard = litellm_test_suite::spans::set_thread_default(subscriber);

        let mut e = env("ready_kek").await;
        let (writer, handle) = e.readiness(&["k1"]);
        e.make_ready(&writer).await;
        assert_eq!(handle.report().status, ReadyStatus::Ready);

        let token = CancellationToken::new();
        let mut rx = handle.watch();
        let task = tokio::spawn(run_publisher(
            handle.clone(),
            Duration::from_secs(1),
            token.clone(),
        ));
        wait_watch(&mut rx, true, Duration::from_secs(2)).await;

        e.set_active_kek("k2").await;
        e.reloader.handle(SubscriptionEvent::Lost).await.unwrap();

        let report = handle.report();
        assert_eq!(report.status, ReadyStatus::NotReady);
        assert_eq!(report.checks["kek"], "active_not_loaded");
        wait_watch(&mut rx, false, Duration::from_secs(2)).await;
        // The flag can already be false here (a publish during the re-subscribe saw the config
        // as stale while the old snapshot still had a loaded KEK), and a snapshot change does
        // not wake the publisher: the ERROR comes with its next tick (interval 1 s).
        let text = wait_log(&logs, "kek_active_not_loaded", Duration::from_secs(3)).await;
        assert!(text.contains("ERROR"), "log was: {text}");

        token.cancel();
        task.await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn publisher_feeds_watch() {
    bounded(async {
        let mut e = env("ready_publisher").await;
        let (writer, handle) = e.readiness(&[]);
        let mut rx = handle.watch();
        assert!(!*rx.borrow());
        let token = CancellationToken::new();
        let task = tokio::spawn(run_publisher(
            handle.clone(),
            Duration::from_secs(1),
            token.clone(),
        ));

        e.make_ready(&writer).await;
        wait_watch(&mut rx, true, Duration::from_secs(2)).await;

        writer.set_shutting_down();
        wait_watch(&mut rx, false, Duration::from_millis(200)).await;

        token.cancel();
        task.await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn live_is_200_until_shutdown() {
    bounded(async {
        let e = env("ready_live").await;
        let (writer, handle) = e.readiness(&[]);
        let app = router(handle);

        let (status, body) = get_json(&app, "/health/live").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, serde_json::json!({"status": "alive"}));

        writer.set_shutting_down();
        let (status, body) = get_json(&app, "/health/live").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body, serde_json::json!({"status": "shutting_down"}));
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn openapi_document_is_public_and_is_the_subcommand_document() {
    bounded(async {
        let e = env("ready_openapi").await;
        let (_writer, handle) = e.readiness(&[]);
        let app = router(handle);

        let (status, headers, body) = call(&app, "GET", "/v1/openapi.json").await;
        assert_eq!(status, StatusCode::OK, "no credential is needed");
        assert_eq!(headers[header::CONTENT_TYPE], "application/json");
        let built = litellm_api_http::data_plane_openapi::data_plane_document().unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
            serde_json::from_str::<serde_json::Value>(&built).unwrap()
        );
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn ready_is_503_while_starting_and_200_after_sync() {
    bounded(async {
        let mut e = env("ready_starting").await;
        let (writer, handle) = e.readiness(&[]);
        let app = router(handle);

        let (status, body) = get_json(&app, "/health/ready").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["status"], "starting");
        assert_eq!(check(&body, "config"), "starting");

        e.make_ready(&writer).await;
        let (status, body) = get_json(&app, "/health/ready").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "ready");
        assert_eq!(
            checks(&body),
            [
                ("config", "ok"),
                ("kek", "ok"),
                ("postgres", "ok"),
                ("redis", "ok")
            ]
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
        );
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn ready_requires_recent_postgres_probe() {
    bounded(async {
        let mut e = env("ready_probe_age").await;
        let (writer, handle) = e.readiness(&[]);
        let app = router(handle);
        e.make_ready(&writer).await;

        let old = e.clock.now() - jiff::SignedDuration::from_secs(16);
        writer.set_postgres(PostgresHealth::Ok, old);
        let (status, body) = get_json(&app, "/health/ready").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["status"], "not_ready");
        assert_eq!(check(&body, "postgres"), "probe_stale");

        writer.set_postgres(PostgresHealth::Ok, e.clock.now());
        let (status, _) = get_json(&app, "/health/ready").await;
        assert_eq!(status, StatusCode::OK);
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn sync_replication_unavailable_is_not_ready() {
    bounded(async {
        let mut e = env("ready_sync_repl").await;
        let (writer, handle) = e.readiness(&[]);
        let app = router(handle);
        e.make_ready(&writer).await;

        writer.set_postgres(
            PostgresHealth::SyncReplicationUnavailable("no standby".to_owned()),
            e.clock.now(),
        );
        let (status, body) = get_json(&app, "/health/ready").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(check(&body, "postgres"), "sync_replication_unavailable");

        writer.set_postgres(
            PostgresHealth::ProbeFailed("connection refused".to_owned()),
            e.clock.now(),
        );
        let (status, body) = get_json(&app, "/health/ready").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(check(&body, "postgres"), "probe_failed");
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn redis_down_is_degraded_but_ready() {
    bounded(async {
        let mut e = env("ready_redis").await;
        let (writer, handle) = e.readiness(&[]);
        let app = router(handle);
        e.make_ready(&writer).await;

        writer.set_redis(RedisHealth::Down);
        let (status, body) = get_json(&app, "/health/ready").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "ready");
        assert_eq!(check(&body, "redis"), "degraded");
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn stale_config_after_deadline_is_not_ready() {
    bounded(async {
        let mut e = env("ready_stale").await;
        let (writer, handle) = e.readiness(&[]);
        let app = router(handle);
        e.make_ready(&writer).await;
        let (status, _) = get_json(&app, "/health/ready").await;
        assert_eq!(status, StatusCode::OK);

        // The listener is lost and nothing confirms the snapshot afterwards.
        assert_eq!(e.terminate_listener().await, 1);
        e.clock.advance(CONFIG_DEADLINE - Duration::from_secs(1));
        writer.set_postgres(PostgresHealth::Ok, e.clock.now());
        let (status, body) = get_json(&app, "/health/ready").await;
        assert_eq!(status, StatusCode::OK, "still inside the deadline");
        assert_eq!(check(&body, "config"), "ok");

        e.clock.advance(Duration::from_secs(2));
        writer.set_postgres(PostgresHealth::Ok, e.clock.now());
        let (status, body) = get_json(&app, "/health/ready").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["status"], "not_ready");
        assert_eq!(check(&body, "config"), "stale");
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn shutting_down_makes_both_probes_503() {
    bounded(async {
        let mut e = env("ready_shutdown").await;
        let (writer, handle) = e.readiness(&[]);
        let app = router(handle);
        e.make_ready(&writer).await;
        for path in ["/health/live", "/health/ready"] {
            let (status, _) = get_json(&app, path).await;
            assert_eq!(status, StatusCode::OK, "{path}");
        }

        writer.set_shutting_down();
        let (status, body) = get_json(&app, "/health/live").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["status"], "shutting_down");
        let (status, body) = get_json(&app, "/health/ready").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["status"], "shutting_down");
        e.close().await;
    })
    .await;
}

fn assert_options_headers(headers: &HeaderMap, path: &str) {
    assert_eq!(headers[header::ALLOW], "GET, OPTIONS", "{path}");
    assert_eq!(
        headers[header::ACCESS_CONTROL_ALLOW_METHODS],
        "GET, OPTIONS",
        "{path}"
    );
}

#[tokio::test]
async fn options_return_allow_header() {
    bounded(async {
        let e = env("ready_options").await;
        let (_writer, handle) = e.readiness(&[]);
        let app = router(handle);
        for path in ["/health/live", "/health/ready"] {
            let (status, headers, _) = call(&app, "OPTIONS", path).await;
            assert_eq!(status, StatusCode::OK, "{path}");
            assert_options_headers(&headers, path);
        }
        e.close().await;
    })
    .await;
}

fn inbound_cfg(max_body_bytes: usize, max_concurrency: usize) -> InboundConfig {
    InboundConfig {
        max_body_bytes,
        max_concurrency,
        data_plane_cors_origins: Vec::new(),
        admin_cors_origins: Vec::new(),
        body_limit_exemption: litellm_api_http::inbound::BodyLimitExemption::none(),
    }
}

async fn echo_len(body: Bytes) -> String {
    body.len().to_string()
}

fn post_request(path: &str, body: Body, content_length: Option<usize>) -> Request<Body> {
    let mut req = Request::builder().method("POST").uri(path);
    if let Some(len) = content_length {
        req = req.header(header::CONTENT_LENGTH, len);
    }
    req.body(body).unwrap()
}

#[tokio::test]
async fn body_over_limit_is_413() {
    bounded(async {
        let e = env("inbound_body").await;
        let (_writer, handle) = e.readiness(&[]);
        let executed = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&executed);
        let routes = Router::new().route(
            "/test/echo",
            post(move |body: Bytes| {
                counter.fetch_add(1, Ordering::SeqCst);
                echo_len(body)
            }),
        );
        let app = apply(
            routes,
            router(handle),
            &inbound_cfg(1024, 16),
            Plane::DataPlane,
        );

        let polled = Arc::new(AtomicBool::new(false));
        let seen = Arc::clone(&polled);
        let oversized = stream::iter([Ok::<_, Infallible>(Bytes::from(vec![0u8; 1025]))])
            .inspect(move |_| seen.store(true, Ordering::SeqCst));
        let (status, _, _) = send(
            &app,
            post_request("/test/echo", Body::from_stream(oversized), Some(1025)),
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert!(!polled.load(Ordering::SeqCst), "Content-Length pre-check");
        assert_eq!(executed.load(Ordering::SeqCst), 0);

        let chunks = stream::iter((0..4).map(|_| Ok::<_, Infallible>(Bytes::from(vec![0u8; 512]))));
        let (status, _, _) = send(
            &app,
            post_request("/test/echo", Body::from_stream(chunks), None),
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(executed.load(Ordering::SeqCst), 0);

        let (status, _, body) = send(
            &app,
            post_request("/test/echo", Body::from(vec![0u8; 1024]), Some(1024)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(&body[..], b"1024");
        assert_eq!(executed.load(Ordering::SeqCst), 1);
        e.close().await;
    })
    .await;
}

struct Gate {
    entered: Notify,
    release: Notify,
}

async fn hang(gate: Arc<Gate>) -> &'static str {
    gate.entered.notify_one();
    gate.release.notified().await;
    "done"
}

#[tokio::test]
async fn concurrency_limit_sheds_with_503_but_health_is_exempt() {
    bounded(async {
        let e = env("inbound_concurrency").await;
        let (_writer, handle) = e.readiness(&[]);
        let gate = Arc::new(Gate {
            entered: Notify::new(),
            release: Notify::new(),
        });
        let held = Arc::clone(&gate);
        let routes = Router::new().route("/test/hang", get(move || hang(Arc::clone(&held))));
        let app = apply(
            routes,
            router(handle),
            &inbound_cfg(1024, 1),
            Plane::DataPlane,
        );

        let first = {
            let app = app.clone();
            tokio::spawn(async move { call(&app, "GET", "/test/hang").await })
        };
        gate.entered.notified().await;

        let (status, headers, body) = call(&app, "GET", "/test/hang").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(headers[header::RETRY_AFTER], "1");
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
            serde_json::json!({"error": "overloaded"})
        );
        let (status, _) = get_json(&app, "/health/live").await;
        assert_eq!(status, StatusCode::OK);

        gate.release.notify_one();
        let (status, _, body) = first.await.unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(&body[..], b"done");
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn streaming_body_holds_its_concurrency_slot() {
    bounded(async {
        let e = env("inbound_streaming").await;
        let (_writer, handle) = e.readiness(&[]);
        let (tx, rx) = tokio::sync::mpsc::channel::<Bytes>(4);
        let pending = Arc::new(Mutex::new(Some(rx)));
        let routes = Router::new().route(
            "/test/stream",
            get(move || {
                let taken = pending
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take();
                async move {
                    match taken {
                        Some(rx) => Body::from_stream(stream::unfold(rx, |mut rx| async move {
                            rx.recv()
                                .await
                                .map(|chunk| (Ok::<_, Infallible>(chunk), rx))
                        })),
                        None => Body::empty(),
                    }
                }
            }),
        );
        let app = apply(
            routes,
            router(handle),
            &inbound_cfg(1024, 1),
            Plane::DataPlane,
        );

        let first = app
            .clone()
            .oneshot(Request::get("/test/stream").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(first.status(), StatusCode::OK);
        tx.send(Bytes::from_static(b"chunk")).await.unwrap();

        let (status, headers, _) = call(&app, "GET", "/test/stream").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(headers[header::RETRY_AFTER], "1");
        let (status, _) = get_json(&app, "/health/live").await;
        assert_eq!(status, StatusCode::OK);

        drop(tx);
        let body = to_bytes(first.into_body(), usize::MAX).await.unwrap();
        assert_eq!(&body[..], b"chunk");
        let (status, _, _) = call(&app, "GET", "/test/stream").await;
        assert_eq!(status, StatusCode::OK, "slot is free once the body ended");
        e.close().await;
    })
    .await;
}

fn with_origin(method: &str, path: &str, origin: &str) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(path)
        .header(header::ORIGIN, origin)
        .body(Body::empty())
        .unwrap()
}

fn cors_headers(headers: &HeaderMap) -> Vec<String> {
    headers
        .keys()
        .map(|name| name.as_str().to_owned())
        .filter(|name| name.starts_with("access-control-"))
        .collect()
}

#[tokio::test]
async fn cors_default_adds_no_headers_and_configured_origin_is_allowed() {
    bounded(async {
        let e = env("inbound_cors").await;
        let (_writer, handle) = e.readiness(&[]);
        let routes = || {
            Router::new().route(
                "/test/echo",
                get(|| async { "ok" }).post(|body: Bytes| echo_len(body)),
            )
        };
        let a = "https://a.example";

        let none = apply(
            routes(),
            router(handle.clone()),
            &inbound_cfg(1024, 16),
            Plane::DataPlane,
        );
        for path in ["/test/echo", "/health/live"] {
            let (status, headers, _) = send(&none, with_origin("GET", path, a)).await;
            assert_eq!(status, StatusCode::OK, "{path}");
            assert_eq!(cors_headers(&headers), Vec::<String>::new(), "{path}");
        }
        let (status, headers, _) = send(&none, with_origin("OPTIONS", "/health/live", a)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(cors_headers(&headers), ["access-control-allow-methods"]);
        assert_options_headers(&headers, "/health/live");

        let cfg = InboundConfig {
            data_plane_cors_origins: vec![HeaderValue::from_static(a)],
            ..inbound_cfg(1024, 16)
        };
        let data = apply(routes(), router(handle.clone()), &cfg, Plane::DataPlane);
        let (_, headers, _) = send(&data, with_origin("GET", "/health/live", a)).await;
        assert_eq!(headers[header::ACCESS_CONTROL_ALLOW_ORIGIN], a);
        let (_, headers, _) = send(&data, with_origin("GET", "/test/echo", a)).await;
        assert_eq!(headers[header::ACCESS_CONTROL_ALLOW_ORIGIN], a);
        let (_, headers, _) = send(
            &data,
            with_origin("GET", "/health/live", "https://b.example"),
        )
        .await;
        assert!(
            !headers.contains_key(header::ACCESS_CONTROL_ALLOW_ORIGIN),
            "unlisted origin"
        );
        let (_, headers, _) = send(&data, with_origin("OPTIONS", "/health/live", a)).await;
        assert_options_headers(&headers, "/health/live");

        let admin = apply(routes(), router(handle), &cfg, Plane::Admin);
        let (_, headers, _) = send(&admin, with_origin("GET", "/health/live", a)).await;
        assert!(
            !headers.contains_key(header::ACCESS_CONTROL_ALLOW_ORIGIN),
            "data-plane origins must not apply to the admin plane"
        );
        e.close().await;
    })
    .await;
}

#[test]
fn ready_status_names_match_the_wire_contract() {
    let names = [
        ReadyStatus::Starting,
        ReadyStatus::Ready,
        ReadyStatus::NotReady,
        ReadyStatus::ShuttingDown,
        ReadyStatus::Maintenance,
    ]
    .map(ReadyStatus::as_str);
    assert_eq!(
        names.into_iter().collect::<BTreeSet<_>>(),
        BTreeSet::from([
            "starting",
            "ready",
            "not_ready",
            "shutting_down",
            "maintenance"
        ])
    );
}

/// The session side of the management authentication in the route tests of the P8 admin routers: a
/// cookie names an actor, and an unsafe method needs the CSRF header to equal the CSRF cookie, as
/// `Sessions` requires.
pub(crate) struct CookieSessions(BTreeMap<String, litellm_app::admin::Actor>);

impl litellm_app::identity::sessions::SessionFlows for CookieSessions {
    async fn authenticate(
        &self,
        session_id: &SecretValue,
        csrf_header: Option<&SecretValue>,
        csrf_cookie: Option<&SecretValue>,
        unsafe_method: bool,
        _ctx: &litellm_app::auth::RequestContext,
    ) -> Result<litellm_app::admin::Actor, litellm_app::auth::AuthError> {
        let actor = self
            .0
            .get(session_id.expose())
            .cloned()
            .ok_or(litellm_app::auth::AuthError::Unauthenticated)?;
        let matched = matches!((csrf_header, csrf_cookie),
            (Some(header), Some(cookie)) if header.expose() == cookie.expose());
        if unsafe_method && !matched {
            return Err(litellm_app::auth::AuthError::CsrfFailed);
        }
        Ok(actor)
    }

    async fn logout(
        &self,
        _session_id: &SecretValue,
    ) -> Result<Option<url::Url>, litellm_app::identity::sessions::SessionError> {
        Ok(None)
    }
}

/// The management authentication of the P8 admin routers over a token table: the bearer token
/// `t` names its actor, and the session cookie `sess-t` names the same one.
pub(crate) fn admin_auth<A>(
    keys: A,
    tokens: &BTreeMap<String, litellm_app::admin::Actor>,
) -> litellm_api_http::admin::extract::AdminAuth<A, CookieSessions>
where
    A: litellm_app::identity::api_auth::ApiAuthentication + 'static,
{
    let sessions = tokens
        .iter()
        .map(|(token, actor)| (format!("sess-{token}"), actor.clone()))
        .collect();
    litellm_api_http::admin::extract::AdminAuth::new(
        Arc::new(keys),
        Arc::new(CookieSessions(sessions)),
        litellm_api_http::session::PublicEdge {
            trusted_proxies: litellm_api_http::client_ip::TrustedProxies {
                cidrs: Vec::new(),
                xff_hops: 1,
            },
            cookies: litellm_api_http::session::CookieConfig {
                secure: false,
                domain: None,
            },
        },
    )
}

/// One request to a moved router with exactly the credentials given.
async fn raw(
    app: &Router,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<serde_json::Value>,
) -> StatusCode {
    let mut builder = Request::builder().method(method).uri(path);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let body = match body {
        Some(body) => {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            Body::from(body.to_string())
        }
        None => Body::empty(),
    };
    let mut req = builder.body(body).unwrap();
    req.extensions_mut()
        .insert(axum::extract::ConnectInfo(std::net::SocketAddr::from((
            [127, 0, 0, 1],
            40_000,
        ))));
    app.clone().oneshot(req).await.unwrap().status()
}

/// What a moved router keeps of the management authentication (design 8.11): no credential is
/// 401; a session holding the right reads with 200; a session without the right is refused with
/// 403 on a write; a write with a session but without the CSRF token is refused; an API key keeps
/// working as before. `reader` and `writer` name tokens of actors who may read and write the
/// routes, `nobody` one with no grant at all.
pub(crate) struct SessionRules<'a> {
    pub(crate) read: &'a str,
    pub(crate) write: &'a str,
    pub(crate) body: serde_json::Value,
    pub(crate) reader: &'a str,
    pub(crate) writer: &'a str,
    pub(crate) nobody: &'a str,
    /// The statuses a write of the writer with the CSRF token may answer: the route's own answer,
    /// whatever it is, as long as it is not an authentication refusal.
    pub(crate) accepted: &'a [StatusCode],
    /// What a caller with no right is told by the route: 403, or 404 where the route hides what a
    /// caller may not see.
    pub(crate) refused: StatusCode,
}

pub(crate) async fn assert_session_rules(app: &Router, rules: SessionRules<'_>) {
    let cookie = |token: &str| format!("litellm_session=sess-{token}");
    let with_csrf = |token: &str| {
        (
            format!("litellm_session=sess-{token}; litellm_csrf=c-1"),
            "c-1".to_owned(),
        )
    };
    assert_eq!(
        raw(app, "GET", rules.read, &[], None).await,
        StatusCode::UNAUTHORIZED,
        "no credential"
    );
    assert_eq!(
        raw(
            app,
            "GET",
            rules.read,
            &[("cookie", &cookie(rules.reader))],
            None
        )
        .await,
        StatusCode::OK,
        "a session that holds the right reads"
    );
    assert_eq!(
        raw(
            app,
            "GET",
            rules.read,
            &[("authorization", &format!("Bearer {}", rules.reader))],
            None
        )
        .await,
        StatusCode::OK,
        "an API key that holds the right reads"
    );
    let (cookies, token) = with_csrf(rules.nobody);
    assert_eq!(
        raw(
            app,
            "POST",
            rules.write,
            &[("cookie", &cookies), ("x-csrf-token", &token)],
            Some(rules.body.clone())
        )
        .await,
        rules.refused,
        "a session without the right is refused"
    );
    assert_eq!(
        raw(
            app,
            "POST",
            rules.write,
            &[("authorization", &format!("Bearer {}", rules.nobody))],
            Some(rules.body.clone())
        )
        .await,
        rules.refused,
        "an API key without the right is refused"
    );
    assert_eq!(
        raw(
            app,
            "POST",
            rules.write,
            &[("cookie", &cookie(rules.writer))],
            Some(rules.body.clone())
        )
        .await,
        StatusCode::FORBIDDEN,
        "a session write without the CSRF token is refused"
    );
    let (cookies, token) = with_csrf(rules.writer);
    let accepted = raw(
        app,
        "POST",
        rules.write,
        &[("cookie", &cookies), ("x-csrf-token", &token)],
        Some(rules.body),
    )
    .await;
    assert!(
        rules.accepted.contains(&accepted),
        "a session write with the CSRF token reaches the route: {accepted}"
    );
}

/// The token of a caller who holds no role at all.
pub(crate) const NOBODY: &str = "tok-nobody";

pub(crate) fn nobody() -> litellm_app::admin::Actor {
    let user = litellm_domain::ids::UserId::new(Ulid::new());
    litellm_app::admin::Actor {
        subject: litellm_domain::authz::Subject {
            caller: litellm_domain::authz::Caller::Session { user },
            grants: Vec::new(),
        },
        audit_id: user.to_string(),
    }
}
mod prioritization_header;
