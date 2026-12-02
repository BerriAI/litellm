//! `POST /v1/rag/ingest` and `/rag/ingest` over HTTP (design §8.23.8): both paths are one route,
//! authentication is the chat route's own, a body that does not describe exactly one document is a
//! 400, the document is stored and attached only to the caller's own store, and the refusals of
//! the ingest service (foreign store, malware signature, size cap) keep their statuses and store
//! nothing.
//!
//! Depends on the unmerged lane `feature/rag-pipeline`: it is a child module of the lane's
//! `rag_ingest` test module (it uses that module's `ingesting` world), so the line
//! `mod http;` must be added at the end of `rag_ingest.rs` when the lane merges. Without that line
//! the file is not compiled.

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::ConnectInfo;
use axum::http::{Request, StatusCode, header};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::inference::{AuthHeaderNames, Edge, router};
use litellm_api_http::ops::DrainState;
use litellm_api_http::realtime::RealtimeEdge;
use litellm_app::SystemClock;
use litellm_app::inference::models::Models;
use litellm_app::ops::edge::{EventLogThrottle, SharedStatus};
use litellm_app::ops::{Readiness, ReadinessConfig};
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::models::PgDiscoveryRepo;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;

use super::{Ingesting, ingesting, locked};
use crate::support::bounded;

const PATHS: [&str; 2] = ["/v1/rag/ingest", "/rag/ingest"];
const EICAR: &str = "X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*";

struct NoAuthHeaders;

impl AuthHeaderNames for NoAuthHeaders {
    fn identity(&self) -> Vec<String> {
        Vec::new()
    }

    fn webhook(&self) -> Vec<String> {
        Vec::new()
    }
}

/// The real router over the world's services with its ingest service attached.
fn app_of(w: &Ingesting) -> Router {
    let rig = &w.v.w.rig;
    let gate = Arc::new(EventLogThrottle::new(rig.limiter(), 100));
    let (_writer, readiness) = Readiness::new(
        ReadinessConfig {
            config_deadline: Duration::from_secs(120),
            probe_max_age: Duration::from_secs(15),
            loaded_keks: Default::default(),
        },
        Arc::new(SystemClock),
        rig.services().snapshot.clone(),
    );
    let shared = Arc::new(SharedStatus::new(
        rig.services().snapshot.clone(),
        rig.health_view(),
        readiness,
        true,
    ));
    let edge = Edge {
        models: Arc::new(Models::new(
            rig.services().snapshot.clone(),
            Arc::new(PgDiscoveryRepo::new(rig.pools())),
            Arc::new(SystemClock),
        )),
        event_log: gate,
        shared_status: shared,
        drain: DrainState::new(),
        trusted_proxies: TrustedProxies {
            cidrs: Vec::new(),
            xff_hops: 1,
        },
        auth_headers: Arc::new(NoAuthHeaders),
        tool_loop: Default::default(),
        max_body_bytes: 33_554_432,
        body_idle_timeout: Duration::from_secs(30),
        body_read_timeout: Duration::from_secs(120),
        event_logging_body_timeout: Duration::from_secs(5),
        drain_token: None,
        drain_timeout: Duration::from_secs(1),
        shutdown: CancellationToken::new(),
        realtime: RealtimeEdge::new(Arc::new(PgAuditSink::new(rig.pools()))),
        agents: None,
        request_log: None,
        rag_limits: litellm_app::inference::rag::RagQueryLimits::default(),
    };
    litellm_api_http::rag::attach(router(rig.services(), edge), Arc::clone(&w.ingest))
}

async fn post(app: &Router, path: &str, key: Option<&str>, body: &Value) -> (StatusCode, Value) {
    let mut builder = Request::builder()
        .method("POST")
        .uri(path)
        .header(header::CONTENT_TYPE, "application/json")
        .extension(ConnectInfo(std::net::SocketAddr::from((
            [10, 1, 2, 3],
            40_000,
        ))));
    if let Some(key) = key {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {key}"));
    }
    let response = app
        .clone()
        .oneshot(builder.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

fn inline(store: &str, name: &str, content: &str) -> Value {
    json!({
        "ingest_options": {"vector_store": {"vector_store_id": store}},
        "file": {"filename": name, "content": STANDARD.encode(content), "content_type": "text/plain"}
    })
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_ingest_without_a_key_is_401_on_both_paths_and_stores_nothing() {
    bounded(async {
        let w = ingesting("ingest_http_auth", |_| {}).await;
        let app = app_of(&w);
        for path in PATHS {
            let (status, _) = post(&app, path, None, &inline(&w.store.id, "a.txt", "hello")).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
        }
        assert!(w.provider_files.received().is_empty());
        w.v.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_body_that_does_not_describe_exactly_one_document_is_400_on_both_paths() {
    bounded(async {
        let w = ingesting("ingest_http_shape", |_| {}).await;
        let app = app_of(&w);
        let key = w.v.w.rig.stack.key.secret.expose().to_owned();
        let options = json!({"vector_store": {"vector_store_id": w.store.id}});
        let cases = [
            ("no source", json!({"ingest_options": options})),
            (
                "two sources",
                json!({"ingest_options": options, "file_id": "f", "file_url": "https://example.test/a.txt"}),
            ),
            (
                "file without a filename",
                json!({"ingest_options": options, "file": {"content": STANDARD.encode("x")}}),
            ),
            (
                "content that is not base64",
                json!({"ingest_options": options, "file": {"filename": "a.txt", "content": "***"}}),
            ),
            (
                "no ingest options",
                json!({"file": {"filename": "a.txt", "content": STANDARD.encode("x")}}),
            ),
        ];
        for path in PATHS {
            for (case, body) in &cases {
                let (status, reply) = post(&app, path, Some(&key), body).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {case}");
                assert!(
                    reply["error"]["message"].as_str().is_some_and(|m| !m.is_empty()),
                    "{path}: {case} names its reason"
                );
            }
        }
        assert!(w.provider_files.received().is_empty(), "nothing was stored");
        w.v.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_inline_text_document_is_stored_and_attached_to_the_callers_store_on_both_paths() {
    bounded(async {
        let w = ingesting("ingest_http_success", |_| {}).await;
        let app = app_of(&w);
        let key = w.v.w.rig.stack.key.secret.expose().to_owned();
        for (index, path) in PATHS.into_iter().enumerate() {
            let body = inline(&w.store.id, &format!("notes-{index}.txt"), "hello store");
            let (status, reply) = post(&app, path, Some(&key), &body).await;
            assert_eq!(status, StatusCode::OK, "{path}: {reply}");
            assert_eq!(reply["status"], "completed");
            assert_eq!(reply["vector_store_id"], json!(w.store.id));
            assert!(reply["file_id"].as_str().is_some_and(|id| !id.is_empty()));
        }
        assert_eq!(
            locked(&w.v.stub.attached).len(),
            2,
            "attached once per ingest"
        );
        let files =
            w.v.vs
                .list_files(&w.owner, &w.store.id, None, 100)
                .await
                .unwrap();
        assert_eq!(files.data.len(), 2);
        w.v.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn another_teams_store_is_404_malware_is_400_and_an_oversized_document_is_413_and_nothing_is_stored()
 {
    bounded(async {
        let mut w = ingesting("ingest_http_refusals", |limits| limits.max_bytes = 100).await;
        let other_key = crate::app::responses::other_team_key(&mut w.v.w.rig, "other-team").await;
        let app = app_of(&w);
        let key = w.v.w.rig.stack.key.secret.expose().to_owned();
        for path in PATHS {
            let (status, _) = post(
                &app,
                path,
                Some(other_key.expose()),
                &inline(&w.store.id, "a.txt", "hello"),
            )
            .await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{path}: a foreign store");
            let (status, _) =
                post(&app, path, Some(&key), &inline(&w.store.id, "e.txt", EICAR)).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{path}: a malware signature"
            );
            let (status, _) = post(
                &app,
                path,
                Some(&key),
                &inline(&w.store.id, "big.txt", &"x".repeat(200)),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::PAYLOAD_TOO_LARGE,
                "{path}: over the size cap"
            );
        }
        assert!(
            w.provider_files.received().is_empty(),
            "no refused document is stored"
        );
        assert_eq!(locked(&w.v.stub.attached).len(), 0);
        w.v.close().await;
    })
    .await;
}

const BOUNDARY: &str = "ragingestboundary";

/// A `multipart/form-data` body: the `request` field (the JSON without `file`), then one `file` part.
fn multipart_body(store: &str, filename: &str, content: &str) -> Vec<u8> {
    let request = json!({"ingest_options": {"vector_store": {"vector_store_id": store}}});
    format!(
        "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"request\"\r\n\
         Content-Type: application/json\r\n\r\n{request}\r\n\
         --{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n\
         Content-Type: text/plain\r\n\r\n{content}\r\n--{BOUNDARY}--\r\n"
    )
    .into_bytes()
}

async fn post_multipart(app: &Router, path: &str, key: &str, body: Vec<u8>) -> (StatusCode, Value) {
    let request = Request::builder()
        .method("POST")
        .uri(path)
        .header(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={BOUNDARY}"),
        )
        .header(header::AUTHORIZATION, format!("Bearer {key}"))
        .extension(ConnectInfo(std::net::SocketAddr::from((
            [10, 1, 2, 3],
            40_000,
        ))))
        .body(Body::from(body))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_multipart_file_part_is_stored_and_attached_to_the_callers_store_on_both_paths() {
    bounded(async {
        let w = ingesting("ingest_http_multipart", |_| {}).await;
        let app = app_of(&w);
        let key = w.v.w.rig.stack.key.secret.expose().to_owned();
        for (index, path) in PATHS.into_iter().enumerate() {
            let body = multipart_body(&w.store.id, &format!("part-{index}.txt"), "hello multipart");
            let (status, reply) = post_multipart(&app, path, &key, body).await;
            assert_eq!(status, StatusCode::OK, "{path}: {reply}");
            assert_eq!(reply["status"], "completed");
            assert_eq!(reply["vector_store_id"], json!(w.store.id));
            assert!(reply["file_id"].as_str().is_some_and(|id| !id.is_empty()));
        }
        assert_eq!(
            locked(&w.v.stub.attached).len(),
            2,
            "attached once per ingest"
        );
        let files =
            w.v.vs
                .list_files(&w.owner, &w.store.id, None, 100)
                .await
                .unwrap();
        assert_eq!(files.data.len(), 2);
        w.v.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_oversized_multipart_file_part_is_413_on_both_paths_and_nothing_is_stored() {
    bounded(async {
        let w = ingesting("ingest_http_multipart_big", |limits| limits.max_bytes = 100).await;
        let app = app_of(&w);
        let key = w.v.w.rig.stack.key.secret.expose().to_owned();
        for path in PATHS {
            let body = multipart_body(&w.store.id, "big.txt", &"x".repeat(200));
            let (status, _) = post_multipart(&app, path, &key, body).await;
            assert_eq!(
                status,
                StatusCode::PAYLOAD_TOO_LARGE,
                "{path}: over the size cap"
            );
        }
        assert!(
            w.provider_files.received().is_empty(),
            "no refused document is stored"
        );
        assert_eq!(locked(&w.v.stub.attached).len(), 0);
        w.v.close().await;
    })
    .await;
}
