//! The WebSocket routes and realtime helpers over a real socket (plan P4 Task 11; design
//! §8.18.1 Session form, §8.18.3 B table, §8.18.4.3). The router is the real one over the
//! pipeline rig, served on a TCP listener and driven by a WebSocket client; the realtime
//! upstream is the typed stub of the plan's OD-8 exception, which imitates no provider's bytes.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{StatusCode, header};
use futures_util::{SinkExt, StreamExt};
use litellm_api_http::realtime::{DEFAULT_MAX_FRAME_BYTES, RealtimeEdge};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::cost::apply::{PricingContext, apply};
use litellm_domain::cost::catalog::parse_document;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::CatalogVersionId;
use litellm_domain::limits::{LimitPolicy, RateLimits};
use litellm_domain::money::Money;
use litellm_domain::router::policy::DeploymentParams;
use litellm_domain::usage::Usage;
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, tungstenite};
use ulid::Ulid;

use super::inference::{Site, json_of, request};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::{STUB_RESPONSES, closed_base};
use crate::app::session::STUB_REALTIME;
use crate::support::{bounded, capture_logs, capture_traces};

const GROUP: &str = "realtime";
const MODEL: &str = "gpt-realtime";
const CAP: u32 = 512;
const SDP: &str = "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=-\r\n";

type Ws = WebSocketStream<MaybeTlsStream<TcpStream>>;

struct World {
    site: Site,
    addr: SocketAddr,
}

fn params(webrtc: bool) -> DeploymentParams {
    DeploymentParams {
        webrtc_allowed: webrtc,
        max_call_seconds: webrtc.then(|| std::num::NonZeroU32::new(60).unwrap()),
        max_response_output_tokens: std::num::NonZeroU32::new(CAP),
        ..DeploymentParams::default()
    }
}

async fn world(case: &str, webrtc: bool, tune: impl FnOnce(&mut RealtimeEdge)) -> World {
    world_with(case, params(webrtc), tune).await
}

async fn world_with(
    case: &str,
    deployment: DeploymentParams,
    tune: impl FnOnce(&mut RealtimeEdge),
) -> World {
    world_with_setup(case, Setup::default(), deployment, tune).await
}

async fn world_with_setup(
    case: &str,
    setup: Setup,
    deployment: DeploymentParams,
    tune: impl FnOnce(&mut RealtimeEdge),
) -> World {
    world_logged(case, setup, deployment, tune, None).await
}

/// A world whose edge writes the request log through `log`, when there is one.
async fn world_logged(
    case: &str,
    setup: Setup,
    deployment: DeploymentParams,
    tune: impl FnOnce(&mut RealtimeEdge),
    log: Option<Arc<litellm_app::request_log::RequestLogHook>>,
) -> World {
    let mut site = Site::open(case, setup, 100).await;
    let realtime = site
        .rig
        .group(GROUP, ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    site.rig
        .deployment_with(realtime, STUB_REALTIME, closed_base(), MODEL, &deployment)
        .await;
    let responses = site
        .rig
        .group("resp-model", ModelGroupKind::Exact, GroupPolicy::default())
        .await;
    site.rig
        .deployment(responses, STUB_RESPONSES, closed_base(), "gpt-4o")
        .await;
    site.rig.publish().await;
    let mut edge = RealtimeEdge::new(Arc::new(PgAuditSink::new(site.rig.pools())));
    tune(&mut edge);
    let app = site.app_with_realtime(edge, log);
    let addr = serve(app).await;
    World { site, addr }
}

async fn serve(app: Router) -> SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await
    });
    addr
}

async fn connect(
    addr: SocketAddr,
    path: &str,
    key: Option<&str>,
) -> Result<Ws, tungstenite::Error> {
    let mut req = format!("ws://{addr}{path}").into_client_request().unwrap();
    if let Some(key) = key {
        req.headers_mut().insert(
            header::AUTHORIZATION,
            format!("Bearer {key}").parse().unwrap(),
        );
    }
    tokio_tungstenite::connect_async(req)
        .await
        .map(|(socket, _)| socket)
}

fn refused_with(result: Result<Ws, tungstenite::Error>) -> StatusCode {
    match result {
        Err(tungstenite::Error::Http(response)) => response.status(),
        Err(other) => panic!("the handshake failed in another way: {other}"),
        Ok(_) => panic!("the connection was accepted"),
    }
}

/// The messages up to and including the first close frame.
async fn until_close(socket: &mut Ws) -> (Vec<Value>, Option<CloseCode>) {
    let mut events = Vec::new();
    loop {
        let next = tokio::time::timeout(Duration::from_secs(20), socket.next())
            .await
            .expect("the socket answered in time");
        match next {
            Some(Ok(tungstenite::Message::Text(text))) => {
                events.push(serde_json::from_str(text.as_str()).unwrap());
            }
            Some(Ok(tungstenite::Message::Close(frame))) => {
                return (events, frame.map(|frame| frame.code));
            }
            Some(Ok(_)) => {}
            Some(Err(_)) | None => return (events, None),
        }
    }
}

async fn operations(w: &World) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM billing_operations"#)
        .fetch_one(w.site.rig.pg())
        .await
        .unwrap()
}

const SOCKET_PATHS: [&str; 6] = [
    "/v1/realtime?model=realtime",
    "/openai/v1/realtime?model=realtime",
    "/v1/live/sessions?model=realtime",
    "/openai/v1/live/sessions?model=realtime",
    "/vertex_ai/live?model=realtime",
    "/v1/responses?model=resp-model",
];

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unauthenticated_upgrade_is_refused_before_accept() {
    bounded(async {
        let w = world("rt_unauth", false, |_| {}).await;
        for path in SOCKET_PATHS {
            assert_eq!(
                refused_with(connect(w.addr, path, None).await),
                StatusCode::UNAUTHORIZED,
                "{path}: no credentials"
            );
            assert_eq!(
                refused_with(connect(w.addr, path, Some("sk-not-a-real-key")).await),
                StatusCode::UNAUTHORIZED,
                "{path}: an unknown key"
            );
        }
        assert_eq!(w.site.rig.stub_realtime.connects.load(Ordering::SeqCst), 0);
        assert_eq!(
            operations(&w).await,
            0,
            "a refused upgrade reserved nothing"
        );

        for path in SOCKET_PATHS {
            let mut socket = connect(w.addr, path, Some(w.site.key()))
                .await
                .unwrap_or_else(|error| panic!("{path}: {error}"));
            socket.close(None).await.ok();
        }
        w.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn upgrade_with_oversized_headers_is_refused_before_authentication() {
    bounded(async {
        let w = world("rt_headers", false, |edge| edge.max_handshake_bytes = 2048).await;
        let mut req = format!("ws://{}/v1/realtime?model=realtime", w.addr)
            .into_client_request()
            .unwrap();
        req.headers_mut().insert(
            header::AUTHORIZATION,
            format!("Bearer {}", w.site.key()).parse().unwrap(),
        );
        req.headers_mut()
            .insert("x-padding", "p".repeat(4096).parse().unwrap());
        let status = refused_with(tokio_tungstenite::connect_async(req).await.map(|(s, _)| s));
        assert_eq!(status, StatusCode::REQUEST_HEADER_FIELDS_TOO_LARGE);
        assert_eq!(w.site.rig.stub_realtime.connects.load(Ordering::SeqCst), 0);
        w.site.close().await;
    })
    .await;
}

#[tokio::test]
async fn frame_limit_is_15_mib() {
    assert_eq!(DEFAULT_MAX_FRAME_BYTES, 15 * 1024 * 1024);
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn oversized_frame_closes_1009() {
    bounded(async {
        let w = world("rt_big_frame", false, |edge| {
            edge.max_frame_bytes = 64 * 1024
        })
        .await;
        let mut socket = connect(w.addr, "/v1/realtime?model=realtime", Some(w.site.key()))
            .await
            .unwrap();
        socket
            .send(tungstenite::Message::Text("x".repeat(64 * 1024 + 1).into()))
            .await
            .unwrap();
        let (_, code) = until_close(&mut socket).await;
        assert_eq!(code, Some(CloseCode::Size));

        let mut within = connect(w.addr, "/v1/realtime?model=realtime", Some(w.site.key()))
            .await
            .unwrap();
        within
            .send(tungstenite::Message::Text(
                json!({"type": "input_audio_buffer.commit"})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
        within
            .send(tungstenite::Message::Close(None))
            .await
            .unwrap();
        let (_, code) = until_close(&mut within).await;
        assert_ne!(
            code,
            Some(CloseCode::Size),
            "a frame within the limit is carried"
        );
        w.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn session_limit_sends_error_event_then_close_1008() {
    bounded(async {
        let w = world("rt_limit", false, |edge| {
            edge.session.limits.max_total = Duration::from_millis(400);
        })
        .await;
        let mut socket = connect(w.addr, "/v1/realtime?model=realtime", Some(w.site.key()))
            .await
            .unwrap();
        let (events, code) = until_close(&mut socket).await;
        let error = events.last().expect("an error event came first");
        assert_eq!(error["type"], "error");
        assert_eq!(error["error"]["code"], "session_limit_reached");
        assert_eq!(code, Some(CloseCode::Policy));
        w.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn session_that_cannot_open_is_refused_with_an_event_and_close_1008() {
    bounded(async {
        let w = world("rt_unknown_model", false, |_| {}).await;
        let mut socket = connect(w.addr, "/v1/realtime?model=missing", Some(w.site.key()))
            .await
            .unwrap();
        let (events, code) = until_close(&mut socket).await;
        assert_eq!(events.last().unwrap()["error"]["code"], "model_not_found");
        assert_eq!(code, Some(CloseCode::Policy));
        w.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn vertex_live_route_maps_to_live_adapter() {
    bounded(async {
        let w = world("rt_wires", false, |_| {}).await;
        let stub = &w.site.rig.stub_realtime;

        let mut openai = connect(w.addr, "/v1/realtime?model=realtime", Some(w.site.key()))
            .await
            .unwrap();
        wait_connects(stub, 1).await;
        let setup = stub.frames();
        assert_eq!(setup.len(), 1, "the OpenAI wire sends its session setup");
        assert_eq!(setup[0]["type"], "session.update");
        openai.close(None).await.ok();

        let mut live = connect(w.addr, "/vertex_ai/live?model=realtime", Some(w.site.key()))
            .await
            .unwrap();
        wait_connects(stub, 2).await;
        assert_eq!(
            stub.frames().len(),
            1,
            "the Gemini Live wire sends no setup of its own"
        );
        live.close(None).await.ok();
        w.site.close().await;
    })
    .await;
}

async fn wait_connects(stub: &crate::app::session::StubRealtimeProvider, count: usize) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    while stub.connects.load(Ordering::SeqCst) < count {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the upstream was connected"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

fn post(
    path: &str,
    key: Option<&str>,
    content_type: &str,
    body: &str,
) -> axum::http::Request<Body> {
    let mut req = request("POST", path, key, Body::from(body.to_owned()));
    req.headers_mut()
        .insert(header::CONTENT_TYPE, content_type.parse().unwrap());
    req
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn webrtc_calls_route_closed_unless_group_allows() {
    bounded(async {
        let closed = world("rt_calls_closed", false, |_| {}).await;
        let (status, _, _) = send(
            &closed.site.app,
            post(
                "/v1/realtime/calls?model=realtime",
                Some(closed.site.key()),
                "application/sdp",
                SDP,
            ),
        )
        .await;
        assert!(!status.is_success(), "{status}");
        assert!(closed.site.rig.stub_realtime.helper_calls().is_empty());
        assert_eq!(operations(&closed).await, 0);
        closed.site.close().await;

        let open = world("rt_calls_open", true, |_| {}).await;
        open.site.rig.stub_realtime.set_helper_body("v=0 answer");
        let (status, headers, body) = send(
            &open.site.app,
            post(
                "/v1/realtime/calls?model=realtime",
                Some(open.site.key()),
                "application/sdp",
                SDP,
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
        assert_eq!(headers[header::CONTENT_TYPE], "application/sdp");
        assert_eq!(&body[..], b"v=0 answer");
        let sent = open.site.rig.stub_realtime.helper_calls();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].body, SDP.as_bytes());
        assert_eq!(
            sent[0].query,
            vec![("model".to_owned(), MODEL.to_owned())],
            "the deployment's own model, not the client's name"
        );
        open.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn webrtc_calls_count_requests_and_hold_no_permit() {
    bounded(async {
        let setup = Setup {
            key_policy: Some(LimitPolicy {
                rate: Some(RateLimits {
                    max_concurrency: Some(0),
                    ..RateLimits::default()
                }),
                ..LimitPolicy::default()
            }),
            ..Setup::default()
        };
        let w = world_with_setup("rt_calls_shape", setup, params(true), |_| {}).await;
        let (status, _, body) = send(
            &w.site.app,
            post(
                "/v1/realtime/calls?model=realtime",
                Some(w.site.key()),
                "application/sdp",
                SDP,
            ),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "a call holds no concurrency permit: {}",
            String::from_utf8_lossy(&body)
        );
        w.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn webrtc_calls_requires_auth() {
    bounded(async {
        let w = world("rt_calls_auth", true, |_| {}).await;
        for key in [None, Some("sk-not-a-real-key")] {
            let (status, _, _) = send(
                &w.site.app,
                post(
                    "/v1/realtime/calls?model=realtime",
                    key,
                    "application/sdp",
                    SDP,
                ),
            )
            .await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{key:?}");
        }
        let (status, _, _) = send(
            &w.site.app,
            post(
                "/v1/realtime/calls?model=realtime",
                Some(w.site.key()),
                "text/plain",
                SDP,
            ),
        )
        .await;
        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert!(w.site.rig.stub_realtime.helper_calls().is_empty());
        assert_eq!(operations(&w).await, 0);
        w.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn webrtc_calls_settles_estimated_at_safety_factor() {
    bounded(async {
        let w = world("rt_calls_settle", true, |_| {}).await;
        let (status, _, _) = send(
            &w.site.app,
            post(
                "/v1/realtime/calls?model=realtime",
                Some(w.site.key()),
                "application/sdp",
                SDP,
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let doc = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
        let entry = doc.entry(MODEL).unwrap();
        let mut usage = Usage::estimated();
        usage.audio_in = 60 * 20 * 12 / 10;
        usage.audio_out = u64::from(CAP) * 12 / 10 + 1;
        let expected = apply(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &usage,
            &PricingContext {
                at: jiff::Timestamp::now(),
                explicit_cache: false,
                price_version: PriceVersion {
                    catalog: CatalogVersionId::new(Ulid::new()),
                    overrides: OverridesRevision(0),
                },
            },
        )
        .unwrap()
        .total;
        assert!(expected > Money::ZERO);

        let row = sqlx::query!(
            r#"SELECT state, settlement_basis, settled_amount, evidence
                 FROM billing_operations"#
        )
        .fetch_one(w.site.rig.pg())
        .await
        .unwrap();
        assert_eq!(row.state, "settled");
        assert_eq!(row.settlement_basis.as_deref(), Some("contract_estimated"));
        assert_eq!(row.settled_amount, Some(expected.amount()));
        let evidence = row.evidence.unwrap();
        assert_eq!(evidence["webrtc_call"]["max_call_seconds"], 60);
        assert_eq!(evidence["webrtc_call"]["safety_factor"], "1.2");
        w.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn client_secrets_returned_value_is_not_logged() {
    bounded(async {
        let (logs, _guard) = capture_logs();
        let w = world("rt_secrets", true, |_| {}).await;
        w.site
            .rig
            .stub_realtime
            .set_helper_body(r#"{"value":"ek_secret_value_8f3a","expires_at":1}"#);
        let body = json!({"session": {"type": "realtime", "model": GROUP}}).to_string();
        let (status, headers, answer) = send(
            &w.site.app,
            post(
                "/v1/realtime/client_secrets",
                Some(w.site.key()),
                "application/json",
                &body,
            ),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers[header::CACHE_CONTROL], "no-store");
        assert_eq!(json_of(&answer)["value"], "ek_secret_value_8f3a");

        let sent = w.site.rig.stub_realtime.helper_calls();
        assert_eq!(sent.len(), 1);
        let forwarded: Value = serde_json::from_slice(&sent[0].body).unwrap();
        assert_eq!(
            forwarded["session"]["model"], MODEL,
            "the deployment's own model"
        );
        assert_eq!(
            operations(&w).await,
            1,
            "issuing a key is one billed operation"
        );
        let basis = sqlx::query_scalar!(r#"SELECT settlement_basis FROM billing_operations"#)
            .fetch_one(w.site.rig.pg())
            .await
            .unwrap();
        assert_eq!(basis.as_deref(), Some("contract_estimated"));
        assert!(
            !logs.text().contains("ek_secret_value_8f3a"),
            "the secret reached a log line"
        );
        w.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn helper_bodies_are_judged_as_the_one_document_the_upstream_reads() {
    bounded(async {
        let w = world("rt_helper_bodies", true, |_| {}).await;
        for (path, body) in [
            (
                "/v1/realtime/client_secrets",
                r#"{"session":{"model":"realtime","model":"other"}}"#,
            ),
            (
                "/v1/realtime/client_secrets",
                r#"{"session":{"type":"realtime"}}"#,
            ),
            (
                "/v1/realtime/client_secrets",
                r#"{"session":{"model":"realtime","tools":[{"model":"realtime"},{"model":"other"}]}}"#,
            ),
            ("/v1/realtime/transcription_sessions", "[1]"),
        ] {
            let (status, _, _) = send(
                &w.site.app,
                post(path, Some(w.site.key()), "application/json", body),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path} {body}");
        }
        assert!(w.site.rig.stub_realtime.helper_calls().is_empty());
        w.site.close().await;
    })
    .await;
}

/// User ruling 2026-12-06 (ruling 123): a `client_secrets` or `transcription_sessions` body with a
/// field outside the helper's allowlist (a stored prompt, a hosted tool, an unknown key at any
/// depth) is refused with 400 naming the field before anything is admitted or sent; a body of
/// documented fields goes upstream with only those fields.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn realtime_client_secret_unknown_session_key_is_refused() {
    bounded(async {
        let w = world("rt_helper_allowlist", true, |_| {}).await;
        w.site.rig.stub_realtime.set_helper_body("{}");
        let mcp = json!([{"type": "mcp", "server_label": "x", "server_url": "https://example.com"}]);
        let refused = [
            (SECRET_PATHS[0], json!({"session": {"model": GROUP, "prompt": {"id": "pmpt_1"}}}), "session.prompt"),
            (SECRET_PATHS[0], json!({"session": {"model": GROUP, "tools": mcp}}), "session.tools[0]"),
            (SECRET_PATHS[0], json!({"session": {"model": GROUP, "unknown": 1}}), "session.unknown"),
            (SECRET_PATHS[0], json!({"model": GROUP, "extra": 1}), "extra"),
            (SECRET_PATHS[1], json!({"session": {"model": GROUP},
                "expires_after": {"anchor": "created_at", "seconds": 30, "extra": 1}}), "expires_after.extra"),
            (SECRET_PATHS[2], json!({"model": GROUP, "session": {}}), "session"),
            (SECRET_PATHS[3], json!({"model": GROUP, "tools": []}), "tools"),
        ];
        for (path, body, field) in &refused {
            let (status, _, answer) = send(
                &w.site.app,
                post(path, Some(w.site.key()), "application/json", &body.to_string()),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path} {body}");
            let text = String::from_utf8_lossy(&answer).to_string();
            assert!(text.contains(field), "{path} {body}: {text}");
        }
        assert!(w.site.rig.stub_realtime.helper_calls().is_empty());
        assert_eq!(operations(&w).await, 0);

        let documented = json!({
            "expires_after": {"anchor": "created_at", "seconds": 30},
            "session": {"type": "realtime", "model": GROUP, "instructions": "be brief",
                        "output_modalities": ["audio"],
                        "audio": {"output": {"voice": "marin"}},
                        "tools": [{"type": "function", "name": "f", "parameters": {}}]},
        });
        let (status, _, _) = send(
            &w.site.app,
            post(SECRET_PATHS[0], Some(w.site.key()), "application/json", &documented.to_string()),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let sent = w.site.rig.stub_realtime.helper_calls();
        let forwarded: Value = serde_json::from_slice(&sent[0].body).unwrap();
        let mut expected = documented;
        expected["session"]["model"] = json!(MODEL);
        expected["session"]["max_output_tokens"] = json!(CAP);
        assert_eq!(forwarded, expected, "only the documented fields go upstream");
        w.site.close().await;
    })
    .await;
}

const HELPER_PATHS: [(&str, &str, &str); 6] = [
    (
        "/v1/realtime/client_secrets",
        "application/json",
        r#"{"session":{"model":"realtime"}}"#,
    ),
    (
        "/openai/v1/realtime/client_secrets",
        "application/json",
        r#"{"session":{"model":"realtime"}}"#,
    ),
    (
        "/v1/realtime/transcription_sessions",
        "application/json",
        r#"{"model":"realtime"}"#,
    ),
    (
        "/openai/v1/realtime/transcription_sessions",
        "application/json",
        r#"{"model":"realtime"}"#,
    ),
    ("/v1/realtime/calls?model=realtime", "application/sdp", SDP),
    (
        "/openai/v1/realtime/calls?model=realtime",
        "application/sdp",
        SDP,
    ),
];

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn every_helper_route_needs_auth_and_a_webrtc_allowed_group() {
    bounded(async {
        let closed = world("rt_helpers_closed", false, |_| {}).await;
        for (path, content_type, body) in HELPER_PATHS {
            for key in [None, Some("sk-not-a-real-key")] {
                let (status, _, _) =
                    send(&closed.site.app, post(path, key, content_type, body)).await;
                assert_eq!(status, StatusCode::UNAUTHORIZED, "{path} {key:?}");
            }
            let (status, _, _) = send(
                &closed.site.app,
                post(path, Some(closed.site.key()), content_type, body),
            )
            .await;
            assert!(!status.is_success(), "{path}: closed group, {status}");
        }
        assert!(closed.site.rig.stub_realtime.helper_calls().is_empty());
        assert_eq!(operations(&closed).await, 0);
        closed.site.close().await;

        let open = world("rt_helpers_open", true, |_| {}).await;
        open.site.rig.stub_realtime.set_helper_body("{}");
        for (path, content_type, body) in HELPER_PATHS {
            let (status, _, answer) = send(
                &open.site.app,
                post(path, Some(open.site.key()), content_type, body),
            )
            .await;
            assert_eq!(
                status,
                StatusCode::OK,
                "{path}: {}",
                String::from_utf8_lossy(&answer)
            );
        }
        assert_eq!(
            open.site.rig.stub_realtime.helper_calls().len(),
            HELPER_PATHS.len()
        );
        open.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn responses_socket_frame_with_a_repeated_key_is_refused() {
    bounded(async {
        let w = world("rt_ws_dup", false, |_| {}).await;
        let mut socket = connect(w.addr, "/v1/responses?model=resp-model", Some(w.site.key()))
            .await
            .unwrap();
        socket
            .send(tungstenite::Message::Text(
                r#"{"type":"response.create","model":"resp-model","input":"a","input":"b"}"#.into(),
            ))
            .await
            .unwrap();
        let reply = tokio::time::timeout(Duration::from_secs(20), socket.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let tungstenite::Message::Text(text) = reply else {
            panic!("an error event was expected");
        };
        let event: Value = serde_json::from_str(text.as_str()).unwrap();
        assert_eq!(event["type"], "error");
        assert_eq!(event["error"]["code"], "invalid_request_error");
        assert_eq!(operations(&w).await, 0);
        w.site.close().await;
    })
    .await;
}

const SECRET_PATHS: [&str; 4] = [
    "/v1/realtime/client_secrets",
    "/openai/v1/realtime/client_secrets",
    "/v1/realtime/transcription_sessions",
    "/openai/v1/realtime/transcription_sessions",
];

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn short_lived_key_requests_are_refused_unless_unambiguous_and_bounded() {
    bounded(async {
        let w = world("rt_key_bodies", true, |_| {}).await;
        w.site.rig.stub_realtime.set_helper_body("{}");
        let refused = [
            r#"{"model":"realtime","session":{"model":"other"}}"#,
            r#"{"session":{"model":"realtime","audio":{"input":{"transcription":{"model":"unlisted"}}}}}"#,
            r#"{"input_audio_transcription":{"model":"realtime"},"session":{"model":"other"}}"#,
            r#"{"session":{"model":"realtime","model":"realtime"}}"#,
            r#"{"session":{"model":7}}"#,
        ];
        for path in SECRET_PATHS {
            for body in refused {
                let (status, _, _) = send(
                    &w.site.app,
                    post(path, Some(w.site.key()), "application/json", body),
                )
                .await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{path} {body}");
            }
        }
        assert!(w.site.rig.stub_realtime.helper_calls().is_empty());
        assert_eq!(operations(&w).await, 0);

        // User ruling 2026-12-06 (ruling 97): an output cap above the model's is refused with 400
        // naming the limit, never lowered; nothing is admitted or sent.
        let session = |cap: Value| {
            json!({
                "expires_after": {"anchor": "created_at", "seconds": 60},
                "session": {"model": GROUP, "max_output_tokens": cap,
                            "audio": {"input": {"transcription": {"model": GROUP}}}},
            })
            .to_string()
        };
        for greedy in [json!(1_000_000), json!(CAP + 1), json!("inf")] {
            let (status, _, body) = send(
                &w.site.app,
                post(
                    SECRET_PATHS[0],
                    Some(w.site.key()),
                    "application/json",
                    &session(greedy.clone()),
                ),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{greedy}");
            let text = String::from_utf8_lossy(&body).to_string();
            assert!(text.contains(&CAP.to_string()), "{greedy}: {text}");
        }
        assert!(w.site.rig.stub_realtime.helper_calls().is_empty());
        assert_eq!(operations(&w).await, 0);
        for (path, cap) in [(SECRET_PATHS[0], json!(CAP - 12)), (SECRET_PATHS[1], Value::Null)] {
            let (status, _, _) = send(
                &w.site.app,
                post(path, Some(w.site.key()), "application/json", &session(cap)),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{path}");
        }
        let sent: Vec<Value> = w
            .site
            .rig
            .stub_realtime
            .helper_calls()
            .iter()
            .map(|sent| serde_json::from_slice(&sent.body).unwrap())
            .collect();
        assert_eq!(sent[0]["session"]["max_output_tokens"], CAP - 12, "sent as asked");
        assert_eq!(sent[1]["session"]["max_output_tokens"], CAP, "a null cap is the model's");
        for body in sent {
            assert_eq!(body["expires_after"]["seconds"], 60, "{body}");
            assert_eq!(body["session"]["model"], MODEL);
            assert_eq!(
                body["session"]["audio"]["input"]["transcription"]["model"],
                MODEL
            );
        }
        w.site.close().await;
    })
    .await;
}

/// User ruling 2026-12-06 (ruling 125): a short-lived key asked to outlive the deployment's longest
/// call (60 seconds here) or to live less than the realtime API's 10 seconds is refused with 400
/// naming the range, never shortened or lengthened; nothing is admitted or sent. A key that states
/// no lifetime lives the longest call.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_short_lived_key_outside_the_longest_call_is_refused_not_shortened() {
    bounded(async {
        let w = world("rt_key_lifetime", true, |_| {}).await;
        w.site.rig.stub_realtime.set_helper_body("{}");
        let refused = [
            (SECRET_PATHS[0], json!({"session": {"model": GROUP},
                "expires_after": {"anchor": "created_at", "seconds": 7200}})),
            (SECRET_PATHS[1], json!({"session": {"model": GROUP},
                "expires_after": {"anchor": "created_at", "seconds": 5}})),
            (SECRET_PATHS[0], json!({"session": {"model": GROUP},
                "expires_after": {"anchor": "created_at", "seconds": "61"}})),
            (SECRET_PATHS[2], json!({"model": GROUP,
                "client_secret": {"expires_at": {"anchor": "created_at", "seconds": 600}}})),
        ];
        for (path, body) in &refused {
            let (status, _, answer) = send(
                &w.site.app,
                post(path, Some(w.site.key()), "application/json", &body.to_string()),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path} {body}");
            let text = String::from_utf8_lossy(&answer).to_string();
            assert!(text.contains("from 10 to 60"), "{path} {body}: {text}");
        }
        assert!(w.site.rig.stub_realtime.helper_calls().is_empty());
        assert_eq!(operations(&w).await, 0);
        for body in [
            json!({"session": {"model": GROUP}, "expires_after": {"anchor": "created_at", "seconds": 30}}),
            json!({"session": {"model": GROUP}}),
        ] {
            let (status, _, _) = send(
                &w.site.app,
                post(SECRET_PATHS[0], Some(w.site.key()), "application/json", &body.to_string()),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
        }
        let sent: Vec<Value> = w
            .site
            .rig
            .stub_realtime
            .helper_calls()
            .iter()
            .map(|sent| serde_json::from_slice(&sent.body).unwrap())
            .collect();
        assert_eq!(sent[0]["expires_after"]["seconds"], 30, "sent as asked");
        assert_eq!(sent[1]["expires_after"]["seconds"], 60, "a missing lifetime is the longest call");
        w.site.close().await;
    })
    .await;
}

/// Ruling 132: a transcription session that states no key lifetime gets the longest call (60
/// seconds here) like a client secret, and one it states within the range goes as asked.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_transcription_session_without_a_lifetime_lives_the_longest_call() {
    bounded(async {
        let w = world("rt_transcription_lifetime", true, |_| {}).await;
        w.site.rig.stub_realtime.set_helper_body("{}");
        for body in [
            json!({"model": GROUP}),
            json!({"model": GROUP, "client_secret": {"expires_at": {"seconds": 30}}}),
        ] {
            let (status, _, _) = send(
                &w.site.app,
                post(SECRET_PATHS[2], Some(w.site.key()), "application/json", &body.to_string()),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
        }
        let sent: Vec<Value> = w
            .site
            .rig
            .stub_realtime
            .helper_calls()
            .iter()
            .map(|sent| serde_json::from_slice(&sent.body).unwrap())
            .collect();
        assert_eq!(
            sent[0]["client_secret"]["expires_at"],
            json!({"anchor": "created_at", "seconds": 60})
        );
        assert_eq!(sent[1]["client_secret"]["expires_at"]["seconds"], 30, "sent as asked");
        w.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn key_helpers_without_a_declared_longest_call_fail_closed() {
    bounded(async {
        let uncapped = DeploymentParams {
            webrtc_allowed: true,
            max_call_seconds: None,
            ..params(true)
        };
        let w = world_with("rt_key_uncapped", uncapped, |_| {}).await;
        for (path, content_type, body) in HELPER_PATHS {
            let (status, _, _) = send(
                &w.site.app,
                post(path, Some(w.site.key()), content_type, body),
            )
            .await;
            assert!(!status.is_success(), "{path}: {status}");
        }
        assert!(w.site.rig.stub_realtime.helper_calls().is_empty());
        assert_eq!(operations(&w).await, 0);
        w.site.close().await;
    })
    .await;
}

async fn connect_with_protocols(
    addr: SocketAddr,
    path: &str,
    header_key: Option<&str>,
    protocols: &str,
) -> Result<(Ws, http::HeaderMap), tungstenite::Error> {
    let mut req = format!("ws://{addr}{path}").into_client_request().unwrap();
    req.headers_mut()
        .insert("sec-websocket-protocol", protocols.parse().unwrap());
    if let Some(key) = header_key {
        req.headers_mut().insert(
            header::AUTHORIZATION,
            format!("Bearer {key}").parse().unwrap(),
        );
    }
    tokio_tungstenite::connect_async(req)
        .await
        .map(|(socket, response)| (socket, response.headers().clone()))
}

fn key_protocol(key: &str) -> String {
    format!("realtime, openai-insecure-api-key.{key}, openai-beta.realtime-v1")
}

fn refused_connect(result: Result<(Ws, http::HeaderMap), tungstenite::Error>) -> StatusCode {
    refused_with(result.map(|(socket, _)| socket))
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn websocket_accepts_the_key_in_the_sdk_subprotocol_on_every_route() {
    bounded(async {
        let (logs, _guard) = capture_logs();
        let w = world("rt_subprotocol_key", false, |_| {}).await;
        let key = w.site.key().to_owned();
        for path in SOCKET_PATHS {
            let (mut socket, response) =
                connect_with_protocols(w.addr, path, None, &key_protocol(&key))
                    .await
                    .unwrap_or_else(|error| panic!("{path}: {error}"));
            let chosen = response
                .get("sec-websocket-protocol")
                .map(|value| value.to_str().unwrap().to_owned());
            assert_eq!(chosen.as_deref(), Some("realtime"), "{path}");
            assert!(
                !format!("{response:?}").contains(&key),
                "{path}: the key came back in the handshake response"
            );
            socket.close(None).await.ok();

            let bad =
                connect_with_protocols(w.addr, path, None, &key_protocol("sk-not-a-real-key"))
                    .await;
            assert_eq!(refused_connect(bad), StatusCode::UNAUTHORIZED, "{path}");
            let empty =
                connect_with_protocols(w.addr, path, None, "realtime, openai-insecure-api-key.")
                    .await;
            assert_eq!(
                refused_connect(empty),
                StatusCode::UNAUTHORIZED,
                "{path}: an empty key"
            );
            let other_tokens =
                connect_with_protocols(w.addr, path, None, "realtime, openai-beta.realtime-v1")
                    .await;
            assert_eq!(
                refused_connect(other_tokens),
                StatusCode::UNAUTHORIZED,
                "{path}: no key in any token"
            );
            let mismatch = connect_with_protocols(
                w.addr,
                path,
                None,
                &format!(
                    "realtime, openai-insecure-api-key.{key}, openai-insecure-api-key.sk-other"
                ),
            )
            .await;
            assert_eq!(
                refused_connect(mismatch),
                StatusCode::UNAUTHORIZED,
                "{path}: two different keys"
            );
        }
        assert!(!logs.text().contains(&key), "the key reached a log line");
        w.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn websocket_header_key_wins_over_the_subprotocol_key() {
    bounded(async {
        let w = world("rt_header_wins", false, |_| {}).await;
        let key = w.site.key().to_owned();
        let path = SOCKET_PATHS[0];
        let valid_header =
            connect_with_protocols(w.addr, path, Some(&key), &key_protocol("sk-not-a-real-key"))
                .await;
        assert!(valid_header.is_ok(), "a valid header key is not overridden");
        let bad_header =
            connect_with_protocols(w.addr, path, Some("sk-not-a-real-key"), &key_protocol(&key))
                .await;
        assert_eq!(
            refused_connect(bad_header),
            StatusCode::UNAUTHORIZED,
            "a bad header key is not rescued by the subprotocol"
        );
        let header_only = connect(w.addr, path, Some(&key)).await;
        assert!(header_only.is_ok(), "header-only auth still works");
        w.site.close().await;
    })
    .await;
}

#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn a_native_websocket_with_the_sdk_subprotocols_opens_with_its_key() {
    bounded(async {
        let test = "api_http::realtime_routes::a_native_websocket_with_the_sdk_subprotocols_opens_with_its_key";
        if !litellm_test_suite::sdk::ensure_installed(test).unwrap() {
            return;
        }
        let w = world("rt_sdk_native", false, |_| {}).await;
        let base = url::Url::parse(&format!("http://{}", w.addr)).unwrap();
        let key = litellm_util::secret::SecretValue::new(w.site.key());
        let run = |args: Value| {
            litellm_test_suite::sdk::run_case("realtime_open", &base, &key, &args).unwrap()
        };
        let opened = run(json!({"model": GROUP}));
        assert_eq!(opened["opened"], true, "{opened}");
        assert_eq!(
            opened["protocol"], "realtime",
            "the gateway selects the non-secret subprotocol: {opened}"
        );
        let wrong = run(json!({"model": GROUP, "use_wrong_key": true}));
        assert_eq!(wrong["opened"], false, "{wrong}");
        assert_eq!(w.site.rig.stub_realtime.connects.load(Ordering::SeqCst), 1);
        w.site.close().await;
    })
    .await;
}

fn refusal_text(result: Result<(Ws, http::HeaderMap), tungstenite::Error>) -> String {
    match result {
        Err(tungstenite::Error::Http(response)) => {
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
            format!(
                "{:?} {}",
                response.headers(),
                String::from_utf8_lossy(response.body().as_deref().unwrap_or_default())
            )
        }
        Err(other) => panic!("the handshake failed in another way: {other}"),
        Ok(_) => panic!("the connection was accepted"),
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn websocket_never_echoes_a_presented_key_in_a_response_a_span_or_a_log_line() {
    bounded(async {
        let (traces, _guard) = capture_traces();
        let w = world("rt_key_never_echoed", false, |_| {}).await;
        let key = w.site.key().to_owned();
        let bad = "sk-bad-presented-key-4711";
        for path in SOCKET_PATHS {
            let (mut socket, response) = connect_with_protocols(
                w.addr,
                path,
                None,
                &format!("openai-insecure-api-key.{key}, realtime"),
            )
            .await
            .unwrap_or_else(|error| panic!("{path}: {error}"));
            assert_eq!(
                response
                    .get("sec-websocket-protocol")
                    .map(|value| value.to_str().unwrap()),
                Some("realtime"),
                "{path}: a key-bearing token is never the selected subprotocol"
            );
            assert!(!format!("{response:?}").contains(&key), "{path}");
            socket.close(None).await.ok();

            let refusals = [
                connect_with_protocols(w.addr, path, None, &key_protocol(bad)).await,
                connect_with_protocols(
                    w.addr,
                    path,
                    None,
                    &format!("openai-insecure-api-key.{key}, openai-insecure-api-key.{bad}"),
                )
                .await,
                connect_with_protocols(w.addr, path, Some(bad), &key_protocol(&key)).await,
                connect_with_protocols(w.addr, path, Some(bad), &key_protocol(bad)).await,
            ];
            for refused in refusals {
                let text = refusal_text(refused);
                assert!(
                    !text.contains(bad) && !text.contains(&key),
                    "{path}: a refusal carried a presented key: {text}"
                );
            }
        }
        let text = traces.text();
        assert!(
            !text.is_empty(),
            "the capture saw nothing, so the check below proves nothing"
        );
        for secret in [bad, key.as_str()] {
            assert!(
                !text.contains(secret),
                "a presented key reached a span field or a log line"
            );
        }
        w.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn websocket_session_logs_one_record_on_close() {
    use super::request_log_mw::{Recorder, hook, records};
    use litellm_domain::request_log::{Outcome, Surface};
    bounded(async {
        let sink = Arc::new(Recorder::default());
        let w = world_logged(
            "rt_log_close",
            Setup::default(),
            params(false),
            |_| {},
            Some(hook(sink.clone(), 20)),
        )
        .await;
        let mut socket = connect(w.addr, "/v1/realtime?model=realtime", Some(w.site.key()))
            .await
            .unwrap();
        socket
            .send(tungstenite::Message::Text(
                json!({"type": "input_audio_buffer.commit"})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(
            sink.0.lock().unwrap().is_empty(),
            "nothing is recorded while the socket is open"
        );
        socket
            .send(tungstenite::Message::Close(None))
            .await
            .unwrap();
        until_close(&mut socket).await;
        let seen = records(&sink, 1).await;
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(
            sink.0.lock().unwrap().len(),
            1,
            "one record for the session"
        );
        let record = &seen[0];
        assert_eq!(record.surface, Surface::Realtime);
        assert_eq!(record.outcome, Outcome::Success);
        assert!(record.key_id.is_some() && record.org_id.is_some() && record.team_id.is_some());
        assert!(record.ended_at >= record.started_at);
        w.site.close().await;
    })
    .await;
}
