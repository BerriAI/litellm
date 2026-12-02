//! The Claude Code gateway surface (plan P9 Task 53, design §8.23.12): the 410 of the OTLP ingest
//! routes, the authenticated 200-discard sinks with their body cap, and the aliases that hand a
//! request to the canonical router.

use std::collections::BTreeSet;
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::http::StatusCode;
use axum::routing::{get, post};
use futures_util::stream;
use litellm_api_http::claude_code_gateway::{TelemetryApi, alias_router, telemetry_router};
use litellm_api_http::client_ip::TrustedProxies;
use litellm_domain::admission::models::ModelGroupKind;
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::json;
use tower::ServiceExt;

use super::agents_list_routes::ViaServices;
use super::inference::{Site, header_of, json_of, post_json, request, with_headers};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::app::inference::rig::{STUB_COUNT, closed_base};
use crate::support::bounded;

const CAP: usize = 4096;

/// The routers the server assembles: the telemetry sinks, the aliases and the canonical routes.
fn gateway(site: &Site) -> Router {
    let canonical = site.app.clone();
    telemetry_router(TelemetryApi {
        auth: Arc::new(ViaServices(site.rig.services())),
        trusted_proxies: TrustedProxies {
            cidrs: Vec::new(),
            xff_hops: 1,
        },
        identity_header_names: Vec::new(),
        webhook_header_names: Vec::new(),
        max_body_bytes: CAP,
    })
    .merge(alias_router(&canonical))
    .merge(canonical)
}

/// A body that never ends; `pulled` counts the chunks the reader took.
fn endless_chunks(chunk: usize, pulled: &Arc<AtomicUsize>) -> Body {
    let pulled = Arc::clone(pulled);
    let payload = Bytes::from(vec![b'x'; chunk]);
    Body::from_stream(stream::iter(std::iter::repeat_with(move || {
        pulled.fetch_add(1, Ordering::SeqCst);
        Ok::<_, Infallible>(payload.clone())
    })))
}

fn model_ids(body: &Bytes) -> BTreeSet<String> {
    json_of(body)["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|model| model["id"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn traces_and_logs_ingest_return_410() {
    bounded(async {
        let site = Site::open("http_cc_gateway_410", Setup::default(), 100).await;
        let app = gateway(&site);
        for path in ["/v1/traces", "/v1/logs"] {
            for key in [None, Some(site.key())] {
                let (status, headers, body) =
                    send(&app, request("POST", path, key, Body::from("{}"))).await;
                assert_eq!(status, StatusCode::GONE, "{path}");
                assert_eq!(json_of(&body)["error"]["code"], "telemetry_ingest_removed");
                assert_eq!(header_of(&headers, "cache-control"), "no-store");
            }
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claude_code_gateway_telemetry_posts_are_200_discard_with_a_valid_key_and_401_without() {
    bounded(async {
        let site = Site::open("http_cc_gateway_sink", Setup::default(), 100).await;
        let app = gateway(&site);
        for name in ["traces", "logs", "metrics"] {
            let path = format!("/claude_code_gateway/v1/{name}");
            let (status, _, _) = send(&app, request("POST", &path, None, Body::from("{}"))).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
            let (status, _, _) = send(
                &app,
                request("POST", &path, Some("sk-not-a-key"), Body::from("{}")),
            )
            .await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
            let (status, _, body) = send(
                &app,
                request("POST", &path, Some(site.key()), Body::from(vec![0u8; CAP])),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{path}");
            assert_eq!(json_of(&body), json!({}));
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn telemetry_body_over_the_cap_is_413_and_never_buffered_beyond_the_cap() {
    bounded(async {
        let site = Site::open("http_cc_gateway_cap", Setup::default(), 100).await;
        let app = gateway(&site);
        let path = "/claude_code_gateway/v1/logs";

        let over = Body::from(vec![0u8; CAP + 1]);
        let (status, _, body) = send(&app, request("POST", path, Some(site.key()), over)).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(json_of(&body)["error"]["type"], "invalid_request_error");

        let declared = with_headers(
            request("POST", path, Some(site.key()), Body::empty()),
            &[("content-length", &(CAP + 1).to_string())],
        );
        let (status, _, _) = send(&app, declared).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "declared length");

        let pulled = Arc::new(AtomicUsize::new(0));
        let endless = endless_chunks(1024, &pulled);
        let (status, _, _) = send(&app, request("POST", path, Some(site.key()), endless)).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "endless body");
        let taken = pulled.load(Ordering::SeqCst);
        assert!(
            taken <= CAP / 1024 + 2,
            "{taken} chunks of 1 KiB were read for a cap of {CAP} bytes"
        );

        let unread = Arc::new(AtomicUsize::new(0));
        let endless = endless_chunks(1024, &unread);
        let (status, _, _) = send(&app, request("POST", path, None, endless)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(
            unread.load(Ordering::SeqCst),
            0,
            "the body is not read before authentication"
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn gateway_aliases_use_the_same_auth_admission_and_billing_as_the_canonical_routes() {
    bounded(async {
        let mut site = Site::open("http_cc_gateway_alias", Setup::default(), 100).await;
        let native = site
            .rig
            .group("native", ModelGroupKind::Exact, GroupPolicy::default())
            .await;
        site.rig
            .deployment(native, STUB_COUNT, closed_base(), "claude-x")
            .await;
        site.rig.publish().await;
        let app = gateway(&site);
        let key = site.key();

        let body = json!({"model": "native", "messages": [{"role": "user", "content": "hello"}]});
        for (alias, canonical) in [
            (
                "/claude_code_gateway/v1/messages/count_tokens",
                "/v1/messages/count_tokens",
            ),
            ("/claude_code_gateway/v1/messages", "/v1/messages"),
        ] {
            for presented in [None, Some("sk-not-a-key"), Some(key)] {
                let (a_status, _, a_body) = send(&app, post_json(alias, presented, &body)).await;
                let (c_status, _, c_body) =
                    send(&app, post_json(canonical, presented, &body)).await;
                assert_eq!(a_status, c_status, "{alias} with key {presented:?}");
                if presented.is_none() || presented == Some("sk-not-a-key") {
                    assert_eq!(a_status, StatusCode::UNAUTHORIZED, "{alias}");
                }
                if alias.ends_with("count_tokens") && presented == Some(key) {
                    assert_eq!(a_status, StatusCode::OK);
                    assert_eq!(json_of(&a_body)["input_tokens"], 42);
                    assert_eq!(json_of(&c_body)["input_tokens"], 42);
                }
            }
            let (status, _, _) = send(&app, post_json(alias, Some(key), &json!({}))).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{alias}: an empty body");
        }

        let models =
            |path: &str, presented: Option<&str>| request("GET", path, presented, Body::empty());
        let (status, _, listed) =
            send(&app, models("/claude_code_gateway/v1/models", Some(key))).await;
        let (canonical_status, _, canonical_listed) =
            send(&app, models("/v1/models", Some(key))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(status, canonical_status);
        assert!(model_ids(&listed).contains("native"));
        assert_eq!(model_ids(&listed), model_ids(&canonical_listed));
        let (status, _, _) = send(&app, models("/claude_code_gateway/v1/models", None)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);

        site.close().await;
    })
    .await;
}

fn canonical_stub() -> Router {
    Router::new()
        .route(
            "/.well-known/oauth-authorization-server",
            get(|| async { "metadata" }),
        )
        .route("/oauth/device_authorization", post(|| async { "device" }))
        .route("/token", post(|| async { "token" }))
        .route("/revoke", post(|| async { "revoke" }))
        .route(
            "/v1/models",
            get(|request: axum::extract::Request| async move {
                request.uri().query().unwrap_or("no-query").to_owned()
            }),
        )
}

async fn text(app: &Router, method: &str, path: &str) -> (StatusCode, String) {
    let request = axum::http::Request::builder()
        .method(method)
        .uri(path)
        .body(Body::empty())
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

#[tokio::test]
async fn oauth_aliases_reach_the_canonical_authorization_server_and_issue_nothing_themselves() {
    let canonical = canonical_stub();
    let app = alias_router(&canonical).merge(canonical);
    for (method, alias, answer) in [
        (
            "GET",
            "/claude_code_gateway/.well-known/oauth-authorization-server",
            "metadata",
        ),
        (
            "POST",
            "/claude_code_gateway/oauth/device_authorization",
            "device",
        ),
        ("POST", "/claude_code_gateway/oauth/token", "token"),
        ("POST", "/claude_code_gateway/oauth/revoke", "revoke"),
        ("GET", "/claude_code_gateway/v1/models", "no-query"),
        ("GET", "/claude_code_gateway/v1/models?a=1", "a=1"),
    ] {
        let (status, body) = text(&app, method, alias).await;
        assert_eq!(status, StatusCode::OK, "{alias}");
        assert_eq!(body, answer, "{alias} is answered by the canonical handler");
    }
    let (status, _) = text(&app, "GET", "/claude_code_gateway/oauth/token").await;
    assert_eq!(
        status,
        StatusCode::METHOD_NOT_ALLOWED,
        "an alias keeps its method"
    );
}

#[tokio::test]
async fn managed_settings_route_and_unlisted_aliases_are_not_registered() {
    let canonical = canonical_stub();
    let app = alias_router(&canonical).merge(canonical);
    for (method, path) in [
        ("GET", "/claude_code_gateway/managed/settings"),
        ("POST", "/claude_code_gateway/managed/settings"),
        ("POST", "/claude_code_gateway/token"),
        ("POST", "/claude_code_gateway/revoke"),
        ("GET", "/claude_code_gateway/v1/models/alpha"),
        ("POST", "/claude_code_gateway/v1/chat/completions"),
    ] {
        let (status, _) = text(&app, method, path).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{method} {path}");
    }
}
