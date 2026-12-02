//! `/v1/traces*` over HTTP (plan P9 Task 53b, design §8.23.13): authentication through the real
//! authenticator of the pipeline rig, the real trace service over real PostgreSQL, and what the
//! replies show: scoped traces, no bodies, 404 for a trace outside the scope, 501 for the query
//! language and for an instance without a request log.

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::StatusCode;
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::inference::traces::{TracesApi, router};
use litellm_app::SystemClock;
use litellm_app::platform::traces::{
    NotConfiguredTraceRepo, TraceConfig, TraceFlows, TraceService,
};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::traces::PgTraceRepo;
use serde_json::{Value, json};
use ulid::Ulid;

use super::agents_list_routes::ViaServices;
use super::inference::{Site, request};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

const BODY_CANARY: &str = "canary-trace-body-3f9a";
const CONFIG: TraceConfig = TraceConfig {
    retention_days: 30,
    max_spans: 100,
};

fn app<S: TraceFlows>(site: &Site, service: S) -> Router {
    router(TracesApi {
        auth: Arc::new(ViaServices(site.rig.services())),
        service: Arc::new(service),
        trusted_proxies: TrustedProxies {
            cidrs: Vec::new(),
            xff_hops: 1,
        },
        identity_header_names: Vec::new(),
        webhook_header_names: Vec::new(),
    })
}

async fn get(app: &Router, method: &str, path: &str, key: &str) -> (StatusCode, Value) {
    let (status, headers, bytes) = send(app, request(method, path, Some(key), Body::empty())).await;
    assert_eq!(headers["cache-control"], "no-store", "{method} {path}");
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

async fn seed(site: &Site, trace: &str, key: Option<ulid::Ulid>, outcome: &str) -> String {
    let id = format!("req_{}", Ulid::new());
    let pool = site.rig.pg();
    sqlx::query!(
        "INSERT INTO request_logs (request_id, started_at, surface, route_family, outcome, http_status,
                                   key_id, trace_id, duration_ms, error_code)
         VALUES ($1, now(), 'inference', 'chat', $2, 200, $3, $4, 9,
                 CASE WHEN $2 = 'success' THEN NULL ELSE 'upstream_failed' END)",
        id,
        outcome,
        key.map(to_uuid),
        trace
    )
    .execute(pool)
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO request_log_bodies (started_at, request_id, team_id, dek_id, request_body, response_body, truncated)
         SELECT started_at, request_id, gen_random_uuid(), 'team', $2, $2, false FROM request_logs WHERE request_id = $1",
        id,
        BODY_CANARY.as_bytes()
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn trace_routes_are_authenticated_scoped_and_carry_no_body() {
    bounded(async {
        let site = Site::open("http_traces", Setup::default(), 100).await;
        let svc = TraceService::new(
            PgTraceRepo::new(site.rig.pools(), Duration::from_secs(10)),
            SystemClock,
            CONFIG,
        );
        let app = app(&site, svc);
        let key = site.key().to_owned();
        let own_key = site.rig.stack.key.key.ulid();

        for (method, path) in [
            ("GET", "/v1/traces"),
            ("GET", "/v1/traces/agents"),
            ("GET", "/v1/traces/t"),
            ("GET", "/v1/traces/t/spans/s"),
            ("GET", "/v1/traces/t/spans/s/error"),
            ("POST", "/v1/traces/query"),
            ("GET", "/v1/traces/query/help"),
        ] {
            let (status, _, _) = send(&app, request(method, path, None, Body::empty())).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {path}");
        }

        let ok_span = seed(&site, "trace-own", Some(own_key), "success").await;
        let bad_span = seed(&site, "trace-own", Some(own_key), "upstream_error").await;
        seed(&site, "trace-foreign", Some(Ulid::new()), "success").await;

        let (status, list) = get(&app, "GET", "/v1/traces", &key).await;
        assert_eq!(status, StatusCode::OK, "{list}");
        let ids: Vec<&str> = list["traces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["trace_id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, ["trace-own"]);
        assert_eq!(list["traces"][0]["spans"], 2);
        assert_eq!(list["traces"][0]["errors"], 1);

        let (status, trace) = get(&app, "GET", "/v1/traces/trace-own", &key).await;
        assert_eq!(status, StatusCode::OK, "{trace}");
        assert_eq!(trace["spans"].as_array().unwrap().len(), 2);
        let text = trace.to_string();
        assert!(!text.contains(BODY_CANARY), "{text}");
        for field in ["request_body", "response_body", "body"] {
            assert!(trace["spans"][0].get(field).is_none(), "{field}");
        }

        let (status, _) = get(&app, "GET", "/v1/traces/trace-foreign", &key).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, one) = get(
            &app,
            "GET",
            &format!("/v1/traces/trace-own/spans/{ok_span}"),
            &key,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{one}");
        assert_eq!(one["span_id"], ok_span);
        let (status, err) = get(
            &app,
            "GET",
            &format!("/v1/traces/trace-own/spans/{bad_span}/error"),
            &key,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{err}");
        assert_eq!(err["error_code"], "upstream_failed");
        let (status, _) = get(
            &app,
            "GET",
            &format!("/v1/traces/trace-own/spans/{ok_span}/error"),
            &key,
        )
        .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "a span that succeeded has no error"
        );

        let (status, bad_page) = get(&app, "GET", "/v1/traces?limit=0", &key).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(bad_page["error"]["code"], "invalid_page");
        let (status, twice) = get(&app, "GET", "/v1/traces?limit=1&limit=2", &key).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(twice["error"]["code"], "invalid_query");

        for (method, path) in [
            ("POST", "/v1/traces/query"),
            ("GET", "/v1/traces/query/help"),
        ] {
            let (status, body) = get(&app, method, path, &key).await;
            assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{path}");
            assert_eq!(body["error"]["code"], "query_language_not_defined");
        }
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_instance_without_a_request_log_answers_501_traces_not_configured() {
    bounded(async {
        let site = Site::open("http_traces_unconfigured", Setup::default(), 100).await;
        let app = app(
            &site,
            TraceService::new(NotConfiguredTraceRepo, SystemClock, CONFIG),
        );
        let key = site.key().to_owned();
        for path in ["/v1/traces", "/v1/traces/agents", "/v1/traces/t"] {
            let (status, body) = get(&app, "GET", path, &key).await;
            assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{path}");
            assert_eq!(body["error"]["code"], "traces_not_configured");
        }
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn trace_intake_routes_answer_410_and_the_claude_code_intake_discards_after_authentication() {
    bounded(async {
        let site = Site::open("http_trace_intake", Setup::default(), 100).await;
        let app = app(
            &site,
            TraceService::new(NotConfiguredTraceRepo, SystemClock, CONFIG),
        );
        let key = site.key().to_owned();
        let body = || Body::from(r#"{"resourceSpans":[]}"#);

        for path in ["/v1/traces", "/v1/logs"] {
            for presented in [None, Some("sk-not-a-key")] {
                let (status, _, _) = send(&app, request("POST", path, presented, body())).await;
                assert_eq!(status, StatusCode::UNAUTHORIZED, "{path} {presented:?}");
            }
            let (status, headers, bytes) =
                send(&app, request("POST", path, Some(&key), body())).await;
            assert_eq!(status, StatusCode::GONE, "{path}");
            assert_eq!(headers["cache-control"], "no-store", "{path}");
            let answer: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(answer["error"]["code"], "traces_not_stored", "{path}");
        }

        for path in [
            "/claude_code_gateway/v1/traces",
            "/claude_code_gateway/v1/logs",
            "/claude_code_gateway/v1/metrics",
        ] {
            for presented in [None, Some("sk-not-a-key")] {
                let (status, _, _) = send(&app, request("POST", path, presented, body())).await;
                assert_eq!(status, StatusCode::UNAUTHORIZED, "{path} {presented:?}");
            }
            let (status, _, _) = send(&app, request("POST", path, Some(&key), body())).await;
            assert_eq!(status, StatusCode::OK, "{path}");

            let at_limit = Body::from(vec![b'x'; 4 * 1024 * 1024]);
            let (status, _, _) = send(&app, request("POST", path, Some(&key), at_limit)).await;
            assert_eq!(status, StatusCode::OK, "{path}: a body of exactly 4 MiB");
            let over = Body::from(vec![b'x'; 4 * 1024 * 1024 + 1]);
            let (status, _, _) = send(&app, request("POST", path, Some(&key), over)).await;
            assert_eq!(
                status,
                StatusCode::PAYLOAD_TOO_LARGE,
                "{path}: one byte over"
            );
        }
        site.close().await;
    })
    .await;
}
