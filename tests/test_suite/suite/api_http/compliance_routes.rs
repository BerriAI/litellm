//! `POST /compliance/eu-ai-act` and `POST /compliance/gdpr` over HTTP (design §8.23.22): any caller
//! that holds a valid key is served, the report is the pure function of the body (the router holds
//! no store, so nothing is read), and malformed bodies are refused.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::StatusCode;
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::inference::compliance::{ComplianceApi, router};
use serde_json::{Value, json};

use super::agents_list_routes::ViaServices;
use super::inference::{Site, request};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

fn app(site: &Site) -> Router {
    router(ComplianceApi {
        auth: Arc::new(ViaServices(site.rig.services())),
        trusted_proxies: TrustedProxies {
            cidrs: Vec::new(),
            xff_hops: 1,
        },
        identity_header_names: Vec::new(),
        webhook_header_names: Vec::new(),
    })
}

async fn post(app: &Router, path: &str, key: Option<&str>, body: Body) -> (StatusCode, Value) {
    let (status, headers, bytes) = send(app, request("POST", path, key, body)).await;
    assert_eq!(headers["cache-control"], "no-store", "{path}");
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

fn details(report: &Value) -> Vec<&str> {
    report["checks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|check| check["detail"].as_str().unwrap())
        .collect()
}

fn sample() -> Value {
    json!({
        "request_id": "req-1",
        "user_id": "user-1",
        "model": "gpt-4o",
        "timestamp": "2026-12-01T10:00:00Z",
        "guardrail_information": [
            {"guardrail_name": "pii", "guardrail_mode": "pre_call", "guardrail_status": "success"},
            {"guardrail_name": "tox", "guardrail_mode": "post_call", "guardrail_status": "success"},
            {"guardrail_name": "off", "guardrail_mode": "pre_call", "guardrail_status": "not_run"}
        ]
    })
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn both_checks_answer_any_key_with_the_rules_of_the_reference() {
    bounded(async {
        let site = Site::open("http_compliance_checks", Setup::default(), 100).await;
        let app = app(&site);
        let key = site.key().to_owned();
        for path in ["/compliance/eu-ai-act", "/compliance/gdpr"] {
            let (status, _) = post(&app, path, None, Body::empty()).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
        }

        let body = || Body::from(sample().to_string());
        let (status, eu) = post(&app, "/compliance/eu-ai-act", Some(&key), body()).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(eu["regulation"], "EU AI Act");
        assert_eq!(eu["compliant"], true);
        assert_eq!(
            details(&eu),
            [
                "2 guardrail(s) applied",
                "1 pre-call guardrail(s) screened content",
                "All required audit fields present"
            ]
        );
        assert_eq!(eu["checks"][2]["article"], "Art. 12");

        let (status, gdpr) = post(&app, "/compliance/gdpr", Some(&key), body()).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(gdpr["regulation"], "GDPR");
        assert_eq!(gdpr["compliant"], true);
        assert_eq!(gdpr["checks"][1]["article"], "Art. 5(1)(c)");
        assert_eq!(gdpr["checks"][2]["article"], "Art. 30");
        assert_eq!(
            details(&gdpr),
            [
                "1 pre-call guardrail(s) protect data",
                "No sensitive data detected",
                "All required audit fields present"
            ]
        );

        let minimal = json!({"request_id": "req-2"}).to_string();
        let (status, bare) = post(
            &app,
            "/compliance/eu-ai-act",
            Some(&key),
            Body::from(minimal),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(bare["compliant"], false);
        assert_eq!(
            details(&bare),
            [
                "No guardrails applied",
                "No pre-call screening applied",
                "Missing: user_id, model, timestamp, guardrail_results"
            ]
        );
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_mode_shapes_and_the_dead_statuses_follow_the_reference() {
    bounded(async {
        let site = Site::open("http_compliance_modes", Setup::default(), 100).await;
        let app = app(&site);
        let key = site.key().to_owned();
        let check = |records: Value| {
            let body = json!({"request_id": "r", "guardrail_information": records});
            Body::from(body.to_string())
        };
        // No mode at all counts as pre_call; a dead status `blocked` is an intervention.
        let (_, report) = post(
            &app,
            "/compliance/gdpr",
            Some(&key),
            check(json!([{"guardrail_status": "blocked"}])),
        )
        .await;
        assert_eq!(
            report["checks"][1]["detail"],
            "Guardrail intervened to protect sensitive data"
        );
        // A list over two modes, a `{default}` missing, a tag branch in another mode and a value
        // of another type guarantee nothing.
        for mode in [
            json!(["pre_call", "post_call"]),
            json!({"tags": {"a": "pre_call"}}),
            json!({"default": "pre_call", "tags": {"a": "post_call"}}),
            json!(5),
        ] {
            let (_, report) = post(
                &app,
                "/compliance/gdpr",
                Some(&key),
                check(json!([{"guardrail_mode": mode, "guardrail_status": "success"}])),
            )
            .await;
            assert_eq!(
                report["checks"][0]["detail"], "No pre-call data protection applied",
                "{mode}"
            );
        }
        let (_, report) = post(
            &app,
            "/compliance/gdpr",
            Some(&key),
            check(json!([{
                "guardrail_mode": {"default": ["pre_call"], "tags": {"a": "pre_call"}},
                "guardrail_status": "guardrail_flagged"
            }])),
        )
        .await;
        assert_eq!(report["checks"][0]["passed"], true);
        assert_eq!(report["checks"][1]["passed"], false);
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn malformed_and_oversized_bodies_are_refused() {
    bounded(async {
        let site = Site::open("http_compliance_bodies", Setup::default(), 100).await;
        let app = app(&site);
        let key = site.key().to_owned();
        for body in [
            "not json".to_owned(),
            json!({}).to_string(),
            json!({"request_id": 7}).to_string(),
            json!({"request_id": "r", "guardrail_information": ["text"]}).to_string(),
            json!({"request_id": "r", "guardrail_information": {"a": 1}}).to_string(),
        ] {
            let (status, refused) = post(
                &app,
                "/compliance/gdpr",
                Some(&key),
                Body::from(body.clone()),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(refused["error"]["code"], "invalid_body");
        }
        let big = json!({"request_id": "r", "model": "m".repeat(1024 * 1024)}).to_string();
        let (status, refused) =
            post(&app, "/compliance/eu-ai-act", Some(&key), Body::from(big)).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(refused["error"]["code"], "compliance_body_too_large");
        site.close().await;
    })
    .await;
}
