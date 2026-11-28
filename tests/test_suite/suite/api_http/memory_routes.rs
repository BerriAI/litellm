//! `/v1/memory` over HTTP (plan P9 Task 18, design §8.23.5): authentication through the real
//! authenticator of the pipeline rig, the real memory service over real PostgreSQL, request
//! parsing, and what the replies show.

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::StatusCode;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::memory::{MemoryApi, router};
use litellm_app::UlidGen;
use litellm_app::platform::memory::MemoryService;
use litellm_app::secrets::TeamSealer;
use litellm_infra_postgres::memories::PgMemoryRepo;
use litellm_infra_postgres::team_deks::PgTeamDekRepo;
use litellm_infra_secrets::KeyRing;
use litellm_ports::secrets::KekId;
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serde_json::{Value, json};

use super::agents_list_routes::ViaServices;
use super::inference::{Site, request};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

const CANARY: &str = "canary-memory-http-9b40";

fn app(site: &Site) -> Router {
    let mut material = [0u8; 32];
    OsRng.fill_bytes(&mut material);
    let ring = KeyRing::from_material(
        KekId("responses-kek".to_owned()),
        SecretValue::new(STANDARD.encode(material)),
    )
    .unwrap();
    let sealer = TeamSealer::new(
        ring,
        PgTeamDekRepo::new(site.rig.pools()),
        site.rig.services().snapshot.clone(),
        Duration::from_secs(60),
        16,
    );
    router(MemoryApi {
        auth: Arc::new(ViaServices(site.rig.services())),
        service: Arc::new(MemoryService::new(
            PgMemoryRepo::new(site.rig.pools()),
            sealer,
            UlidGen,
        )),
        trusted_proxies: TrustedProxies {
            cidrs: Vec::new(),
            xff_hops: 1,
        },
        identity_header_names: Vec::new(),
        webhook_header_names: Vec::new(),
    })
}

fn json_request(
    method: &str,
    path: &str,
    key: Option<&str>,
    body: &Value,
) -> axum::http::Request<Body> {
    request(method, path, key, Body::from(body.to_string()))
}

async fn call(
    app: &Router,
    method: &str,
    path: &str,
    key: &str,
    body: Option<&Value>,
) -> (StatusCode, Value) {
    let req = match body {
        Some(body) => json_request(method, path, Some(key), body),
        None => request(method, path, Some(key), Body::empty()),
    };
    let (status, headers, bytes) = send(app, req).await;
    assert_eq!(headers["cache-control"], "no-store", "{method} {path}");
    let parsed = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, parsed)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn memory_is_created_read_listed_changed_and_deleted_over_http() {
    bounded(async {
        let site = Site::open("http_memory_crud", Setup::default(), 100).await;
        let app = app(&site);
        let key = site.key().to_owned();

        for (method, path) in [
            ("POST", "/v1/memory"),
            ("GET", "/v1/memory"),
            ("GET", "/v1/memory/a"),
            ("PUT", "/v1/memory/a"),
            ("DELETE", "/v1/memory/a"),
        ] {
            let (status, _, _) = send(&app, request(method, path, None, Body::empty())).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {path}");
        }

        let (status, created) = call(
            &app,
            "POST",
            "/v1/memory",
            &key,
            Some(&json!({"key": "notes/one", "value": CANARY, "metadata": {"a": 1}})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{created}");
        for field in [
            "memory_id",
            "key",
            "value",
            "metadata",
            "user_id",
            "team_id",
            "created_at",
            "created_by",
            "updated_at",
        ] {
            assert!(created.get(field).is_some(), "{field}");
        }
        assert_eq!(created["value"], CANARY);
        assert_eq!(created["metadata"], json!({"a": 1}));
        let id = created["memory_id"].as_str().unwrap().to_owned();

        let (status, taken) = call(
            &app,
            "POST",
            "/v1/memory",
            &key,
            Some(&json!({"key": "notes/one", "value": "other"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(taken["error"]["code"], "memory_key_taken");
        let text = taken.to_string();
        assert!(
            !text.contains("notes/one") && !text.contains(CANARY),
            "{text}"
        );

        let (status, read) = call(&app, "GET", "/v1/memory/notes/one", &key, None).await;
        assert_eq!(
            (status, read["value"].clone()),
            (StatusCode::OK, json!(CANARY))
        );
        let (status, _) = call(&app, "GET", "/v1/memory/missing", &key, None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let (status, spaced) = call(
            &app,
            "PUT",
            "/v1/memory/my%20note",
            &key,
            Some(&json!({"value": "x"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(spaced["key"], "my note");

        let (status, changed) = call(
            &app,
            "PUT",
            "/v1/memory/notes/one",
            &key,
            Some(&json!({"value": "v2"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(changed["memory_id"], id.as_str());
        assert_eq!(
            (&changed["value"], &changed["metadata"]),
            (&json!("v2"), &json!({"a": 1}))
        );
        let (_, cleared) = call(
            &app,
            "PUT",
            "/v1/memory/notes/one",
            &key,
            Some(&json!({"metadata": null})),
        )
        .await;
        assert_eq!(
            (&cleared["value"], &cleared["metadata"]),
            (&json!("v2"), &Value::Null)
        );
        for (path, body, code) in [
            ("/v1/memory/notes/one", json!({}), "empty_update"),
            ("/v1/memory/fresh", json!({"metadata": {}}), "missing_value"),
        ] {
            let (status, refused) = call(&app, "PUT", path, &key, Some(&body)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path}");
            assert_eq!(refused["error"]["code"], code);
        }

        let (status, listed) = call(&app, "GET", "/v1/memory?key_prefix=notes", &key, None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(listed["total"], 1);
        assert_eq!(listed["memories"][0]["key"], "notes/one");
        let (_, by_id) = call(&app, "GET", &format!("/v1/memory?search={id}"), &key, None).await;
        assert_eq!(by_id["memories"][0]["key"], "notes/one");
        let (_, exact) = call(&app, "GET", "/v1/memory?key=my%20note", &key, None).await;
        assert_eq!(exact["total"], 1);
        let (_, everything) = call(&app, "GET", "/v1/memory", &key, None).await;
        assert_eq!(everything["total"], 2);
        let (_, paged) = call(&app, "GET", "/v1/memory?page=2&page_size=1", &key, None).await;
        assert_eq!(
            (
                paged["total"].clone(),
                paged["memories"].as_array().map(Vec::len)
            ),
            (json!(2), Some(1))
        );
        for query in [
            "page_size=501",
            "page_size=0",
            "page=0",
            "page_size=abc",
            "page=1&page=2",
            "search=a&search=b",
        ] {
            let (status, refused) =
                call(&app, "GET", &format!("/v1/memory?{query}"), &key, None).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{query}");
            assert!(refused["error"]["code"].is_string());
        }

        let (status, deleted) = call(&app, "DELETE", "/v1/memory/notes/one", &key, None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(deleted, json!({"key": "notes/one", "deleted": true}));
        let (status, _) = call(&app, "GET", "/v1/memory/notes/one", &key, None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _) = call(&app, "DELETE", "/v1/memory/notes/one", &key, None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn malformed_and_oversized_requests_are_refused_without_echoing_them() {
    bounded(async {
        let site = Site::open("http_memory_bad", Setup::default(), 100).await;
        let app = app(&site);
        let key = site.key().to_owned();

        for body in [
            json!({"key": "k"}),
            json!({"value": "v"}),
            json!({"key": 7, "value": "v"}),
            json!({"key": "k", "value": "v", "user_id": "not-an-id"}),
            json!({"key": "k", "value": "v", "team_id": "not-an-id"}),
        ] {
            let (status, refused) = call(&app, "POST", "/v1/memory", &key, Some(&body)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert!(refused["error"]["code"].is_string());
        }
        let req = request("POST", "/v1/memory", Some(&key), Body::from("{not json"));
        assert_eq!(send(&app, req).await.0, StatusCode::BAD_REQUEST);

        let (status, refused) = call(
            &app,
            "POST",
            "/v1/memory",
            &key,
            Some(&json!({"key": "big", "value": "v".repeat(1024 * 1024 + 1)})),
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(refused["error"]["code"], "memory_too_large");
        let huge = Body::from(vec![b' '; 9 * 1024 * 1024]);
        let (status, _, _) = send(&app, request("POST", "/v1/memory", Some(&key), huge)).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);

        let (status, refused) = call(
            &app,
            "POST",
            "/v1/memory",
            &key,
            Some(&json!({"key": "bad\u{7}key", "value": "v"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(refused["error"]["code"], "invalid_key");
        let (_, empty) = call(&app, "GET", "/v1/memory", &key, None).await;
        assert_eq!(empty["total"], 0);
        site.close().await;
    })
    .await;
}
