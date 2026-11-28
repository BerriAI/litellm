//! `/v1/workflows/runs` over HTTP (plan P9 Task 19, design §8.23.14): authentication through the
//! real authenticator of the pipeline rig, the real workflow service over real PostgreSQL, request
//! parsing, limits and what the replies show.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::StatusCode;
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::workflows::{WorkflowsApi, router};
use litellm_app::UlidGen;
use litellm_app::auth::{ApiCredentials, AuthError, Credentials, Principal, RequestContext};
use litellm_app::identity::api_auth::{ApiAuthentication, McpAuthenticated};
use litellm_app::platform::workflows::WorkflowService;
use litellm_domain::authz::{KeyScope, Role, RoleGrant, RoleScope};
use litellm_infra_postgres::workflows::PgWorkflowRepo;
use litellm_ports::tenancy::Actor;
use serde_json::{Value, json};

use super::agents_list_routes::ViaServices;
use super::inference::{Site, request};
use super::send;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

struct Grants<A: ApiAuthentication> {
    inner: ViaServices<A>,
    admin: bool,
    write: bool,
}

impl<A: ApiAuthentication + 'static> ApiAuthentication for Grants<A> {
    async fn authenticate_inference(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
    ) -> Result<Arc<Principal>, AuthError> {
        let found = self.inner.authenticate_inference(creds, ctx).await?;
        let mut principal = (*found).clone();
        principal.subject.grants = if self.admin {
            vec![RoleGrant {
                role: Role::OrgAdmin,
                scope: RoleScope::Org(principal.org),
            }]
        } else {
            Vec::new()
        };
        if self.write {
            principal.scopes.insert(KeyScope::WorkflowsWrite);
        }
        Ok(Arc::new(principal))
    }

    async fn authenticate_admin(
        &self,
        creds: Option<&Credentials>,
        ctx: &RequestContext,
    ) -> Result<Actor, AuthError> {
        self.inner.authenticate_admin(creds, ctx).await
    }

    async fn authenticate_mcp(
        &self,
        creds: &ApiCredentials,
        ctx: &RequestContext,
    ) -> Result<McpAuthenticated, AuthError> {
        self.inner.authenticate_mcp(creds, ctx).await
    }
}

fn app(site: &Site, admin: bool, write: bool) -> Router {
    router(WorkflowsApi {
        auth: Arc::new(Grants {
            inner: ViaServices(site.rig.services()),
            admin,
            write,
        }),
        service: Arc::new(WorkflowService::new(
            PgWorkflowRepo::new(site.rig.pools()),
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

async fn call(
    app: &Router,
    method: &str,
    path: &str,
    key: &str,
    body: Option<&Value>,
) -> (StatusCode, Value) {
    let req = match body {
        Some(body) => request(method, path, Some(key), Body::from(body.to_string())),
        None => request(method, path, Some(key), Body::empty()),
    };
    let (status, headers, bytes) = send(app, req).await;
    assert_eq!(headers["cache-control"], "no-store", "{method} {path}");
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn runs_events_and_messages_round_trip_over_http() {
    bounded(async {
        let site = Site::open("http_workflows_crud", Setup::default(), 100).await;
        let app = app(&site, true, true);
        let key = site.key().to_owned();

        for (method, path) in [
            ("POST", "/v1/workflows/runs"),
            ("GET", "/v1/workflows/runs"),
            ("GET", "/v1/workflows/runs/x"),
            ("PATCH", "/v1/workflows/runs/x"),
            ("POST", "/v1/workflows/runs/x/events"),
            ("GET", "/v1/workflows/runs/x/events"),
            ("POST", "/v1/workflows/runs/x/messages"),
            ("GET", "/v1/workflows/runs/x/messages"),
        ] {
            let (status, _, _) = send(&app, request(method, path, None, Body::empty())).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {path}");
        }

        let (status, created) = call(
            &app,
            "POST",
            "/v1/workflows/runs",
            &key,
            Some(&json!({"workflow_type": "triage", "input": {"a": 1}, "metadata": {"m": 2}})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{created}");
        for field in [
            "run_id",
            "session_id",
            "workflow_type",
            "status",
            "input",
            "output",
            "metadata",
            "created_by",
            "team_id",
            "created_at",
            "updated_at",
        ] {
            assert!(created.get(field).is_some(), "{field}");
        }
        assert_eq!(created["status"], "pending");
        assert_eq!(created["input"], json!({"a": 1}));
        let id = created["run_id"].as_str().unwrap().to_owned();
        let base = format!("/v1/workflows/runs/{id}");

        let (status, event) = call(
            &app,
            "POST",
            &format!("{base}/events"),
            &key,
            Some(&json!({"event_type": "hook.waiting", "step_name": "approve", "data": {"x": 1}})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{event}");
        assert_eq!(event["sequence_number"], 1);
        assert_eq!(event["data"], json!({"x": 1}));

        let (_, detail) = call(&app, "GET", &base, &key, None).await;
        assert_eq!(detail["status"], "paused");
        assert_eq!(detail["events"].as_array().map(Vec::len), Some(1));
        assert_eq!(detail["events"][0]["event_type"], "hook.waiting");

        let (status, patched) = call(
            &app,
            "PATCH",
            &base,
            &key,
            Some(&json!({"status": "completed", "output": {"ok": true}})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            (&patched["status"], &patched["output"]),
            (&json!("completed"), &json!({"ok": true}))
        );

        let (status, message) = call(
            &app,
            "POST",
            &format!("{base}/messages"),
            &key,
            Some(&json!({"role": "user", "content": "hello", "session_id": "s1"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{message}");
        assert_eq!(
            (&message["sequence_number"], &message["session_id"]),
            (&json!(1), &json!("s1"))
        );
        let (_, events) = call(&app, "GET", &format!("{base}/events"), &key, None).await;
        assert_eq!(events["count"], 1);
        assert_eq!(events["events"][0]["step_name"], "approve");
        let (_, messages) = call(&app, "GET", &format!("{base}/messages"), &key, None).await;
        assert_eq!(messages["count"], 1);
        assert_eq!(messages["messages"][0]["content"], "hello");

        let (_, listed) = call(
            &app,
            "GET",
            "/v1/workflows/runs?workflow_type=triage&status=completed,failed",
            &key,
            None,
        )
        .await;
        assert_eq!(listed["count"], 1);
        assert_eq!(listed["runs"][0]["run_id"], id.as_str());
        let (_, none) = call(&app, "GET", "/v1/workflows/runs?status=running", &key, None).await;
        assert_eq!(none["count"], 0);

        for path in [
            "/v1/workflows/runs/not-an-id",
            &format!("/v1/workflows/runs/{}", ulid::Ulid::new()),
        ] {
            let (status, refused) = call(&app, "GET", path, &key, None).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
            assert_eq!(refused["error"]["code"], "not_found");
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_key_without_the_write_scope_reads_but_cannot_write() {
    bounded(async {
        let site = Site::open("http_workflows_scope", Setup::default(), 100).await;
        let writer = app(&site, true, true);
        let reader = app(&site, true, false);
        let key = site.key().to_owned();
        let (_, created) = call(
            &writer,
            "POST",
            "/v1/workflows/runs",
            &key,
            Some(&json!({"workflow_type": "t"})),
        )
        .await;
        let base = format!("/v1/workflows/runs/{}", created["run_id"].as_str().unwrap());

        let (status, listed) = call(&reader, "GET", "/v1/workflows/runs", &key, None).await;
        assert_eq!(
            (status, listed["count"].clone()),
            (StatusCode::OK, json!(1))
        );
        for (method, path, body) in [
            (
                "POST",
                "/v1/workflows/runs".to_owned(),
                json!({"workflow_type": "t"}),
            ),
            ("PATCH", base.clone(), json!({"status": "running"})),
            (
                "POST",
                format!("{base}/events"),
                json!({"event_type": "step.started", "step_name": "s"}),
            ),
            (
                "POST",
                format!("{base}/messages"),
                json!({"role": "user", "content": "c"}),
            ),
        ] {
            let (status, refused) = call(&reader, method, &path, &key, Some(&body)).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{method} {path}");
            assert_eq!(refused["error"]["code"], "forbidden");
        }
        let (_, detail) = call(&writer, "GET", &base, &key, None).await;
        assert_eq!(detail["status"], "pending");
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn default_limits_and_caps_apply_to_every_listing() {
    bounded(async {
        let site = Site::open("http_workflows_limits", Setup::default(), 100).await;
        let app = app(&site, true, true);
        let key = site.key().to_owned();
        let mut first = String::new();
        for index in 0..51 {
            let (_, run) = call(
                &app,
                "POST",
                "/v1/workflows/runs",
                &key,
                Some(&json!({"workflow_type": format!("t{index}")})),
            )
            .await;
            if index == 0 {
                first = run["run_id"].as_str().unwrap().to_owned();
            }
        }
        let (_, default) = call(&app, "GET", "/v1/workflows/runs", &key, None).await;
        assert_eq!(default["count"], 50);
        let (_, wide) = call(&app, "GET", "/v1/workflows/runs?limit=250", &key, None).await;
        assert_eq!(wide["count"], 51);

        let base = format!("/v1/workflows/runs/{first}");
        for index in 0..101 {
            for suffix in ["events", "messages"] {
                let body = if suffix == "events" {
                    json!({"event_type": "step.progress", "step_name": index.to_string()})
                } else {
                    json!({"role": "user", "content": index.to_string()})
                };
                let (status, _) =
                    call(&app, "POST", &format!("{base}/{suffix}"), &key, Some(&body)).await;
                assert_eq!(status, StatusCode::OK);
            }
        }
        for (suffix, field) in [("events", "events"), ("messages", "messages")] {
            let (_, default) = call(&app, "GET", &format!("{base}/{suffix}"), &key, None).await;
            assert_eq!(default["count"], 100, "{suffix}");
            let (_, wide) = call(
                &app,
                "GET",
                &format!("{base}/{suffix}?limit=500"),
                &key,
                None,
            )
            .await;
            assert_eq!(wide["count"], 101, "{suffix}");
            assert_eq!(wide[field][100]["sequence_number"], 101);
        }
        for query in [
            "/v1/workflows/runs?limit=0",
            "/v1/workflows/runs?limit=251",
            "/v1/workflows/runs?limit=abc",
            "/v1/workflows/runs?limit=1&limit=2",
            "/v1/workflows/runs?status=a&status=b",
            &format!("{base}/events?limit=501"),
            &format!("{base}/messages?limit=0"),
        ] {
            let (status, refused) = call(&app, "GET", query, &key, None).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{query}");
            assert!(refused["error"]["code"].is_string());
        }
        site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn malformed_and_oversized_requests_are_refused_without_echoing_them() {
    bounded(async {
        let site = Site::open("http_workflows_bad", Setup::default(), 100).await;
        let app = app(&site, true, true);
        let key = site.key().to_owned();
        let (_, created) = call(
            &app,
            "POST",
            "/v1/workflows/runs",
            &key,
            Some(&json!({"workflow_type": "t"})),
        )
        .await;
        let base = format!("/v1/workflows/runs/{}", created["run_id"].as_str().unwrap());

        for (path, body) in [
            ("/v1/workflows/runs".to_owned(), json!({})),
            ("/v1/workflows/runs".to_owned(), json!({"workflow_type": 3})),
            (
                "/v1/workflows/runs".to_owned(),
                json!({"workflow_type": "t", "input": [1]}),
            ),
            (
                "/v1/workflows/runs".to_owned(),
                json!({"workflow_type": "t", "metadata": "m"}),
            ),
            (format!("{base}/events"), json!({"event_type": "e"})),
            (
                format!("{base}/events"),
                json!({"event_type": "e", "step_name": "s", "data": 5}),
            ),
            (format!("{base}/messages"), json!({"role": "user"})),
        ] {
            let (status, refused) = call(&app, "POST", &path, &key, Some(&body)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path} {body}");
            assert_eq!(refused["error"]["code"], "invalid_body");
        }
        let (status, refused) =
            call(&app, "PATCH", &base, &key, Some(&json!({"status": "done"}))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(refused["error"]["code"], "invalid_status");
        let (status, refused) = call(&app, "PATCH", &base, &key, Some(&json!({}))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(refused["error"]["code"], "empty_update");
        let (status, refused) = call(
            &app,
            "POST",
            "/v1/workflows/runs",
            &key,
            Some(&json!({"workflow_type": ""})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(refused["error"]["code"], "invalid_name");
        let req = request(
            "POST",
            "/v1/workflows/runs",
            Some(&key),
            Body::from("{not json"),
        );
        assert_eq!(send(&app, req).await.0, StatusCode::BAD_REQUEST);

        let canary = "workflow-canary-4e1a";
        let (status, refused) = call(
            &app,
            "POST",
            &format!("{base}/events"),
            &key,
            Some(&json!({
                "event_type": "step.started",
                "step_name": canary,
                "data": {"blob": "x".repeat(1024 * 1024)}
            })),
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(refused["error"]["code"], "workflow_too_large");
        assert!(!refused.to_string().contains(canary));

        let huge = Body::from(vec![b' '; 3 * 1024 * 1024]);
        let (status, _, _) = send(
            &app,
            request("POST", &format!("{base}/events"), Some(&key), huge),
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);

        let (_, events) = call(&app, "GET", &format!("{base}/events"), &key, None).await;
        assert_eq!(events["count"], 0);
        let (_, detail) = call(&app, "GET", &base, &key, None).await;
        assert_eq!(detail["status"], "pending");
        site.close().await;
    })
    .await;
}
