//! `/admin/v1/system/*`, `/admin/v1/job-runs` and `/admin/v1/cache/*` (plan P10 Tasks 22 and 23;
//! design §8.11.8, §8.23.26) over the real authentication chain.

use std::time::Duration;

use axum::Router;
use futures_util::future::BoxFuture;
use http::{Method, StatusCode};
use jiff::Timestamp;
use litellm_api_http::admin::extract::AdminAuthority;
use litellm_api_http::session::PublicEdge;
use litellm_app::admin::cache::CacheAdminService;
use litellm_app::admin::system::SystemService;
use litellm_app::{SystemClock, UlidGen};
use litellm_infra_postgres::audit::PgAuditSink;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::instances::PgInstanceRegistry;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::system_admin::PgSystemRepo;
use litellm_infra_redis::{KeySpace, RedisCacheAdmin};
use litellm_ports::secrets::{KekId, KekStore};
use litellm_ports::system_admin::{DependencyStatus, SystemProbe};
use serde_json::{Value, json};

use super::admin_identity::{AdminRig, code};
use super::{Base, body_json};

/// The facts of the instance: break-glass on, one KEK, one egress address.
struct Probe;

impl SystemProbe for Probe {
    fn license_expires_at(&self) -> Option<Timestamp> {
        None
    }

    fn redis_degraded(&self) -> bool {
        false
    }

    fn break_glass_enabled(&self) -> bool {
        true
    }

    fn dropped_request_logs(&self) -> Option<u64> {
        None
    }

    fn loaded_keks(&self) -> Vec<KekId> {
        vec![KekId("kek-a".to_owned()), KekId("kek-b".to_owned())]
    }

    fn egress_ips(&self) -> Vec<String> {
        vec!["203.0.113.7".to_owned()]
    }

    fn dependencies(&self, test: bool) -> BoxFuture<'_, Vec<DependencyStatus>> {
        Box::pin(async move {
            vec![DependencyStatus {
                name: "postgres",
                configured: true,
                reachable: test.then_some(true),
                latency_ms: None,
            }]
        })
    }

    fn secret_backends(&self, test: bool) -> BoxFuture<'_, Vec<DependencyStatus>> {
        Box::pin(async move {
            vec![DependencyStatus {
                name: "vault",
                configured: true,
                reachable: test.then_some(true),
                latency_ms: None,
            }]
        })
    }

    fn heartbeat_ttl(&self) -> Duration {
        Duration::from_secs(60)
    }
}

/// The system and cache routes over the rig's databases.
pub(super) fn routes<Au: AdminAuthority>(base: &Base, auth: Au, edge: PublicEdge) -> Router {
    let keys = || KeySpace::new(base.redis.prefix());
    let system = litellm_api_http::admin::system::router(
        auth.clone(),
        std::sync::Arc::new(SystemService::new(
            PgSystemRepo::new(&base.pools),
            PgKekStore::new(&base.pools),
            PgInstanceRegistry::new(&base.pools),
            Probe,
            PgAuditSink::new(&base.pools),
            SystemClock,
            UlidGen,
        )),
        edge.clone(),
    );
    let cache = litellm_api_http::admin::cache::router(
        auth,
        std::sync::Arc::new(CacheAdminService::new(
            RedisCacheAdmin::new(base.client.clone(), keys()),
            PgIdempotencyRepo::new(&base.pools),
            PgAuditSink::new(&base.pools),
            UlidGen,
        )),
        edge,
    );
    system.merge(cache)
}

async fn ready(rig: &AdminRig) {
    PgKekStore::new(&rig.base.pools)
        .initialize(&KekId("kek-a".to_owned()))
        .await
        .unwrap();
    rig.bootstrap().await;
}

#[tokio::test]
async fn warnings_can_be_acknowledged_and_org_admins_reach_nothing() {
    let rig = AdminRig::new("ops_system").await;
    ready(&rig).await;
    let admin = rig.admin_browser().await;
    let listed = body_json(admin.get("/admin/v1/system/warnings").send(&rig.app).await).await;
    let id = listed["items"][0]["id"].as_str().unwrap().to_owned();
    assert_eq!(listed["items"][0]["kind"], json!("break_glass_enabled"));
    let until = (Timestamp::now() + jiff::SignedDuration::from_hours(2)).to_string();
    let acked = admin
        .write(Method::PATCH, &format!("/admin/v1/system/warnings/{id}"))
        .json(&json!({"action": "snooze", "until": until}))
        .send(&rig.app)
        .await;
    assert_eq!(acked.status(), StatusCode::NO_CONTENT);
    let after = body_json(admin.get("/admin/v1/system/warnings").send(&rig.app).await).await;
    assert!(after["items"].as_array().unwrap().is_empty());
    let too_long = (Timestamp::now() + jiff::SignedDuration::from_hours(24 * 31)).to_string();
    let refused = admin
        .write(Method::PATCH, &format!("/admin/v1/system/warnings/{id}"))
        .json(&json!({"action": "snooze", "until": too_long}))
        .send(&rig.app)
        .await;
    assert_eq!(refused.status(), StatusCode::UNPROCESSABLE_ENTITY);

    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    for path in [
        "/admin/v1/system/warnings",
        "/admin/v1/system/instances",
        "/admin/v1/system/dependencies",
        "/admin/v1/system/secret-backends",
        "/admin/v1/system/kek",
        "/admin/v1/job-runs",
        "/admin/v1/cache/ping",
        "/admin/v1/cache/info",
    ] {
        let denied = org_admin.get(path).send(&rig.app).await;
        assert_eq!(denied.status(), StatusCode::FORBIDDEN, "{path}");
        assert_eq!(code(&body_json(denied).await), "forbidden");
    }
}

#[tokio::test]
async fn connectivity_tests_ignore_a_url_in_the_body_and_status_has_fixed_fields() {
    let rig = AdminRig::new("ops_backends").await;
    ready(&rig).await;
    let admin = rig.admin_browser().await;
    let tested = admin
        .write(Method::POST, "/admin/v1/system/secret-backends:test")
        .json(&json!({"url": "http://169.254.169.254/latest/meta-data"}))
        .send(&rig.app)
        .await;
    assert_eq!(tested.status(), StatusCode::OK);
    let body: Value = body_json(tested).await;
    let item = body["items"][0].as_object().unwrap();
    let mut names: Vec<&str> = item.keys().map(String::as_str).collect();
    names.sort_unstable();
    assert_eq!(names, ["configured", "latency_ms", "name", "reachable"]);
    let plain = rig.browser_with("plain@example.test", None, false).await;
    let egress = body_json(plain.get("/admin/v1/system/egress-ips").send(&rig.app).await).await;
    assert_eq!(egress["items"], json!(["203.0.113.7"]));
}

#[tokio::test]
async fn kek_rotation_needs_a_loaded_target() {
    let rig = AdminRig::new("ops_kek").await;
    ready(&rig).await;
    let admin = rig.admin_browser().await;
    let unknown = admin
        .write(Method::POST, "/admin/v1/system/kek")
        .json(&json!({"target_kek_id": "kek-z"}))
        .send(&rig.app)
        .await;
    assert_eq!(unknown.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let started = admin
        .write(Method::POST, "/admin/v1/system/kek")
        .json(&json!({"target_kek_id": "kek-b"}))
        .send(&rig.app)
        .await;
    assert_eq!(started.status(), StatusCode::OK);
    let state = body_json(admin.get("/admin/v1/system/kek").send(&rig.app).await).await;
    assert_eq!(state["phase"], json!("waiting_for_instances"));
    assert_eq!(state["target"], json!("kek-b"));
}

#[tokio::test]
async fn flush_requires_an_idempotency_key_and_a_platform_administrator() {
    let rig = AdminRig::new("ops_cache").await;
    ready(&rig).await;
    let admin = rig.admin_browser().await;
    let body = json!({"namespace": rig.base.team.to_string()});
    let missing = admin
        .write(Method::POST, "/admin/v1/cache/flush")
        .json(&body)
        .send(&rig.app)
        .await;
    assert_eq!(missing.status(), StatusCode::BAD_REQUEST);
    assert_eq!(code(&body_json(missing).await), "idempotency_key_required");
    let flushed = admin
        .write(Method::POST, "/admin/v1/cache/flush")
        .header("idempotency-key", "flush-http-1")
        .json(&body)
        .send(&rig.app)
        .await;
    assert_eq!(flushed.status(), StatusCode::OK);
    assert_eq!(body_json(flushed).await["removed"], json!(0));
    let org_admin = rig.browser_with("oa2@example.test", None, true).await;
    let denied = org_admin
        .write(Method::POST, "/admin/v1/cache/flush")
        .header("idempotency-key", "flush-http-2")
        .json(&body)
        .send(&rig.app)
        .await;
    assert_eq!(denied.status(), StatusCode::FORBIDDEN);
}
