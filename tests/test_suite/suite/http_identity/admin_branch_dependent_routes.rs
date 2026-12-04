    let source = remote.map_or_else(closed_port_source, Remote::beta_header_source);
    let admin = BetaHeaderAdmin::new(//! Routes whose code is not on this branch: the Anthropic beta header catalog
//! (`/admin/v1/catalogs/anthropic-beta-headers/*`, appendix A.2 g30) and the router profile
//! validation (`/admin/v1/router-profiles/validate`, appendix A.2 g31).
//!
//! These tests resolve only after the merge of two lane branches:
//! - `feature/p9-gateway-misc` (worktree `p9-gateway-misc`): `litellm_api_http::admin::beta_headers`,
//!   `litellm_app::platform::beta_headers::BetaHeaderAdmin`, `litellm_infra_postgres::beta_headers`,
//!   `litellm_infra_catalog::remote`, and the fixture `g30-beta-headers.toml` (identical here).
//! - `feature/routing-subscriptions` (worktree `routing-subscriptions`):
//!   `litellm_api_http::admin::router_profiles`, whose `routes` that branch already merges into
//!   `AdminRig` (`admin_routing_subscriptions::routes`). The group insert below uses the same
//!   `query!` text as that branch.

use std::sync::Arc;

use axum::Router;
use http::{Method, StatusCode};
use litellm_api_http::admin::extract::AdminAuthority;
use litellm_api_http::session::PublicEdge;
use litellm_app::UlidGen;
use litellm_app::platform::beta_headers::{BetaHeaderAdmin, BetaHeaderLimits};
use litellm_domain::authz::Role;
use litellm_infra_catalog::remote::{RefreshSourceConfig, RemoteCatalogSource, RetryPolicy};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_postgres::beta_headers::PgBetaHeaderRepo;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::ids::to_uuid;
use serde_json::{Value, json};
use ulid::Ulid;

use super::admin_collab_remote::Remote;
use super::admin_identity::{AdminRig, Browser, code};
use super::{Base, Req, body_bytes};

const BETA: &str = "/admin/v1/catalogs/anthropic-beta-headers";
const PROFILES: &str = "/admin/v1/router-profiles";

/// A source whose address is a closed loopback port.
fn closed_port_source() -> RemoteCatalogSource {
    RemoteCatalogSource::new(
        &HttpClients::new(HttpConfig::default()).unwrap(),
        RefreshSourceConfig {
            url: url::Url::parse("http://127.0.0.1:9/anthropic_beta_headers.json").unwrap(),
            expected_sha256: None,
            pinned_commit: None,
            allow_private: vec!["127.0.0.0/8".parse().unwrap()],
            max_bytes: 1024 * 1024,
            retry: RetryPolicy {
                max_attempts: 1,
                ..RetryPolicy::default()
            },
        },
    )
    .unwrap()
}

/// The beta header routes over the real tables. Without a `remote` the configured source is a
/// closed loopback port: the schedule routes never fetch, and a reload fails as an unreachable
/// source does. With one, the source is the beta header document the `remote` serves.
pub(super) fn beta_header_routes<Au: AdminAuthority>(
    base: &Base,
    auth: Au,
    edge: PublicEdge,
    remote: Option<&Remote>,
) -> Router {
    let source = remote.map_or_else(closed_port_source, Remote::beta_header_source);
    let admin = BetaHeaderAdmin::new(
        PgBetaHeaderRepo::new(&base.pools, Arc::new(UlidGen)),
        PgCatalogStore::new(&base.pools, Arc::new(UlidGen)),
        Some(source),
        BetaHeaderLimits {
            min_retained_permille: 500,
        },
        UlidGen,
    );
    litellm_api_http::admin::beta_headers::router(auth, Arc::new(admin), edge)
}

async fn send(
    rig: &AdminRig,
    who: &Browser,
    method: Method,
    uri: &str,
    body: Option<&Value>,
) -> (StatusCode, Value) {
    let mut req = if method == Method::GET {
        who.get(uri)
    } else {
        who.write(method, uri)
    };
    if let Some(body) = body {
        req = req.json(body);
    }
    let resp = req.send(&rig.app).await;
    let status = resp.status();
    let bytes = body_bytes(resp).await;
    let body = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap_or(Value::Null)
    };
    (status, body)
}

/// `POST /reload/anthropic_beta_headers`, `POST` and `DELETE /schedule/anthropic_beta_headers_reload`
/// and `GET /schedule/anthropic_beta_headers_reload/status` at the catalog routes.
#[tokio::test]
async fn beta_header_schedule_is_set_read_and_cleared_by_platform_admins_only() {
    let rig = AdminRig::new("beta_header_routes").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let viewer = rig
        .browser_with("pv@example.test", Some(Role::PlatformViewer), false)
        .await;
    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    let plain = rig.browser_with("plain@example.test", None, false).await;
    let status_uri = format!("{BETA}/schedule/status");
    let schedule_uri = format!("{BETA}/schedule");

    let (status, none) = send(&rig, &admin, Method::GET, &status_uri, None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(none["scheduled"], false);

    // POST /schedule/anthropic_beta_headers_reload
    let (status, set) = send(
        &rig,
        &admin,
        Method::PUT,
        &schedule_uri,
        Some(&json!({"interval_hours": 6})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{set}");
    assert_eq!(set["scheduled"], true);
    assert_eq!(set["interval_hours"], 6);
    let (_, read) = send(&rig, &admin, Method::GET, &status_uri, None).await;
    assert_eq!(read["interval_hours"], 6);

    // The interval is between one hour and one year; an unknown field is refused.
    for hours in [0, 8761] {
        let (status, refused) = send(
            &rig,
            &admin,
            Method::PUT,
            &schedule_uri,
            Some(&json!({"interval_hours": hours})),
        )
        .await;
        assert_eq!(
            (status, code(&refused)),
            (StatusCode::UNPROCESSABLE_ENTITY, "validation_failed"),
            "{hours}"
        );
    }
    let (status, _) = send(
        &rig,
        &admin,
        Method::PUT,
        &schedule_uri,
        Some(&json!({"interval_hours": 6, "nope": 1})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (_, still) = send(&rig, &admin, Method::GET, &status_uri, None).await;
    assert_eq!(
        still["interval_hours"], 6,
        "a refused write changes nothing"
    );

    // A viewer reads the status and writes nothing; an organization administrator and a plain
    // user read nothing and write nothing.
    assert_eq!(
        send(&rig, &viewer, Method::GET, &status_uri, None).await.0,
        StatusCode::OK
    );
    for who in [&viewer, &org_admin, &plain] {
        for (method, uri, body) in [
            (Method::POST, format!("{BETA}/reload"), json!({})),
            (
                Method::PUT,
                schedule_uri.clone(),
                json!({"interval_hours": 1}),
            ),
            (Method::DELETE, schedule_uri.clone(), json!({})),
        ] {
            let (status, _) = send(&rig, who, method.clone(), &uri, Some(&body)).await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{method} {uri}");
        }
    }
    for who in [&org_admin, &plain] {
        assert_eq!(
            send(&rig, who, Method::GET, &status_uri, None).await.0,
            StatusCode::FORBIDDEN
        );
    }
    let anonymous = Req::get(&status_uri).send(&rig.app).await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
    let (_, kept) = send(&rig, &admin, Method::GET, &status_uri, None).await;
    assert_eq!(
        kept["interval_hours"], 6,
        "a refused caller changes nothing"
    );

    // POST /reload/anthropic_beta_headers: an unreachable source fails the reload and activates
    // no catalog version.
    let (status, failed) = send(
        &rig,
        &admin,
        Method::POST,
        &format!("{BETA}/reload"),
        Some(&json!({})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{failed}");
    let versions = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM catalog_versions WHERE doc_kind = 'beta_headers'"#
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(versions, 0, "a failed fetch activates nothing");

    // DELETE /schedule/anthropic_beta_headers_reload
    let (status, cleared) = send(&rig, &admin, Method::DELETE, &schedule_uri, None).await;
    assert_eq!(status, StatusCode::OK, "{cleared}");
    assert_eq!(cleared["scheduled"], false);
    let (_, after) = send(&rig, &viewer, Method::GET, &status_uri, None).await;
    assert_eq!(after["scheduled"], false);
}

#[test]
fn legacy_beta_header_route_parity() {
    super::admin_parity::check(&["g30-beta-headers"]);
}

#[test]
fn legacy_smart_routing_route_parity() {
    super::admin_parity::check(&["g31-router-profiles"]);
}

async fn global_group(rig: &AdminRig, name: &str) {
    sqlx::query!(
        "INSERT INTO model_groups (id, owner_org, name) VALUES ($1, $2, $3)",
        to_uuid(Ulid::new()),
        None::<sqlx::types::Uuid>,
        name,
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
}

/// `POST /auto_router/validate_complexity_router_config` at
/// `POST /admin/v1/router-profiles/validate` for a complexity profile: broken rules are listed, a
/// good document is valid, nothing is stored, and a caller who may not write a gateway-wide
/// profile is refused. The other `/auto_router/*` rows and `/adaptive_router/state` have no served
/// route yet (fixture `g31-router-profiles`); `/auto_router/availability` [ENT] is among them, so
/// its licensed and unlicensed case waits for its route.
#[tokio::test]
async fn complexity_validation_itemizes_rules_stores_nothing_and_needs_a_writer() {
    let rig = AdminRig::new("validate_complexity").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let org_admin = rig.browser_with("oa@example.test", None, true).await;
    let uri = format!("{PROFILES}/validate");
    let config = json!({
        "tiers": {"SIMPLE": "fast", "MEDIUM": "mid", "COMPLEX": "strong", "REASONING": "deep"}
    });
    let body = json!({"kind": "complexity", "config": config});
    // Tiers that name no group are issues, listed in one reply.
    let (status, report) = send(&rig, &admin, Method::POST, &uri, Some(&body)).await;
    assert_eq!(status, StatusCode::OK, "{report}");
    assert_eq!(report["valid"], false);
    assert!(!report["issues"].as_array().unwrap().is_empty(), "{report}");
    for name in ["fast", "mid", "strong", "deep"] {
        global_group(&rig, name).await;
    }
    let (status, report) = send(&rig, &admin, Method::POST, &uri, Some(&body)).await;
    assert_eq!(status, StatusCode::OK, "{report}");
    assert_eq!(report["valid"], true, "{report}");
    assert_eq!(report["issues"], json!([]));
    // An unknown body field is a bad request.
    let (status, _) = send(
        &rig,
        &admin,
        Method::POST,
        &uri,
        Some(&json!({"kind": "complexity", "config": config, "nope": 1})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let stored = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM router_profiles"#)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap();
    assert_eq!(stored, 0, "validation writes nothing");
    // A gateway-wide document is the platform's: an organization administrator is refused.
    let (status, _) = send(&rig, &org_admin, Method::POST, &uri, Some(&body)).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let anonymous = Req::new(Method::POST, &uri)
        .json(&body)
        .send(&rig.app)
        .await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
}
