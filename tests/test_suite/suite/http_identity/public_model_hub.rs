//! `GET /public/model_hub` and `/public/model_hub/info` (design §8.23.17): the catalog answers
//! without a session only while the hub settings switch it on, lists only the global groups an
//! administrator marked public, and shows nothing of a deployment but its provider and probe status.

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use http::{Method, StatusCode};
use litellm_api_http::mcp::public::{IpLimiter, PublicRateLimit};
use litellm_app::admin::model_hub::PublicModelHub;
use litellm_infra_postgres::admin_models::PgPublicModelGroups;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::settings::PgSettingsRepo;
use serde_json::{Value, json};
use ulid::Ulid;
use uuid::Uuid;

use super::admin_identity::{AdminRig, Browser};
use super::{Req, body_json, edge, header};

const ENDPOINT_SECRET: &str = "https://upstream.internal.example/secret-path";
const PROBE_DETAIL: &str = "probe-detail-that-must-not-leak";

fn hub(rig: &AdminRig, requests: u32) -> Router {
    litellm_api_http::model_hub::router(
        Arc::new(PublicModelHub::new(
            PgPublicModelGroups::new(&rig.base.pools),
            PgSettingsRepo::new(&rig.base.pools),
        )),
        Arc::new(IpLimiter::new(
            PublicRateLimit {
                requests,
                window: Duration::from_secs(60),
            },
            16,
        )),
        edge(&[], true, None),
    )
}

async fn set_catalog(rig: &AdminRig, admin: &Browser, on: bool, version: Option<u64>) {
    let mut req = admin.write(Method::PUT, "/admin/v1/hub-settings");
    if let Some(version) = version {
        req = req.header("if-match", &format!("\"{version}\""));
    }
    let resp = req
        .json(&json!({
            "public_catalog": on,
            "introduction": "welcome to the catalog",
            "useful_links": ["https://docs.example.test/start"]
        }))
        .send(&rig.app)
        .await;
    assert_eq!(resp.status(), StatusCode::OK);
}

async fn group(rig: &AdminRig, name: &str, owner: Option<Uuid>, public: bool) -> Uuid {
    let id = to_uuid(Ulid::new());
    sqlx::query!(
        "INSERT INTO model_groups (id, owner_org, name, public) VALUES ($1, $2, $3, $4)",
        id,
        owner,
        name,
        public
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
    id
}

async fn deployment(rig: &AdminRig, group: Uuid, provider: &str, state: &str) -> Uuid {
    let id = to_uuid(Ulid::new());
    sqlx::query!(
        "INSERT INTO deployments (id, model_group_id, provider, endpoint, upstream_model, admin_state)
         VALUES ($1, $2, $3, $4, 'upstream-model', $5)",
        id,
        group,
        provider,
        json!({"base_url": ENDPOINT_SECRET}),
        state
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
    id
}

async fn probe(rig: &AdminRig, deployment: Uuid, group: Uuid, status: &str) {
    sqlx::query!(
        "INSERT INTO deployment_health_checks
            (check_id, deployment_id, model_group_id, checked_at, source, status, error_message)
         VALUES ($1, $2, $3, now(), 'probe', $4, $5)",
        to_uuid(Ulid::new()),
        deployment,
        group,
        status,
        PROBE_DETAIL
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn catalog_is_off_until_the_hub_settings_switch_it_on() {
    let rig = AdminRig::new("public_hub_switch").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let app = hub(&rig, 100);
    for uri in ["/public/model_hub", "/public/model_hub/info"] {
        // The hub settings were never written: the route answers like one that does not exist.
        let resp = Req::get(uri).send(&app).await;
        assert_eq!(
            resp.status(),
            StatusCode::NOT_FOUND,
            "{uri} before any write"
        );
    }
    set_catalog(&rig, &admin, false, None).await;
    for uri in ["/public/model_hub", "/public/model_hub/info"] {
        let resp = Req::get(uri).send(&app).await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND, "{uri} while off");
    }
    set_catalog(&rig, &admin, true, Some(1)).await;
    let resp = Req::get("/public/model_hub/info").send(&app).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let info = body_json(resp).await;
    assert_eq!(info["introduction"], "welcome to the catalog");
    assert_eq!(
        info["useful_links"],
        json!(["https://docs.example.test/start"])
    );
}

#[tokio::test]
async fn catalog_lists_only_global_public_groups_with_provider_and_status() {
    let rig = AdminRig::new("public_hub_groups").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    set_catalog(&rig, &admin, true, None).await;
    let app = hub(&rig, 100);
    // A public global group with two enabled providers, a disabled one and a probe result.
    let shown = group(&rig, "gpt-shown", None, true).await;
    let first = deployment(&rig, shown, "openai", "enabled").await;
    deployment(&rig, shown, "azure", "enabled").await;
    deployment(&rig, shown, "disabled-provider", "disabled").await;
    probe(&rig, first, shown, "healthy").await;
    // A global group nobody marked public, and a row of an organization that carries the flag
    // (the application refuses it; the catalog must not trust the flag alone).
    let hidden = group(&rig, "gpt-hidden", None, false).await;
    deployment(&rig, hidden, "openai", "enabled").await;
    let org = to_uuid(rig.base.org.ulid());
    let private = group(&rig, "org-private", Some(org), true).await;
    deployment(&rig, private, "openai", "enabled").await;
    let resp = Req::get("/public/model_hub").send(&app).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        header(&resp, "cache-control").as_deref(),
        Some("public, max-age=30")
    );
    let text = body_json(resp).await;
    let items = text["items"].as_array().unwrap();
    assert_eq!(items.len(), 1, "{text}");
    assert_eq!(items[0]["model_group"], "gpt-shown");
    assert_eq!(items[0]["providers"], json!(["azure", "openai"]));
    assert_eq!(items[0]["health"]["status"], "healthy");
    assert!(
        items[0]["health"]["checked_at"]
            .as_str()
            .unwrap()
            .contains('T')
    );
    // Nothing of an endpoint, a probe's error text or an owner leaks, and no price or id appears.
    let body = text.to_string();
    for secret in [
        ENDPOINT_SECRET,
        PROBE_DETAIL,
        "org-private",
        "gpt-hidden",
        "disabled-provider",
        "upstream-model",
    ] {
        assert!(!body.contains(secret), "{secret} leaked: {body}");
    }
    let mut keys: Vec<&str> = items[0]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(keys, ["health", "model_group", "providers"]);
}

#[tokio::test]
async fn catalog_limits_each_client_address_and_refuses_with_retry_after() {
    let rig = AdminRig::new("public_hub_limit").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    set_catalog(&rig, &admin, true, None).await;
    let app = hub(&rig, 2);
    for _ in 0..2 {
        let resp = Req::get("/public/model_hub").send(&app).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }
    let refused = Req::get("/public/model_hub").send(&app).await;
    assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(header(&refused, "retry-after").is_some());
    // The info route shares the address's window; another address has its own.
    let info = Req::get("/public/model_hub/info").send(&app).await;
    assert_eq!(info.status(), StatusCode::TOO_MANY_REQUESTS);
    let other = Req::get("/public/model_hub")
        .from([198, 51, 100, 7])
        .send(&app)
        .await;
    assert_eq!(other.status(), StatusCode::OK);
    let body: Value = body_json(other).await;
    assert!(body["items"].as_array().unwrap().is_empty());
}
