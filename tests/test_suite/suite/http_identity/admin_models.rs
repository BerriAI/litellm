//! `/admin/v1/model-groups`, `/deployments`, `/credentials`, `/meta/providers`, the routing
//! resources and `/routing-defaults` (plan P10 Tasks 17 and 18; design §8.11.4) over the real
//! authentication chain and use cases.

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use base64::Engine;
use http::{Method, StatusCode};
use litellm_api_http::admin::extract::AdminAuthority;
use litellm_api_http::session::PublicEdge;
use litellm_app::UlidGen;
use litellm_app::admin::credentials::CredentialsAdmin;
use litellm_app::admin::models::{DeploymentRow, ModelsAdmin, ProviderEntry, ReachabilityProbe};
use litellm_app::admin::routing::RoutingAdmin;
use litellm_app::admin::settings::SettingsAdmin;
use litellm_app::admin::tenancy::Tenancy;
use litellm_app::license::{Gate, GateCounters};
use litellm_app::secrets::{CredentialService, PlaintextCache};
use litellm_domain::authz::Role;
use litellm_infra_http::{HttpAgentOutbound, HttpClients, HttpConfig};
use litellm_infra_postgres::admin_models::PgModelAdminRepo;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::settings::PgSettingsRepo;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_infra_secrets::KeyRing;
use litellm_ports::admin::ProviderDirectory;
use litellm_ports::secrets::{KekId, KekStore};
use litellm_ports::tenancy::NewOrg;
use litellm_test_suite::http_fixture::HttpFixture;
use litellm_test_suite::workspace_root;
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serde_json::{Value, json};
use zeroize::Zeroizing;

use super::admin_identity::{AdminRig, Browser, code};
use super::{Base, body_bytes};

pub(super) mod legacy_routes;

pub(super) const KEK: &str = "kek-http-models";
/// The one model the rig's catalog prices for video seconds.
const VIDEO_MODEL: &str = "sora-2";
const CANARY: &str = "sk-test-canary-0123456789";

struct Directory;

impl ProviderDirectory for Directory {
    fn canonical(&self, name: &str) -> Option<String> {
        match name {
            "openai" | "ollama" => Some(name.to_owned()),
            "aiohttp_openai" => Some("openai".to_owned()),
            _ => None,
        }
    }

    fn adapter_max_batch(&self, _deployment: &DeploymentRow) -> Option<u32> {
        None
    }

    fn serves_video(&self, deployment: &DeploymentRow) -> bool {
        deployment.provider == "openai"
    }

    fn providers(&self) -> Vec<ProviderEntry> {
        vec![
            ProviderEntry {
                id: "ollama".to_owned(),
                aliases: Vec::new(),
            },
            ProviderEntry {
                id: "openai".to_owned(),
                aliases: vec!["aiohttp_openai".to_owned()],
            },
        ]
    }
}

fn key_ring() -> KeyRing {
    let mut material = Zeroizing::new([0u8; 32]);
    OsRng.fill_bytes(&mut *material);
    let encoded = base64::engine::general_purpose::STANDARD.encode(*material);
    KeyRing::from_material(KekId(KEK.to_owned()), SecretValue::new(encoded)).unwrap()
}

/// The routes of the model resources over the services of `base`.
pub(super) fn routes<Au: AdminAuthority>(base: &Base, auth: Au, edge: PublicEdge) -> Router {
    let tenancy = || {
        Tenancy::new(
            PgTenancyRepo::new(&base.pools),
            UlidGen,
            base.license.clone(),
        )
    };
    let gate = || {
        Gate::new(
            base.license.clone(),
            PgLicenseRepo::new(&base.pools, Arc::new(UlidGen)),
            UlidGen,
            Arc::new(GateCounters::default()),
        )
    };
    let outbound = Arc::new(HttpAgentOutbound::new(
        Arc::new(HttpClients::new(HttpConfig::default()).unwrap()),
        vec!["127.0.0.0/8".parse().unwrap()],
    ));
    let models = Arc::new(
        ModelsAdmin::new(
            PgModelAdminRepo::new(&base.pools),
            tenancy(),
            gate(),
            UlidGen,
            Arc::new(Directory),
            Arc::new(
                |_owner: Option<litellm_domain::ids::OrgId>,
                 provider: &str,
                 model: &str,
                 family: litellm_domain::usage::detail::EndpointFamily| {
                    family == litellm_domain::usage::detail::EndpointFamily::Video
                        && (provider, model) == ("openai", VIDEO_MODEL)
                },
            ),
            Arc::new(ReachabilityProbe::new(outbound)),
        )
        .with_info(Arc::new(
            |_owner: Option<litellm_domain::ids::OrgId>, provider: &str, model: &str| {
                let deprecation_date = match (provider, model) {
                    ("openai", "gpt-test") => None,
                    ("openai", "gpt-old") => Some("2026-06-30".to_owned()),
                    _ => return None,
                };
                Some(litellm_app::admin::models::ModelInfo {
                    mode: Some("chat".to_owned()),
                    input_cost_per_token: Some("0.000002".to_owned()),
                    output_cost_per_token: Some("0.000006".to_owned()),
                    max_input_tokens: Some(128_000),
                    max_output_tokens: Some(4096),
                    supports: vec!["function_calling".to_owned()],
                    deprecation_date,
                })
            },
        )),
    );
    let credentials = Arc::new(CredentialsAdmin::new(
        PgModelAdminRepo::new(&base.pools),
        Arc::new(CredentialService::new(
            PgCredentialRepo::new(&base.pools),
            key_ring(),
            Arc::new(PlaintextCache::new(Duration::from_secs(60), 100)),
        )),
        PgKekStore::new(&base.pools),
        tenancy(),
        UlidGen,
        Arc::new(Directory),
    ));
    let routing = Arc::new(RoutingAdmin::new(
        PgModelAdminRepo::new(&base.pools),
        UlidGen,
        SettingsAdmin::new(
            PgSettingsRepo::new(&base.pools),
            UlidGen,
            gate(),
            30,
            Default::default(),
        ),
    ));
    litellm_api_http::admin::models::router(auth.clone(), Arc::clone(&models), edge.clone())
        .merge(litellm_api_http::admin::deployments::router(
            auth.clone(),
            models,
            edge.clone(),
        ))
        .merge(litellm_api_http::admin::credentials::router(
            auth.clone(),
            credentials,
            edge.clone(),
        ))
        .merge(litellm_api_http::admin::routing::router(
            auth, routing, edge,
        ))
}

/// The key encryption key the routes seal under is the active one.
pub(super) async fn ensure_kek(rig: &AdminRig) {
    PgKekStore::new(&rig.base.pools)
        .initialize(&KekId(KEK.to_owned()))
        .await
        .unwrap();
}

struct Reply {
    status: StatusCode,
    etag: Option<String>,
    body: Value,
}

async fn call(
    rig: &AdminRig,
    who: &Browser,
    method: Method,
    uri: &str,
    body: Option<&Value>,
    if_match: Option<&str>,
) -> Reply {
    let mut req = if method == Method::GET {
        who.get(uri)
    } else {
        who.write(method, uri)
    };
    if let Some(body) = body {
        req = req.json(body);
    }
    if let Some(version) = if_match {
        req = req.header("if-match", version);
    }
    let resp = req.send(&rig.app).await;
    let status = resp.status();
    let etag = resp
        .headers()
        .get("etag")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let bytes = body_bytes(resp).await;
    let body = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap_or(Value::Null)
    };
    Reply { status, etag, body }
}

async fn get(rig: &AdminRig, who: &Browser, uri: &str) -> Reply {
    call(rig, who, Method::GET, uri, None, None).await
}

async fn post(rig: &AdminRig, who: &Browser, uri: &str, body: &Value) -> Reply {
    call(rig, who, Method::POST, uri, Some(body), None).await
}

struct Cast {
    platform: Browser,
    org_admin: Browser,
    viewer: Browser,
    member: Browser,
    org: String,
    other_org: String,
}

async fn cast(rig: &AdminRig) -> Cast {
    rig.bootstrap().await;
    let platform = rig.admin_browser().await;
    let org_admin = rig.browser_with("org-admin@example.test", None, true).await;
    let viewer = rig
        .browser_with("viewer@example.test", Some(Role::PlatformViewer), false)
        .await;
    let member = rig.browser_with("member@example.test", None, false).await;
    let other = rig
        .base
        .tenancy
        .create_org(
            &rig.base.root,
            NewOrg {
                name: "other-org".to_owned(),
            },
        )
        .await
        .unwrap();
    Cast {
        platform,
        org_admin,
        viewer,
        member,
        org: rig.base.org.to_string(),
        other_org: other.to_string(),
    }
}

fn group_body(owner: Option<&str>, name: &str) -> Value {
    match owner {
        Some(owner) => json!({"owner_org_id": owner, "name": name}),
        None => json!({"name": name}),
    }
}

fn id(reply: &Reply) -> String {
    reply.body["id"].as_str().unwrap().to_owned()
}

fn deployment_body(group: &str, base_url: &str) -> Value {
    json!({
        "group_id": group, "provider": "openai", "endpoint": {"kind": "url", "base_url": base_url},
        "upstream_model": "gpt-test"
    })
}

#[tokio::test]
async fn org_admin_manages_private_groups_and_credentials_only() {
    let rig = AdminRig::new("models_http_scope").await;
    ensure_kek(&rig).await;
    let c = cast(&rig).await;
    let own = post(
        &rig,
        &c.org_admin,
        "/admin/v1/model-groups",
        &group_body(Some(&c.org), "own"),
    )
    .await;
    assert_eq!(own.status, StatusCode::CREATED);
    assert_eq!(own.etag.as_deref(), Some("\"1\""));
    for body in [
        group_body(None, "global"),
        group_body(Some(&c.other_org), "foreign"),
    ] {
        let denied = post(&rig, &c.org_admin, "/admin/v1/model-groups", &body).await;
        assert_eq!(denied.status, StatusCode::FORBIDDEN);
        assert_eq!(code(&denied.body), "forbidden");
    }
    let global = post(
        &rig,
        &c.platform,
        "/admin/v1/model-groups",
        &group_body(None, "global"),
    )
    .await;
    assert_eq!(global.status, StatusCode::CREATED);
    let global_id = id(&global);
    assert_eq!(
        get(
            &rig,
            &c.org_admin,
            &format!("/admin/v1/model-groups/{global_id}")
        )
        .await
        .status,
        StatusCode::NOT_FOUND
    );
    let listed = get(&rig, &c.org_admin, "/admin/v1/model-groups").await;
    assert_eq!(listed.body["items"].as_array().unwrap().len(), 1);
    assert_eq!(listed.body["items"][0]["name"], "own");
    assert_eq!(
        get(&rig, &c.platform, "/admin/v1/model-groups").await.body["items"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    // Credentials follow the same ownership.
    let credential = |owner: Option<&str>, name: &str| {
        let mut body = json!({"name": name, "kind": "api_key", "payload": {"api_key": CANARY}});
        if let Some(owner) = owner {
            body["owner_org_id"] = json!(owner);
        }
        body
    };
    assert_eq!(
        post(
            &rig,
            &c.org_admin,
            "/admin/v1/credentials",
            &credential(Some(&c.org), "mine")
        )
        .await
        .status,
        StatusCode::CREATED
    );
    for body in [
        credential(None, "platform"),
        credential(Some(&c.other_org), "foreign"),
    ] {
        assert_eq!(
            post(&rig, &c.org_admin, "/admin/v1/credentials", &body)
                .await
                .status,
            StatusCode::FORBIDDEN
        );
    }
    assert_eq!(
        post(
            &rig,
            &c.platform,
            "/admin/v1/credentials",
            &credential(None, "platform")
        )
        .await
        .status,
        StatusCode::CREATED
    );
    assert_eq!(
        get(&rig, &c.org_admin, "/admin/v1/credentials").await.body["items"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    // Deployments of the organization's group, and the platform's, by the same rule.
    let own_id = id(&own);
    assert_eq!(
        post(
            &rig,
            &c.org_admin,
            "/admin/v1/deployments",
            &deployment_body(&own_id, "https://api.example.com")
        )
        .await
        .status,
        StatusCode::CREATED
    );
    assert_eq!(
        post(
            &rig,
            &c.org_admin,
            "/admin/v1/deployments",
            &deployment_body(&global_id, "https://api.example.com")
        )
        .await
        .status,
        StatusCode::FORBIDDEN
    );
}

#[tokio::test]
async fn platform_viewer_reads_but_cannot_write() {
    let rig = AdminRig::new("models_http_viewer").await;
    ensure_kek(&rig).await;
    let c = cast(&rig).await;
    let group = post(
        &rig,
        &c.platform,
        "/admin/v1/model-groups",
        &group_body(None, "global"),
    )
    .await;
    let group_id = id(&group);
    for uri in [
        "/admin/v1/model-groups",
        "/admin/v1/deployments",
        "/admin/v1/credentials",
    ] {
        assert_eq!(
            get(&rig, &c.viewer, uri).await.status,
            StatusCode::OK,
            "{uri}"
        );
    }
    assert_eq!(
        get(
            &rig,
            &c.viewer,
            &format!("/admin/v1/model-groups/{group_id}")
        )
        .await
        .status,
        StatusCode::OK
    );
    for (method, uri, body) in [
        (
            Method::POST,
            "/admin/v1/model-groups".to_owned(),
            group_body(None, "x"),
        ),
        (
            Method::PATCH,
            format!("/admin/v1/model-groups/{group_id}"),
            json!({"name": "y"}),
        ),
        (
            Method::DELETE,
            format!("/admin/v1/model-groups/{group_id}"),
            Value::Null,
        ),
        (
            Method::POST,
            "/admin/v1/deployments".to_owned(),
            deployment_body(&group_id, "https://api.example.com"),
        ),
        (
            Method::POST,
            "/admin/v1/credentials".to_owned(),
            json!({"name": "k", "kind": "api_key", "payload": {"api_key": CANARY}}),
        ),
        (
            Method::PUT,
            format!("/admin/v1/model-groups/{group_id}/fallbacks"),
            json!({"general": []}),
        ),
        (
            Method::PUT,
            "/admin/v1/routing-defaults".to_owned(),
            json!({}),
        ),
    ] {
        let body = (!body.is_null()).then_some(&body);
        let denied = call(&rig, &c.viewer, method.clone(), &uri, body, Some("\"1\"")).await;
        assert_eq!(denied.status, StatusCode::FORBIDDEN, "{method} {uri}");
    }
}

#[tokio::test]
async fn member_gets_403_on_every_write() {
    let rig = AdminRig::new("models_http_member").await;
    ensure_kek(&rig).await;
    let c = cast(&rig).await;
    let group = post(
        &rig,
        &c.org_admin,
        "/admin/v1/model-groups",
        &group_body(Some(&c.org), "own"),
    )
    .await;
    let group_id = id(&group);
    let deployment = post(
        &rig,
        &c.org_admin,
        "/admin/v1/deployments",
        &deployment_body(&group_id, "https://api.example.com"),
    )
    .await;
    let deployment_id = id(&deployment);
    let credential = post(
        &rig,
        &c.org_admin,
        "/admin/v1/credentials",
        &json!({"owner_org_id": c.org, "name": "k", "kind": "api_key", "payload": {"api_key": CANARY}}),
    )
    .await;
    let credential_id = id(&credential);
    for (method, uri, body) in [
        (
            Method::POST,
            "/admin/v1/model-groups".to_owned(),
            group_body(Some(&c.org), "x"),
        ),
        (
            Method::PATCH,
            format!("/admin/v1/model-groups/{group_id}"),
            json!({"name": "y"}),
        ),
        (
            Method::PUT,
            format!("/admin/v1/model-groups/{group_id}/visibility"),
            json!({"visibility": "private"}),
        ),
        (
            Method::PUT,
            format!("/admin/v1/model-groups/{group_id}/aliases"),
            json!({"aliases": ["a"]}),
        ),
        (
            Method::PUT,
            format!("/admin/v1/model-groups/{group_id}/fallbacks"),
            json!({"general": []}),
        ),
        (
            Method::PUT,
            format!("/admin/v1/model-groups/{group_id}/routing-policy"),
            json!({}),
        ),
        (
            Method::PUT,
            format!("/admin/v1/model-groups/{group_id}/cache-policy"),
            json!({}),
        ),
        (
            Method::DELETE,
            format!("/admin/v1/model-groups/{group_id}"),
            Value::Null,
        ),
        (
            Method::POST,
            "/admin/v1/deployments".to_owned(),
            deployment_body(&group_id, "https://api.example.com"),
        ),
        (
            Method::PATCH,
            format!("/admin/v1/deployments/{deployment_id}"),
            json!({"weight": 2}),
        ),
        (
            Method::POST,
            format!("/admin/v1/deployments/{deployment_id}/disable"),
            Value::Null,
        ),
        (
            Method::POST,
            format!("/admin/v1/deployments/{deployment_id}/test-connection"),
            Value::Null,
        ),
        (
            Method::DELETE,
            format!("/admin/v1/deployments/{deployment_id}"),
            Value::Null,
        ),
        (
            Method::POST,
            "/admin/v1/credentials".to_owned(),
            json!({"owner_org_id": c.org, "name": "z", "kind": "api_key", "payload": {"api_key": CANARY}}),
        ),
        (
            Method::PATCH,
            format!("/admin/v1/credentials/{credential_id}"),
            json!({"name": "q"}),
        ),
        (
            Method::DELETE,
            format!("/admin/v1/credentials/{credential_id}"),
            Value::Null,
        ),
    ] {
        let body = (!body.is_null()).then_some(&body);
        let denied = call(&rig, &c.member, method.clone(), &uri, body, Some("\"1\"")).await;
        assert_eq!(denied.status, StatusCode::FORBIDDEN, "{method} {uri}");
    }
}

#[tokio::test]
async fn group_lifecycle_needs_the_version_last_read() {
    let rig = AdminRig::new("models_http_lifecycle").await;
    let c = cast(&rig).await;
    let created = post(
        &rig,
        &c.platform,
        "/admin/v1/model-groups",
        &json!({"name": "fast", "aliases": ["quick"]}),
    )
    .await;
    let group_id = id(&created);
    let uri = format!("/admin/v1/model-groups/{group_id}");
    // A write without If-Match is 428, with a stale one 409.
    let missing = call(
        &rig,
        &c.platform,
        Method::PATCH,
        &uri,
        Some(&json!({"name": "fast2"})),
        None,
    )
    .await;
    assert_eq!(
        (missing.status, code(&missing.body)),
        (StatusCode::PRECONDITION_REQUIRED, "precondition_required")
    );
    let renamed = call(
        &rig,
        &c.platform,
        Method::PATCH,
        &uri,
        Some(&json!({"name": "fast2"})),
        Some("\"1\""),
    )
    .await;
    assert_eq!(renamed.status, StatusCode::OK);
    assert_eq!(renamed.etag.as_deref(), Some("\"2\""));
    let stale = call(
        &rig,
        &c.platform,
        Method::PATCH,
        &uri,
        Some(&json!({"name": "fast3"})),
        Some("\"1\""),
    )
    .await;
    assert_eq!(
        (stale.status, code(&stale.body)),
        (StatusCode::CONFLICT, "version_conflict")
    );
    let visible = call(
        &rig,
        &c.platform,
        Method::PUT,
        &format!("{uri}/visibility"),
        Some(&json!({"visibility": "public"})),
        Some("\"2\""),
    )
    .await;
    assert_eq!(visible.body["visibility"], "public");
    let aliased = call(
        &rig,
        &c.platform,
        Method::PUT,
        &format!("{uri}/aliases"),
        Some(&json!({"aliases": ["a", "b"]})),
        Some("\"3\""),
    )
    .await;
    assert_eq!(aliased.body["aliases"], json!(["a", "b"]));
    // An unknown body field is a bad request; a name that is invalid for its kind is 422.
    let unknown = call(
        &rig,
        &c.platform,
        Method::PATCH,
        &uri,
        Some(&json!({"nope": 1})),
        Some("\"4\""),
    )
    .await;
    assert_eq!(unknown.status, StatusCode::BAD_REQUEST);
    let bad = post(
        &rig,
        &c.platform,
        "/admin/v1/model-groups",
        &json!({"name": "has*star"}),
    )
    .await;
    assert_eq!(
        (bad.status, code(&bad.body)),
        (StatusCode::UNPROCESSABLE_ENTITY, "validation_failed")
    );
    assert_eq!(
        call(&rig, &c.platform, Method::DELETE, &uri, None, None)
            .await
            .status,
        StatusCode::NO_CONTENT
    );
    assert_eq!(
        get(&rig, &c.platform, &uri).await.status,
        StatusCode::NOT_FOUND
    );
}

#[tokio::test]
async fn credential_get_and_list_never_return_payload_fields() {
    let rig = AdminRig::new("models_http_credential_fields").await;
    ensure_kek(&rig).await;
    let c = cast(&rig).await;
    let created = post(
        &rig,
        &c.org_admin,
        "/admin/v1/credentials",
        &json!({"owner_org_id": c.org, "name": "k", "kind": "api_key", "payload": {"api_key": CANARY},
                "allowed_provider": "aiohttp_openai", "allowed_origins": ["https://api.example.com"]}),
    )
    .await;
    assert_eq!(created.status, StatusCode::CREATED);
    let credential_id = id(&created);
    let one = get(
        &rig,
        &c.org_admin,
        &format!("/admin/v1/credentials/{credential_id}"),
    )
    .await;
    let list = get(&rig, &c.org_admin, "/admin/v1/credentials").await;
    let expected: std::collections::BTreeSet<&str> = [
        "id",
        "owner_org_id",
        "name",
        "kind",
        "allowed_provider",
        "allowed_origins",
        "version",
        "created_at",
        "updated_at",
    ]
    .into_iter()
    .collect();
    for object in [&created.body, &one.body, &list.body["items"][0]] {
        let fields: std::collections::BTreeSet<&str> = object
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(fields, expected);
    }
    for text in [
        created.body.to_string(),
        one.body.to_string(),
        list.body.to_string(),
    ] {
        assert!(!text.contains(CANARY));
    }
    assert_eq!(one.body["allowed_provider"], "openai");
}

#[tokio::test]
async fn credential_patch_payload_is_write_only_and_returns_new_version_only() {
    let rig = AdminRig::new("models_http_credential_patch").await;
    ensure_kek(&rig).await;
    let c = cast(&rig).await;
    let created = post(
        &rig,
        &c.org_admin,
        "/admin/v1/credentials",
        &json!({"owner_org_id": c.org, "name": "k", "kind": "api_key", "payload": {"api_key": CANARY}}),
    )
    .await;
    let uri = format!("/admin/v1/credentials/{}", id(&created));
    let second = "sk-test-second-0123456789";
    let replaced = call(
        &rig,
        &c.org_admin,
        Method::PATCH,
        &uri,
        Some(&json!({"payload": {"api_key": second}})),
        Some("\"1\""),
    )
    .await;
    assert_eq!(replaced.status, StatusCode::OK);
    assert_eq!(replaced.body, json!({"version": 2}));
    assert_eq!(replaced.etag.as_deref(), Some("\"2\""));
    let renamed = call(
        &rig,
        &c.org_admin,
        Method::PATCH,
        &uri,
        Some(&json!({"name": "k2"})),
        Some("\"2\""),
    )
    .await;
    assert_eq!(renamed.body, json!({"version": 3}));
    // One of the two per request, and the version last read.
    let both = call(
        &rig,
        &c.org_admin,
        Method::PATCH,
        &uri,
        Some(&json!({"name": "k3", "payload": {"api_key": second}})),
        Some("\"3\""),
    )
    .await;
    assert_eq!(both.status, StatusCode::BAD_REQUEST);
    let stale = call(
        &rig,
        &c.org_admin,
        Method::PATCH,
        &uri,
        Some(&json!({"name": "k3"})),
        Some("\"1\""),
    )
    .await;
    assert_eq!(stale.status, StatusCode::CONFLICT);
    let missing = call(
        &rig,
        &c.org_admin,
        Method::PATCH,
        &uri,
        Some(&json!({"name": "k3"})),
        None,
    )
    .await;
    assert_eq!(missing.status, StatusCode::PRECONDITION_REQUIRED);
    let read = get(&rig, &c.org_admin, &uri).await;
    assert!(!read.body.to_string().contains(second));
    assert_eq!(read.body["name"], "k2");
    // The audit rows name the credential and never the payload.
    let audit = sqlx::query_scalar!(
        r#"SELECT concat_ws(' ', action, target_id, details::text) AS "row!" FROM audit_log"#
    )
    .fetch_all(&rig.base.pool)
    .await
    .unwrap()
    .join("\n");
    assert!(!audit.contains(CANARY) && !audit.contains(second));
}

#[tokio::test]
async fn deployment_test_connection_uses_url_policy_for_org_callers() {
    let rig = AdminRig::new("models_http_probe").await;
    let c = cast(&rig).await;
    let upstream = HttpFixture::start(None).await.unwrap();
    let draft = |owner: Option<&str>, base_url: String| {
        let mut body =
            json!({"provider": "ollama", "endpoint": {"kind": "url", "base_url": base_url}});
        if let Some(owner) = owner {
            body["owner_org_id"] = json!(owner);
        }
        body
    };
    for refused in [
        format!("http://127.0.0.1:{}/", upstream.port()),
        "http://10.0.0.5:11434".to_owned(),
    ] {
        let reply = post(
            &rig,
            &c.org_admin,
            "/admin/v1/deployments:test-connection",
            &draft(Some(&c.org), refused),
        )
        .await;
        assert_eq!(
            (reply.status, code(&reply.body)),
            (StatusCode::UNPROCESSABLE_ENTITY, "validation_failed")
        );
    }
    assert_eq!(upstream.connections(), 0);
    // The platform may check a global address on an allowed internal network.
    let allowed = post(
        &rig,
        &c.platform,
        "/admin/v1/deployments:test-connection",
        &draft(None, format!("http://127.0.0.1:{}/", upstream.port())),
    )
    .await;
    assert_eq!(allowed.status, StatusCode::OK);
    assert_eq!(
        (
            allowed.body["reachable"].clone(),
            allowed.body["status"].clone()
        ),
        (json!(true), json!(200))
    );
    // A saved deployment is checked by its writers only.
    let group = post(
        &rig,
        &c.platform,
        "/admin/v1/model-groups",
        &group_body(None, "global"),
    )
    .await;
    let saved = post(
        &rig,
        &c.platform,
        "/admin/v1/deployments",
        &deployment_body(
            &id(&group),
            &format!("http://127.0.0.1:{}/", upstream.port()),
        ),
    )
    .await;
    let uri = format!("/admin/v1/deployments/{}/test-connection", id(&saved));
    assert_eq!(
        post(&rig, &c.platform, &uri, &json!({})).await.status,
        StatusCode::OK
    );
    assert_eq!(
        post(&rig, &c.org_admin, &uri, &json!({})).await.status,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        post(&rig, &c.viewer, &uri, &json!({})).await.status,
        StatusCode::FORBIDDEN
    );
}

/// The legacy `POST /health/test_connection` (an enterprise row) is served by the deployment
/// test-connection routes, which no license feature controls: a licensed deployment, a community
/// one and one whose license lapsed get the same answers (design §8.17.2, the row of
/// `models-and-endpoints` that names no feature).
#[tokio::test]
async fn deployment_test_connection_answers_alike_licensed_and_unlicensed() {
    use crate::support::license_kit::Condition;

    const FEATURES: [&str; 2] = ["scim", "saml_sso"];
    for case in [None, Some(Condition::Community), Some(Condition::Lapsed)] {
        let rig = AdminRig::new("models_http_probe_license").await;
        let c = cast(&rig).await;
        match case {
            None => rig.base.grant(&FEATURES).await,
            Some(condition) => rig.base.condition(condition, &FEATURES).await,
        }
        let upstream = HttpFixture::start(None).await.unwrap();
        let local = format!("http://127.0.0.1:{}/", upstream.port());
        let draft = |owner: Option<&str>, base_url: &str| {
            let mut body =
                json!({"provider": "ollama", "endpoint": {"kind": "url", "base_url": base_url}});
            if let Some(owner) = owner {
                body["owner_org_id"] = json!(owner);
            }
            body
        };
        let draft_uri = "/admin/v1/deployments:test-connection";
        let refused = post(
            &rig,
            &c.org_admin,
            draft_uri,
            &draft(Some(&c.org), "http://10.0.0.5:11434"),
        )
        .await;
        assert_eq!(
            (refused.status, code(&refused.body)),
            (StatusCode::UNPROCESSABLE_ENTITY, "validation_failed"),
            "{case:?}"
        );
        let allowed = post(&rig, &c.platform, draft_uri, &draft(None, &local)).await;
        assert_eq!(allowed.status, StatusCode::OK, "{case:?}");
        assert_eq!(allowed.body["reachable"], json!(true), "{case:?}");
        assert_eq!(allowed.body["status"], json!(200), "{case:?}");

        let group = post(
            &rig,
            &c.platform,
            "/admin/v1/model-groups",
            &group_body(None, "global"),
        )
        .await;
        let saved = post(
            &rig,
            &c.platform,
            "/admin/v1/deployments",
            &deployment_body(&id(&group), &local),
        )
        .await;
        let uri = format!("/admin/v1/deployments/{}/test-connection", id(&saved));
        for (who, expected) in [
            (&c.platform, StatusCode::OK),
            (&c.org_admin, StatusCode::FORBIDDEN),
            (&c.viewer, StatusCode::FORBIDDEN),
        ] {
            assert_eq!(
                post(&rig, who, &uri, &json!({})).await.status,
                expected,
                "{case:?}"
            );
        }
    }
}

#[tokio::test]
async fn meta_providers_lists_aliases_without_a_second_adapter_entry() {
    let rig = AdminRig::new("models_http_meta").await;
    let c = cast(&rig).await;
    let reply = get(&rig, &c.member, "/admin/v1/meta/providers").await;
    assert_eq!(reply.status, StatusCode::OK);
    let providers = reply.body["providers"].as_array().unwrap();
    let ids: Vec<&str> = providers
        .iter()
        .map(|p| p["id"].as_str().unwrap())
        .collect();
    assert_eq!(
        ids,
        ["ollama", "openai"],
        "an alias has no entry of its own"
    );
    assert_eq!(providers[1]["aliases"], json!(["aiohttp_openai"]));
    // The route needs a signed-in caller.
    let anonymous = super::Req::get("/admin/v1/meta/providers")
        .send(&rig.app)
        .await;
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
    let fields = get(&rig, &c.member, "/admin/v1/meta/routing-fields").await;
    assert_eq!(fields.status, StatusCode::OK);
    assert_eq!(fields.body["fallbacks"]["max_chain_len"], 5);
}

/// A resource that exists but is not the caller's and one that does not exist answer alike: reads
/// are 404, writes are 403.
#[tokio::test]
async fn existence_oracle_table() {
    let rig = AdminRig::new("models_http_oracle").await;
    ensure_kek(&rig).await;
    let c = cast(&rig).await;
    let foreign_group = id(&post(
        &rig,
        &c.platform,
        "/admin/v1/model-groups",
        &group_body(Some(&c.other_org), "foreign"),
    )
    .await);
    let foreign_deployment = id(&post(
        &rig,
        &c.platform,
        "/admin/v1/deployments",
        &deployment_body(&foreign_group, "https://api.example.com"),
    )
    .await);
    let foreign_credential = id(&post(
        &rig,
        &c.platform,
        "/admin/v1/credentials",
        &json!({"owner_org_id": c.other_org, "name": "foreign", "kind": "api_key", "payload": {"api_key": CANARY}}),
    )
    .await);
    let nothing = ulid::Ulid::new().to_string();
    let reads = |group: &str, deployment: &str, credential: &str| {
        vec![
            format!("/admin/v1/model-groups/{group}"),
            format!("/admin/v1/model-groups/{group}/fallbacks"),
            format!("/admin/v1/model-groups/{group}/routing-policy"),
            format!("/admin/v1/model-groups/{group}/cache-policy"),
            format!("/admin/v1/deployments/{deployment}"),
            format!("/admin/v1/credentials/{credential}"),
            format!("/admin/v1/credentials/{credential}/usage"),
        ]
    };
    let real = reads(&foreign_group, &foreign_deployment, &foreign_credential);
    let missing = reads(&nothing, &nothing, &nothing);
    for (existing, absent) in real.iter().zip(&missing) {
        let seen = get(&rig, &c.org_admin, existing).await;
        let unseen = get(&rig, &c.org_admin, absent).await;
        assert_eq!(
            (seen.status, seen.body.clone()),
            (unseen.status, unseen.body),
            "{existing}"
        );
        assert_eq!(seen.status, StatusCode::NOT_FOUND);
    }
    let writes = |group: &str, deployment: &str, credential: &str| {
        vec![
            (
                Method::PATCH,
                format!("/admin/v1/model-groups/{group}"),
                json!({"name": "x"}),
            ),
            (
                Method::DELETE,
                format!("/admin/v1/model-groups/{group}"),
                Value::Null,
            ),
            (
                Method::PUT,
                format!("/admin/v1/model-groups/{group}/fallbacks"),
                json!({"general": []}),
            ),
            (
                Method::PUT,
                format!("/admin/v1/model-groups/{group}/routing-policy"),
                json!({}),
            ),
            (
                Method::PATCH,
                format!("/admin/v1/deployments/{deployment}"),
                json!({"weight": 2}),
            ),
            (
                Method::POST,
                format!("/admin/v1/deployments/{deployment}/enable"),
                Value::Null,
            ),
            (
                Method::DELETE,
                format!("/admin/v1/deployments/{deployment}"),
                Value::Null,
            ),
            (
                Method::PATCH,
                format!("/admin/v1/credentials/{credential}"),
                json!({"name": "x"}),
            ),
            (
                Method::DELETE,
                format!("/admin/v1/credentials/{credential}"),
                Value::Null,
            ),
        ]
    };
    let real = writes(&foreign_group, &foreign_deployment, &foreign_credential);
    let absent = writes(&nothing, &nothing, &nothing);
    for ((method, existing, body), (_, missing, _)) in real.iter().zip(&absent) {
        let body = (!body.is_null()).then_some(body);
        let seen = call(
            &rig,
            &c.org_admin,
            method.clone(),
            existing,
            body,
            Some("\"1\""),
        )
        .await;
        let unseen = call(
            &rig,
            &c.org_admin,
            method.clone(),
            missing,
            body,
            Some("\"1\""),
        )
        .await;
        assert_eq!(
            (seen.status, seen.body.clone()),
            (unseen.status, unseen.body),
            "{method} {existing}"
        );
        assert_eq!(seen.status, StatusCode::FORBIDDEN);
    }
}

#[tokio::test]
async fn routing_fallbacks_and_defaults_over_http() {
    let rig = AdminRig::new("models_http_routing").await;
    let c = cast(&rig).await;
    let primary = id(&post(
        &rig,
        &c.platform,
        "/admin/v1/model-groups",
        &group_body(None, "primary"),
    )
    .await);
    let backup = id(&post(
        &rig,
        &c.platform,
        "/admin/v1/model-groups",
        &group_body(None, "backup"),
    )
    .await);
    let uri = format!("/admin/v1/model-groups/{primary}/fallbacks");
    // Names and ids both name a target; the reply lists ids and the new version.
    let put = call(
        &rig,
        &c.platform,
        Method::PUT,
        &uri,
        Some(&json!({"general": ["backup"]})),
        Some("\"1\""),
    )
    .await;
    assert_eq!(put.status, StatusCode::OK);
    assert_eq!(put.body["general"], json!([backup]));
    assert_eq!(put.etag.as_deref(), Some("\"2\""));
    assert_eq!(
        get(&rig, &c.platform, &uri).await.body["general"],
        json!([backup])
    );
    // A cycle is a validation error naming the field.
    let back = format!("/admin/v1/model-groups/{backup}/fallbacks");
    let cycle = call(
        &rig,
        &c.platform,
        Method::PUT,
        &back,
        Some(&json!({"general": [primary]})),
        Some("\"1\""),
    )
    .await;
    assert_eq!(
        (cycle.status, code(&cycle.body)),
        (StatusCode::UNPROCESSABLE_ENTITY, "validation_failed")
    );
    assert_eq!(
        cycle.body["error"]["details"]["fields"][0]["path"],
        "fallbacks"
    );
    // The routing policy and cache policy are typed documents.
    let policy_uri = format!("/admin/v1/model-groups/{primary}/routing-policy");
    let bad = call(
        &rig,
        &c.platform,
        Method::PUT,
        &policy_uri,
        Some(&json!({"nope": 1})),
        Some("\"2\""),
    )
    .await;
    assert_eq!(
        (bad.status, code(&bad.body)),
        (StatusCode::UNPROCESSABLE_ENTITY, "validation_failed")
    );
    assert!(
        bad.body["error"]["details"]["fields"][0]["reason"]
            .as_str()
            .unwrap()
            .contains("nope")
    );
    let cache_uri = format!("/admin/v1/model-groups/{primary}/cache-policy");
    let cache = call(
        &rig,
        &c.platform,
        Method::PUT,
        &cache_uri,
        Some(&json!({"enabled": true, "ttl_s": 90})),
        Some("\"2\""),
    )
    .await;
    assert_eq!(cache.body["cache_policy"]["ttl_s"], 90);
    // The defaults are global and the platform's.
    let defaults = call(
        &rig,
        &c.platform,
        Method::PUT,
        "/admin/v1/routing-defaults",
        Some(&json!({})),
        None,
    )
    .await;
    assert_eq!(defaults.status, StatusCode::OK);
    assert_eq!(defaults.body["namespace"], "routing-defaults");
    assert_eq!(
        call(
            &rig,
            &c.org_admin,
            Method::PUT,
            "/admin/v1/routing-defaults",
            Some(&json!({})),
            Some("\"1\"")
        )
        .await
        .status,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        get(&rig, &c.org_admin, "/admin/v1/routing-defaults")
            .await
            .status,
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        get(&rig, &c.platform, "/admin/v1/routing-defaults")
            .await
            .status,
        StatusCode::OK
    );
}

/// The legacy routes of the model, credential, fallback and router groups are each routed to a
/// route the document has, or recorded as not applicable or owned by another phase.
#[test]
fn legacy_model_and_credential_route_parity() {
    let document: Value =
        serde_json::from_str(&litellm_api_http::admin::openapi::admin_document().unwrap()).unwrap();
    for file in ["g28-models.toml", "g32-routing.toml"] {
        let path = workspace_root()
            .join("tests/test_suite/fixtures/admin/parity")
            .join(file);
        let fixture: toml::Value = std::fs::read_to_string(&path).unwrap().parse().unwrap();
        let rows = fixture["rows"].as_array().unwrap();
        assert!(!rows.is_empty(), "{file} has no rows");
        for row in rows {
            let cells: Vec<&str> = row
                .as_array()
                .unwrap()
                .iter()
                .map(|c| c.as_str().unwrap())
                .collect();
            let [_method, legacy, disposition, target] = cells[..] else {
                panic!("{file}: a row has {} cells: {cells:?}", cells.len());
            };
            match disposition {
                "route" => {
                    let (method, route) = target.split_once(' ').unwrap();
                    assert!(
                        document["paths"][route][method.to_lowercase()].is_object(),
                        "{file}: `{legacy}` maps to `{target}`, which the document lacks"
                    );
                }
                "not_applicable" | "other_phase" => {
                    assert!(!target.is_empty(), "{file}: `{legacy}` gives no reason");
                }
                other => panic!("{file}: `{legacy}` has the disposition `{other}`"),
            }
        }
    }
}

/// Both routes that write the routing defaults run the same check: a fallback must name a live
/// global group.
#[tokio::test]
async fn settings_route_checks_routing_defaults_like_the_dedicated_route() {
    let rig = AdminRig::new("models_http_defaults_check").await;
    let c = cast(&rig).await;
    let private = id(&post(
        &rig,
        &c.platform,
        "/admin/v1/model-groups",
        &group_body(Some(&c.org), "private"),
    )
    .await);
    let global = id(&post(
        &rig,
        &c.platform,
        "/admin/v1/model-groups",
        &group_body(None, "global"),
    )
    .await);
    let with = |group: &str| json!({"fallbacks": {"generic": [group]}});
    for (method, uri) in [
        (Method::PUT, "/admin/v1/settings/routing-defaults"),
        (Method::PUT, "/admin/v1/routing-defaults"),
    ] {
        let refused = call(
            &rig,
            &c.platform,
            method.clone(),
            uri,
            Some(&with(&private)),
            None,
        )
        .await;
        assert_eq!(
            (refused.status, code(&refused.body)),
            (StatusCode::UNPROCESSABLE_ENTITY, "validation_failed"),
            "{uri}"
        );
        let unknown = call(
            &rig,
            &c.platform,
            method,
            uri,
            Some(&with(&ulid::Ulid::new().to_string())),
            None,
        )
        .await;
        assert_eq!(unknown.status, StatusCode::UNPROCESSABLE_ENTITY, "{uri}");
    }
    let ok = call(
        &rig,
        &c.platform,
        Method::PUT,
        "/admin/v1/settings/routing-defaults",
        Some(&with(&global)),
        None,
    )
    .await;
    assert_eq!(ok.status, StatusCode::OK);
}

/// A group listing carries the catalog's price and capability fields of its model, as the legacy
/// `/v2/model/info` did, and null for a group with nothing to price.
#[tokio::test]
async fn model_group_reads_carry_price_and_capability_fields() {
    let rig = AdminRig::new("models_http_info").await;
    let c = cast(&rig).await;
    let group = id(&post(
        &rig,
        &c.platform,
        "/admin/v1/model-groups",
        &group_body(None, "priced"),
    )
    .await);
    let empty = id(&post(
        &rig,
        &c.platform,
        "/admin/v1/model-groups",
        &group_body(None, "empty"),
    )
    .await);
    post(
        &rig,
        &c.platform,
        "/admin/v1/deployments",
        &deployment_body(&group, "https://api.example.com"),
    )
    .await;
    let one = get(
        &rig,
        &c.platform,
        &format!("/admin/v1/model-groups/{group}"),
    )
    .await;
    assert_eq!(one.body["info"]["input_cost_per_token"], "0.000002");
    assert_eq!(one.body["info"]["max_input_tokens"], 128_000);
    assert_eq!(one.body["info"]["supports"], json!(["function_calling"]));
    let listed = get(&rig, &c.platform, "/admin/v1/model-groups").await;
    let items = listed.body["items"].as_array().unwrap();
    let find = |name: &str| items.iter().find(|g| g["name"] == name).unwrap();
    assert_eq!(find("priced")["info"]["output_cost_per_token"], "0.000006");
    assert!(
        find("empty")["info"].is_null(),
        "no deployment, no model to price: {empty}"
    );
}

/// A video deployment states how a failed job is billed (user ruling 76): written without
/// `failed_job_billing`, by create or by patch, it is refused, and a chat model of the same adapter
/// needs no declaration.
#[tokio::test]
async fn video_deployment_without_failed_job_billing_is_refused_on_create_and_patch() {
    let rig = AdminRig::new("models_http_video_billing").await;
    ensure_kek(&rig).await;
    let c = cast(&rig).await;
    let group = id(&post(
        &rig,
        &c.platform,
        "/admin/v1/model-groups",
        &group_body(None, "video"),
    )
    .await);
    let mut video = deployment_body(&group, "https://api.example.com");
    video["upstream_model"] = json!(VIDEO_MODEL);
    let refused = post(&rig, &c.platform, "/admin/v1/deployments", &video).await;
    assert_eq!(
        (refused.status, code(&refused.body)),
        (StatusCode::UNPROCESSABLE_ENTITY, "validation_failed")
    );
    assert_eq!(
        refused.body["error"]["details"]["fields"][0]["path"],
        "params.failed_job_billing"
    );
    assert!(
        refused.body["error"]["details"]["fields"][0]["reason"]
            .as_str()
            .unwrap()
            .contains("failed_job_billing")
    );
    video["params"] = json!({"failed_job_billing": "free"});
    let declared = post(&rig, &c.platform, "/admin/v1/deployments", &video).await;
    assert_eq!(declared.status, StatusCode::CREATED);
    let cleared = call(
        &rig,
        &c.platform,
        Method::PATCH,
        &format!("/admin/v1/deployments/{}", id(&declared)),
        Some(&json!({"params": {}})),
        declared.etag.as_deref(),
    )
    .await;
    assert_eq!(
        (cleared.status, code(&cleared.body)),
        (StatusCode::UNPROCESSABLE_ENTITY, "validation_failed")
    );
    assert_eq!(
        cleared.body["error"]["details"]["fields"][0]["path"],
        "params.failed_job_billing"
    );
    let chat = post(
        &rig,
        &c.platform,
        "/admin/v1/deployments",
        &deployment_body(&group, "https://api.example.com"),
    )
    .await;
    assert_eq!(chat.status, StatusCode::CREATED);
}
