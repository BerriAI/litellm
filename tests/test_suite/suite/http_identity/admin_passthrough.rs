//! `/admin/v1/passthrough-endpoints`, `/admin/v1/provider-specs` and `/admin/v1/plugins` (plan P10
//! Task 20; design §8.11.4, §8.18.9, §7.4.6, §6.2) over the real authentication chain and the real
//! tables.

use std::sync::Arc;

use axum::Router;
use http::{Method, StatusCode};
use litellm_api_http::admin::extract::AdminAuthority;
use litellm_api_http::admin::{passthrough, plugins, provider_specs};
use litellm_api_http::session::PublicEdge;
use litellm_app::UlidGen;
use litellm_app::admin::passthrough::{HttpMethod, PassthroughAdmin, TargetCheck};
use litellm_app::admin::plugins::PluginsAdmin;
use litellm_app::admin::provider_specs::ProviderSpecsAdmin;
use litellm_app::passthrough::{Audience, Hit, PassthroughConfigService, RouteTable};
use litellm_domain::authz::Role;
use litellm_domain::ids::{CredentialId, OrgId};
use litellm_domain::passthrough::route::PassthroughRoute;
use litellm_infra_http::UrlPolicy;
use litellm_infra_postgres::admin_passthrough::PgPassthroughAdminRepo;
use litellm_infra_postgres::admin_plugins::PgPluginAdminRepo;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::passthrough::PgPassthroughRepo;
use litellm_infra_postgres::spec_attestations::PgSpecAttestationRepo;
use litellm_infra_providers_compat::spec::{ProviderSpec, spec_hash};
use litellm_infra_providers_compat::spec_source::CatalogActiveSpecs;
use litellm_ports::catalog::{StoredSpec, specs_sha256};
use litellm_ports::tenancy::NewOrg;
use serde_json::{Value, json};
use ulid::Ulid;

use super::admin_identity::{AdminRig, Browser, code};
use super::{Base, body_json, header};

/// The built-in routes of the gateway the endpoints are checked against: a real subset of the
/// server's table.
fn builtin() -> Vec<PassthroughRoute> {
    ["/v1/chat/completions", "/v1/models", "/health/live"]
        .iter()
        .map(|path| PassthroughRoute::builtin(path, &HttpMethod::DEFAULT, false).unwrap())
        .collect()
}

fn public_only() -> TargetCheck {
    Arc::new(|url| UrlPolicy::public_only().check_url(url).is_ok())
}

/// The three route groups over `base`, for the rig that merges them.
pub(super) fn routes<Au: AdminAuthority>(base: &Base, auth: Au, edge: PublicEdge) -> Router {
    let endpoints = Arc::new(PassthroughAdmin::new(
        PgPassthroughAdminRepo::new(&base.pools),
        PgIdempotencyRepo::new(&base.pools),
        UlidGen,
        builtin(),
        public_only(),
        public_only(),
    ));
    let specs = Arc::new(ProviderSpecsAdmin::new(
        CatalogActiveSpecs::new(PgCatalogStore::new(&base.pools, Arc::new(UlidGen))),
        PgSpecAttestationRepo::new(&base.pools),
    ));
    let instances = Arc::new(PluginsAdmin::new(
        PgPluginAdminRepo::new(&base.pools),
        PgIdempotencyRepo::new(&base.pools),
        UlidGen,
    ));
    passthrough::router(auth.clone(), endpoints, edge.clone())
        .merge(provider_specs::router(auth.clone(), specs, edge.clone()))
        .merge(plugins::router(auth, instances, edge))
}

async fn platform(rig: &AdminRig) -> Browser {
    rig.bootstrap().await;
    rig.admin_browser().await
}

async fn org_admin(rig: &AdminRig) -> Browser {
    rig.browser_with("org-admin@example.test", None, true).await
}

async fn second_org(rig: &AdminRig) -> OrgId {
    let base = &rig.base;
    base.tenancy
        .create_org(
            &base.root,
            NewOrg {
                name: "other-org".to_owned(),
            },
        )
        .await
        .unwrap()
}

async fn credential(rig: &AdminRig, owner: Option<OrgId>, name: &str) -> CredentialId {
    let id = CredentialId::new(Ulid::new());
    sqlx::query!(
        "INSERT INTO credentials (id, owner_org, name, credential_kind, ciphertext, wrapped_dek, kek_id)
         VALUES ($1, $2, $3, 'api_key', $4, $5, 'test-kek')",
        to_uuid(id.ulid()),
        owner.map(|o| to_uuid(o.ulid())),
        name,
        &b"sealed"[..],
        &b"wrapped"[..],
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
    id
}

async fn post(
    rig: &AdminRig,
    who: &Browser,
    uri: &str,
    idem: &str,
    body: &Value,
) -> (StatusCode, Value) {
    let resp = who
        .write(Method::POST, uri)
        .header("idempotency-key", idem)
        .json(body)
        .send(&rig.app)
        .await;
    let status = resp.status();
    (status, body_json(resp).await)
}

async fn get(rig: &AdminRig, who: &Browser, uri: &str) -> (StatusCode, Value, Option<String>) {
    let resp = who.get(uri).send(&rig.app).await;
    let status = resp.status();
    let etag = header(&resp, "etag");
    (status, body_json(resp).await, etag)
}

async fn patch(
    rig: &AdminRig,
    who: &Browser,
    uri: &str,
    if_match: Option<&str>,
    body: &Value,
) -> (StatusCode, Value) {
    let mut req = who.write(Method::PATCH, uri);
    if let Some(version) = if_match {
        req = req.header("if-match", version);
    }
    let resp = req.json(body).send(&rig.app).await;
    let status = resp.status();
    (status, body_json(resp).await)
}

async fn delete(rig: &AdminRig, who: &Browser, uri: &str) -> StatusCode {
    who.write(Method::DELETE, uri).send(&rig.app).await.status()
}

fn field_path(body: &Value) -> &str {
    body["error"]["details"]["fields"][0]["path"]
        .as_str()
        .unwrap_or("")
}

/// A create body stating the price every endpoint must state (ruling 107): free unless a test sets
/// another.
fn endpoint(org: Option<OrgId>, path: &str, target: &str) -> Value {
    let mut body = json!({"path": path, "target": target, "cost_per_request": "0"});
    if let Some(org) = org {
        body["org_id"] = json!(org.to_string());
    }
    body
}

async fn audit_count(rig: &AdminRig, action: &str, target: &str) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = $1 AND target_id = $2"#,
        action,
        target
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap()
}

async fn global_revision(rig: &AdminRig) -> i64 {
    sqlx::query_scalar!("SELECT revision FROM config_revision WHERE org_id IS NULL")
        .fetch_one(&rig.base.pool)
        .await
        .unwrap()
}

const UPSTREAM: &str = "https://upstream.example.test/api";

#[tokio::test]
async fn org_admin_endpoint_requires_auth_and_public_only_target() {
    let rig = AdminRig::new("pt_org_endpoint").await;
    platform(&rig).await;
    let oa = org_admin(&rig).await;
    let org = rig.base.org;

    let mut open = endpoint(Some(org), "/acme/open", UPSTREAM);
    open["auth"] = json!("none");
    let (status, body) = post(&rig, &oa, "/admin/v1/passthrough-endpoints", "k1", &open).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(field_path(&body), "auth");

    for target in [
        "http://10.0.0.5/internal",
        "http://127.0.0.1:9000/x",
        "http://169.254.169.254/latest",
        "http://metadata.google.internal/computeMetadata",
    ] {
        let (status, body) = post(
            &rig,
            &oa,
            "/admin/v1/passthrough-endpoints",
            "k2",
            &endpoint(Some(org), "/acme/internal", target),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{target}");
        assert_eq!(field_path(&body), "target", "{target}");
    }

    let (status, made) = post(
        &rig,
        &oa,
        "/admin/v1/passthrough-endpoints",
        "k3",
        &endpoint(Some(org), "/acme/echo", UPSTREAM),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(made["auth"], "required");
    assert_eq!(made["org_id"], json!(org.to_string()));

    // The administrator of an organization writes neither the gateway-wide endpoints nor another
    // organization's.
    let (status, denied) = post(
        &rig,
        &oa,
        "/admin/v1/passthrough-endpoints",
        "k4",
        &endpoint(None, "/acme/global", UPSTREAM),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(code(&denied), "forbidden");
    let other = second_org(&rig).await;
    let (status, _) = post(
        &rig,
        &oa,
        "/admin/v1/passthrough-endpoints",
        "k5",
        &endpoint(Some(other), "/other/echo", UPSTREAM),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn org_endpoint_injects_only_its_own_credential() {
    let rig = AdminRig::new("pt_credential_owner").await;
    platform(&rig).await;
    let oa = org_admin(&rig).await;
    let org = rig.base.org;
    let other = second_org(&rig).await;
    let own = credential(&rig, Some(org), "own").await;
    let foreign = credential(&rig, Some(other), "foreign").await;
    let global = credential(&rig, None, "platform").await;
    for (key, credential) in [("c1", foreign), ("c2", global)] {
        let mut body = endpoint(Some(org), "/acme/cred", UPSTREAM);
        body["credential_id"] = json!(credential.to_string());
        let (status, refused) =
            post(&rig, &oa, "/admin/v1/passthrough-endpoints", key, &body).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{key}");
        assert_eq!(field_path(&refused), "credential_id", "{key}");
    }
    let mut body = endpoint(Some(org), "/acme/cred", UPSTREAM);
    body["credential_id"] = json!(own.to_string());
    let (status, made) = post(&rig, &oa, "/admin/v1/passthrough-endpoints", "c3", &body).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(made["credential_id"], json!(own.to_string()));
    // The credential is an id; its payload is nowhere in the reply.
    assert!(!made.to_string().contains("sealed"));
}

#[tokio::test]
async fn auth_none_is_platform_global_only() {
    let rig = AdminRig::new("pt_auth_none").await;
    let admin = platform(&rig).await;
    let mut open = endpoint(None, "/public/status", UPSTREAM);
    open["auth"] = json!("none");
    let (status, made) = post(&rig, &admin, "/admin/v1/passthrough-endpoints", "n1", &open).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(made["auth"], "none");

    // Without authentication an endpoint costs nothing and injects no credential.
    let credential = credential(&rig, None, "platform").await;
    let mut with_credential = open.clone();
    with_credential["path"] = json!("/public/other");
    with_credential["credential_id"] = json!(credential.to_string());
    let (status, refused) = post(
        &rig,
        &admin,
        "/admin/v1/passthrough-endpoints",
        "n2",
        &with_credential,
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(field_path(&refused), "auth");
    let mut priced = open.clone();
    priced["path"] = json!("/public/priced");
    priced["cost_per_request"] = json!("0.01");
    let (status, _) = post(
        &rig,
        &admin,
        "/admin/v1/passthrough-endpoints",
        "n3",
        &priced,
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // An administrator of an organization cannot make a gateway-wide endpoint, and an
    // organization's endpoint cannot go without authentication even for the platform.
    let oa = org_admin(&rig).await;
    let (status, _) = post(&rig, &oa, "/admin/v1/passthrough-endpoints", "n4", &open).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let mut org_open = endpoint(Some(rig.base.org), "/acme/none", UPSTREAM);
    org_open["auth"] = json!("none");
    let (status, _) = post(
        &rig,
        &admin,
        "/admin/v1/passthrough-endpoints",
        "n5",
        &org_open,
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn path_conflicting_with_a_builtin_route_is_422() {
    let rig = AdminRig::new("pt_builtin_path").await;
    let admin = platform(&rig).await;
    for (key, path) in [
        ("b1", "/v1/chat/completions"),
        ("b2", "/health/live"),
        ("b3", "/admin/v1/keys"),
        ("b4", "/auth/v1/anything"),
        ("b5", "/ui"),
        ("b6", "/not/absolute/../dots"),
        ("b7", "/trailing/"),
    ] {
        let (status, body) = post(
            &rig,
            &admin,
            "/admin/v1/passthrough-endpoints",
            key,
            &endpoint(None, path, UPSTREAM),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{path}");
        assert_eq!(field_path(&body), "path", "{path}");
    }
    // A path below a built-in one is the operator's own.
    let (status, _) = post(
        &rig,
        &admin,
        "/admin/v1/passthrough-endpoints",
        "b8",
        &endpoint(None, "/v1/chat/completions/legacy", UPSTREAM),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
}

#[tokio::test]
async fn write_bumps_revision_and_route_is_live_without_restart() {
    let rig = AdminRig::new("pt_live_route").await;
    let admin = platform(&rig).await;
    let before = global_revision(&rig).await;
    let (status, made) = post(
        &rig,
        &admin,
        "/admin/v1/passthrough-endpoints",
        "l1",
        &endpoint(None, "/vendor/echo", UPSTREAM),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let id = made["id"].as_str().unwrap().to_owned();
    assert!(
        global_revision(&rig).await > before,
        "a global write bumps the global revision"
    );
    assert_eq!(
        audit_count(&rig, "passthrough_endpoint.create", &id).await,
        1
    );

    // A route table that rereads the registry (what every instance does on its interval) serves
    // the endpoint; a deleted one is gone again.
    let table = Arc::new(RouteTable::new(builtin(), true));
    let service = PassthroughConfigService::new(
        Arc::new(PgPassthroughRepo::new(&rig.base.pools)),
        Arc::clone(&table),
        Arc::new(UlidGen),
        1 << 20,
    );
    service.reload().await.unwrap();
    assert!(matches!(
        table.lookup(HttpMethod::Post, "/vendor/echo", Audience::Global),
        Hit::Endpoint(_)
    ));
    let status = delete(
        &rig,
        &admin,
        &format!("/admin/v1/passthrough-endpoints/{id}"),
    )
    .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert_eq!(
        audit_count(&rig, "passthrough_endpoint.delete", &id).await,
        1
    );
    service.reload().await.unwrap();
    assert!(matches!(
        table.lookup(HttpMethod::Post, "/vendor/echo", Audience::Global),
        Hit::Pass
    ));
}

#[tokio::test]
async fn endpoint_update_needs_the_version_last_read() {
    let rig = AdminRig::new("pt_if_match").await;
    let admin = platform(&rig).await;
    let (_, made) = post(
        &rig,
        &admin,
        "/admin/v1/passthrough-endpoints",
        "u1",
        &endpoint(None, "/vendor/one", UPSTREAM),
    )
    .await;
    let uri = format!(
        "/admin/v1/passthrough-endpoints/{}",
        made["id"].as_str().unwrap()
    );
    let change = json!({"allow_streaming": true, "max_cost_per_request": null});
    let (status, body) = patch(&rig, &admin, &uri, None, &change).await;
    assert_eq!(status, StatusCode::PRECONDITION_REQUIRED);
    assert_eq!(code(&body), "precondition_required");
    let (status, body) = patch(&rig, &admin, &uri, Some("\"7\""), &change).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(code(&body), "version_conflict");
    let (status, updated) = patch(&rig, &admin, &uri, Some("\"1\""), &change).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(updated["allow_streaming"], true);
    assert_eq!(updated["version"], 2);
    let (status, read, etag) = get(&rig, &admin, &uri).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(read["version"], 2);
    assert_eq!(etag.as_deref(), Some("\"2\""));
    // A patch that breaks a rule is refused and leaves the endpoint alone.
    let (status, body) = patch(
        &rig,
        &admin,
        &uri,
        Some("\"2\""),
        &json!({"path": "/v1/chat/completions"}),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(field_path(&body), "path");
    assert_eq!(
        audit_count(
            &rig,
            "passthrough_endpoint.update",
            made["id"].as_str().unwrap()
        )
        .await,
        1
    );
}

#[tokio::test]
async fn endpoint_create_is_idempotent() {
    let rig = AdminRig::new("pt_idempotent").await;
    let admin = platform(&rig).await;
    let body = endpoint(None, "/vendor/idem", UPSTREAM);
    let missing = admin
        .write(Method::POST, "/admin/v1/passthrough-endpoints")
        .json(&body)
        .send(&rig.app)
        .await;
    assert_eq!(missing.status(), StatusCode::BAD_REQUEST);
    assert_eq!(code(&body_json(missing).await), "idempotency_key_required");
    let (status, first) = post(&rig, &admin, "/admin/v1/passthrough-endpoints", "i1", &body).await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, replay) = post(&rig, &admin, "/admin/v1/passthrough-endpoints", "i1", &body).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(replay["id"], first["id"]);
    let other = endpoint(None, "/vendor/other", UPSTREAM);
    let (status, mismatch) = post(
        &rig,
        &admin,
        "/admin/v1/passthrough-endpoints",
        "i1",
        &other,
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(code(&mismatch), "idempotency_mismatch");
    let count = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM passthrough_endpoints WHERE path = '/vendor/idem'"#
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(count, 1);
}

#[tokio::test]
async fn endpoint_reads_and_writes_do_not_reveal_other_organizations() {
    let rig = AdminRig::new("pt_oracle").await;
    let admin = platform(&rig).await;
    let oa = org_admin(&rig).await;
    let other = second_org(&rig).await;
    let (_, foreign) = post(
        &rig,
        &admin,
        "/admin/v1/passthrough-endpoints",
        "o1",
        &endpoint(Some(other), "/other/echo", UPSTREAM),
    )
    .await;
    let (_, global) = post(
        &rig,
        &admin,
        "/admin/v1/passthrough-endpoints",
        "o2",
        &endpoint(None, "/vendor/global", UPSTREAM),
    )
    .await;
    let (_, own) = post(
        &rig,
        &admin,
        "/admin/v1/passthrough-endpoints",
        "o3",
        &endpoint(Some(rig.base.org), "/acme/own", UPSTREAM),
    )
    .await;
    let missing = Ulid::new();
    // Reads: another organization's, a gateway-wide one and a missing one are alike not found.
    for id in [
        foreign["id"].as_str().unwrap().to_owned(),
        global["id"].as_str().unwrap().to_owned(),
        missing.to_string(),
    ] {
        let (status, body, _) =
            get(&rig, &oa, &format!("/admin/v1/passthrough-endpoints/{id}")).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{id}");
        assert_eq!(code(&body), "not_found");
    }
    // Writes: all alike forbidden.
    for id in [
        foreign["id"].as_str().unwrap().to_owned(),
        global["id"].as_str().unwrap().to_owned(),
        missing.to_string(),
    ] {
        let uri = format!("/admin/v1/passthrough-endpoints/{id}");
        let (status, _) = patch(
            &rig,
            &oa,
            &uri,
            Some("\"1\""),
            &json!({"allow_streaming": true}),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{id}");
        assert_eq!(delete(&rig, &oa, &uri).await, StatusCode::FORBIDDEN, "{id}");
    }
    // The listing holds the caller's own endpoints and nothing else.
    let (status, listed, _) = get(&rig, &oa, "/admin/v1/passthrough-endpoints").await;
    assert_eq!(status, StatusCode::OK);
    let ids: Vec<&str> = listed["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, [own["id"].as_str().unwrap()]);
    let (_, all, _) = get(&rig, &admin, "/admin/v1/passthrough-endpoints").await;
    assert_eq!(all["items"].as_array().unwrap().len(), 3);
}

#[tokio::test]
async fn member_and_platform_viewer_cannot_write_endpoints() {
    let rig = AdminRig::new("pt_roles").await;
    platform(&rig).await;
    let viewer = rig
        .browser_with("viewer@example.test", Some(Role::PlatformViewer), false)
        .await;
    let (status, _) = post(
        &rig,
        &viewer,
        "/admin/v1/passthrough-endpoints",
        "r1",
        &endpoint(None, "/vendor/viewer", UPSTREAM),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _, _) = get(&rig, &viewer, "/admin/v1/passthrough-endpoints").await;
    assert_eq!(status, StatusCode::OK);
    let plain = rig.browser_with("plain@example.test", None, false).await;
    let (status, _) = post(
        &rig,
        &plain,
        "/admin/v1/passthrough-endpoints",
        "r2",
        &endpoint(None, "/vendor/plain", UPSTREAM),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _, _) = get(&rig, &plain, "/admin/v1/passthrough-endpoints").await;
    assert_eq!(status, StatusCode::FORBIDDEN);
}

#[test]
fn legacy_config_route_parity() {
    let rows: toml::Table = toml::from_str(include_str!(
        "../../fixtures/admin/parity/g11-passthrough-config.toml"
    ))
    .unwrap();
    let rows = rows["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 6, "every A.2 g11 row has a disposition");
    let document: Value =
        serde_json::from_str(&litellm_api_http::admin::openapi::admin_document().unwrap()).unwrap();
    for row in rows {
        let row = row.as_array().unwrap();
        let disposition = row[2].as_str().unwrap();
        assert_eq!(disposition, "route");
        let (method, path) = row[3].as_str().unwrap().split_once(' ').unwrap();
        assert!(
            document["paths"][path][method.to_ascii_lowercase()].is_object(),
            "{method} {path} is in the OpenAPI document"
        );
    }
}

// Provider specs.

const SPEC_TEMPLATE: &str = r#"
schema_version = 1
id = "{ID}"
family = "compat_config"
trust = "{TRUST}"

[endpoint]
base_url = "https://api.acme.test/v1"
base_url_override = "deployment"

[auth]
kind = "header"
header = "Authorization"
format = "Bearer {key}"

[protocols.chat]
stream = true
stream_usage = "stream_options"

[params.chat]
output_cap = "max_tokens"
supported = ["temperature", "max_tokens", "stream", "stream_options"]

[usage]
source = "upstream"
mapping = "openai_chat"

[settlement]
proven_zero = [400, 401, 429]

[cost_bound]
input = "context_window"
output_cap_enforced = true
default_output_cap = "catalog"
image_input = "unbounded"
tool_schema_overhead = "context_window"
"#;

pub(super) fn stored_spec(id: &str, trust: &str) -> StoredSpec {
    let content = SPEC_TEMPLATE.replace("{ID}", id).replace("{TRUST}", trust);
    let canonical = ProviderSpec::from_toml(&content)
        .unwrap()
        .canonical_toml()
        .unwrap();
    StoredSpec {
        spec_id: id.to_owned(),
        spec_hash: spec_hash(&canonical),
        content,
    }
}

/// Activates a price catalog version that pins `specs`.
pub(super) async fn pin_specs(rig: &AdminRig, specs: &[StoredSpec]) {
    let pool = &rig.base.pool;
    sqlx::query!("UPDATE catalog_versions SET is_active = false WHERE doc_kind = 'price_catalog'")
        .execute(pool)
        .await
        .unwrap();
    let version = to_uuid(Ulid::new());
    let content_sha = "0".repeat(64);
    sqlx::query!(
        "INSERT INTO catalog_versions
           (id, doc_kind, content_sha256, content_gz, specs_sha256, entry_count, load_report,
            source, is_active, activated_at)
         VALUES ($1, 'price_catalog', $2, $3, $4, 0, '{}'::jsonb, 'embedded', true, now())",
        version,
        content_sha,
        &b"unused"[..],
        specs_sha256(specs),
    )
    .execute(pool)
    .await
    .unwrap();
    for spec in specs {
        sqlx::query!(
            "INSERT INTO catalog_provider_specs (catalog_version_id, spec_id, spec_hash, content)
             VALUES ($1, $2, $3, $4)",
            version,
            spec.spec_id,
            hex::encode(spec.spec_hash),
            spec.content,
        )
        .execute(pool)
        .await
        .unwrap();
    }
}

fn evidence() -> Value {
    json!([{
        "url": "https://docs.acme.test/billing",
        "checked_on": "2026-11-10",
        "quote": "output is capped at max_tokens"
    }])
}

fn spec_entry<'a>(listed: &'a Value, id: &str) -> &'a Value {
    listed["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["id"] == id)
        .unwrap()
}

#[tokio::test]
async fn attestation_requires_matching_current_hash() {
    let rig = AdminRig::new("ps_hash").await;
    let admin = platform(&rig).await;
    let acme = stored_spec("acme_ai", "attested");
    let builtin_spec = stored_spec("mistral", "builtin");
    pin_specs(&rig, &[acme.clone(), builtin_spec.clone()]).await;

    let (status, listed, _) = get(&rig, &admin, "/admin/v1/provider-specs").await;
    assert_eq!(status, StatusCode::OK);
    let entry = spec_entry(&listed, "acme_ai");
    assert_eq!(entry["hash"], hex::encode(acme.spec_hash));
    assert_eq!(entry["trust"], "attested");
    assert_eq!(entry["attested"], false);
    assert_eq!(spec_entry(&listed, "mistral")["trust"], "builtin");

    let uri = "/admin/v1/provider-specs/acme_ai/attestations";
    // The hash of text nobody read (not the spec in force) is a conflict and writes nothing.
    let (status, body) = post(
        &rig,
        &admin,
        uri,
        "a0",
        &json!({"spec_hash": hex::encode([9u8; 32]), "contract_evidence": evidence()}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(code(&body), "version_conflict");
    let rows = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM provider_spec_attestations"#)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap();
    assert_eq!(rows, 0);
    // Malformed hash and missing evidence are validation errors.
    let (status, body) = post(
        &rig,
        &admin,
        uri,
        "a1",
        &json!({"spec_hash": "nothex", "contract_evidence": evidence()}),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(field_path(&body), "spec_hash");
    let (status, body) = post(
        &rig,
        &admin,
        uri,
        "a2",
        &json!({"spec_hash": hex::encode(acme.spec_hash), "contract_evidence": []}),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(field_path(&body), "contract_evidence");
    // A built-in spec needs none; an unknown one is not found.
    let (status, _) = post(
        &rig,
        &admin,
        "/admin/v1/provider-specs/mistral/attestations",
        "a3",
        &json!({"spec_hash": hex::encode(builtin_spec.spec_hash), "contract_evidence": evidence()}),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    let (status, _) = post(
        &rig,
        &admin,
        "/admin/v1/provider-specs/ghost/attestations",
        "a4",
        &json!({"spec_hash": hex::encode(acme.spec_hash), "contract_evidence": evidence()}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    // The matching hash attests.
    let (status, done) = post(
        &rig,
        &admin,
        uri,
        "a5",
        &json!({"spec_hash": hex::encode(acme.spec_hash), "contract_evidence": evidence()}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(done["attested"], true);
    let (_, listed, _) = get(&rig, &admin, "/admin/v1/provider-specs").await;
    assert_eq!(spec_entry(&listed, "acme_ai")["attested"], true);
}

#[tokio::test]
async fn only_platform_admin_attests() {
    let rig = AdminRig::new("ps_roles").await;
    let admin = platform(&rig).await;
    let acme = stored_spec("acme_ai", "attested");
    pin_specs(&rig, std::slice::from_ref(&acme)).await;
    let body = json!({"spec_hash": hex::encode(acme.spec_hash), "contract_evidence": evidence()});
    let uri = "/admin/v1/provider-specs/acme_ai/attestations";
    let oa = org_admin(&rig).await;
    let viewer = rig
        .browser_with("viewer@example.test", Some(Role::PlatformViewer), false)
        .await;
    let plain = rig.browser_with("plain@example.test", None, false).await;
    for (who, key) in [(&oa, "p1"), (&viewer, "p2"), (&plain, "p3")] {
        let (status, denied) = post(&rig, who, uri, key, &body).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{key}");
        assert_eq!(code(&denied), "forbidden");
    }
    // The platform viewer reads the list; an organization's administrator does not.
    let (status, _, _) = get(&rig, &viewer, "/admin/v1/provider-specs").await;
    assert_eq!(status, StatusCode::OK);
    let (status, _, _) = get(&rig, &oa, "/admin/v1/provider-specs").await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let rows = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM provider_spec_attestations"#)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap();
    assert_eq!(rows, 0, "no refused request attested anything");
    let (status, _) = post(&rig, &admin, uri, "p4", &body).await;
    assert_eq!(status, StatusCode::CREATED);
}

#[tokio::test]
async fn attestation_is_audited() {
    let rig = AdminRig::new("ps_audit").await;
    let admin = platform(&rig).await;
    let acme = stored_spec("acme_ai", "attested");
    pin_specs(&rig, std::slice::from_ref(&acme)).await;
    let (status, _) = post(
        &rig,
        &admin,
        "/admin/v1/provider-specs/acme_ai/attestations",
        "d1",
        &json!({"spec_hash": hex::encode(acme.spec_hash), "contract_evidence": evidence()}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    // The attestation repository writes the audit row in the transaction of the attestation.
    assert_eq!(
        audit_count(&rig, "provider_spec.attested", "acme_ai").await,
        1
    );
    let details = sqlx::query_scalar!(
        r#"SELECT details AS "details!" FROM audit_log WHERE action = 'provider_spec.attested'"#
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(details["spec_hash"], hex::encode(acme.spec_hash));
}

// Plugins.

fn plugin(owner: Option<OrgId>, kind: &str, position: u32) -> Value {
    let mut body = json!({"kind": kind, "position": position, "params": {"max_tokens": 10}});
    if let Some(owner) = owner {
        body["owner_org"] = json!(owner.to_string());
    }
    body
}

#[tokio::test]
async fn global_plugin_is_platform_only_and_private_plugin_is_org_admin() {
    let rig = AdminRig::new("pl_roles").await;
    let admin = platform(&rig).await;
    let oa = org_admin(&rig).await;
    let org = rig.base.org;
    let (status, global) = post(
        &rig,
        &admin,
        "/admin/v1/plugins",
        "g1",
        &plugin(None, "compress", 1),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, denied) = post(
        &rig,
        &oa,
        "/admin/v1/plugins",
        "g2",
        &plugin(None, "compress", 2),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(code(&denied), "forbidden");
    let (status, private) = post(
        &rig,
        &oa,
        "/admin/v1/plugins",
        "g3",
        &plugin(Some(org), "compress", 3),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let other = second_org(&rig).await;
    let (status, _) = post(
        &rig,
        &oa,
        "/admin/v1/plugins",
        "g4",
        &plugin(Some(other), "compress", 4),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    let global_uri = format!("/admin/v1/plugins/{}", global["id"].as_str().unwrap());
    let private_uri = format!("/admin/v1/plugins/{}", private["id"].as_str().unwrap());
    // The organization's administrator neither sees nor changes the gateway-wide plugin.
    let (status, _, _) = get(&rig, &oa, &global_uri).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = patch(
        &rig,
        &oa,
        &global_uri,
        Some("\"1\""),
        &json!({"enabled": false}),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(delete(&rig, &oa, &global_uri).await, StatusCode::FORBIDDEN);
    let (status, listed, _) = get(&rig, &oa, "/admin/v1/plugins").await;
    assert_eq!(status, StatusCode::OK);
    let ids: Vec<&str> = listed["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, [private["id"].as_str().unwrap()]);
    // It manages its own: version-checked changes and a delete, each audited.
    let (status, body) = patch(&rig, &oa, &private_uri, None, &json!({"enabled": false})).await;
    assert_eq!(status, StatusCode::PRECONDITION_REQUIRED);
    assert_eq!(code(&body), "precondition_required");
    let (status, body) = patch(
        &rig,
        &oa,
        &private_uri,
        Some("\"9\""),
        &json!({"enabled": false}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(code(&body), "version_conflict");
    let (status, updated) = patch(
        &rig,
        &oa,
        &private_uri,
        Some("\"1\""),
        &json!({"enabled": false, "position": 7}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(updated["enabled"], false);
    assert_eq!(updated["position"], 7);
    assert_eq!(updated["version"], 2);
    let id = private["id"].as_str().unwrap();
    assert_eq!(audit_count(&rig, "plugin.create", id).await, 1);
    assert_eq!(audit_count(&rig, "plugin.update", id).await, 1);
    assert_eq!(
        delete(&rig, &oa, &private_uri).await,
        StatusCode::NO_CONTENT
    );
    assert_eq!(audit_count(&rig, "plugin.delete", id).await, 1);
    let (status, _, _) = get(&rig, &oa, &private_uri).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn params_never_expose_secret_values() {
    let rig = AdminRig::new("pl_secrets").await;
    let admin = platform(&rig).await;
    // A secret-shaped parameter is refused at the write, at any depth.
    for params in [
        json!({"api_key": "sk-canary-value"}),
        json!({"nested": {"client_secret": "sk-canary-value"}}),
        json!({"list": [{"access_token": "sk-canary-value"}]}),
    ] {
        let mut body = plugin(None, "vendor_filter", 1);
        body["params"] = params;
        let (status, refused) = post(&rig, &admin, "/admin/v1/plugins", "s1", &body).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(field_path(&refused).starts_with("params"));
        assert!(!refused.to_string().contains("sk-canary-value"));
    }
    // `max_tokens` is a count, not a token.
    let mut ok_body = plugin(None, "vendor_filter", 1);
    ok_body["params"] = json!({"max_tokens": 128, "mode": "strict"});
    let (status, made) = post(&rig, &admin, "/admin/v1/plugins", "s2", &ok_body).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(made["params"]["max_tokens"], 128);
    // A row that holds one anyway (written some other way) is shown redacted.
    let legacy = to_uuid(Ulid::new());
    sqlx::query!(
        "INSERT INTO plugins (id, kind, position, params)
         VALUES ($1, 'legacy_filter', 9, '{\"api_key\": \"sk-canary-value\", \"mode\": \"x\"}')",
        legacy
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
    let id = litellm_infra_postgres::ids::from_uuid(legacy);
    let (status, shown, _) = get(&rig, &admin, &format!("/admin/v1/plugins/{id}")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(shown["params"]["api_key"], "***");
    assert_eq!(shown["params"]["mode"], "x");
    let (_, listed, _) = get(&rig, &admin, "/admin/v1/plugins").await;
    assert!(!listed.to_string().contains("sk-canary-value"));
    // The audit rows and idempotency records of the writes name no parameter.
    let holders = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log t WHERE t::text LIKE '%sk-canary-value%'"#
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(holders, 0);
}

#[tokio::test]
async fn plugin_credential_belongs_to_the_plugins_owner_and_create_is_idempotent() {
    let rig = AdminRig::new("pl_credential").await;
    let admin = platform(&rig).await;
    let oa = org_admin(&rig).await;
    let org = rig.base.org;
    let own = credential(&rig, Some(org), "own").await;
    let global = credential(&rig, None, "platform").await;
    // A private plugin never takes a gateway-wide credential, nor a gateway-wide plugin a private one.
    let mut body = plugin(Some(org), "vendor_filter", 1);
    body["credential_id"] = json!(global.to_string());
    let (status, refused) = post(&rig, &oa, "/admin/v1/plugins", "c1", &body).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(field_path(&refused), "credential_id");
    let mut body = plugin(None, "vendor_filter", 1);
    body["credential_id"] = json!(own.to_string());
    let (status, _) = post(&rig, &admin, "/admin/v1/plugins", "c2", &body).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    let mut body = plugin(Some(org), "vendor_filter", 1);
    body["credential_id"] = json!(own.to_string());
    let (status, first) = post(&rig, &oa, "/admin/v1/plugins", "c3", &body).await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, replay) = post(&rig, &oa, "/admin/v1/plugins", "c3", &body).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(replay["id"], first["id"]);
    let mut other = body.clone();
    other["position"] = json!(2);
    let (status, mismatch) = post(&rig, &oa, "/admin/v1/plugins", "c3", &other).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(code(&mismatch), "idempotency_mismatch");
    let count = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM plugins"#)
        .fetch_one(&rig.base.pool)
        .await
        .unwrap();
    assert_eq!(count, 1);
    // A kind that is not a plain name is refused.
    let (status, bad) = post(
        &rig,
        &oa,
        "/admin/v1/plugins",
        "c4",
        &plugin(Some(org), "Bad Kind", 1),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(field_path(&bad), "kind");
}

#[test]
fn cloud_provider_passthrough_rows_are_served_or_waived_with_a_reason() {
    super::admin_parity::check(&["g11-provider-passthrough"]);
}

/// Every usage parser is capped at a positive `max_cost_per_request`: one that reads the reported
/// cost (user ruling 78) and one that reads only tokens (ruling 106). Without a cap, or with a cap
/// of 0, it is refused on create and on patch; with one it is accepted.
#[tokio::test]
async fn usage_parser_without_positive_max_cost_is_refused_on_create_and_patch() {
    let rig = AdminRig::new("pt_cost_uncapped").await;
    let admin = platform(&rig).await;
    let uri = "/admin/v1/passthrough-endpoints";
    let mut uncapped = endpoint(None, "/vendor/reported", UPSTREAM);
    uncapped["usage_parser"] = json!({"cost": "$.cost"});
    let (status, refused) = post(&rig, &admin, uri, "c1", &uncapped).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(field_path(&refused), "max_cost_per_request");

    let mut capped = uncapped.clone();
    capped["max_cost_per_request"] = json!("1");
    let (status, made) = post(&rig, &admin, uri, "c2", &capped).await;
    assert_eq!(status, StatusCode::CREATED);
    let endpoint_uri = format!("{uri}/{}", made["id"].as_str().unwrap());
    let (status, body) = patch(
        &rig,
        &admin,
        &endpoint_uri,
        Some("\"1\""),
        &json!({"max_cost_per_request": null}),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(field_path(&body), "max_cost_per_request");

    let mut tokens = endpoint(None, "/vendor/tokens", UPSTREAM);
    tokens["usage_parser"] = json!({"input_tokens": "$.usage.in"});
    let (status, refused) = post(&rig, &admin, uri, "c3", &tokens).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(field_path(&refused), "max_cost_per_request");
    let mut zero_cap = tokens.clone();
    zero_cap["max_cost_per_request"] = json!("0");
    let (status, refused) = post(&rig, &admin, uri, "c4", &zero_cap).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(field_path(&refused), "max_cost_per_request");
    let mut capped_tokens = tokens.clone();
    capped_tokens["max_cost_per_request"] = json!("0.5");
    let (status, made) = post(&rig, &admin, uri, "c5", &capped_tokens).await;
    assert_eq!(status, StatusCode::CREATED);
    let tokens_uri = format!("{uri}/{}", made["id"].as_str().unwrap());
    let (status, body) = patch(
        &rig,
        &admin,
        &tokens_uri,
        Some("\"1\""),
        &json!({"max_cost_per_request": "0"}),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(field_path(&body), "max_cost_per_request");
}

/// Ruling 107: `cost_per_request` is stated on create. Without it the create is refused on that
/// field and nothing is written; an explicit 0 is a free endpoint, also for `auth = none`, and is
/// shown as a stated price.
#[tokio::test]
async fn endpoint_without_cost_per_request_is_refused_and_an_explicit_zero_is_free() {
    let rig = AdminRig::new("pt_price_required").await;
    let admin = platform(&rig).await;
    let uri = "/admin/v1/passthrough-endpoints";
    let mut unstated = endpoint(None, "/vendor/unpriced", UPSTREAM);
    unstated.as_object_mut().unwrap().remove("cost_per_request");
    let (status, refused) = post(&rig, &admin, uri, "p1", &unstated).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(field_path(&refused), "cost_per_request");
    let mut null_price = unstated.clone();
    null_price["cost_per_request"] = Value::Null;
    let (status, refused) = post(&rig, &admin, uri, "p2", &null_price).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(field_path(&refused), "cost_per_request");
    let written = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM passthrough_endpoints WHERE path = '/vendor/unpriced'"#
    )
    .fetch_one(&rig.base.pool)
    .await
    .unwrap();
    assert_eq!(written, 0, "a refused create writes nothing");

    let free_body = endpoint(None, "/vendor/free", UPSTREAM);
    let (status, free) = post(&rig, &admin, uri, "p3", &free_body).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(free["cost_per_request"], "0");
    assert_eq!(free["price_unstated"], false);

    let mut open = endpoint(None, "/public/free", UPSTREAM);
    open["auth"] = json!("none");
    open.as_object_mut().unwrap().remove("cost_per_request");
    let (status, refused) = post(&rig, &admin, uri, "p4", &open).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(field_path(&refused), "cost_per_request");
    open["cost_per_request"] = json!("0");
    let (status, _) = post(&rig, &admin, uri, "p5", &open).await;
    assert_eq!(status, StatusCode::CREATED);
}

/// Ruling 107: a stored endpoint whose price was never stated (a NULL `cost_per_request`) reads as
/// 0 with `price_unstated`, a patch that does not state the price is refused on that field, and a
/// patch that states one, even 0, clears the flag.
#[tokio::test]
async fn stored_endpoint_without_a_price_reads_unstated_until_a_patch_states_one() {
    let rig = AdminRig::new("pt_price_unstated").await;
    let admin = platform(&rig).await;
    let uri = "/admin/v1/passthrough-endpoints";
    let legacy_body = endpoint(None, "/vendor/legacy", UPSTREAM);
    let (status, made) = post(&rig, &admin, uri, "u1", &legacy_body).await;
    assert_eq!(status, StatusCode::CREATED);
    let id = made["id"].as_str().unwrap().to_owned();
    sqlx::query!(
        "UPDATE passthrough_endpoints SET cost_per_request = NULL WHERE id = $1",
        to_uuid(id.parse::<Ulid>().unwrap())
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
    let endpoint_uri = format!("{uri}/{id}");

    let (status, legacy, _) = get(&rig, &admin, &endpoint_uri).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(legacy["cost_per_request"], "0");
    assert_eq!(legacy["price_unstated"], true);
    let (status, listed, _) = get(&rig, &admin, uri).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(listed["items"][0]["price_unstated"], true);

    let (status, refused) = patch(
        &rig,
        &admin,
        &endpoint_uri,
        Some("\"1\""),
        &json!({"allow_streaming": true}),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(field_path(&refused), "cost_per_request");

    let (status, repriced) = patch(
        &rig,
        &admin,
        &endpoint_uri,
        Some("\"1\""),
        &json!({"cost_per_request": "0"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(repriced["price_unstated"], false);
    let (_, now, _) = get(&rig, &admin, &endpoint_uri).await;
    assert_eq!(now["price_unstated"], false);
    assert_eq!(now["cost_per_request"], "0");
}
