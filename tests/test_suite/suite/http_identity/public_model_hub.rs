//! `GET /public/model_hub` and `/public/model_hub/info` (design §8.23.17): the catalog answers
//! without a session only while the hub settings switch it on, lists only the global groups an
//! administrator marked public, and shows nothing of a deployment but its provider and probe status.

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use http::{Method, StatusCode};
use litellm_api_http::mcp::public::{IpLimiter, PublicRateLimit};
use litellm_app::admin::model_hub::PublicModelHub;
use litellm_infra_postgres::admin_models::{PgPublicAgents, PgPublicModelGroups};
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::settings::PgSettingsRepo;
use litellm_ports::admin::ModelInfo;
use serde_json::{Value, json};
use ulid::Ulid;
use uuid::Uuid;

use super::admin_identity::{AdminRig, Browser};
use super::{Req, body_json, edge, header};

const ENDPOINT_SECRET: &str = "https://upstream.internal.example/secret-path";
const PROBE_DETAIL: &str = "probe-detail-that-must-not-leak";

/// The catalog the hub is asked about the models of a group. It knows prices too, which no reply may show.
fn fake_catalog(
    owner: Option<litellm_domain::ids::OrgId>,
    provider: &str,
    model: &str,
) -> Option<ModelInfo> {
    assert!(
        owner.is_none(),
        "the public catalog asks only for global deployments"
    );
    let info = |mode: &str, supports: &[&str]| ModelInfo {
        mode: Some(mode.to_owned()),
        input_cost_per_token: Some("0.0001234".to_owned()),
        output_cost_per_token: Some("0.0005678".to_owned()),
        max_input_tokens: Some(128_000),
        max_output_tokens: Some(4096),
        supports: supports.iter().map(|s| (*s).to_owned()).collect(),
        deprecation_date: None,
    };
    match (provider, model) {
        ("openai", "chat-model") => Some(info("chat", &["function_calling", "supports_vision"])),
        ("azure", "embed-model") => Some(info("embedding", &[])),
        _ => None,
    }
}

fn hub(rig: &AdminRig, requests: u32) -> Router {
    litellm_api_http::model_hub::router(
        Arc::new(PublicModelHub::new(
            PgPublicModelGroups::new(&rig.base.pools),
            PgPublicAgents::new(&rig.base.pools),
            PgSettingsRepo::new(&rig.base.pools),
            Arc::new(fake_catalog),
            url::Url::parse("https://gateway.example.test/").unwrap(),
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

pub(super) async fn set_catalog(rig: &AdminRig, admin: &Browser, on: bool, version: Option<u64>) {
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
    assert_eq!(
        keys,
        ["features", "health", "model_group", "modes", "providers"]
    );
    assert_eq!(
        items[0]["modes"],
        json!([]),
        "a model without a catalog entry adds nothing"
    );
    assert_eq!(items[0]["features"], json!([]));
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

async fn public_groups(rig: &AdminRig, groups: &[(&str, &[&str])]) {
    for (name, providers) in groups {
        let id = group(rig, name, None, true).await;
        for provider in *providers {
            deployment(rig, id, provider, "enabled").await;
        }
    }
}

fn names(body: &Value) -> Vec<&str> {
    body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| g["model_group"].as_str().unwrap())
        .collect()
}

async fn v1(app: &Router, uri: &str) -> (StatusCode, Value, Option<String>) {
    let resp = Req::get(uri).send(app).await;
    let status = resp.status();
    let content_type = header(&resp, "content-type");
    (status, body_json(resp).await, content_type)
}

#[tokio::test]
async fn v1_list_pages_sorts_searches_and_filters_public_groups() {
    let rig = AdminRig::new("public_hub_v1_list").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    // Off: a problem document, not a list.
    let app = hub(&rig, 1000);
    let (status, body, content_type) = v1(&app, "/public/v1/model_hub").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(content_type.as_deref(), Some("application/problem+json"));
    assert_eq!(body["status"], 404);
    set_catalog(&rig, &admin, true, None).await;
    public_groups(
        &rig,
        &[
            ("alpha", &["openai"]),
            ("bravo", &["azure", "openai"]),
            ("charlie", &["azure"]),
        ],
    )
    .await;
    // A private group never shows, whatever the query.
    group(&rig, "alpha-private", None, false).await;
    let (status, all, _) = v1(&app, "/public/v1/model_hub").await;
    assert_eq!(status, StatusCode::OK, "{all}");
    assert_eq!(names(&all), ["alpha", "bravo", "charlie"]);
    assert_eq!(
        all["meta"],
        json!({"page": 1, "page_size": 50, "has_more": false})
    );
    // Paging; a size above the cap is refused (see the problems test), the cap itself is served.
    let (_, first, _) = v1(&app, "/public/v1/model_hub?page_size=2").await;
    assert_eq!(names(&first), ["alpha", "bravo"]);
    assert_eq!(first["meta"]["has_more"], true);
    let (_, second, _) = v1(&app, "/public/v1/model_hub?page_size=2&page=2").await;
    assert_eq!(names(&second), ["charlie"]);
    assert_eq!(second["meta"]["has_more"], false);
    let (status, capped, _) = v1(&app, "/public/v1/model_hub?page_size=100").await;
    assert_eq!(status, StatusCode::OK, "{capped}");
    assert_eq!(capped["meta"]["page_size"], 100);
    // Sort, search, filters (bracket names arrive percent-encoded).
    let (_, desc, _) = v1(&app, "/public/v1/model_hub?sort=-model_group").await;
    assert_eq!(names(&desc), ["charlie", "bravo", "alpha"]);
    let (_, found, _) = v1(&app, "/public/v1/model_hub?search=RAV").await;
    assert_eq!(names(&found), ["bravo"]);
    let (_, azure, _) = v1(&app, "/public/v1/model_hub?filter%5Bproviders%5D=azure").await;
    assert_eq!(names(&azure), ["bravo", "charlie"]);
    let (_, either, _) = v1(
        &app,
        "/public/v1/model_hub?filter%5Bproviders%5D%5Bin%5D=azure,openai&sort=-providers",
    )
    .await;
    // Descending by the provider list: ["openai"] > ["azure", "openai"] > ["azure"].
    assert_eq!(names(&either), ["alpha", "bravo", "charlie"]);
}

#[tokio::test]
async fn v1_refuses_unknown_repeated_and_malformed_parameters_with_problem_documents() {
    let rig = AdminRig::new("public_hub_v1_problems").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    set_catalog(&rig, &admin, true, None).await;
    let app = hub(&rig, 1000);
    for (uri, kind) in [
        ("/public/v1/model_hub?color=red", "unknown-query-parameter"),
        ("/public/v1/model_hub?page=0", "invalid-query-parameter"),
        ("/public/v1/model_hub?page=two", "invalid-query-parameter"),
        (
            "/public/v1/model_hub?page_size=0",
            "invalid-query-parameter",
        ),
        (
            "/public/v1/model_hub?page_size=101",
            "invalid-query-parameter",
        ),
        (
            "/public/v1/model_hub?page=1&page=2",
            "duplicate-query-parameter",
        ),
        ("/public/v1/model_hub?sort=price", "invalid-sort-field"),
        (
            "/public/v1/model_hub?sort=model_group,-model_group",
            "duplicate-sort-field",
        ),
        (
            "/public/v1/model_hub?filter%5Bproviders%5D=",
            "invalid-query-parameter",
        ),
        (
            "/public/v1/model_hub/providers?sort=model_group",
            "unknown-query-parameter",
        ),
    ] {
        let (status, body, content_type) = v1(&app, uri).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {body}");
        assert_eq!(
            content_type.as_deref(),
            Some("application/problem+json"),
            "{uri}"
        );
        assert_eq!(body["type"], format!("urn:litellm:error:{kind}"), "{uri}");
    }
    // The unknown-parameter problem names what the route accepts.
    let (_, body, _) = v1(&app, "/public/v1/model_hub?color=red").await;
    assert!(
        body["allowed"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n == "sort")
    );
    // A facet the catalog does not have looks like a missing route.
    let (status, _, _) = v1(&app, "/public/v1/model_hub/prices").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn v1_provider_facet_lists_distinct_providers_of_public_groups_only() {
    let rig = AdminRig::new("public_hub_v1_facet").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    set_catalog(&rig, &admin, true, None).await;
    public_groups(
        &rig,
        &[("alpha", &["openai"]), ("bravo", &["azure", "openai"])],
    )
    .await;
    let hidden = group(&rig, "hidden", None, false).await;
    deployment(&rig, hidden, "secret-provider", "enabled").await;
    let app = hub(&rig, 1000);
    let (status, facet, _) = v1(&app, "/public/v1/model_hub/providers").await;
    assert_eq!(status, StatusCode::OK, "{facet}");
    assert_eq!(facet["data"], json!(["azure", "openai"]));
    let (_, narrowed, _) = v1(
        &app,
        "/public/v1/model_hub/providers?search=alpha&page_size=1",
    )
    .await;
    assert_eq!(narrowed["data"], json!(["openai"]));
    assert_eq!(narrowed["meta"]["has_more"], false);
    let (_, paged, _) = v1(&app, "/public/v1/model_hub/providers?page_size=1").await;
    assert_eq!(paged["data"], json!(["azure"]));
    assert_eq!(paged["meta"]["has_more"], true);
    assert!(!facet.to_string().contains("secret-provider"));
}

async fn agent(
    rig: &AdminRig,
    name: &str,
    owner: Option<Uuid>,
    public: bool,
    enabled: bool,
    managed: bool,
) -> Uuid {
    let id = to_uuid(Ulid::new());
    sqlx::query!(
        "INSERT INTO agents (id, owner_org, name, card, card_version, backend_kind, backend_url,
                             enabled, visibility, public, identity_managed)
         VALUES ($1, $2, $3, $4, '0.3', 'a2a', $5, $6, $7, $8, $9)",
        id,
        owner,
        name,
        json!({
            "name": name, "description": "a public agent", "version": "1.0",
            "url": BACKEND_URL, "skills": [],
            "additionalInterfaces": [{"url": BACKEND_URL, "transport": "JSONRPC"}]
        }),
        BACKEND_URL,
        enabled,
        if public { "public" } else { "private" },
        public,
        managed
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
    id
}

const BACKEND_URL: &str = "https://agent-backend.internal.example/rpc";

#[tokio::test]
async fn agent_hub_lists_only_enabled_global_public_agents_with_the_gateway_endpoint() {
    let rig = AdminRig::new("public_hub_agents").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let app = hub(&rig, 1000);
    let (status, _, _) = v1(&app, "/public/agent_hub").await;
    assert_eq!(
        status,
        StatusCode::NOT_FOUND,
        "off before the setting is written"
    );
    set_catalog(&rig, &admin, true, None).await;
    let shown = agent(&rig, "shown-agent", None, true, true, false).await;
    agent(&rig, "private-agent", None, false, true, false).await;
    agent(&rig, "disabled-agent", None, true, false, false).await;
    agent(&rig, "managed-agent", None, true, true, true).await;
    let org = to_uuid(rig.base.org.ulid());
    agent(&rig, "org-agent", Some(org), false, true, false).await;
    let (status, body, _) = v1(&app, "/public/agent_hub").await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let items = body["items"].as_array().unwrap();
    assert_eq!(items.len(), 1, "{body}");
    assert_eq!(items[0]["name"], "shown-agent");
    // The card names the gateway, never the backend: the endpoint is rewritten and the
    // additional interfaces are dropped, exactly as the agent's own card route serves it.
    assert_eq!(
        items[0]["url"],
        format!(
            "https://gateway.example.test/a2a/{}",
            litellm_domain::ids::AgentId::new(litellm_infra_postgres::ids::from_uuid(shown))
        )
    );
    let text = body.to_string();
    assert!(!text.contains(BACKEND_URL), "{text}");
    for name in [
        "private-agent",
        "disabled-agent",
        "managed-agent",
        "org-agent",
    ] {
        assert!(!text.contains(name), "{name} leaked: {text}");
    }
}

#[tokio::test]
async fn v1_and_agent_routes_share_the_configured_address_limit() {
    let rig = AdminRig::new("public_hub_v1_limit").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    set_catalog(&rig, &admin, true, None).await;
    let app = hub(&rig, 3);
    for uri in [
        "/public/v1/model_hub",
        "/public/v1/model_hub/providers",
        "/public/agent_hub",
    ] {
        let (status, _, _) = v1(&app, uri).await;
        assert_eq!(status, StatusCode::OK, "{uri}");
    }
    for uri in ["/public/v1/model_hub", "/public/agent_hub"] {
        let resp = Req::get(uri).send(&app).await;
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS, "{uri}");
        assert!(header(&resp, "retry-after").is_some());
    }
}

async fn serving(rig: &AdminRig, group: Uuid, provider: &str, model: &str, state: &str) {
    sqlx::query!(
        "INSERT INTO deployments (id, model_group_id, provider, endpoint, upstream_model, admin_state)
         VALUES ($1, $2, $3, $4, $5, $6)",
        to_uuid(Ulid::new()),
        group,
        provider,
        json!({"base_url": ENDPOINT_SECRET}),
        model,
        state
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn modes_and_features_are_the_union_of_the_catalog_entries_of_the_groups_models() {
    let rig = AdminRig::new("public_hub_modes_features").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    set_catalog(&rig, &admin, true, None).await;
    // `mixed` serves a chat model and an embedding model; `chat` only the chat one; `plain` a
    // model the catalog does not know; `dormant` a disabled deployment of a known model.
    let mixed = group(&rig, "mixed", None, true).await;
    serving(&rig, mixed, "openai", "chat-model", "enabled").await;
    serving(&rig, mixed, "azure", "embed-model", "enabled").await;
    let chat = group(&rig, "chat", None, true).await;
    serving(&rig, chat, "openai", "chat-model", "enabled").await;
    let plain = group(&rig, "plain", None, true).await;
    serving(&rig, plain, "openai", "no-such-model", "enabled").await;
    let dormant = group(&rig, "dormant", None, true).await;
    serving(&rig, dormant, "openai", "chat-model", "disabled").await;
    let app = hub(&rig, 1000);
    let (status, all, _) = v1(&app, "/public/v1/model_hub").await;
    assert_eq!(status, StatusCode::OK, "{all}");
    let by_name = |name: &str| {
        all["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|g| g["model_group"] == name)
            .unwrap_or_else(|| panic!("{name} is listed: {all}"))
            .clone()
    };
    assert_eq!(by_name("mixed")["modes"], json!(["chat", "embedding"]));
    assert_eq!(
        by_name("mixed")["features"],
        json!(["function_calling", "vision"])
    );
    assert_eq!(by_name("chat")["modes"], json!(["chat"]));
    assert_eq!(by_name("plain")["modes"], json!([]));
    assert_eq!(
        by_name("dormant")["modes"],
        json!([]),
        "a disabled deployment adds nothing"
    );
    // Neither a price, a token limit, an endpoint nor an upstream model name is in the reply.
    let text = all.to_string();
    for secret in [
        "0.0001234",
        "0.0005678",
        "128000",
        ENDPOINT_SECRET,
        "chat-model",
        "embed-model",
    ] {
        assert!(!text.contains(secret), "{secret} leaked: {text}");
    }
    // Facets.
    let (_, modes, _) = v1(&app, "/public/v1/model_hub/modes").await;
    assert_eq!(modes["data"], json!(["chat", "embedding"]));
    let (_, features, _) = v1(&app, "/public/v1/model_hub/features").await;
    assert_eq!(features["data"], json!(["function_calling", "vision"]));
    let (_, embedding_providers, _) = v1(
        &app,
        "/public/v1/model_hub/providers?filter%5Bmode%5D=embedding",
    )
    .await;
    assert_eq!(embedding_providers["data"], json!(["azure", "openai"]));
    // Filters: mode (one value and a list) and features (any of the named).
    let (_, embedding, _) = v1(&app, "/public/v1/model_hub?filter%5Bmode%5D=embedding").await;
    assert_eq!(names(&embedding), ["mixed"]);
    let (_, chat_modes, _) = v1(
        &app,
        "/public/v1/model_hub?filter%5Bmode%5D%5Bin%5D=chat,rerank",
    )
    .await;
    assert_eq!(names(&chat_modes), ["chat", "mixed"]);
    let (_, vision, _) = v1(
        &app,
        "/public/v1/model_hub?filter%5Bfeatures%5D%5Bin%5D=vision,audio",
    )
    .await;
    assert_eq!(names(&vision), ["chat", "mixed"]);
    let (_, none, _) = v1(
        &app,
        "/public/v1/model_hub?filter%5Bfeatures%5D%5Bin%5D=audio",
    )
    .await;
    assert!(names(&none).is_empty());
    // Sorting by mode and by features: the lists compare element by element, empty first.
    let (_, by_mode, _) = v1(&app, "/public/v1/model_hub?sort=-mode,model_group").await;
    assert_eq!(names(&by_mode), ["mixed", "chat", "dormant", "plain"]);
    let (_, by_features, _) = v1(&app, "/public/v1/model_hub?sort=features").await;
    assert_eq!(names(&by_features), ["dormant", "plain", "chat", "mixed"]);
    // `features` takes only the list form, as the legacy hub did.
    let (status, body, _) = v1(&app, "/public/v1/model_hub?filter%5Bfeatures%5D=vision").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
}
