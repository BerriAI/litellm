//! The reference routes of the public catalog (design §8.23.17): providers, provider and agent
//! create fields, the endpoint matrix, the price table, the blog posts, the auto-router presets
//! and the complexity router defaults. They answer only while the hub settings switch the catalog
//! on, share the model hub's limiter, and never carry a private price or a remote failure.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::Router;
use http::StatusCode;
use litellm_api_http::mcp::public::{IpLimiter, PublicRateLimit};
use litellm_app::admin::public_catalog::{
    BLOG_POSTS_TTL, PublicCatalog, agent_fields, endpoints, overlay_prices, parse_rss,
};
use litellm_infra_catalog::public_documents::HttpDocument;
use litellm_infra_postgres::catalog::PgPublicCostMap;
use litellm_infra_postgres::settings::PgSettingsRepo;
use litellm_ports::admin::{ProviderDirectory, ProviderEntry, RemoteDocument, RemoteDocumentError};
use litellm_ports::config::DeploymentRow;
use serde_json::{Value, json};

use super::admin_identity::AdminRig;
use super::public_model_hub::set_catalog;
use super::{Req, body_json, edge, header};

struct Directory;

impl ProviderDirectory for Directory {
    fn canonical(&self, name: &str) -> Option<String> {
        Some(name.to_owned())
    }

    fn adapter_max_batch(&self, _deployment: &DeploymentRow) -> Option<u32> {
        None
    }

    fn serves_video(&self, _deployment: &DeploymentRow) -> bool {
        false
    }

    fn providers(&self) -> Vec<ProviderEntry> {
        ["openai", "azure", "anthropic"]
            .into_iter()
            .map(|id| ProviderEntry {
                id: id.to_owned(),
                aliases: Vec::new(),
            })
            .collect()
    }
}

/// A remote document that counts how often it is asked.
#[derive(Clone)]
struct FakeDocument {
    calls: Arc<AtomicUsize>,
    answer: Result<String, String>,
}

impl FakeDocument {
    fn answering(text: &str) -> (FakeDocument, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        (
            FakeDocument {
                calls: Arc::clone(&calls),
                answer: Ok(text.to_owned()),
            },
            calls,
        )
    }

    fn failing() -> (FakeDocument, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        (
            FakeDocument {
                calls: Arc::clone(&calls),
                answer: Err("connection refused".to_owned()),
            },
            calls,
        )
    }
}

impl RemoteDocument for FakeDocument {
    async fn fetch(&self) -> Result<Vec<u8>, RemoteDocumentError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.answer
            .clone()
            .map(String::into_bytes)
            .map_err(RemoteDocumentError)
    }
}

fn catalog(
    rig: &AdminRig,
    blog: Option<FakeDocument>,
    presets: Option<FakeDocument>,
    ttl: Duration,
) -> Router {
    litellm_api_http::public_catalog::router(
        Arc::new(PublicCatalog::new(
            PgSettingsRepo::new(&rig.base.pools),
            Arc::new(Directory),
            PgPublicCostMap::new(&rig.base.pools),
            blog,
            presets,
            ttl,
        )),
        Arc::new(IpLimiter::new(
            PublicRateLimit {
                requests: 1000,
                window: Duration::from_secs(60),
            },
            16,
        )),
        edge(&[], true, None),
    )
}

async fn get(app: &Router, uri: &str) -> (StatusCode, Value) {
    let resp = Req::get(uri).send(app).await;
    (resp.status(), body_json(resp).await)
}

const ROUTES: [&str; 9] = [
    "/public/providers",
    "/public/providers/fields",
    "/public/endpoints",
    "/public/agents/fields",
    "/public/litellm_model_cost_map",
    "/public/litellm_blog_posts",
    "/public/autorouter_presets",
    "/public/complexity_router/scorer_defaults",
    "/public/complexity_router/fuse_presets",
];

const RSS: &str = r#"<?xml version="1.0"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom"><channel>
<title>Feed</title><atom:link href="https://feed.example/rss.xml" rel="self"/>
<item><title><![CDATA[First & best]]></title><link>https://blog.example/first</link>
<description>A &lt;b&gt;post&lt;/b&gt;</description><pubDate>Thu, 12 Mar 2026 10:00:00 GMT</pubDate>
<category>routing</category><category><![CDATA[cost]]></category></item>
<item><title>No link</title></item>
<item><title>Second</title><link>https://blog.example/second</link><pubDate>garbled</pubDate></item>
</channel></rss>"#;

#[tokio::test]
async fn every_reference_route_is_off_until_the_hub_settings_switch_the_catalog_on() {
    let rig = AdminRig::new("public_catalog_switch").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    let app = catalog(&rig, None, None, BLOG_POSTS_TTL);
    for uri in ROUTES {
        let (status, _) = get(&app, uri).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{uri} before any write");
    }
    set_catalog(&rig, &admin, false, None).await;
    for uri in ROUTES {
        let (status, _) = get(&app, uri).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{uri} while off");
    }
    set_catalog(&rig, &admin, true, Some(1)).await;
    sqlx::query!("UPDATE catalog_versions SET is_active = false WHERE doc_kind = 'price_catalog'")
        .execute(&rig.base.pool)
        .await
        .unwrap();
    for uri in ROUTES {
        // The price table has no catalog version in this rig: it is unavailable, not missing.
        let expected = if uri == "/public/litellm_model_cost_map" {
            StatusCode::SERVICE_UNAVAILABLE
        } else {
            StatusCode::OK
        };
        let (status, body) = get(&app, uri).await;
        assert_eq!(status, expected, "{uri}: {body}");
    }
}

#[tokio::test]
async fn static_documents_have_their_shape_and_a_short_cache_lifetime() {
    let rig = AdminRig::new("public_catalog_static").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    set_catalog(&rig, &admin, true, None).await;
    let app = catalog(&rig, None, None, BLOG_POSTS_TTL);
    let (_, providers) = get(&app, "/public/providers").await;
    assert_eq!(providers, json!(["anthropic", "azure", "openai"]));
    let (_, fields) = get(&app, "/public/providers/fields").await;
    assert!(fields.as_array().is_some_and(|f| !f.is_empty()));
    assert!(fields[0]["provider"].is_string() && fields[0]["credential_fields"].is_array());
    let (_, matrix) = get(&app, "/public/endpoints").await;
    let entry = matrix["endpoints"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["key"] == "chat_completions")
        .expect("chat completions is a documented endpoint");
    assert_eq!(entry["label"], "Chat Completions");
    assert_eq!(entry["endpoint"], "/chat/completions");
    let supporting = entry["providers"].as_array().unwrap();
    assert!(!supporting.is_empty());
    assert!(
        supporting
            .iter()
            .all(|p| p["slug"].is_string() && !p["display_name"].as_str().unwrap().contains("(`")),
        "display names lose their slug suffix"
    );
    let (_, defaults) = get(&app, "/public/complexity_router/scorer_defaults").await;
    assert_eq!(
        defaults["tier_boundaries"],
        json!({"simple_medium": 0.15, "medium_complex": 0.35, "complex_reasoning": 0.6})
    );
    assert_eq!(
        defaults["token_thresholds"],
        json!({"simple": 15, "complex": 400})
    );
    assert_eq!(defaults["dimension_weights"]["codePresence"], 0.3);
    assert_eq!(defaults["dimension_weights"].as_object().unwrap().len(), 7);
    let (_, fuse) = get(&app, "/public/complexity_router/fuse_presets").await;
    assert!(fuse["version"].is_string() && fuse["models"].is_array());
    let resp = Req::get("/public/providers").send(&app).await;
    assert_eq!(
        header(&resp, "cache-control").as_deref(),
        Some("public, max-age=30")
    );
}

#[test]
fn agent_fields_append_the_inherited_providers_credential_fields_and_drop_the_marker() {
    let agents = agent_fields().expect("the bundled agent fields parse");
    let agents = agents.as_array().unwrap();
    assert!(
        agents
            .iter()
            .all(|a| a.get("inherit_credentials_from_provider").is_none()),
        "the marker is not part of the reply"
    );
    let fields_of = |agent_type: &str| -> Vec<Value> {
        agents
            .iter()
            .find(|a| a["agent_type"] == agent_type)
            .and_then(|a| a["credential_fields"].as_array().cloned())
            .unwrap_or_default()
    };
    // The AgentCore agent has fields of its own and the Bedrock provider's, marked as params.
    let inherited: Vec<Value> = fields_of("bedrock_agentcore")
        .into_iter()
        .filter(|f| f["include_in_litellm_params"] == true)
        .collect();
    assert!(
        !inherited.is_empty(),
        "Bedrock's credential fields are appended"
    );
    // An agent that names no provider keeps exactly its own fields.
    assert!(
        fields_of("a2a").is_empty(),
        "the standard agent has no credential fields"
    );
}

/// `A1:pydantic_ai_agents` is not applicable: a Pydantic AI agent registers as a plain A2A agent,
/// so the catalog offers no agent type whose provider has no adapter.
#[test]
fn agent_fields_offer_no_pydantic_ai_type_because_it_registers_as_a_plain_a2a_agent() {
    let agents = agent_fields().expect("the bundled agent fields parse");
    let agents = agents.as_array().unwrap();
    assert!(agents.iter().any(|a| a["agent_type"] == "a2a"));
    assert!(agents.iter().all(|a| {
        a["agent_type"] != "pydantic_ai_agents"
            && a["litellm_params_template"]["custom_llm_provider"] != "pydantic_ai_agents"
    }));
}

#[test]
fn the_endpoint_matrix_lists_each_key_once_with_its_supporting_providers() {
    let matrix = endpoints().expect("the bundled matrix parses");
    let keys: Vec<&str> = matrix["endpoints"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["key"].as_str().unwrap())
        .collect();
    let mut unique = keys.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(keys.len(), unique.len());
    assert!(keys.contains(&"embeddings") && keys.contains(&"responses"));
}

#[test]
fn rss_items_need_a_title_and_a_link_and_decode_cdata_entities_dates_and_tags() {
    let posts = parse_rss(RSS).unwrap();
    assert_eq!(posts.len(), 2, "the item without a link is skipped");
    assert_eq!(posts[0].title, "First & best");
    assert_eq!(posts[0].url, "https://blog.example/first");
    assert_eq!(posts[0].description, "A <b>post</b>");
    assert_eq!(posts[0].date, "2026-03-12");
    assert_eq!(posts[0].tags, ["routing", "cost"]);
    assert_eq!(
        posts[1].date, "garbled",
        "an unreadable date is kept as it is"
    );
    assert!(
        parse_rss("<rss></rss>").is_err(),
        "a feed without a channel is refused"
    );
    assert!(parse_rss("not xml at all").is_err());
    let many = format!(
        "<rss><channel>{}</channel></rss>",
        "<item><title>t</title><link>https://x.example</link></item>".repeat(80)
    );
    assert_eq!(parse_rss(&many).unwrap().len(), 50, "at most fifty posts");
}

#[test]
fn overrides_replace_fields_of_catalog_entries_and_add_nothing() {
    let catalog = json!({
        "sample_spec": {"note": "kept"},
        "m-a": {"input_cost_per_token": 1e-6, "mode": "chat"},
    });
    let overrides = json!({
        "m-a": {"input_cost_per_token": 2e-6},
        "sandbox_profile/01H": {"price_per_second": 9},
        "m-missing": {"input_cost_per_token": 3e-6},
    });
    let merged = overlay_prices(catalog, overrides.as_object().unwrap());
    assert_eq!(merged["m-a"]["input_cost_per_token"], 2e-6);
    assert_eq!(merged["m-a"]["mode"], "chat");
    assert_eq!(merged["sample_spec"]["note"], "kept");
    assert!(merged.get("sandbox_profile/01H").is_none());
    assert!(merged.get("m-missing").is_none());
}

async fn price_rows(rig: &AdminRig, org: &str) {
    // An active catalog version of two models, and an override version with a gateway-wide entry,
    // a sandbox profile's price, and an organization's own price for a catalog model.
    let doc = json!({"m-a": {"input_cost_per_token": 1e-6, "mode": "chat"}, "m-b": {"mode": "embedding"}});
    let gz = litellm_util::compress::gzip(doc.to_string().as_bytes()).unwrap();
    sqlx::query!("UPDATE catalog_versions SET is_active = false WHERE doc_kind = 'price_catalog'")
        .execute(&rig.base.pool)
        .await
        .unwrap();
    sqlx::query!(
        "INSERT INTO catalog_versions (id, doc_kind, content_sha256, content_gz, specs_sha256,
                                       entry_count, load_report, source, is_active)
         VALUES ($1, 'price_catalog', $2, $3, $2, 2, '{}', 'embedded', true)",
        litellm_infra_postgres::ids::to_uuid(ulid::Ulid::new()),
        "a".repeat(64),
        gz
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
    let content = json!({
        "model_price_overrides": {
            "m-a": {"input_cost_per_token": 5e-6},
            "sandbox_profile/01HZ": {"price_per_second": 7},
        },
        "org_price_overrides": {org: {"m-a": {"input_cost_per_token": 0.123456}}}
    });
    sqlx::query!(
        "INSERT INTO price_override_versions (revision, content) VALUES (1, $1)",
        content
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn cost_map_lays_gateway_overrides_over_the_catalog_and_never_an_organizations() {
    let rig = AdminRig::new("public_catalog_cost_map").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    set_catalog(&rig, &admin, true, None).await;
    price_rows(&rig, &rig.base.org.to_string()).await;
    let app = catalog(&rig, None, None, BLOG_POSTS_TTL);
    let (status, merged) = get(&app, "/public/litellm_model_cost_map").await;
    assert_eq!(status, StatusCode::OK, "{merged}");
    assert_eq!(merged["m-a"]["input_cost_per_token"], 5e-6);
    assert_eq!(merged["m-a"]["mode"], "chat");
    assert_eq!(merged["m-b"]["mode"], "embedding");
    let text = merged.to_string();
    for private in [
        "0.123456",
        "sandbox_profile",
        "price_per_second",
        "org_price_overrides",
    ] {
        assert!(!text.contains(private), "{private} leaked: {text}");
    }
    // The catalog alone has the catalog's own price.
    let (_, only) = get(&app, "/public/litellm_model_cost_map?catalog_only=true").await;
    assert_eq!(only["m-a"]["input_cost_per_token"], 1e-6);
    let (_, explicit_false) = get(&app, "/public/litellm_model_cost_map?catalog_only=false").await;
    assert_eq!(explicit_false["m-a"]["input_cost_per_token"], 5e-6);
    for bad in [
        "catalog_only=yes",
        "catalog_only=true&catalog_only=false",
        "other=1",
        "catalog_only=true&other=1",
    ] {
        let (status, _) = get(&app, &format!("/public/litellm_model_cost_map?{bad}")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}");
    }
}

#[tokio::test]
async fn blog_posts_are_fetched_once_per_window_and_a_failure_falls_back_to_the_bundled_posts() {
    let rig = AdminRig::new("public_catalog_blog").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    set_catalog(&rig, &admin, true, None).await;
    // A good feed: parsed, and asked once however often the route is read.
    let (feed, calls) = FakeDocument::answering(RSS);
    let app = catalog(&rig, Some(feed), None, BLOG_POSTS_TTL);
    for _ in 0..3 {
        let (status, body) = get(&app, "/public/litellm_blog_posts").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["posts"][0]["title"], "First & best");
        assert_eq!(body["posts"][0]["tags"], json!(["routing", "cost"]));
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    // A feed that is down: the bundled posts, and the feed is not asked again inside the window.
    let (down, down_calls) = FakeDocument::failing();
    let app = catalog(&rig, Some(down), None, BLOG_POSTS_TTL);
    for _ in 0..3 {
        let (status, body) = get(&app, "/public/litellm_blog_posts").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            body["posts"][0]["url"],
            "https://docs.litellm.ai/blog/realtime_webrtc_http_endpoints"
        );
    }
    assert_eq!(down_calls.load(Ordering::SeqCst), 1);
    // A feed that is not a feed, and one with no item: the bundled posts as well.
    for text in ["<html>maintenance</html>", "<rss><channel></channel></rss>"] {
        let (bad, _) = FakeDocument::answering(text);
        let app = catalog(&rig, Some(bad), None, BLOG_POSTS_TTL);
        let (_, body) = get(&app, "/public/litellm_blog_posts").await;
        assert_eq!(body["posts"].as_array().unwrap().len(), 1, "{text}");
    }
    // Past the window the feed is asked again; offline (no source) it is never asked.
    let (feed, calls) = FakeDocument::answering(RSS);
    let app = catalog(&rig, Some(feed), None, Duration::from_millis(1));
    get(&app, "/public/litellm_blog_posts").await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    get(&app, "/public/litellm_blog_posts").await;
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    let offline = catalog(&rig, None, None, BLOG_POSTS_TTL);
    let (_, body) = get(&offline, "/public/litellm_blog_posts").await;
    assert_eq!(body["posts"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn autorouter_presets_are_fetched_once_per_process_and_fall_back_when_unusable() {
    let rig = AdminRig::new("public_catalog_presets").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    set_catalog(&rig, &admin, true, None).await;
    let remote = json!({"remote_only": {"label": "Remote", "complexity_router_config": {}}});
    let (source, calls) = FakeDocument::answering(&remote.to_string());
    let app = catalog(&rig, None, Some(source), BLOG_POSTS_TTL);
    for _ in 0..3 {
        let (status, body) = get(&app, "/public/autorouter_presets").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, remote);
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1, "fetched once per process");
    let bundled = get(
        &catalog(&rig, None, None, BLOG_POSTS_TTL),
        "/public/autorouter_presets",
    )
    .await
    .1;
    assert!(
        bundled.get("1m_context").is_some(),
        "the bundled catalog has its presets"
    );
    // Down, empty, not JSON and not objects: the bundled catalog, for the life of the process.
    let (down, down_calls) = FakeDocument::failing();
    let app = catalog(&rig, None, Some(down), BLOG_POSTS_TTL);
    for _ in 0..2 {
        assert_eq!(get(&app, "/public/autorouter_presets").await.1, bundled);
    }
    assert_eq!(down_calls.load(Ordering::SeqCst), 1);
    for text in ["{}", "nope", "[1,2]", "{\"a\": 1}"] {
        let (source, _) = FakeDocument::answering(text);
        let app = catalog(&rig, None, Some(source), BLOG_POSTS_TTL);
        assert_eq!(
            get(&app, "/public/autorouter_presets").await.1,
            bundled,
            "{text}"
        );
    }
}

#[tokio::test]
async fn remote_documents_go_through_the_url_policy() {
    let rig = AdminRig::new("public_catalog_url_policy").await;
    let http = &rig.base.http;
    let at = |url: &str| {
        HttpDocument::new(
            http,
            url::Url::parse(url).unwrap(),
            Duration::from_secs(2),
            1 << 20,
        )
    };
    // Only https without userinfo is a source.
    assert!(at("http://docs.example.test/rss.xml").is_err());
    assert!(at("https://user:secret@docs.example.test/rss.xml").is_err());
    // A private or loopback address is refused by the policy before any connection is made.
    for url in [
        "https://127.0.0.1:9/presets.json",
        "https://10.0.0.5/presets.json",
        "https://169.254.169.254/latest/meta-data",
    ] {
        let source = at(url).unwrap();
        let error = source.fetch().await.expect_err(url);
        assert!(!error.0.is_empty(), "{url}");
    }
}

/// The price table's source, counting how often each kind of read happens; `delay` holds a read
/// open so that concurrent requests overlap it.
struct CountingCostMap {
    inner: PgPublicCostMap,
    version_reads: Arc<AtomicUsize>,
    document_reads: Arc<AtomicUsize>,
    delay: Duration,
}

impl litellm_ports::admin::PublicCostMapSource for CountingCostMap {
    async fn versions(
        &self,
    ) -> Result<Option<litellm_ports::admin::CostMapVersions>, litellm_ports::admin::ModelRepoError>
    {
        self.version_reads.fetch_add(1, Ordering::SeqCst);
        self.inner.versions().await
    }

    async fn documents(
        &self,
    ) -> Result<Option<litellm_ports::admin::CostMapDocuments>, litellm_ports::admin::ModelRepoError>
    {
        self.document_reads.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(self.delay).await;
        self.inner.documents().await
    }
}

fn counted_cost_map(
    rig: &AdminRig,
    delay: Duration,
    max_bytes: usize,
) -> (Router, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let version_reads = Arc::new(AtomicUsize::new(0));
    let document_reads = Arc::new(AtomicUsize::new(0));
    let app = litellm_api_http::public_catalog::router(
        Arc::new(
            PublicCatalog::<_, _, FakeDocument>::new(
                PgSettingsRepo::new(&rig.base.pools),
                Arc::new(Directory),
                CountingCostMap {
                    inner: PgPublicCostMap::new(&rig.base.pools),
                    version_reads: Arc::clone(&version_reads),
                    document_reads: Arc::clone(&document_reads),
                    delay,
                },
                None,
                None,
                BLOG_POSTS_TTL,
            )
            .with_cost_map_limit(max_bytes),
        ),
        Arc::new(IpLimiter::new(
            PublicRateLimit {
                requests: 1000,
                window: Duration::from_secs(60),
            },
            16,
        )),
        edge(&[], true, None),
    );
    (app, version_reads, document_reads)
}

#[tokio::test]
async fn cost_map_is_built_once_per_versions_and_rebuilt_when_a_version_changes() {
    let rig = AdminRig::new("public_catalog_cost_map_cache").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    set_catalog(&rig, &admin, true, None).await;
    price_rows(&rig, &rig.base.org.to_string()).await;
    let (app, version_reads, document_reads) = counted_cost_map(&rig, Duration::ZERO, 16 << 20);
    for uri in [
        "/public/litellm_model_cost_map",
        "/public/litellm_model_cost_map",
        "/public/litellm_model_cost_map?catalog_only=true",
    ] {
        let (status, _) = get(&app, uri).await;
        assert_eq!(status, StatusCode::OK, "{uri}");
    }
    // Each request asks for the versions (a small read); the documents were read and merged once,
    // and both forms of the table come from that one build.
    assert_eq!(version_reads.load(Ordering::SeqCst), 3);
    assert_eq!(document_reads.load(Ordering::SeqCst), 1);
    // A new override version: the next request rebuilds and shows the new price, the one after
    // that does not.
    sqlx::query!(
        "INSERT INTO price_override_versions (revision, content) VALUES (2, $1)",
        json!({"model_price_overrides": {"m-a": {"input_cost_per_token": 9e-6}}})
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
    let (_, merged) = get(&app, "/public/litellm_model_cost_map").await;
    assert_eq!(merged["m-a"]["input_cost_per_token"], 9e-6);
    assert_eq!(document_reads.load(Ordering::SeqCst), 2);
    get(&app, "/public/litellm_model_cost_map").await;
    assert_eq!(document_reads.load(Ordering::SeqCst), 2);
    // A different active catalog version rebuilds as well.
    let doc = json!({"m-c": {"mode": "chat"}});
    let gz = litellm_util::compress::gzip(doc.to_string().as_bytes()).unwrap();
    sqlx::query!("UPDATE catalog_versions SET is_active = false WHERE doc_kind = 'price_catalog'")
        .execute(&rig.base.pool)
        .await
        .unwrap();
    sqlx::query!(
        "INSERT INTO catalog_versions (id, doc_kind, content_sha256, content_gz, specs_sha256,
                                       entry_count, load_report, source, is_active)
         VALUES ($1, 'price_catalog', $2, $3, $2, 1, '{}', 'embedded', true)",
        litellm_infra_postgres::ids::to_uuid(ulid::Ulid::new()),
        "b".repeat(64),
        gz
    )
    .execute(&rig.base.pool)
    .await
    .unwrap();
    let (_, replaced) = get(&app, "/public/litellm_model_cost_map?catalog_only=true").await;
    assert_eq!(replaced, doc);
    assert_eq!(document_reads.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn concurrent_cost_map_misses_do_one_rebuild() {
    let rig = AdminRig::new("public_catalog_cost_map_flight").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    set_catalog(&rig, &admin, true, None).await;
    price_rows(&rig, &rig.base.org.to_string()).await;
    // The read is held open long enough for every request to arrive while it runs.
    let (app, _, document_reads) = counted_cost_map(&rig, Duration::from_millis(300), 16 << 20);
    let requests: Vec<_> = (0..8)
        .map(|n| {
            let app = app.clone();
            tokio::spawn(async move {
                let uri = if n % 2 == 0 {
                    "/public/litellm_model_cost_map"
                } else {
                    "/public/litellm_model_cost_map?catalog_only=true"
                };
                Req::get(uri).send(&app).await.status()
            })
        })
        .collect();
    for request in requests {
        assert_eq!(request.await.unwrap(), StatusCode::OK);
    }
    assert_eq!(document_reads.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn cost_map_over_the_size_limit_is_unavailable_never_cut_and_is_not_rebuilt_per_request() {
    let rig = AdminRig::new("public_catalog_cost_map_limit").await;
    rig.bootstrap().await;
    let admin = rig.admin_browser().await;
    set_catalog(&rig, &admin, true, None).await;
    price_rows(&rig, &rig.base.org.to_string()).await;
    // The test table is about a hundred bytes: a limit of ten refuses both forms.
    let (app, _, document_reads) = counted_cost_map(&rig, Duration::ZERO, 10);
    for uri in [
        "/public/litellm_model_cost_map",
        "/public/litellm_model_cost_map?catalog_only=true",
        "/public/litellm_model_cost_map",
    ] {
        let resp = Req::get(uri).send(&app).await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE, "{uri}");
        let body = body_json(resp).await;
        assert!(
            body.get("m-a").is_none(),
            "no part of the table is served: {body}"
        );
    }
    assert_eq!(
        document_reads.load(Ordering::SeqCst),
        1,
        "the refusal is kept for the versions"
    );
    // A limit that fits serves the whole table.
    let (roomy, _, _) = counted_cost_map(&rig, Duration::ZERO, 16 << 20);
    let (status, table) = get(&roomy, "/public/litellm_model_cost_map").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(table["m-a"]["input_cost_per_token"], 5e-6);
}
