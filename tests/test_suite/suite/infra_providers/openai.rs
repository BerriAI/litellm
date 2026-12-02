//! Task 34: the OpenAI and Azure OpenAI adapters. The request direction is observed on the wire
//! through a `FaultProxy` that records the request and resets. The response and stream direction
//! is read from `DocServer`, a local server that returns fixed bodies built from the examples of
//! the official API references. Those bodies are "doc example, not recorded": the shape follows
//! the reference example objects named at each constant (the reference pages returned HTTP 403 to
//! the fetch tool on 2026-11-06, so the values are the ones this project wrote and were not
//! re-checked against the live page that day). Recordings replace them in `e2e::recorded`.

use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body as AxumBody;
use axum::extract::Request;
use axum::http::{Response, header};
use bytes::Bytes;
use futures_util::StreamExt;
use ipnet::IpNet;
use litellm_domain::cost::catalog::{CatalogDocument, CatalogEntry, parse_document};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint, UnsupportedPolicy};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::{ServiceTier, Usage};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_providers_compat::adapter::CompatDeps;
use litellm_infra_providers_compat::quirks::builtin_registry;
use litellm_infra_providers_openai::adapter::{service_tier, tokenizer_for};
use litellm_infra_providers_openai::azure::{
    ApiVersionRefused, ad_host_allowed, bearer, resolve_api_version,
};
use litellm_infra_providers_openai::{AzureOpenAiAdapter, OpenAiAdapter};
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, ChatProvider, CompletionProvider, DeploymentView, EmbeddingsProvider,
    ModelListingProvider, Outcome, PriceLookup, Provider, ProviderId, ResolvedCredentials,
    ResponsesProvider, StreamItem, UpstreamError,
};
use litellm_protocol::{chat, completions, embeddings, responses};
use litellm_test_suite::faults::{Fault, FaultProxy};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;

const KEY: &str = "test-key";

fn catalog() -> &'static CatalogDocument {
    static DOC: OnceLock<CatalogDocument> = OnceLock::new();
    DOC.get_or_init(|| {
        let bytes = std::fs::read(litellm_test_suite::catalog_path()).unwrap();
        parse_document(&bytes).unwrap()
    })
}

struct RealCatalog;

impl PriceLookup for RealCatalog {
    fn model(&self, _: &PriceVersion, _: &ProviderId, model: &str) -> Option<Arc<CatalogEntry>> {
        catalog().entry(model).cloned().map(Arc::new)
    }
}

struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> jiff::Timestamp {
        "2026-11-06T02:00:00Z".parse().unwrap()
    }
}

fn loopback() -> UrlPolicy {
    let net: IpNet = "127.0.0.0/8".parse().unwrap();
    UrlPolicy::with_allowed(vec![net])
}

fn deps() -> CompatDeps {
    CompatDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        quirks: builtin_registry(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        estimate_margin_permille: 100,
        ids: Arc::new(litellm_app::UlidGen),
    }
}

fn openai() -> OpenAiAdapter {
    OpenAiAdapter::openai(&deps()).unwrap()
}

fn azure() -> AzureOpenAiAdapter {
    AzureOpenAiAdapter::azure(&deps()).unwrap()
}

fn deployment_row(
    provider: &str,
    base_url: &str,
    model: &str,
    params: DeploymentParams,
) -> DeploymentRow {
    DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org: None,
        provider: provider.to_owned(),
        endpoint: Endpoint::Url {
            base_url: Url::parse(base_url).unwrap(),
        },
        upstream_model: model.to_owned(),
        protocol: None,
        weight: 1,
        region: None,
        tags: Vec::new(),
        params,
        credential_id: None,
        enabled: true,
        version: 1,
        rpm: None,
        tpm: None,
        ptu_count: None,
        cost_per_ptu_per_hour: None,
        subscription_account: None,

        lar1_type: None,
    }
}

fn dropping() -> DeploymentParams {
    DeploymentParams {
        unsupported_params: UnsupportedPolicy::Drop,
        ..DeploymentParams::default()
    }
}

fn with_provider_params(pairs: &[(&str, &str)]) -> DeploymentParams {
    DeploymentParams {
        provider: pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
        ..DeploymentParams::default()
    }
}

enum Body {
    Chat(chat::Request),
    Completions(completions::Request),
    Responses(responses::Request),
    Embeddings(embeddings::Request),
}

fn chat_req(body: Value) -> Body {
    Body::Chat(serde_json::from_value(body).unwrap())
}

fn responses_req(body: Value) -> Body {
    Body::Responses(serde_json::from_value(body).unwrap())
}

fn call<'a, R>(
    request: R,
    deployment: &'a DeploymentView<'a>,
    credentials: &'a ResolvedCredentials,
    span: &'a tracing::Span,
) -> Call<'a, R> {
    Call {
        request,
        deployment,
        credentials,
        timeouts: Timeouts::default(),
        request_budget: Instant::now() + Duration::from_secs(60),
        cancel: CancellationToken::new(),
        span,
        attempt_index: 0,
        session_id: None,
        client_headers: litellm_ports::provider::ClientHeaders::default(),
    }
}

fn deployment_view<'a>(row: &'a DeploymentRow, base: &'a Url) -> DeploymentView<'a> {
    DeploymentView {
        row,
        captured_model: None,
        base_url: base,
        provider_params: &row.params.provider,
        flags: None,
    }
}

fn base_of(row: &DeploymentRow) -> Url {
    match &row.endpoint {
        Endpoint::Url { base_url } => base_url.clone(),
        Endpoint::K8sService(_) => panic!("url endpoints only"),
    }
}

async fn send<A>(
    adapter: &A,
    row: &DeploymentRow,
    credentials: &ResolvedCredentials,
    body: Body,
) -> Result<(), UpstreamError>
where
    A: ChatProvider + CompletionProvider + ResponsesProvider + EmbeddingsProvider,
{
    let base = base_of(row);
    let view = deployment_view(row, &base);
    let span = tracing::Span::none();
    match body {
        Body::Chat(req) => adapter
            .chat(call(req, &view, credentials, &span))
            .await
            .map(|_| ()),
        Body::Completions(req) => adapter
            .complete(call(req, &view, credentials, &span))
            .await
            .map(|_| ()),
        Body::Responses(req) => adapter
            .responses(call(req, &view, credentials, &span))
            .await
            .map(|_| ()),
        Body::Embeddings(req) => adapter
            .embed(call(req, &view, credentials, &span))
            .await
            .map(|_| ()),
    }
}

struct Sent {
    head: String,
    body: Value,
}

impl Sent {
    fn request_line(&self) -> &str {
        self.head.lines().next().unwrap()
    }

    fn path(&self) -> &str {
        self.request_line().split(' ').nth(1).unwrap()
    }

    fn header(&self, name: &str) -> Option<String> {
        self.head.lines().skip(1).find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.eq_ignore_ascii_case(name)
                .then(|| value.trim().to_owned())
        })
    }
}

fn parsed(raw: &Bytes) -> Sent {
    let text = std::str::from_utf8(raw).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    Sent {
        head: head.to_owned(),
        body: serde_json::from_str(body).unwrap_or(Value::Null),
    }
}

fn unused_target() -> SocketAddr {
    "127.0.0.1:9".parse().unwrap()
}

/// What reached a proxy that reset the connection: the request, and the call's error.
async fn capture_via<A>(
    adapter: &A,
    provider: &str,
    base_path: &str,
    model: &str,
    params: DeploymentParams,
    credentials: &ResolvedCredentials,
    body: Body,
) -> (Result<(), UpstreamError>, Vec<Sent>)
where
    A: ChatProvider + CompletionProvider + ResponsesProvider + EmbeddingsProvider,
{
    let proxy = FaultProxy::start(unused_target(), Fault::CaptureThenReset)
        .await
        .unwrap();
    let row = deployment_row(
        provider,
        &format!("http://{}{base_path}", proxy.addr()),
        model,
        params,
    );
    let result = send(adapter, &row, credentials, body).await;
    (
        result,
        proxy.captured_requests().iter().map(parsed).collect(),
    )
}

fn api_key() -> ResolvedCredentials {
    ResolvedCredentials::Header {
        name: http::HeaderName::from_static("authorization"),
        value: SecretValue::new(format!("Bearer {KEY}")),
    }
}

async fn sent_openai(model: &str, params: DeploymentParams, body: Body) -> Sent {
    let adapter = openai();
    let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
    let (result, mut requests) =
        capture_via(&adapter, "openai", "/v1", model, params, &creds, body).await;
    let err = result.unwrap_err();
    assert_eq!(
        (err.class, err.sent),
        (UpstreamErrorClass::Connection, true),
        "{err:?}"
    );
    assert_eq!(requests.len(), 1);
    requests.remove(0)
}

async fn refused_openai(model: &str, params: DeploymentParams, body: Body) -> UpstreamError {
    let adapter = openai();
    let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
    let (result, requests) =
        capture_via(&adapter, "openai", "/v1", model, params, &creds, body).await;
    assert!(requests.is_empty(), "nothing may reach the upstream");
    let err = result.unwrap_err();
    assert!(!err.sent, "{err:?}");
    err
}

#[test]
fn both_specs_build_and_serve_their_ids() {
    assert_eq!(openai().id(), ProviderId("openai".to_owned()));
    assert_eq!(azure().id(), ProviderId("azure".to_owned()));
    for ports in [openai().ports(), azure().ports()] {
        assert!(ports.chat.is_some() && ports.responses.is_some());
        assert!(ports.completions.is_some() && ports.embeddings.is_some());
        assert!(ports.models.is_some() && ports.messages.is_none());
    }
}

#[tokio::test]
async fn o_series_renames_max_tokens() {
    let sent = sent_openai(
        "o3-mini",
        DeploymentParams::default(),
        chat_req(json!({
            "model": "client-name",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
            "temperature": 1
        })),
    )
    .await;
    assert_eq!(sent.path(), "/v1/chat/completions");
    assert_eq!(sent.body["max_completion_tokens"], json!(100));
    assert!(sent.body.get("max_tokens").is_none());
    assert_eq!(sent.body["model"], json!("o3-mini"));
    assert_eq!(
        sent.header("authorization").as_deref(),
        Some("Bearer test-key")
    );
}

#[tokio::test]
async fn o_series_refuses_what_the_model_cannot_take() {
    let chat = |extra: Value| {
        let mut body = json!({"model": "o3", "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        chat_req(body)
    };
    let err = refused_openai(
        "o3",
        DeploymentParams::default(),
        chat(json!({"temperature": 0.5})),
    )
    .await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);
    let err = refused_openai(
        "o3",
        DeploymentParams::default(),
        chat(json!({"top_p": 0.9})),
    )
    .await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);
    let sent = sent_openai("o3", dropping(), chat(json!({"top_p": 0.9, "seed": 7}))).await;
    assert!(sent.body.get("top_p").is_none());
    assert_eq!(sent.body["seed"], json!(7));
}

#[tokio::test]
async fn gpt_5_sampling_params_follow_the_reasoning_effort() {
    let chat = |model: &str, extra: Value| {
        let mut body = json!({"model": model, "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        chat_req(body)
    };
    let none = json!({"top_p": 0.5, "temperature": 0.2, "reasoning_effort": "none"});
    let sent = sent_openai(
        "gpt-5.1",
        DeploymentParams::default(),
        chat("gpt-5.1", none.clone()),
    )
    .await;
    assert_eq!(sent.body["top_p"], json!(0.5));
    assert_eq!(sent.body["temperature"], json!(0.2));

    let medium = json!({"top_p": 0.5, "reasoning_effort": "medium"});
    let err = refused_openai(
        "gpt-5.1",
        DeploymentParams::default(),
        chat("gpt-5.1", medium),
    )
    .await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);

    let err = refused_openai("gpt-5", DeploymentParams::default(), chat("gpt-5", none)).await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);

    let sent = sent_openai(
        "gpt-5-chat-latest",
        DeploymentParams::default(),
        chat(
            "gpt-5-chat-latest",
            json!({"top_p": 0.5, "temperature": 0.2}),
        ),
    )
    .await;
    assert_eq!(sent.body["top_p"], json!(0.5));
    assert_eq!(sent.body["temperature"], json!(0.2));
}

#[tokio::test]
async fn o1_preview_system_messages_become_user_messages() {
    let sent = sent_openai(
        "o1-preview",
        DeploymentParams::default(),
        chat_req(json!({
            "model": "o1-preview",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"}
            ]
        })),
    )
    .await;
    let roles: Vec<&str> = sent.body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, ["user", "user"]);
}

#[tokio::test]
async fn gpt_4o_keeps_max_tokens_semantics_through_the_rename() {
    let sent = sent_openai(
        "gpt-4o",
        DeploymentParams::default(),
        chat_req(json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
            "top_p": 0.3,
            "service_tier": "flex"
        })),
    )
    .await;
    assert_eq!(sent.body["max_completion_tokens"], json!(64));
    assert_eq!(sent.body["top_p"], json!(0.3));
    assert_eq!(sent.body["service_tier"], json!("flex"));
}

#[tokio::test]
async fn responses_forces_store_false_and_encrypted_include() {
    let sent = sent_openai(
        "gpt-5",
        DeploymentParams::default(),
        responses_req(json!({
            "model": "gpt-5",
            "input": "hi",
            "store": true,
            "include": ["web_search_call.action.sources"]
        })),
    )
    .await;
    assert_eq!(sent.path(), "/v1/responses");
    assert_eq!(sent.body["store"], json!(false));
    let include: BTreeSet<&str> = sent.body["include"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(
        include,
        BTreeSet::from([
            "reasoning.encrypted_content",
            "web_search_call.action.sources"
        ])
    );

    let sent = sent_openai(
        "gpt-5",
        DeploymentParams::default(),
        responses_req(json!({"model": "gpt-5", "input": "hi"})),
    )
    .await;
    assert_eq!(sent.body["store"], json!(false));
    assert_eq!(sent.body["include"], json!(["reasoning.encrypted_content"]));
}

#[tokio::test]
async fn completions_and_embeddings_go_to_their_paths() {
    let adapter = openai();
    let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
    let completion = Body::Completions(
        serde_json::from_value(json!({
            "model": "x", "prompt": "hi", "max_tokens": 5
        }))
        .unwrap(),
    );
    let (_, requests) = capture_via(
        &adapter,
        "openai",
        "/v1",
        "gpt-3.5-turbo-instruct",
        DeploymentParams::default(),
        &creds,
        completion,
    )
    .await;
    assert_eq!(requests[0].path(), "/v1/completions");
    assert_eq!(requests[0].body["model"], json!("gpt-3.5-turbo-instruct"));

    let embedding = Body::Embeddings(
        serde_json::from_value(json!({
            "model": "x", "input": ["a", "b"], "dimensions": 256
        }))
        .unwrap(),
    );
    let (_, requests) = capture_via(
        &adapter,
        "openai",
        "/v1",
        "text-embedding-3-small",
        DeploymentParams::default(),
        &creds,
        embedding,
    )
    .await;
    assert_eq!(requests[0].path(), "/v1/embeddings");
    assert_eq!(requests[0].body["dimensions"], json!(256));
}

#[tokio::test]
async fn azure_url_and_api_version() {
    let adapter = azure();
    let key = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
    let chat = || {
        chat_req(json!({
            "model": "client-name",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 20
        }))
    };
    let (_, requests) = capture_via(
        &adapter,
        "azure",
        "",
        "my-gpt4o",
        DeploymentParams::default(),
        &key,
        chat(),
    )
    .await;
    let sent = &requests[0];
    assert_eq!(
        sent.path(),
        "/openai/deployments/my-gpt4o/chat/completions?api-version=2025-02-01-preview"
    );
    assert_eq!(sent.header("api-key").as_deref(), Some(KEY));
    assert!(sent.header("authorization").is_none());
    assert_eq!(sent.body["max_completion_tokens"], json!(20));

    let (_, requests) = capture_via(
        &adapter,
        "azure",
        "/",
        "my-gpt4o",
        with_provider_params(&[("api_version", "2024-10-21")]),
        &key,
        chat(),
    )
    .await;
    assert_eq!(
        requests[0].path(),
        "/openai/deployments/my-gpt4o/chat/completions?api-version=2024-10-21"
    );

    let (_, requests) = capture_via(
        &adapter,
        "azure",
        "",
        "my-gpt4o",
        with_provider_params(&[("api_version", "2024-10-21")]),
        &key,
        responses_req(json!({"model": "x", "input": "hi"})),
    )
    .await;
    assert_eq!(
        requests[0].path(),
        "/openai/v1/responses?api-version=preview"
    );
    assert_eq!(requests[0].body["store"], json!(false));

    let (_, requests) = capture_via(
        &adapter,
        "azure",
        "",
        "text-embedding-3-small",
        DeploymentParams::default(),
        &key,
        Body::Embeddings(serde_json::from_value(json!({"model": "x", "input": "a"})).unwrap()),
    )
    .await;
    assert_eq!(
        requests[0].path(),
        "/openai/deployments/text-embedding-3-small/embeddings?api-version=2025-02-01-preview"
    );
}

#[test]
fn azure_ad_token_is_a_bearer_and_pinned_to_azure_hosts() {
    let ResolvedCredentials::Header { name, value } = bearer(&SecretValue::new("ad-token")) else {
        panic!("a header expected");
    };
    assert_eq!(name.as_str(), "authorization");
    assert_eq!(value.expose(), "Bearer ad-token");
    let allowed = |url: &str| ad_host_allowed(&Url::parse(url).unwrap());
    assert!(allowed("https://res.openai.azure.com"));
    assert!(allowed("https://res.cognitiveservices.azure.com/"));
    assert!(!allowed("http://res.openai.azure.com"));
    assert!(!allowed("https://openai.azure.com.evil.example"));
    assert!(!allowed("https://evil.example"));
    assert!(!allowed("http://127.0.0.1:8080"));
}

#[tokio::test]
async fn azure_ad_token_is_never_sent_to_another_host_and_names_are_checked() {
    let adapter = azure();
    let token = ResolvedCredentials::AzureAd(SecretValue::new("ad-token"));
    let (result, requests) = capture_via(
        &adapter,
        "azure",
        "",
        "my-gpt4o",
        DeploymentParams::default(),
        &token,
        chat_req(json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]})),
    )
    .await;
    assert!(
        requests.is_empty(),
        "the token must not leave for a non-Azure host"
    );
    let err = result.unwrap_err();
    assert_eq!((err.class, err.sent), (UpstreamErrorClass::Server, false));

    let (result, requests) = capture_via(
        &adapter,
        "azure",
        "",
        "evil/../name",
        DeploymentParams::default(),
        &api_key(),
        chat_req(json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]})),
    )
    .await;
    assert!(requests.is_empty());
    let err = result.unwrap_err();
    assert_eq!((err.class, err.sent), (UpstreamErrorClass::Server, false));
}

#[test]
fn azure_client_api_version_whitelist() {
    let allowed: BTreeSet<String> = ["2024-10-21".to_owned()].into();
    assert_eq!(
        resolve_api_version("2025-02-01-preview", None, &allowed).as_deref(),
        Ok("2025-02-01-preview")
    );
    assert_eq!(
        resolve_api_version("2025-02-01-preview", Some("2024-10-21"), &allowed).as_deref(),
        Ok("2024-10-21")
    );
    assert_eq!(
        resolve_api_version("2025-02-01-preview", Some("2023-05-15"), &allowed),
        Err(ApiVersionRefused("2023-05-15".to_owned()))
    );
    assert_eq!(
        resolve_api_version("2025-02-01-preview", Some("2024-10-21"), &BTreeSet::new()),
        Err(ApiVersionRefused("2024-10-21".to_owned()))
    );
}

#[test]
fn tokenizers_follow_the_model_family() {
    for (model, tokenizer) in [
        ("gpt-4o-mini", Some("o200k_base")),
        ("gpt-4.1", Some("o200k_base")),
        ("gpt-5.1", Some("o200k_base")),
        ("o3-mini", Some("o200k_base")),
        ("gpt-4-turbo", Some("cl100k_base")),
        ("gpt-3.5-turbo", Some("cl100k_base")),
        ("text-embedding-3-small", Some("cl100k_base")),
        ("my-deployment", None),
    ] {
        assert_eq!(tokenizer_for(model), tokenizer, "{model}");
    }
}

#[test]
fn capabilities_name_the_tokenizer_and_the_protocols() {
    let adapter = openai();
    let row = deployment_row(
        "openai",
        "https://api.openai.com/v1",
        "gpt-4o",
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let caps = adapter.capabilities(&deployment_view(&row, &base));
    assert_eq!(caps.tokenizer, Some("o200k_base"));
    assert!(caps.params.supported.contains("max_completion_tokens"));
    let embed = litellm_ports::provider::Protocol::Embeddings;
    assert!(
        !caps.native.contains(embed),
        "a chat model has no embeddings endpoint"
    );
    let instruct = row_for("gpt-3.5-turbo-instruct");
    let base = base_of(&instruct);
    let caps = adapter.capabilities(&deployment_view(&instruct, &base));
    assert!(
        caps.native
            .contains(litellm_ports::provider::Protocol::TextCompletion)
    );
    assert!(
        !caps
            .native
            .contains(litellm_ports::provider::Protocol::Chat)
    );
    let row = row_for("text-embedding-3-small");
    let base = base_of(&row);
    let caps = adapter.capabilities(&deployment_view(&row, &base));
    assert!(caps.native.contains(embed));
    assert_eq!(caps.tokenizer, Some("cl100k_base"));
}

fn row_for(model: &str) -> DeploymentRow {
    deployment_row(
        "openai",
        "https://api.openai.com/v1",
        model,
        DeploymentParams::default(),
    )
}

#[test]
fn service_tier_mapping_is_total_over_the_known_tiers() {
    assert_eq!(service_tier(None).unwrap(), ServiceTier::Standard);
    assert_eq!(
        service_tier(Some("default")).unwrap(),
        ServiceTier::Standard
    );
    assert_eq!(service_tier(Some("flex")).unwrap(), ServiceTier::Flex);
    assert_eq!(
        service_tier(Some("priority")).unwrap(),
        ServiceTier::Priority
    );
    let err = service_tier(Some("scale")).unwrap_err();
    assert_eq!((err.class, err.sent), (UpstreamErrorClass::Server, true));
}

// ---- Doc-example upstream ----

struct Seen {
    path: String,
    headers: BTreeMap<String, String>,
}

/// Returns one fixed body for every request, and remembers the requests.
struct DocServer {
    addr: SocketAddr,
    seen: Arc<Mutex<Vec<Seen>>>,
    task: tokio::task::JoinHandle<()>,
}

impl DocServer {
    async fn start(status: u16, content_type: &'static str, body: &'static str) -> DocServer {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let app = Router::new().fallback(move |req: Request| {
            let log = Arc::clone(&log);
            async move {
                log.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(Seen {
                        path: req
                            .uri()
                            .path_and_query()
                            .map(ToString::to_string)
                            .unwrap_or_default(),
                        headers: req
                            .headers()
                            .iter()
                            .map(|(k, v)| {
                                (k.to_string(), v.to_str().unwrap_or_default().to_owned())
                            })
                            .collect(),
                    });
                Response::builder()
                    .status(status)
                    .header(header::CONTENT_TYPE, content_type)
                    .body(AxumBody::from(body))
                    .unwrap()
            }
        });
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        DocServer { addr, seen, task }
    }

    async fn json(status: u16, body: &'static str) -> DocServer {
        DocServer::start(status, "application/json", body).await
    }

    async fn sse(body: &'static str) -> DocServer {
        DocServer::start(200, "text/event-stream", body).await
    }

    fn base(&self, path: &str) -> String {
        format!("http://{}{path}", self.addr)
    }

    fn requests(&self) -> Vec<(String, BTreeMap<String, String>)> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|s| (s.path.clone(), s.headers.clone()))
            .collect()
    }
}

impl Drop for DocServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Doc example, not recorded. Shape of the chat completion object in
/// https://platform.openai.com/docs/api-reference/chat/object (not re-fetched, see module docs).
const CHAT_RESPONSE: &str = r#"{
  "id": "chatcmpl-B9MBs8CjcvOU2jLn4n570S5qMJKcT",
  "object": "chat.completion",
  "created": 1741569952,
  "model": "gpt-4.1-2025-04-14",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "Hello! How can I assist you today?", "refusal": null, "annotations": []},
    "logprobs": null,
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 19, "completion_tokens": 10, "total_tokens": 29,
    "prompt_tokens_details": {"cached_tokens": 4, "audio_tokens": 0},
    "completion_tokens_details": {"reasoning_tokens": 3, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}
  },
  "service_tier": "default"
}"#;

const CHAT_RESPONSE_FLEX: &str = r#"{
  "id": "chatcmpl-B9MBs8CjcvOU2jLn4n570S5qMJKcT",
  "object": "chat.completion",
  "created": 1741569952,
  "model": "o4-mini-2025-04-16",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 19, "completion_tokens": 10, "total_tokens": 29},
  "service_tier": "flex"
}"#;

const CHAT_RESPONSE_UNKNOWN_TIER: &str = r#"{
  "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "gpt-4o",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
  "service_tier": "scale"
}"#;

/// Doc example, not recorded. Shape of the chunk objects in
/// https://platform.openai.com/docs/api-reference/chat-streaming and of the final usage chunk
/// that `stream_options.include_usage` adds (not re-fetched, see module docs).
const CHAT_STREAM: &str = concat!(
    "data: {\"id\":\"chatcmpl-123\",\"object\":\"chat.completion.chunk\",\"created\":1694268190,\"model\":\"o4-mini\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"logprobs\":null,\"finish_reason\":null}],\"service_tier\":\"flex\"}\n\n",
    "data: {\"id\":\"chatcmpl-123\",\"object\":\"chat.completion.chunk\",\"created\":1694268190,\"model\":\"o4-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"},\"logprobs\":null,\"finish_reason\":null}],\"service_tier\":\"flex\"}\n\n",
    "data: {\"id\":\"chatcmpl-123\",\"object\":\"chat.completion.chunk\",\"created\":1694268190,\"model\":\"o4-mini\",\"choices\":[{\"index\":0,\"delta\":{},\"logprobs\":null,\"finish_reason\":\"stop\"}],\"service_tier\":\"flex\"}\n\n",
    "data: {\"id\":\"chatcmpl-123\",\"object\":\"chat.completion.chunk\",\"created\":1694268190,\"model\":\"o4-mini\",\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":2,\"total_tokens\":11},\"service_tier\":\"flex\"}\n\n",
    "data: [DONE]\n\n",
);

/// Doc example, not recorded. Shape of the response object in
/// https://platform.openai.com/docs/api-reference/responses/object (not re-fetched).
const RESPONSES_RESPONSE: &str = r#"{
  "id": "resp_67ccd2bed1ec8190b14f964abc0542670bb6a6b452d3795b",
  "object": "response",
  "created_at": 1741476542,
  "status": "completed",
  "error": null,
  "incomplete_details": null,
  "model": "gpt-4.1-2025-04-14",
  "output": [{
    "type": "message", "id": "msg_67ccd2bf17f0819081ff3bb2cf6508e60bb6a6b452d3795b",
    "status": "completed", "role": "assistant",
    "content": [{"type": "output_text", "text": "In a peaceful grove beneath a silver moon.", "annotations": []}]
  }],
  "parallel_tool_calls": true,
  "store": false,
  "usage": {
    "input_tokens": 36, "input_tokens_details": {"cached_tokens": 0},
    "output_tokens": 87, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 123
  },
  "service_tier": "priority"
}"#;

/// Doc example, not recorded. Event sequence of
/// https://platform.openai.com/docs/api-reference/responses-streaming (not re-fetched).
const RESPONSES_STREAM: &str = concat!(
    "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"gpt-5\",\"output\":[]}}\n\n",
    "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"sequence_number\":1,\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"Hi\"}\n\n",
    "event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":2,\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"gpt-5\",\"output\":[],\"usage\":{\"input_tokens\":5,\"input_tokens_details\":{\"cached_tokens\":0},\"output_tokens\":7,\"output_tokens_details\":{\"reasoning_tokens\":2},\"total_tokens\":12},\"service_tier\":\"priority\"}}\n\n",
);

/// Doc example, not recorded. https://platform.openai.com/docs/api-reference/embeddings/object
const EMBEDDINGS_RESPONSE: &str = r#"{
  "object": "list",
  "data": [{"object": "embedding", "embedding": [0.0023064255, -0.009327292, -0.0028842222], "index": 0}],
  "model": "text-embedding-3-small",
  "usage": {"prompt_tokens": 8, "total_tokens": 8}
}"#;

/// Doc example, not recorded. https://platform.openai.com/docs/api-reference/models/list
const MODELS_RESPONSE: &str = r#"{
  "object": "list",
  "data": [
    {"id": "gpt-4o", "object": "model", "created": 1686935002, "owned_by": "openai"},
    {"id": "text-embedding-3-small", "object": "model", "created": 1705948997, "owned_by": "system"}
  ]
}"#;

/// Doc example, not recorded. Error object of
/// https://platform.openai.com/docs/guides/error-codes (not re-fetched).
const ERROR_401: &str = r#"{"error":{"message":"Incorrect API key provided: sk-proj-****. You can find your API key at https://platform.openai.com/account/api-keys.","type":"invalid_request_error","param":null,"code":"invalid_api_key"}}"#;
const ERROR_400: &str = r#"{"error":{"message":"Invalid value for 'temperature': expected a number.","type":"invalid_request_error","param":"temperature","code":"invalid_type"}}"#;
const ERROR_404: &str = r#"{"error":{"message":"The model `gpt-9` does not exist or you do not have access to it.","type":"invalid_request_error","param":null,"code":"model_not_found"}}"#;
const ERROR_CONTEXT: &str = r#"{"error":{"message":"This model's maximum context length is 128000 tokens. However, your messages resulted in 130000 tokens. Please reduce the length of the messages.","type":"invalid_request_error","param":"messages","code":"context_length_exceeded"}}"#;
const ERROR_QUOTA: &str = r#"{"error":{"message":"You exceeded your current quota, please check your plan and billing details.","type":"insufficient_quota","param":null,"code":"insufficient_quota"}}"#;
/// Doc example, not recorded. Error of
/// https://learn.microsoft.com/en-us/azure/ai-foundry/openai/concepts/content-filter
const ERROR_AZURE_FILTER: &str = r#"{"error":{"message":"The response was filtered due to the prompt triggering Azure OpenAI's content management policy.","type":null,"param":"prompt","code":"content_filter","status":400}}"#;

fn hello() -> Value {
    json!({"model": "client-name", "messages": [{"role": "user", "content": "hi"}]})
}

fn streamed(mut body: Value) -> Value {
    body["stream"] = json!(true);
    body
}

async fn chat_complete(
    server: &DocServer,
    model: &str,
    body: Value,
) -> Result<(chat::Response, Usage), UpstreamError> {
    let adapter = openai();
    let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
    let row = deployment_row(
        "openai",
        &server.base("/v1"),
        model,
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let span = tracing::Span::none();
    let req: chat::Request = serde_json::from_value(body).unwrap();
    match adapter.chat(call(req, &view, &creds, &span)).await? {
        Outcome::Complete(resp, usage) => Ok((resp, usage)),
        Outcome::Stream(_) => panic!("a stream for a non-stream call"),
    }
}

async fn chat_stream(
    server: &DocServer,
    model: &str,
) -> Vec<Result<StreamItem<chat::Chunk>, UpstreamError>> {
    let adapter = openai();
    let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
    let row = deployment_row(
        "openai",
        &server.base("/v1"),
        model,
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let span = tracing::Span::none();
    let req: chat::Request = serde_json::from_value(streamed(hello())).unwrap();
    match adapter.chat(call(req, &view, &creds, &span)).await.unwrap() {
        Outcome::Stream(stream) => stream.collect().await,
        Outcome::Complete(..) => panic!("a complete response for a stream call"),
    }
}

#[tokio::test]
async fn chat_response_normalizes_usage_and_default_tier() {
    let server = DocServer::json(200, CHAT_RESPONSE).await;
    let (resp, usage) = chat_complete(&server, "gpt-4.1", hello()).await.unwrap();
    assert_eq!(resp.choices.len(), 1);
    assert_eq!(
        (
            usage.input_uncached,
            usage.cache_read,
            usage.output_text,
            usage.output_reasoning
        ),
        (15, 4, 7, 3)
    );
    assert_eq!(usage.service_tier, ServiceTier::Standard);
    let (path, headers) = &server.requests()[0];
    assert_eq!(path, "/v1/chat/completions");
    assert_eq!(
        headers.get("authorization").map(String::as_str),
        Some("Bearer test-key")
    );
}

#[tokio::test]
async fn service_tier_of_the_response_is_written_to_usage() {
    let server = DocServer::json(200, CHAT_RESPONSE_FLEX).await;
    let (_, usage) = chat_complete(&server, "o4-mini", hello()).await.unwrap();
    assert_eq!(usage.service_tier, ServiceTier::Flex);

    let server = DocServer::json(200, CHAT_RESPONSE_UNKNOWN_TIER).await;
    let err = chat_complete(&server, "gpt-4o", hello()).await.unwrap_err();
    assert_eq!((err.class, err.sent), (UpstreamErrorClass::Server, true));
}

#[tokio::test]
async fn chat_stream_ends_with_usage_under_the_streamed_tier() {
    let server = DocServer::sse(CHAT_STREAM).await;
    let items = chat_stream(&server, "o4-mini").await;
    let events = items
        .iter()
        .filter(|item| matches!(item, Ok(StreamItem::Event(_))))
        .count();
    assert_eq!(events, 4);
    let Some(Ok(StreamItem::Usage(usage))) = items.last() else {
        panic!("the stream must end with its usage: {items:?}");
    };
    assert_eq!((usage.input_uncached, usage.output_text), (9, 2));
    assert_eq!(usage.service_tier, ServiceTier::Flex);
    let body = server.requests();
    assert_eq!(body.len(), 1);
}

#[tokio::test]
async fn responses_response_and_stream_carry_the_tier() {
    let adapter = openai();
    let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
    let span = tracing::Span::none();

    let server = DocServer::json(200, RESPONSES_RESPONSE).await;
    let row = deployment_row(
        "openai",
        &server.base("/v1"),
        "gpt-4.1",
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let req: responses::Request =
        serde_json::from_value(json!({"model": "x", "input": "hi"})).unwrap();
    let Outcome::Complete(_, usage) = adapter
        .responses(call(req, &view, &creds, &span))
        .await
        .unwrap()
    else {
        panic!("complete expected");
    };
    assert_eq!((usage.input_uncached, usage.output_text), (36, 87));
    assert_eq!(usage.service_tier, ServiceTier::Priority);

    let server = DocServer::sse(RESPONSES_STREAM).await;
    let row = deployment_row(
        "openai",
        &server.base("/v1"),
        "gpt-5",
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let req: responses::Request =
        serde_json::from_value(json!({"model": "x", "input": "hi", "stream": true})).unwrap();
    let Outcome::Stream(stream) = adapter
        .responses(call(req, &view, &creds, &span))
        .await
        .unwrap()
    else {
        panic!("stream expected");
    };
    let items: Vec<_> = stream.collect().await;
    let Some(Ok(StreamItem::Usage(usage))) = items.last() else {
        panic!("usage last: {items:?}");
    };
    assert_eq!(
        (
            usage.input_uncached,
            usage.output_text,
            usage.output_reasoning
        ),
        (5, 5, 2)
    );
    assert_eq!(usage.service_tier, ServiceTier::Priority);
}

#[tokio::test]
async fn embeddings_and_model_listing_parse() {
    let adapter = openai();
    let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
    let span = tracing::Span::none();

    let server = DocServer::json(200, EMBEDDINGS_RESPONSE).await;
    let row = deployment_row(
        "openai",
        &server.base("/v1"),
        "text-embedding-3-small",
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let req: embeddings::Request =
        serde_json::from_value(json!({"model": "x", "input": "hello"})).unwrap();
    let (resp, usage) = adapter
        .embed(call(req, &view, &creds, &span))
        .await
        .unwrap();
    assert_eq!(resp.data.len(), 1);
    assert_eq!(usage.input_uncached, 8);

    let server = DocServer::json(200, MODELS_RESPONSE).await;
    let row = deployment_row(
        "openai",
        &server.base("/v1"),
        "gpt-4o",
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let models = adapter.list_models(&view, &creds).await.unwrap();
    let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["gpt-4o", "text-embedding-3-small"]);
    assert_eq!(server.requests()[0].0, "/v1/models");
}

#[tokio::test]
async fn upstream_errors_are_classified() {
    let cases: [(u16, &'static str, UpstreamErrorClass, &str); 5] = [
        (401, ERROR_401, UpstreamErrorClass::Auth, "invalid_api_key"),
        (
            400,
            ERROR_400,
            UpstreamErrorClass::BadRequest,
            "invalid_type",
        ),
        (
            404,
            ERROR_404,
            UpstreamErrorClass::NotFound,
            "model_not_found",
        ),
        (
            400,
            ERROR_CONTEXT,
            UpstreamErrorClass::ContextWindow,
            "context_length_exceeded",
        ),
        (
            429,
            ERROR_QUOTA,
            UpstreamErrorClass::PaymentRequired,
            "insufficient_quota",
        ),
    ];
    for (status, body, class, code) in cases {
        let server = DocServer::json(status, body).await;
        let err = chat_complete(&server, "gpt-4o", hello()).await.unwrap_err();
        assert_eq!(err.class, class, "{status} {code}");
        assert_eq!(err.status, Some(status));
        assert_eq!(err.provider_code.as_deref(), Some(code));
        assert!(err.sent);
    }
}

#[tokio::test]
async fn azure_content_filter_is_a_content_policy_error() {
    let server = DocServer::json(400, ERROR_AZURE_FILTER).await;
    let adapter = azure();
    let key = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
    let row = deployment_row(
        "azure",
        &server.base(""),
        "my-gpt4o",
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let span = tracing::Span::none();
    let req: chat::Request = serde_json::from_value(hello()).unwrap();
    let Err(err) = adapter.chat(call(req, &view, &key, &span)).await else {
        panic!("a 400 must fail");
    };
    assert_eq!(err.class, UpstreamErrorClass::ContentPolicy);
    assert_eq!(adapter.proven_zero_statuses(&view), BTreeSet::from([400]));
}

#[tokio::test]
async fn a_call_without_credentials_is_refused_before_anything_is_sent() {
    for (provider, base_path) in [("openai", "/v1"), ("azure", "")] {
        let body =
            || chat_req(json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]}));
        let (result, requests) = if provider == "openai" {
            capture_via(
                &openai(),
                provider,
                base_path,
                "gpt-4o",
                DeploymentParams::default(),
                &ResolvedCredentials::None,
                body(),
            )
            .await
        } else {
            capture_via(
                &azure(),
                provider,
                base_path,
                "my-gpt4o",
                DeploymentParams::default(),
                &ResolvedCredentials::None,
                body(),
            )
            .await
        };
        assert!(requests.is_empty(), "{provider}");
        let err = result.unwrap_err();
        assert_eq!(
            (err.class, err.sent),
            (UpstreamErrorClass::Auth, false),
            "{provider}"
        );
    }
}

#[tokio::test]
async fn client_media_is_limited_to_https_data_and_unowned_file_ids_are_refused() {
    let chat_with = |part: Value| {
        chat_req(json!({
            "model": "x",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "look"}, part]}]
        }))
    };
    for refused_part in [
        json!({"type": "image_url", "image_url": {"url": "http://169.254.169.254/latest"}}),
        json!({"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}),
        json!({"type": "file", "file": {"file_id": "file-abc123"}}),
    ] {
        let err = refused_openai(
            "gpt-4o",
            DeploymentParams::default(),
            chat_with(refused_part.clone()),
        )
        .await;
        assert_eq!(err.class, UpstreamErrorClass::BadRequest, "{refused_part}");
    }
    for allowed_part in [
        json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}),
        json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}),
        json!({"type": "file", "file": {"file_data": "data:application/pdf;base64,AAAA", "filename": "a.pdf"}}),
    ] {
        let sent = sent_openai(
            "gpt-4o",
            DeploymentParams::default(),
            chat_with(allowed_part),
        )
        .await;
        assert!(sent.body["messages"][0]["content"].is_array());
    }
    let err = refused_openai(
        "gpt-5",
        DeploymentParams::default(),
        responses_req(json!({
            "model": "x",
            "input": [{"role": "user", "content": [{"type": "input_file", "file_id": "file-abc123"}]}]
        })),
    )
    .await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);
    let err = refused_openai(
        "gpt-5",
        DeploymentParams::default(),
        responses_req(json!({
            "model": "x",
            "input": [{"role": "user", "content": [{"type": "input_image", "image_url": "http://internal/x.png"}]}]
        })),
    )
    .await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);
}

async fn azure_chat_asking_for(
    version: Option<&str>,
    allowed: &[&str],
) -> (Result<(), UpstreamError>, Vec<Sent>) {
    let adapter = azure();
    let key = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
    let proxy = FaultProxy::start(unused_target(), Fault::CaptureThenReset)
        .await
        .unwrap();
    let params = DeploymentParams {
        client_api_versions: allowed.iter().map(|v| (*v).to_owned()).collect(),
        ..DeploymentParams::default()
    };
    let row = deployment_row(
        "azure",
        &format!("http://{}", proxy.addr()),
        "my-gpt4o",
        params,
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let span = tracing::Span::none();
    let request = serde_json::from_value(json!({
        "model": "client-name",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 20
    }))
    .unwrap();
    let result = adapter
        .chat(Call {
            client_headers: litellm_ports::provider::ClientHeaders {
                api_version: version.map(str::to_owned),
                anthropic_beta: None,
            },
            ..call(request, &view, &key, &span)
        })
        .await
        .map(|_| ());
    (
        result,
        proxy.captured_requests().iter().map(parsed).collect(),
    )
}

#[tokio::test]
async fn a_clients_api_version_is_used_only_when_the_deployment_lists_it() {
    let (_, sent) = azure_chat_asking_for(Some("2024-10-21"), &["2024-10-21"]).await;
    assert_eq!(
        sent[0].path(),
        "/openai/deployments/my-gpt4o/chat/completions?api-version=2024-10-21"
    );

    let (result, sent) = azure_chat_asking_for(Some("2023-05-15"), &["2024-10-21"]).await;
    assert!(sent.is_empty(), "nothing may reach the upstream");
    let error = result.unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );

    let (_, sent) = azure_chat_asking_for(None, &["2024-10-21"]).await;
    assert_eq!(
        sent[0].path(),
        "/openai/deployments/my-gpt4o/chat/completions?api-version=2025-02-01-preview"
    );
}
