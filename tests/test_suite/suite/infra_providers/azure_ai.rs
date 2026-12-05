//! Task 38: the azure_ai adapter (design §7.3.8 #3). The request direction is observed on the wire
//! through a `FaultProxy` that records the request and resets. The response and stream direction
//! is read from `DocServer`, a local server that returns fixed bodies built from the examples of
//! the official references (narrow D2 exception: no bytes are claimed to be recorded). Those
//! bodies are "doc example, not recorded": the Messages shapes follow
//! https://platform.claude.com/docs/en/api/messages and
//! https://platform.claude.com/docs/en/build-with-claude/streaming, the Foundry Claude route
//! follows https://learn.microsoft.com/en-us/azure/ai-foundry/foundry-models/how-to/use-foundry-models-claude,
//! the chat shape follows https://platform.openai.com/docs/api-reference/chat/object (checked
//! against the project's own examples on 2026-11-06, the pages were not re-fetched that day).
//! Recordings replace them in `e2e::recorded::azure_ai`.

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
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{CatalogVersionId, DeploymentId, ModelGroupId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::Usage;
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_providers_azure_ai::{
    AzureAiAdapter, COHERE_EMBED_MAX_BATCH, DEFAULT_API_VERSION, Shape, chat_base,
    chat_credentials, claude_base, claude_credentials, shape_of, takes_max_completion_tokens,
};
use litellm_infra_providers_core::adapter::CompatDeps;
use litellm_infra_providers_core::azure_hosts::ad_host_allowed;
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, ChatProvider, CostBoundProvider, CountTokensProvider, DeploymentView, EmbeddingsProvider,
    FrozenBody, FrozenRequest, MessagesProvider, Outcome, PriceLookup, Protocol, Provider,
    ProviderId, ResolvedCredentials, StreamItem, UpstreamError,
};
use litellm_protocol::{chat, embeddings, messages};
use litellm_test_suite::faults::{Fault, FaultProxy};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;

mod listing;

pub(super) const KEY: &str = "test-key";
const CLAUDE: &str = "claude-sonnet-4-5";
const GPT: &str = "gpt-4o";

fn catalog() -> &'static CatalogDocument {
    static DOC: OnceLock<CatalogDocument> = OnceLock::new();
    DOC.get_or_init(|| {
        let bytes = std::fs::read(litellm_test_suite::catalog_path()).unwrap();
        parse_document(&bytes).unwrap()
    })
}

pub(super) struct RealCatalog;

impl PriceLookup for RealCatalog {
    fn model(&self, _: &PriceVersion, _: &ProviderId, model: &str) -> Option<Arc<CatalogEntry>> {
        catalog().entry(model).cloned().map(Arc::new)
    }
}

pub(super) struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> jiff::Timestamp {
        "2026-11-06T02:00:00Z".parse().unwrap()
    }
}

pub(super) fn loopback() -> UrlPolicy {
    let net: IpNet = "127.0.0.0/8".parse().unwrap();
    UrlPolicy::with_allowed(vec![net])
}

fn deps() -> CompatDeps {
    CompatDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: loopback(),
        quirks: litellm_infra_providers_compat::quirks::builtin_registry(),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        estimate_margin_permille: 100,
        ids: Arc::new(litellm_app::UlidGen),
    }
}

fn adapter() -> AzureAiAdapter {
    AzureAiAdapter::new(&deps()).unwrap()
}

pub(super) fn deployment_row(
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

pub(super) fn with_provider_params(pairs: &[(&str, &str)]) -> DeploymentParams {
    DeploymentParams {
        provider: pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
        ..DeploymentParams::default()
    }
}

pub(super) fn call<'a, R>(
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

pub(super) fn base_of(row: &DeploymentRow) -> Url {
    match &row.endpoint {
        Endpoint::Url { base_url } => base_url.clone(),
        Endpoint::K8sService(_) => panic!("url endpoints only"),
    }
}

pub(super) fn deployment_view<'a>(row: &'a DeploymentRow, base: &'a Url) -> DeploymentView<'a> {
    DeploymentView {
        row,
        captured_model: None,
        base_url: base,
        provider_params: &row.params.provider,
        flags: None,
    }
}

/// One request a proxy captured: the head and the JSON body.
pub(super) struct Sent {
    head: String,
    pub(super) body: Value,
}

impl Sent {
    pub(super) fn path(&self) -> &str {
        self.head.lines().next().unwrap().split(' ').nth(1).unwrap()
    }

    pub(super) fn header(&self, name: &str) -> Option<String> {
        self.head.lines().skip(1).find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.eq_ignore_ascii_case(name)
                .then(|| value.trim().to_owned())
        })
    }
}

pub(super) fn parsed(raw: &Bytes) -> Sent {
    let text = std::str::from_utf8(raw).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    Sent {
        head: head.to_owned(),
        body: serde_json::from_str(body).unwrap_or(Value::Null),
    }
}

pub(super) fn unused_target() -> SocketAddr {
    "127.0.0.1:9".parse().unwrap()
}

enum Body {
    Chat(chat::Request),
    Messages(messages::Request),
    Count(messages::CountTokensRequest),
    Embeddings(embeddings::Request),
}

fn chat_req(body: Value) -> Body {
    Body::Chat(serde_json::from_value(body).unwrap())
}

fn messages_req(body: Value) -> Body {
    Body::Messages(serde_json::from_value(body).unwrap())
}

fn count_req(body: Value) -> Body {
    Body::Count(serde_json::from_value(body).unwrap())
}

fn embed_req(body: Value) -> Body {
    Body::Embeddings(serde_json::from_value(body).unwrap())
}

async fn send(
    adapter: &AzureAiAdapter,
    row: &DeploymentRow,
    credentials: &ResolvedCredentials,
    body: Body,
) -> Result<(), UpstreamError> {
    let base = base_of(row);
    let view = deployment_view(row, &base);
    let span = tracing::Span::none();
    match body {
        Body::Chat(req) => adapter
            .chat(call(req, &view, credentials, &span))
            .await
            .map(|_| ()),
        Body::Messages(req) => adapter
            .messages(call(req, &view, credentials, &span))
            .await
            .map(|_| ()),
        Body::Count(req) => adapter
            .count_tokens(call(req, &view, credentials, &span))
            .await
            .map(|_| ()),
        Body::Embeddings(req) => adapter
            .embed(call(req, &view, credentials, &span))
            .await
            .map(|_| ()),
    }
}

/// What reached a proxy that reset the connection: the call's result and the requests.
async fn capture(
    model: &str,
    base_path: &str,
    params: DeploymentParams,
    credentials: &ResolvedCredentials,
    body: Body,
) -> (Result<(), UpstreamError>, Vec<Sent>) {
    let proxy = FaultProxy::start(unused_target(), Fault::CaptureThenReset)
        .await
        .unwrap();
    let row = deployment_row(
        "azure_ai",
        &format!("http://{}{base_path}", proxy.addr()),
        model,
        params,
    );
    let result = send(&adapter(), &row, credentials, body).await;
    (
        result,
        proxy.captured_requests().iter().map(parsed).collect(),
    )
}

fn key() -> ResolvedCredentials {
    adapter().credentials_for(&SecretValue::new(KEY)).unwrap()
}

/// A call that reached the proxy: the connection reset after the request was sent.
async fn sent_once(
    model: &str,
    base_path: &str,
    params: DeploymentParams,
    credentials: &ResolvedCredentials,
    body: Body,
) -> Sent {
    let (result, mut requests) = capture(model, base_path, params, credentials, body).await;
    let err = result.unwrap_err();
    assert_eq!(
        (err.class, err.sent),
        (UpstreamErrorClass::Connection, true),
        "{err:?}"
    );
    assert_eq!(requests.len(), 1);
    requests.remove(0)
}

/// A call refused before anything was sent.
async fn refused_with(
    model: &str,
    base_path: &str,
    credentials: &ResolvedCredentials,
    body: Body,
) -> UpstreamError {
    let (result, requests) = capture(
        model,
        base_path,
        DeploymentParams::default(),
        credentials,
        body,
    )
    .await;
    assert!(requests.is_empty(), "nothing may reach the upstream");
    let err = result.unwrap_err();
    assert!(!err.sent, "{err:?}");
    err
}

fn user_chat(model: &str) -> Body {
    chat_req(json!({"model": model, "messages": [{"role": "user", "content": "hi"}]}))
}

fn user_messages(model: &str) -> Body {
    messages_req(json!({
        "model": model, "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}]
    }))
}

fn user_count(model: &str) -> Body {
    count_req(json!({"model": model, "messages": [{"role": "user", "content": "hi"}]}))
}

fn user_embed(model: &str) -> Body {
    embed_req(json!({"model": model, "input": "hi"}))
}

#[test]
fn the_adapter_serves_chat_messages_count_tokens_and_embeddings() {
    assert_eq!(adapter().id(), ProviderId("azure_ai".to_owned()));
    let ports = adapter().ports();
    assert!(ports.chat.is_some() && ports.messages.is_some());
    assert!(ports.count_tokens.is_some() && ports.embeddings.is_some());
    assert!(ports.responses.is_some() && ports.completions.is_none());
}

#[test]
fn the_shape_follows_the_model_name() {
    assert_eq!(shape_of("claude-sonnet-4-5"), Shape::Messages);
    assert_eq!(shape_of("Claude-Opus-4"), Shape::Messages);
    assert_eq!(shape_of("gpt-4o"), Shape::Chat);
    assert_eq!(shape_of("Mistral-Large-2411"), Shape::Chat);
}

#[test]
fn capabilities_name_the_native_protocols_of_each_shape() {
    let adapter = adapter();
    let base = Url::parse("https://r.services.ai.azure.com").unwrap();
    let claude_row = deployment_row(
        "azure_ai",
        base.as_str(),
        CLAUDE,
        DeploymentParams::default(),
    );
    let gpt_row = deployment_row("azure_ai", base.as_str(), GPT, DeploymentParams::default());
    let claude = adapter.capabilities(&deployment_view(&claude_row, &base));
    assert!(claude.native.contains(Protocol::Messages));
    assert!(
        !claude.native.contains(Protocol::Chat) && !claude.native.contains(Protocol::Embeddings)
    );
    assert!(claude.count_tokens_native);
    let gpt = adapter.capabilities(&deployment_view(&gpt_row, &base));
    assert!(gpt.native.contains(Protocol::Chat) && gpt.native.contains(Protocol::Embeddings));
    assert!(!gpt.native.contains(Protocol::Messages));
    assert!(!gpt.count_tokens_native);
}

/// Design ruling (UD-43): `count_tokens` on azure_ai is native for the Claude shape only, as the
/// Anthropic token counting page lists Foundry as supported and free; every other model estimates.
#[test]
fn azure_ai_counts_tokens_natively_only_for_claude_models() {
    let adapter = adapter();
    let base = Url::parse("https://r.services.ai.azure.com").unwrap();
    for (model, native) in [
        (CLAUDE, true),
        ("Claude-Opus-4", true),
        (GPT, false),
        ("Mistral-Large-2411", false),
        ("DeepSeek-R1", false),
    ] {
        let row = deployment_row(
            "azure_ai",
            base.as_str(),
            model,
            DeploymentParams::default(),
        );
        let caps = adapter.capabilities(&deployment_view(&row, &base));
        assert_eq!(caps.count_tokens_native, native, "{model}");
    }
}

#[tokio::test]
async fn claude_models_use_messages_shape() {
    let sent = sent_once(
        CLAUDE,
        "",
        DeploymentParams::default(),
        &key(),
        user_messages("client-name"),
    )
    .await;
    assert_eq!(sent.path(), "/anthropic/v1/messages");
    assert_eq!(sent.header("x-api-key").as_deref(), Some(KEY));
    assert_eq!(
        sent.header("anthropic-version").as_deref(),
        Some("2023-06-01")
    );
    assert!(sent.header("api-key").is_none() && sent.header("authorization").is_none());
    assert_eq!(sent.body["model"], json!(CLAUDE));
    assert_eq!(sent.body["max_tokens"], json!(64));
    assert_eq!(sent.body["messages"][0]["content"], json!("hi"));

    let err = refused_with(CLAUDE, "", &key(), user_chat(CLAUDE)).await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);
    let err = refused_with(GPT, "", &key(), user_messages(GPT)).await;
    assert_eq!(err.class, UpstreamErrorClass::BadRequest);
}

#[tokio::test]
async fn a_messages_deployment_base_with_the_anthropic_route_is_not_doubled() {
    let sent = sent_once(
        CLAUDE,
        "/anthropic",
        DeploymentParams::default(),
        &key(),
        user_messages(CLAUDE),
    )
    .await;
    assert_eq!(sent.path(), "/anthropic/v1/messages");
}

#[tokio::test]
async fn count_tokens_goes_to_the_anthropic_count_endpoint() {
    let sent = sent_once(
        CLAUDE,
        "",
        DeploymentParams::default(),
        &key(),
        user_count("x"),
    )
    .await;
    assert_eq!(sent.path(), "/anthropic/v1/messages/count_tokens");
    assert_eq!(sent.header("x-api-key").as_deref(), Some(KEY));
    assert_eq!(
        sent.header("anthropic-version").as_deref(),
        Some("2023-06-01")
    );
    assert_eq!(sent.body["model"], json!(CLAUDE));
    assert!(sent.body.get("max_tokens").is_none());
}

#[tokio::test]
async fn other_models_use_the_chat_shape_and_the_models_route() {
    let params = with_provider_params(&[("api_version", "2024-05-01-preview")]);
    let sent = sent_once(
        "Mistral-Large-2411",
        "/models",
        params,
        &key(),
        chat_req(json!({
            "model": "x", "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 50, "top_p": 0.5
        })),
    )
    .await;
    assert_eq!(
        sent.path(),
        "/models/chat/completions?api-version=2024-05-01-preview"
    );
    assert_eq!(sent.body["model"], json!("Mistral-Large-2411"));
    assert_eq!(sent.body["max_tokens"], json!(50));
    assert!(sent.body.get("max_completion_tokens").is_none());
    assert_eq!(
        sent.header("authorization").as_deref(),
        Some("Bearer test-key")
    );
    assert!(sent.header("api-key").is_none());

    let sent = sent_once(
        "Cohere-embed-v3-english",
        "/models",
        DeploymentParams::default(),
        &key(),
        embed_req(json!({"model": "x", "input": ["a", "b"]})),
    )
    .await;
    assert_eq!(sent.path(), "/models/embeddings");
    assert_eq!(sent.body["input"], json!(["a", "b"]));
}

#[test]
fn the_output_cap_name_follows_the_model_family() {
    for model in ["gpt-5", "GPT-5.2-chat", "o3", "o4-mini", "gpt-6", "gpt-10"] {
        assert!(takes_max_completion_tokens(model), "{model}");
    }
    for model in [
        "gpt-4o",
        "gpt-4.1",
        "gpt-oss-120b",
        "Mistral-Large-2411",
        "Llama-4-Scout-17B-16E-Instruct",
        "Phi-4",
        "DeepSeek-R1",
        "ornament",
    ] {
        assert!(!takes_max_completion_tokens(model), "{model}");
    }
}

#[tokio::test]
async fn gpt5_and_o_series_keep_max_completion_tokens_and_the_others_get_max_tokens() {
    for model in ["gpt-5", "o3"] {
        for cap in ["max_completion_tokens", "max_tokens"] {
            let sent = sent_once(
                model,
                "/models",
                DeploymentParams::default(),
                &key(),
                chat_req(json!({
                    "model": "x", "messages": [{"role": "user", "content": "hi"}], cap: 50
                })),
            )
            .await;
            assert_eq!(
                sent.body["max_completion_tokens"],
                json!(50),
                "{model} {cap}"
            );
            assert!(sent.body.get("max_tokens").is_none(), "{model} {cap}");
        }
    }
    for model in ["gpt-4o", "Phi-4"] {
        let sent = sent_once(
            model,
            "/models",
            DeploymentParams::default(),
            &key(),
            chat_req(json!({
                "model": "x", "messages": [{"role": "user", "content": "hi"}],
                "max_completion_tokens": 50
            })),
        )
        .await;
        assert_eq!(sent.body["max_tokens"], json!(50), "{model}");
        assert!(sent.body.get("max_completion_tokens").is_none(), "{model}");
    }
}

#[test]
fn cohere_embed_deployments_take_the_documented_batch_and_other_models_none() {
    let adapter = adapter();
    let base = Url::parse("https://r.services.ai.azure.com").unwrap();
    let max_batch = |model: &str| {
        let row = deployment_row(
            "azure_ai",
            base.as_str(),
            model,
            DeploymentParams::default(),
        );
        adapter
            .capabilities(&deployment_view(&row, &base))
            .max_batch
    };
    assert_eq!(
        max_batch("Cohere-embed-v3-english"),
        Some(COHERE_EMBED_MAX_BATCH)
    );
    assert_eq!(max_batch("cohere-embed-4"), Some(COHERE_EMBED_MAX_BATCH));
    assert_eq!(max_batch("text-embedding-3-small"), None);
    assert_eq!(max_batch("gpt-5"), None);
}

#[test]
fn foundry_hosts_get_the_models_route_the_api_version_and_the_api_key_header() {
    let foundry = Url::parse("https://res.services.ai.azure.com").unwrap();
    let row = deployment_row(
        "azure_ai",
        foundry.as_str(),
        GPT,
        DeploymentParams::default(),
    );
    let view = deployment_view(&row, &foundry);
    let base = chat_base(&view);
    assert_eq!(base.path(), "/models");
    assert_eq!(
        base.query(),
        Some(format!("api-version={DEFAULT_API_VERSION}").as_str())
    );
    let kept = chat_credentials(&base, &key());
    assert!(kept.is_none(), "the api-key header stays on a Foundry host");

    let own = Url::parse("https://res.services.ai.azure.com/models").unwrap();
    let row = deployment_row(
        "azure_ai",
        own.as_str(),
        GPT,
        with_provider_params(&[("api_version", "2025-01-01")]),
    );
    let base = chat_base(&deployment_view(&row, &own));
    assert_eq!(base.path(), "/models");
    assert_eq!(base.query(), Some("api-version=2025-01-01"));

    let serverless = Url::parse("https://x.eastus2.models.ai.azure.com").unwrap();
    let row = deployment_row(
        "azure_ai",
        serverless.as_str(),
        GPT,
        DeploymentParams::default(),
    );
    let base = chat_base(&deployment_view(&row, &serverless));
    assert_eq!((base.path(), base.query()), ("/", None));
    let Some(ResolvedCredentials::Header { name, value }) = chat_credentials(&base, &key()) else {
        panic!("a bearer header expected");
    };
    assert_eq!(
        (name.as_str(), value.expose()),
        ("authorization", "Bearer test-key")
    );

    let claude_url = Url::parse("https://res.services.ai.azure.com/anthropic/").unwrap();
    let row = deployment_row(
        "azure_ai",
        claude_url.as_str(),
        CLAUDE,
        DeploymentParams::default(),
    );
    assert_eq!(claude_base(&deployment_view(&row, &claude_url)).path(), "/");
    let Some(ResolvedCredentials::Header { name, value }) = claude_credentials(&key()) else {
        panic!("an x-api-key header expected");
    };
    assert_eq!((name.as_str(), value.expose()), ("x-api-key", KEY));
}

// ---------------------------------------------------------------------------------------------
// The three security self-checks
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn an_organizations_deployment_never_borrows_the_hosts_identity() {
    let err = adapter().host_credentials(true).await.unwrap_err();
    assert_eq!(
        err.to_string(),
        "credentials: an organization's azure ai deployment has no azure identity of its own"
    );
}

#[tokio::test]
async fn a_call_without_credentials_is_refused_before_anything_is_sent() {
    for (model, body) in [
        (GPT, user_chat(GPT)),
        (CLAUDE, user_messages(CLAUDE)),
        (CLAUDE, user_count(CLAUDE)),
        (GPT, user_embed(GPT)),
    ] {
        let err = refused_with(model, "", &ResolvedCredentials::None, body).await;
        assert_eq!(err.class, UpstreamErrorClass::Auth, "{model}");
    }
}

#[test]
fn an_azure_ad_token_is_pinned_to_azure_hosts_over_https() {
    for allowed in [
        "https://res.services.ai.azure.com",
        "https://res.openai.azure.com/openai",
        "https://res.cognitiveservices.azure.com",
    ] {
        assert!(ad_host_allowed(&Url::parse(allowed).unwrap()), "{allowed}");
    }
    for refused in [
        "http://res.services.ai.azure.com",
        "https://services.ai.azure.com.evil.example",
        "https://evil.example/.services.ai.azure.com",
        "https://res.blob.core.windows.net",
        "https://127.0.0.1",
    ] {
        assert!(!ad_host_allowed(&Url::parse(refused).unwrap()), "{refused}");
    }
}

#[tokio::test]
async fn an_azure_ad_token_is_never_sent_to_another_host() {
    let token = ResolvedCredentials::AzureAd(SecretValue::new("ad-token"));
    for (model, body) in [
        (GPT, user_chat(GPT)),
        (CLAUDE, user_messages(CLAUDE)),
        (CLAUDE, user_count(CLAUDE)),
        (GPT, user_embed(GPT)),
    ] {
        let err = refused_with(model, "", &token, body).await;
        assert_eq!(err.class, UpstreamErrorClass::Server, "{model}");
    }
    let base = Url::parse("https://res.services.ai.azure.com").unwrap();
    let Some(ResolvedCredentials::Header { name, value }) = chat_credentials(&base, &token) else {
        panic!("a bearer header expected");
    };
    assert_eq!(
        (name.as_str(), value.expose()),
        ("authorization", "Bearer ad-token")
    );
    let Some(ResolvedCredentials::Header { value, .. }) = claude_credentials(&token) else {
        panic!("a bearer header expected");
    };
    assert_eq!(value.expose(), "Bearer ad-token");
}

fn media_parts() -> (Vec<Value>, Vec<Value>) {
    let refused = vec![
        json!({"type": "image_url", "image_url": {"url": "http://169.254.169.254/latest"}}),
        json!({"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}),
        json!({"type": "image_url", "image_url": {"url": "gs://bucket/object.png"}}),
        json!({"type": "image_url", "image_url": {"url": "s3://bucket/object.png"}}),
        json!({"type": "file", "file": {"file_id": "file-abc123"}}),
        json!({"type": "image", "source": {"type": "url", "url": "http://internal/x.png"}}),
        json!({"type": "image", "source": {"type": "url", "url": "gs://bucket/x.png"}}),
        json!({"type": "image", "source": {"type": "file", "file_id": "file_011CNha8iCJcU1wXNR6q4V8w"}}),
        json!({"type": "document", "source": {"type": "file", "file_id": "file_011CNha8iCJcU1wXNR6q4V8w"}}),
    ];
    let allowed = vec![
        json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}),
        json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}),
        json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}),
        json!({"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}),
    ];
    (refused, allowed)
}

fn with_part(entry: &str, model: &str, part: Value) -> Body {
    let messages = json!([{"role": "user", "content": [{"type": "text", "text": "look"}, part]}]);
    match entry {
        "chat" => chat_req(json!({"model": model, "messages": messages})),
        "messages" => messages_req(json!({"model": model, "max_tokens": 64, "messages": messages})),
        "count_tokens" => count_req(json!({"model": model, "messages": messages})),
        other => panic!("unknown entry {other}"),
    }
}

/// Every entry that reaches the upstream with the gateway's credential applies the same gate: a
/// client's URL other than https or data, and any file id, never reaches the upstream.
#[tokio::test]
async fn client_media_is_gated_on_every_entry() {
    let (refused, allowed) = media_parts();
    for (entry, model) in [
        ("chat", GPT),
        ("messages", CLAUDE),
        ("count_tokens", CLAUDE),
    ] {
        for part in &refused {
            let is_chat_shape = part["type"] == "image_url" || part["type"] == "file";
            if (entry == "chat") != is_chat_shape {
                continue;
            }
            let err = refused_with(model, "", &key(), with_part(entry, model, part.clone())).await;
            assert_eq!(err.class, UpstreamErrorClass::BadRequest, "{entry} {part}");
        }
        for part in &allowed {
            let is_chat_shape = part["type"] == "image_url";
            if (entry == "chat") != is_chat_shape {
                continue;
            }
            let sent = sent_once(
                model,
                "",
                DeploymentParams::default(),
                &key(),
                with_part(entry, model, part.clone()),
            )
            .await;
            assert!(
                sent.body["messages"][0]["content"].is_array(),
                "{entry} {part}"
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Responses, streams, errors and the cost bound
// ---------------------------------------------------------------------------------------------

struct Seen {
    path: String,
    headers: BTreeMap<String, String>,
}

/// Returns one fixed body for every request, and remembers the requests.
pub(super) struct DocServer {
    addr: SocketAddr,
    seen: Arc<Mutex<Vec<Seen>>>,
    task: tokio::task::JoinHandle<()>,
}

impl DocServer {
    pub(super) async fn start(
        status: u16,
        content_type: &'static str,
        body: &'static str,
    ) -> DocServer {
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

    pub(super) async fn json(status: u16, body: &'static str) -> DocServer {
        DocServer::start(status, "application/json", body).await
    }

    pub(super) async fn sse(body: &'static str) -> DocServer {
        DocServer::start(200, "text/event-stream", body).await
    }

    pub(super) fn base(&self, path: &str) -> String {
        format!("http://{}{path}", self.addr)
    }

    pub(super) fn paths(&self) -> Vec<String> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|s| s.path.clone())
            .collect()
    }

    pub(super) fn header_of_first(&self, name: &str) -> Option<String> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .first()
            .and_then(|s| s.headers.get(name).cloned())
    }
}

impl Drop for DocServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// doc example, not recorded. Response object of the Messages API, as Claude on Foundry returns
/// it (https://platform.claude.com/docs/en/api/messages).
const MESSAGES_RESPONSE: &str = r#"{
  "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
  "type": "message",
  "role": "assistant",
  "content": [{"type": "text", "text": "Hello! How can I help you today?"}],
  "model": "claude-sonnet-4-5",
  "stop_reason": "end_turn",
  "stop_sequence": null,
  "usage": {"input_tokens": 12, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 9}
}"#;

/// doc example, not recorded. https://platform.claude.com/docs/en/api/messages-count-tokens
const COUNT_RESPONSE: &str = r#"{"input_tokens": 2095}"#;

/// doc example, not recorded. Event sequence of
/// https://platform.claude.com/docs/en/build-with-claude/streaming
const MESSAGES_STREAM: &str = concat!(
    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1nZdL29xx5MUA1yADyHTEsnR8uuvGzszyY\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"claude-sonnet-4-5\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":25,\"output_tokens\":1}}}\n\n",
    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    "event: ping\ndata: {\"type\":\"ping\"}\n\n",
    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}\n\n",
    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
    "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":15}}\n\n",
    "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
);

/// doc example, not recorded. Shape of https://platform.openai.com/docs/api-reference/chat/object
const CHAT_RESPONSE: &str = r#"{
  "id": "chatcmpl-B9MBs8CjcvOU2jLn4n570S5qMJKcT",
  "object": "chat.completion",
  "created": 1741569952,
  "model": "Mistral-Large-2411",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi there"}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 19, "completion_tokens": 10, "total_tokens": 29}
}"#;

/// doc example, not recorded. Foundry model inference error for a filtered prompt, in the shape of
/// https://learn.microsoft.com/en-us/azure/ai-foundry/openai/concepts/content-filter
const ERROR_FILTER: &str = r#"{"error":{"message":"The response was filtered due to the prompt triggering the content management policy.","code":"content_filter","status":400}}"#;
/// doc example, not recorded. Anthropic error object for an oversized prompt
/// (https://platform.claude.com/docs/en/api/errors).
const ERROR_TOO_LONG: &str = r#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 210000 tokens > 200000 maximum"}}"#;

async fn messages_stream_items(
    server: &DocServer,
) -> Vec<Result<StreamItem<messages::StreamEvent>, UpstreamError>> {
    let adapter = adapter();
    let row = deployment_row(
        "azure_ai",
        &server.base(""),
        CLAUDE,
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let span = tracing::Span::none();
    let creds = key();
    let req: messages::Request = serde_json::from_value(json!({
        "model": "x", "max_tokens": 64, "stream": true,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    match adapter
        .messages(call(req, &view, &creds, &span))
        .await
        .unwrap()
    {
        Outcome::Stream(stream) => stream.collect().await,
        Outcome::Complete(..) => panic!("a complete response for a stream call"),
    }
}

#[tokio::test]
async fn a_messages_response_normalizes_the_anthropic_usage() {
    let server = DocServer::json(200, MESSAGES_RESPONSE).await;
    let row = deployment_row(
        "azure_ai",
        &server.base(""),
        CLAUDE,
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let span = tracing::Span::none();
    let creds = key();
    let req: messages::Request = serde_json::from_value(json!({
        "model": "x", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    let Outcome::Complete(response, usage) = adapter()
        .messages(call(req, &view, &creds, &span))
        .await
        .unwrap()
    else {
        panic!("a complete response expected");
    };
    assert_eq!(response.id, "msg_01XFDUDYJgAACzvnptvVoYEL");
    assert_eq!((usage.input_uncached, usage.output_text), (12, 9));
    assert_eq!(server.paths(), ["/anthropic/v1/messages"]);
    assert_eq!(server.header_of_first("x-api-key").as_deref(), Some(KEY));
}

#[tokio::test]
async fn a_messages_stream_ends_with_the_usage_of_its_events() {
    let server = DocServer::sse(MESSAGES_STREAM).await;
    let items = messages_stream_items(&server).await;
    let usage: Vec<&Usage> = items
        .iter()
        .filter_map(|item| match item {
            Ok(StreamItem::Usage(usage)) => Some(usage),
            _ => None,
        })
        .collect();
    assert_eq!(usage.len(), 1);
    assert_eq!((usage[0].input_uncached, usage[0].output_text), (25, 15));
    assert!(matches!(items.last(), Some(Ok(StreamItem::Usage(_)))));
    assert!(items.iter().all(Result::is_ok));
}

#[tokio::test]
async fn count_tokens_reads_the_counted_input() {
    let server = DocServer::json(200, COUNT_RESPONSE).await;
    let row = deployment_row(
        "azure_ai",
        &server.base(""),
        CLAUDE,
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let span = tracing::Span::none();
    let creds = key();
    let req: messages::CountTokensRequest = serde_json::from_value(json!({
        "model": "x", "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    let counted = adapter()
        .count_tokens(call(req, &view, &creds, &span))
        .await
        .unwrap();
    assert_eq!(counted.input_tokens, 2095);
    assert_eq!(server.paths(), ["/anthropic/v1/messages/count_tokens"]);
}

#[tokio::test]
async fn a_chat_response_normalizes_the_openai_usage() {
    let server = DocServer::json(200, CHAT_RESPONSE).await;
    let row = deployment_row(
        "azure_ai",
        &server.base("/models"),
        "Mistral-Large-2411",
        DeploymentParams::default(),
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let span = tracing::Span::none();
    let creds = key();
    let req: chat::Request = serde_json::from_value(
        json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .unwrap();
    let Outcome::Complete(response, usage) = adapter()
        .chat(call(req, &view, &creds, &span))
        .await
        .unwrap()
    else {
        panic!("a complete response expected");
    };
    assert_eq!(
        response.choices[0]
            .message
            .content
            .value()
            .map(String::as_str),
        Some("Hi there")
    );
    assert_eq!((usage.input_uncached, usage.output_text), (19, 10));
}

#[tokio::test]
async fn upstream_errors_are_classified_per_shape() {
    let server = DocServer::json(400, ERROR_FILTER).await;
    let err = {
        let row = deployment_row(
            "azure_ai",
            &server.base("/models"),
            GPT,
            DeploymentParams::default(),
        );
        let base = base_of(&row);
        let view = deployment_view(&row, &base);
        let span = tracing::Span::none();
        let creds = key();
        let req: chat::Request = serde_json::from_value(
            json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]}),
        )
        .unwrap();
        adapter()
            .chat(call(req, &view, &creds, &span))
            .await
            .err()
            .unwrap()
    };
    assert_eq!(
        (err.class, err.status, err.sent),
        (UpstreamErrorClass::ContentPolicy, Some(400), true)
    );

    let server = DocServer::json(400, ERROR_TOO_LONG).await;
    let row = deployment_row(
        "azure_ai",
        &server.base(""),
        CLAUDE,
        DeploymentParams::default(),
    );
    let err = send(&adapter(), &row, &key(), user_messages("x"))
        .await
        .unwrap_err();
    assert_eq!(err.class, UpstreamErrorClass::ContextWindow);
}

#[test]
fn settlement_statuses_follow_the_shape() {
    let adapter = adapter();
    let base = Url::parse("https://r.services.ai.azure.com").unwrap();
    let claude_row = deployment_row(
        "azure_ai",
        base.as_str(),
        CLAUDE,
        DeploymentParams::default(),
    );
    let gpt_row = deployment_row("azure_ai", base.as_str(), GPT, DeploymentParams::default());
    let claude = adapter.proven_zero_statuses(&deployment_view(&claude_row, &base));
    assert!(claude.contains(&429) && claude.contains(&413));
    let gpt: BTreeSet<u16> = adapter.proven_zero_statuses(&deployment_view(&gpt_row, &base));
    assert_eq!(gpt, BTreeSet::from([400, 422]));
}

fn price() -> PriceVersion {
    PriceVersion {
        catalog: CatalogVersionId::new(Ulid::new()),
        overrides: OverridesRevision(1),
    }
}

fn frozen(body: FrozenBody, input_tokens: Option<u64>) -> FrozenRequest {
    FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body,
        raw: Bytes::new(),
        input_tokens,
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    }
}

#[test]
fn claude_is_bounded_by_the_counted_input_and_chat_is_not_bounded() {
    let adapter = adapter();
    let base = Url::parse("https://r.services.ai.azure.com").unwrap();
    let claude_row = deployment_row(
        "azure_ai",
        base.as_str(),
        CLAUDE,
        DeploymentParams::default(),
    );
    let gpt_row = deployment_row("azure_ai", base.as_str(), GPT, DeploymentParams::default());
    let messages = |max_tokens: u64| {
        FrozenBody::Messages(
            serde_json::from_value(json!({
                "model": CLAUDE, "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .unwrap(),
        )
    };
    let claude_view = deployment_view(&claude_row, &base);
    let small = adapter
        .bound(&claude_view, &frozen(messages(100), Some(500)), &price())
        .unwrap()
        .amount;
    let large = adapter
        .bound(&claude_view, &frozen(messages(4000), Some(500)), &price())
        .unwrap()
        .amount;
    assert!(small < large);
    let uncounted = adapter
        .bound(&claude_view, &frozen(messages(100), None), &price())
        .unwrap()
        .amount;
    assert!(
        uncounted > small,
        "the context window stands in for a missing count"
    );

    let chat = FrozenBody::Chat(
        serde_json::from_value(json!({
            "model": GPT, "max_tokens": 100, "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap(),
    );
    let gpt_view = deployment_view(&gpt_row, &base);
    assert!(
        adapter
            .bound(&gpt_view, &frozen(chat, Some(500)), &price())
            .is_err()
    );
}

// ---- Betas of Claude on Azure AI (design 8.23.19) ----

const AZURE_BETAS_ASKED: &str = "computer-use-2025-01-24, advanced-tool-use-2025-11-20, \
     compact-2026-09-04, advisor-tool-2026-03-01, bash_20241022, not-in-the-catalog";

/// The one Claude request an adapter sends, with the client's own `anthropic-beta` header.
async fn claude_sent(
    adapter: &AzureAiAdapter,
    params: DeploymentParams,
    client_beta: Option<&str>,
) -> Sent {
    let proxy = FaultProxy::start(unused_target(), Fault::CaptureThenReset)
        .await
        .unwrap();
    let row = deployment_row(
        "azure_ai",
        &format!("http://{}", proxy.addr()),
        CLAUDE,
        params,
    );
    let base = base_of(&row);
    let view = deployment_view(&row, &base);
    let span = tracing::Span::none();
    let credentials = key();
    let Body::Messages(request) = user_messages(CLAUDE) else {
        panic!("a messages request");
    };
    let mut c = call(request, &view, &credentials, &span);
    c.client_headers.anthropic_beta = client_beta.map(str::to_owned);
    let err = adapter.messages(c).await.err().unwrap();
    assert!(err.sent, "{err:?}");
    let mut requests: Vec<Sent> = proxy.captured_requests().iter().map(parsed).collect();
    assert_eq!(requests.len(), 1);
    requests.remove(0)
}

fn forwarding_beta_header(mut params: DeploymentParams) -> DeploymentParams {
    params.forward_headers.insert("anthropic-beta".to_owned());
    params
}

fn adapter_with_catalog() -> AzureAiAdapter {
    adapter().with_betas(super::anthropic::embedded_placements())
}

#[tokio::test]
async fn claude_sends_only_the_betas_the_catalog_names_for_azure_ai_in_the_header() {
    let sent = claude_sent(
        &adapter_with_catalog(),
        with_provider_params(&[("anthropic_beta", AZURE_BETAS_ASKED)]),
        None,
    )
    .await;
    assert_eq!(
        sent.header("anthropic-beta").as_deref(),
        Some("advanced-tool-use-2025-11-20,compact-2026-09-04,computer-use-2025-01-24"),
        "null and unknown betas are dropped"
    );
    assert!(sent.body.get("anthropic_beta").is_none());
}

#[tokio::test]
async fn claude_without_a_catalog_sends_no_beta() {
    let sent = claude_sent(
        &adapter(),
        with_provider_params(&[("anthropic_beta", AZURE_BETAS_ASKED)]),
        Some("computer-use-2025-01-24"),
    )
    .await;
    assert!(sent.header("anthropic-beta").is_none());
}

#[tokio::test]
async fn claude_client_beta_header_needs_forward_headers_and_stays_narrowed() {
    let closed = claude_sent(
        &adapter_with_catalog(),
        DeploymentParams::default(),
        Some("computer-use-2025-01-24"),
    )
    .await;
    assert!(closed.header("anthropic-beta").is_none());

    let open = claude_sent(
        &adapter_with_catalog(),
        forwarding_beta_header(DeploymentParams::default()),
        Some("computer-use-2025-01-24, advisor-tool-2026-03-01, not-in-the-catalog"),
    )
    .await;
    assert_eq!(
        open.header("anthropic-beta").as_deref(),
        Some("computer-use-2025-01-24")
    );
}
