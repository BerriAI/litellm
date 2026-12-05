//! Task 37: the gemini and vertex_ai adapters (design §7.3.8 #6 and #7): the `generateContent`
//! request each chat request becomes, the answers and streams they read, the failure classes,
//! the Vertex AI addressing and Claude publisher path, the embeddings bodies and the cost bound.
//!
//! No recordings exist yet (E-LIVE-1). The answers these cases read are built from the field
//! lists of the official documentation, each marked "doc example, not recorded", and are served
//! by `Upstream`, a local server that captures what the adapter sent (narrow D2 exception: it
//! proves the adapter's request and its reading of the documented shapes, and claims nothing about
//! the bytes Google sends). Recorded cells are in `e2e::recorded::{vertex,gemini}`.
//!
//! Sources, checked 2026-11-06:
//! - Gemini `GenerateContentResponse`, https://aistudio.google.com/api-reference/generate-content
//!   (the page lists the schema and has no complete response example, so the bodies below are
//!   built from its field list: `candidates`, `promptFeedback.blockReason`, `usageMetadata.*`,
//!   `modelVersion`, `responseId`, the `finishReason` values).
//! - Claude on Vertex AI, https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/use-claude
//!   and the Anthropic streaming events, https://docs.anthropic.com/en/docs/build-with-claude/streaming.
//! - Embeddings, https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-reference/text-embeddings-api
//!   and https://ai.google.dev/api/embeddings.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, Response};
use futures_util::StreamExt;
use ipnet::IpNet;
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::catalog::{CatalogDocument, CatalogEntry, parse_document};
use litellm_domain::cost::meter::{InputUnit, Meter, OutputUnit, TokenKind};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{CatalogVersionId, DeploymentId, ModelGroupId};
use litellm_domain::money::Quantity;
use litellm_domain::router::policy::{DeploymentParams, Endpoint, UnsupportedPolicy};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::{SearchTier, ServerToolKind, Usage, UsageSource};
use litellm_infra_cloud_auth::CloudAuthError;
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_providers_google::GoogleDeps;
use litellm_infra_providers_google::embeddings::{
    gemini_body, gemini_response, vertex_body, vertex_response,
};
use litellm_infra_providers_google::gemini::{
    self, GeminiAdapter, SIGNATURE_PREFIX, finish_reason, from_response, to_generate_content,
};
use litellm_infra_providers_google::vertex::{
    self, Publisher, VertexAdapter, claude_body, publisher_of, publisher_path,
};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, ChatProvider, CostBoundProvider, CountTokensProvider, DeploymentView, EmbeddingsProvider,
    FrozenBody, FrozenRequest, MessagesProvider, Outcome, PriceLookup, Protocol, Provider,
    ProviderId, ResolvedCredentials, StreamItem, UpstreamError,
};
use litellm_protocol::{chat, embeddings, messages};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;

mod agent_engine;
mod gemini_agents;
mod gemini_transcription;
mod gemini_vector_stores;
mod interactions;
mod listing;
mod p5_s5a;
mod p5_s5b;
mod p5_s5c;
mod vertex_audio;
mod vertex_gemini_tts;
mod vertex_image_edit;
mod vertex_vector_stores;

const GEMINI_MODEL: &str = "gemini-2.5-flash";
const CLAUDE_MODEL: &str = "claude-haiku-4-5";
const EMBED_MODEL: &str = "text-embedding-005";
const API_KEY: &str = "AIza-test-key-0001";
const TOKEN: &str = "ya29.test-token";

fn catalog() -> &'static CatalogDocument {
    static DOC: OnceLock<CatalogDocument> = OnceLock::new();
    DOC.get_or_init(|| {
        let bytes = std::fs::read(litellm_test_suite::catalog_path()).unwrap();
        parse_document(&bytes).unwrap()
    })
}

struct RealCatalog;

impl PriceLookup for RealCatalog {
    fn model(
        &self,
        _: &PriceVersion,
        provider: &ProviderId,
        model: &str,
    ) -> Option<Arc<CatalogEntry>> {
        litellm_app::catalog::lookup(catalog(), &provider.0, model)
            .cloned()
            .map(Arc::new)
    }
}

struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> jiff::Timestamp {
        "2026-11-05T09:00:00Z".parse().unwrap()
    }
}

struct Ulids;

impl IdGen for Ulids {
    fn ulid(&self) -> Ulid {
        Ulid::new()
    }
}

fn deps() -> GoogleDeps {
    let net: IpNet = "127.0.0.0/8".parse().unwrap();
    GoogleDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: UrlPolicy::with_allowed(vec![net]),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        ids: Arc::new(Ulids),
        estimate_margin_permille: 100,
        extra_token_hosts: vec!["127.0.0.1".to_owned()],
    }
}

fn price() -> PriceVersion {
    PriceVersion {
        catalog: CatalogVersionId::new(Ulid::new()),
        overrides: OverridesRevision(1),
    }
}

fn row(provider: &str, base: &str, model: &str, params: &[(&str, &str)]) -> DeploymentRow {
    let deployment = DeploymentParams {
        provider: params
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect(),
        ..DeploymentParams::default()
    };
    DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org: None,
        provider: provider.to_owned(),
        endpoint: Endpoint::Url {
            base_url: Url::parse(base).unwrap(),
        },
        upstream_model: model.to_owned(),
        protocol: None,
        weight: 1,
        region: None,
        tags: Vec::new(),
        params: deployment,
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

fn timeouts() -> Timeouts {
    Timeouts {
        connect: Duration::from_secs(2),
        ttft: Duration::from_secs(5),
        idle: Duration::from_secs(5),
        total_non_stream: Duration::from_secs(5),
    }
}

/// One deployment under test.
struct Target {
    row: DeploymentRow,
    base: Url,
}

impl Target {
    fn gemini(base: &str) -> Target {
        Target::of(row("gemini", base, GEMINI_MODEL, &[]))
    }

    fn vertex(base: &str, model: &str, params: &[(&str, &str)]) -> Target {
        let mut all = vec![("project", "proj-1"), ("location", "us-central1")];
        all.extend_from_slice(params);
        Target::of(row("vertex_ai", base, model, &all))
    }

    fn of(row: DeploymentRow) -> Target {
        let Endpoint::Url { base_url } = &row.endpoint else {
            panic!("url endpoints only");
        };
        Target {
            base: base_url.clone(),
            row,
        }
    }

    fn view(&self) -> DeploymentView<'_> {
        DeploymentView {
            row: &self.row,
            captured_model: None,
            base_url: &self.base,
            provider_params: &self.row.params.provider,
            flags: None,
        }
    }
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
        timeouts: timeouts(),
        request_budget: Instant::now() + Duration::from_secs(60),
        cancel: CancellationToken::new(),
        span,
        attempt_index: 0,
        session_id: None,
        client_headers: litellm_ports::provider::ClientHeaders::default(),
    }
}

fn api_key() -> ResolvedCredentials {
    GeminiAdapter::new(deps())
        .credentials_for(&SecretValue::new(API_KEY))
        .unwrap()
}

fn bearer() -> ResolvedCredentials {
    ResolvedCredentials::GcpToken(SecretValue::new(TOKEN))
}

// ---- A local upstream that captures what the adapters send ----

#[derive(Clone)]
struct Captured {
    method: String,
    raw: String,
    path: String,
    query: Option<String>,
    headers: HeaderMap,
    body: Value,
}

struct Reply {
    status: u16,
    content_type: &'static str,
    body: String,
    headers: Vec<(&'static str, &'static str)>,
}

impl Reply {
    fn json(status: u16, body: &Value) -> Reply {
        Reply {
            status,
            content_type: "application/json",
            body: body.to_string(),
            headers: Vec::new(),
        }
    }

    fn sse(frames: &[String]) -> Reply {
        Reply {
            status: 200,
            content_type: "text/event-stream",
            body: frames.iter().map(|frame| format!("{frame}\n\n")).collect(),
            headers: Vec::new(),
        }
    }
}

struct Upstream {
    addr: SocketAddr,
    seen: Arc<Mutex<Vec<Captured>>>,
    task: tokio::task::JoinHandle<()>,
}

struct Route {
    method: &'static str,
    path: String,
    query: Option<&'static str>,
    reply: Reply,
}

struct Shared {
    seen: Arc<Mutex<Vec<Captured>>>,
    reply: Reply,
    routes: Vec<Route>,
}

impl Upstream {
    async fn start(reply: Reply) -> Upstream {
        Upstream::serve(reply, Vec::new()).await
    }

    async fn routed(routes: Vec<Route>) -> Upstream {
        Upstream::serve(Reply::json(404, &json!({"error": {"code": 404}})), routes).await
    }

    async fn serve(reply: Reply, routes: Vec<Route>) -> Upstream {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let shared = Arc::new(Shared {
            seen: Arc::clone(&seen),
            reply,
            routes,
        });
        let app = Router::new().fallback(handle).with_state(shared);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Upstream { addr, seen, task }
    }

    fn base(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn only_request(&self) -> Captured {
        let seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(seen.len(), 1, "exactly one request reached the upstream");
        seen[0].clone()
    }

    fn requests(&self) -> usize {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }
}

impl Drop for Upstream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn handle(State(shared): State<Arc<Shared>>, request: Request) -> Response<Body> {
    let (parts, body) = request.into_parts();
    let bytes = axum::body::to_bytes(body, 1 << 24).await.unwrap();
    let port = parts
        .headers
        .get("host")
        .and_then(|host| host.to_str().ok())
        .and_then(|host| host.rsplit(':').next())
        .unwrap_or_default()
        .to_owned();
    let (parts_method, parts_path, parts_query) = (
        parts.method.to_string(),
        parts.uri.path().to_owned(),
        parts.uri.query().map(str::to_owned),
    );
    shared
        .seen
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(Captured {
            method: parts_method.clone(),
            raw: String::from_utf8_lossy(&bytes).into_owned(),
            path: parts_path.clone(),
            query: parts_query.clone(),
            headers: parts.headers,
            body: serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        });
    let reply = if shared.routes.is_empty() {
        &shared.reply
    } else {
        shared
            .routes
            .iter()
            .find(|route| {
                route.method == parts_method
                    && route.path == parts_path
                    && route.query.is_none_or(|wanted| {
                        parts_query
                            .as_deref()
                            .is_some_and(|actual| actual.contains(wanted))
                    })
            })
            .map_or(&shared.reply, |route| &route.reply)
    };
    let mut response = Response::builder()
        .status(reply.status)
        .header("content-type", reply.content_type);
    for (name, value) in &reply.headers {
        response = response.header(*name, value.replace("{port}", &port));
    }
    response.body(Body::from(reply.body.clone())).unwrap()
}

// ---- Fixtures: doc example, not recorded ----

/// A Gemini answer with thoughts, a text part that carries a signature, cached and tool-use prompt
/// tokens. Doc example, not recorded: built from the field list of `GenerateContentResponse`.
fn gemini_answer() -> Value {
    json!({
        "candidates": [{
            "content": { "role": "model", "parts": [
                { "text": "plan", "thought": true },
                { "text": "Hello" },
                { "text": " there", "thoughtSignature": "sigT" }
            ]},
            "finishReason": "STOP",
            "index": 0
        }],
        "usageMetadata": {
            "promptTokenCount": 10, "cachedContentTokenCount": 4, "candidatesTokenCount": 5,
            "thoughtsTokenCount": 7, "toolUsePromptTokenCount": 3, "totalTokenCount": 29
        },
        "modelVersion": "gemini-2.5-flash",
        "responseId": "abc123"
    })
}

/// The same answer as `gemini_answer` with the proto-JSON snake_case spelling.
fn gemini_answer_snake() -> Value {
    json!({
        "candidates": [{
            "content": { "role": "model", "parts": [
                { "text": "plan", "thought": true },
                { "text": "Hello" },
                { "text": " there", "thought_signature": "sigT" }
            ]},
            "finish_reason": "STOP",
            "index": 0
        }],
        "usage_metadata": {
            "prompt_token_count": 10, "cached_content_token_count": 4, "candidates_token_count": 5,
            "thoughts_token_count": 7, "tool_use_prompt_token_count": 3, "total_token_count": 29
        },
        "model_version": "gemini-2.5-flash",
        "response_id": "abc123"
    })
}

fn tool_answer() -> Value {
    json!({
        "candidates": [{
            "content": { "role": "model", "parts": [
                { "text": "Checking." , "thoughtSignature": "sigTXT" },
                { "functionCall": { "name": "get_weather", "args": { "city": "Paris" } },
                  "thoughtSignature": "sigCALL" }
            ]},
            "finishReason": "STOP", "index": 0
        }],
        "usageMetadata": { "promptTokenCount": 8, "candidatesTokenCount": 4, "totalTokenCount": 12 }
    })
}

fn read(answer: &Value) -> (chat::Response, Usage) {
    from_response(
        answer.to_string().as_bytes(),
        GEMINI_MODEL,
        &FixedClock,
        &Ulids,
    )
    .unwrap()
}

fn chat_request(extra: Value) -> chat::Request {
    let mut body = json!({
        "model": GEMINI_MODEL,
        "messages": [{ "role": "user", "content": "hi" }],
        "max_tokens": 64
    });
    if let (Some(base), Some(extra)) = (body.as_object_mut(), extra.as_object()) {
        base.extend(extra.clone());
    }
    serde_json::from_value(body).unwrap()
}

fn generated(request: &chat::Request) -> Value {
    serde_json::to_value(to_generate_content(request).unwrap()).unwrap()
}

fn refused_as(request: &chat::Request) -> UpstreamError {
    to_generate_content(request).unwrap_err()
}

// ---- The request direction ----

#[test]
fn chat_to_generate_content_roles_and_tools() {
    let request: chat::Request = serde_json::from_value(json!({
        "model": GEMINI_MODEL,
        "messages": [
            { "role": "system", "content": "Be brief." },
            { "role": "user", "content": "Weather in Paris?" },
            { "role": "assistant", "content": null, "tool_calls": [
                { "id": "call_a", "type": "function",
                  "function": { "name": "get_weather", "arguments": "{\"city\":\"Paris\"}" } }
            ]},
            { "role": "tool", "tool_call_id": "call_a", "content": "{\"temp_c\":21}" },
            { "role": "user", "content": "thanks" }
        ],
        "tools": [{ "type": "function", "function": {
            "name": "get_weather", "description": "Current weather",
            "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }
        }}],
        "tool_choice": "required"
    }))
    .unwrap();
    assert_eq!(
        generated(&request),
        json!({
            "contents": [
                { "role": "user", "parts": [{ "text": "Weather in Paris?" }] },
                { "role": "model", "parts": [
                    { "functionCall": { "name": "get_weather", "args": { "city": "Paris" } } }
                ]},
                { "role": "user", "parts": [
                    { "functionResponse": { "name": "get_weather", "response": { "temp_c": 21 } } },
                    { "text": "thanks" }
                ]}
            ],
            "systemInstruction": { "parts": [{ "text": "Be brief." }] },
            "tools": [{ "functionDeclarations": [{
                "name": "get_weather", "description": "Current weather",
                "parametersJsonSchema": {
                    "type": "object", "properties": { "city": { "type": "string" } }
                }
            }]}],
            "toolConfig": { "functionCallingConfig": { "mode": "ANY" } }
        })
    );
}

#[test]
fn a_tool_result_that_is_not_an_object_is_wrapped_and_an_unknown_call_is_refused() {
    let wrapped: chat::Request = serde_json::from_value(json!({
        "model": GEMINI_MODEL,
        "messages": [
            { "role": "user", "content": "q" },
            { "role": "assistant", "tool_calls": [
                { "id": "c1", "type": "function", "function": { "name": "f", "arguments": "" } }
            ]},
            { "role": "tool", "tool_call_id": "c1", "content": "plain text" }
        ]
    }))
    .unwrap();
    let body = generated(&wrapped);
    assert_eq!(
        body["contents"][2]["parts"][0]["functionResponse"],
        json!({ "name": "f", "response": { "content": "plain text" } })
    );
    assert_eq!(
        body["contents"][1]["parts"][0]["functionCall"],
        json!({ "name": "f" })
    );

    let orphan: chat::Request = serde_json::from_value(json!({
        "model": GEMINI_MODEL,
        "messages": [
            { "role": "user", "content": "q" },
            { "role": "tool", "tool_call_id": "unknown", "content": "x" }
        ]
    }))
    .unwrap();
    assert_eq!(refused_as(&orphan).class, UpstreamErrorClass::BadRequest);
}

#[test]
fn system_instruction_maps_system_and_developer_messages() {
    let request: chat::Request = serde_json::from_value(json!({
        "model": GEMINI_MODEL,
        "messages": [
            { "role": "system", "content": "one" },
            { "role": "developer", "content": [{ "type": "text", "text": "two" }] },
            { "role": "user", "content": "hi" }
        ]
    }))
    .unwrap();
    let body = generated(&request);
    assert_eq!(
        body["systemInstruction"],
        json!({ "parts": [{ "text": "one" }, { "text": "two" }] }),
        "system and developer messages in order, without a role"
    );
    assert_eq!(body["contents"].as_array().map(Vec::len), Some(1));

    let only_system: chat::Request = serde_json::from_value(json!({
        "model": GEMINI_MODEL, "messages": [{ "role": "system", "content": "x" }]
    }))
    .unwrap();
    assert_eq!(
        refused_as(&only_system).class,
        UpstreamErrorClass::BadRequest
    );
    assert!(
        generated(&chat_request(json!({})))
            .get("systemInstruction")
            .is_none()
    );
}

#[test]
fn inline_media_is_accepted_and_every_other_reference_is_refused() {
    let request: chat::Request = serde_json::from_value(json!({
        "model": GEMINI_MODEL,
        "messages": [{ "role": "user", "content": [
            { "type": "text", "text": "look" },
            { "type": "image_url", "image_url": { "url": "data:image/png;base64,QUJD" } },
            { "type": "file", "file": { "file_data": "data:application/pdf;base64,UERG" } }
        ]}]
    }))
    .unwrap();
    assert_eq!(
        generated(&request)["contents"][0]["parts"],
        json!([
            { "text": "look" },
            { "inlineData": { "mimeType": "image/png", "data": "QUJD" } },
            { "inlineData": { "mimeType": "application/pdf", "data": "UERG" } }
        ])
    );
    for url in [
        "gs://bucket/cat.jpg",
        "https://example.com/a.webp",
        "http://example.com/a.png",
        "ftp://example.com/a.png",
        "file:///etc/passwd",
        "files/abc-123",
        "data:image/png,not-base64",
    ] {
        let part = json!({ "type": "image_url", "image_url": { "url": url } });
        let request: chat::Request = serde_json::from_value(json!({
            "model": GEMINI_MODEL, "messages": [{ "role": "user", "content": [part] }]
        }))
        .unwrap();
        assert_eq!(
            refused_as(&request).class,
            UpstreamErrorClass::BadRequest,
            "{url}"
        );
    }
    let video: chat::Request = serde_json::from_value(json!({
        "model": GEMINI_MODEL,
        "messages": [{ "role": "user", "content": [{ "type": "video_url", "video_url": "gs://b/v.mp4" }] }]
    }))
    .unwrap();
    assert_eq!(refused_as(&video).class, UpstreamErrorClass::BadRequest);
    let file_id: chat::Request = serde_json::from_value(json!({
        "model": GEMINI_MODEL,
        "messages": [{ "role": "user", "content": [{ "type": "file", "file": { "file_id": "files/abc" } }] }]
    }))
    .unwrap();
    assert_eq!(refused_as(&file_id).class, UpstreamErrorClass::BadRequest);
}

#[test]
fn the_vertex_token_goes_only_to_google_endpoints() {
    for good in [
        "https://us-central1-aiplatform.googleapis.com",
        "https://europe-west4-aiplatform.googleapis.com/",
        "https://aiplatform.googleapis.com",
        "https://aiplatform.eu.rep.googleapis.com",
    ] {
        assert!(
            vertex::is_google_endpoint(&Url::parse(good).unwrap()),
            "{good}"
        );
    }
    for bad in [
        "http://us-central1-aiplatform.googleapis.com",
        "https://attacker.example",
        "https://aiplatform.googleapis.com.attacker.example",
        "https://evil-aiplatform.googleapis.com.evil.io",
        "https://-aiplatform.googleapis.com",
        "https://us-central1-aiplatform.googleapis.com:8443",
        "https://user@us-central1-aiplatform.googleapis.com",
        "https://aiplatform..rep.googleapis.com",
        "https://googleapis.com",
    ] {
        assert!(
            !vertex::is_google_endpoint(&Url::parse(bad).unwrap()),
            "{bad}"
        );
    }
}

#[tokio::test]
async fn a_vertex_deployment_on_a_foreign_host_is_refused_before_anything_is_sent() {
    let upstream = Upstream::start(Reply::json(200, &gemini_answer())).await;
    let mut strict = deps();
    strict.extra_token_hosts = Vec::new();
    let adapter = VertexAdapter::new(strict);
    let target = Target::vertex(&upstream.base(), GEMINI_MODEL, &[]);
    let creds = bearer();
    let (view, span) = (target.view(), tracing::Span::none());
    let error = adapter
        .chat(call(chat_request(json!({})), &view, &creds, &span))
        .await
        .err()
        .unwrap();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, false)
    );
    assert_eq!(upstream.requests(), 0, "the token never left the gateway");
}

#[tokio::test]
async fn an_organizations_deployment_never_borrows_the_hosts_identity() {
    let adapter = VertexAdapter::new(deps());
    let error = adapter.host_credentials(true).await.unwrap_err();
    assert_eq!(
        error,
        CloudAuthError::Credentials(vertex::NO_OWN_ACCOUNT.to_owned())
    );
    let platform = adapter.host_credentials(false).await;
    assert_ne!(
        platform.err(),
        Some(CloudAuthError::Credentials(
            vertex::NO_OWN_ACCOUNT.to_owned()
        )),
        "a platform deployment goes on to the host's credentials"
    );
}

#[test]
fn an_organization_credential_without_a_service_account_is_refused_at_validation() {
    use litellm_domain::credential::{
        CredentialError, CredentialPayload, GcpServiceAccountPayload, validate_scope,
    };
    use litellm_domain::ids::OrgId;
    use litellm_domain::scope::ConfigScope;
    let bare = CredentialPayload::GcpServiceAccount(GcpServiceAccountPayload {
        service_account_json: None,
    });
    assert_eq!(
        validate_scope(&bare, &ConfigScope::Org(OrgId::new(Ulid::new())), None),
        Err(CredentialError::HostIdentityNotAllowed)
    );
    assert!(validate_scope(&bare, &ConfigScope::Global, None).is_ok());
}

// ---- The stored credential of a Vertex deployment (user ruling 2026-12-04) ----

const STORED_API_KEY: &str = "stored-api-key-0001";
const KIND_REFUSED: &str = "the credential kind is not served by this provider";

/// One stored api key credential, counting how often it is opened.
struct ApiKeyStore {
    row: litellm_ports::config::CredentialRow,
    opened: Arc<std::sync::atomic::AtomicUsize>,
}

impl litellm_app::providers::CredentialStore for ApiKeyStore {
    fn row(
        &self,
        _: &DeploymentRow,
        id: litellm_domain::ids::CredentialId,
    ) -> Option<litellm_ports::config::CredentialRow> {
        (self.row.id == id).then(|| self.row.clone())
    }

    fn open<'a>(
        &'a self,
        _: &'a litellm_ports::config::CredentialRow,
    ) -> futures_util::future::BoxFuture<
        'a,
        Result<litellm_domain::credential::CredentialPayload, litellm_app::error::AppError>,
    > {
        use litellm_domain::credential::{ApiKeyPayload, CredentialPayload};
        self.opened
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async move {
            Ok(CredentialPayload::ApiKey(ApiKeyPayload {
                api_key: litellm_domain::secret_ref::SecretField::Inline(SecretValue::new(
                    STORED_API_KEY,
                )),
            }))
        })
    }

    fn secret<'a>(
        &'a self,
        _: &'a litellm_ports::config::CredentialRow,
        field: litellm_domain::secret_ref::SecretField,
    ) -> futures_util::future::BoxFuture<'a, Result<SecretValue, litellm_app::error::AppError>>
    {
        use litellm_domain::secret_ref::SecretField;
        Box::pin(async move {
            match field {
                SecretField::Inline(value) => Ok(value),
                SecretField::Reference(_) => {
                    Err(litellm_app::error::AppError::Internal("no references here"))
                }
            }
        })
    }
}

/// A Vertex deployment on `upstream` whose stored credential is an api key, the production
/// credential resolver over the real Vertex adapter, and the count of credential opens.
fn vertex_with_a_stored_api_key(
    upstream: &Upstream,
) -> (
    Target,
    litellm_app::providers::ProviderCredentials,
    Arc<std::sync::atomic::AtomicUsize>,
) {
    use litellm_ports::secrets::{KekId, SealedRecord};
    let row = litellm_ports::config::CredentialRow {
        id: litellm_domain::ids::CredentialId::new(Ulid::new()),
        owner_org: None,
        owner_user_id: None,
        name: "vertex-api-key".to_owned(),
        kind: litellm_domain::credential::CredentialKind::ApiKey,
        allowed_provider: None,
        allowed_origins: Vec::new(),
        sealed: SealedRecord {
            kek_id: KekId("kek-1".to_owned()),
            wrapped_dek: b"wrapped".to_vec(),
            ciphertext: b"cipher".to_vec(),
        },
        version: 1,
    };
    let mut target = Target::vertex(&upstream.base(), GEMINI_MODEL, &[]);
    target.row.credential_id = Some(row.id);
    let opened = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let registry =
        litellm_ports::provider::ProviderRegistry::new([VertexAdapter::new(deps()).ports()])
            .unwrap();
    let creds = litellm_app::providers::ProviderCredentials::new(
        Arc::new(registry),
        Arc::new(ApiKeyStore {
            row,
            opened: Arc::clone(&opened),
        }),
        litellm_app::providers::TokenSources::new(),
    );
    (target, creds, opened)
}

/// What the pipeline does with a call: resolve its credentials, and only then call the adapter.
async fn dispatch_vertex_chat(
    creds: &litellm_app::providers::ProviderCredentials,
    target: &Target,
    client_key: Option<&SecretValue>,
) -> Result<(), litellm_app::error::AppError> {
    use litellm_app::inference::CredentialResolver;
    let resolved = creds.resolve(&target.row, client_key).await?;
    let adapter = VertexAdapter::new(deps());
    let (view, span) = (target.view(), tracing::Span::none());
    complete(
        adapter
            .chat(call(chat_request(json!({})), &view, &resolved, &span))
            .await,
    );
    Ok(())
}

#[tokio::test]
async fn a_stored_api_key_on_a_vertex_deployment_is_a_configuration_error_and_nothing_is_sent() {
    let upstream = Upstream::start(Reply::json(200, &gemini_answer())).await;
    let (target, creds, opened) = vertex_with_a_stored_api_key(&upstream);

    let error = dispatch_vertex_chat(&creds, &target, None)
        .await
        .unwrap_err();
    assert!(
        matches!(error, litellm_app::error::AppError::Internal(text) if text == KIND_REFUSED),
        "{error:?}"
    );
    assert!(!format!("{error:?} {error}").contains(STORED_API_KEY));
    assert_eq!(
        opened.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "the stored key is refused before it is opened"
    );

    let passthrough = creds
        .format(vertex::PROVIDER_ID, &SecretValue::new(STORED_API_KEY))
        .unwrap_err();
    assert!(
        matches!(passthrough, litellm_app::error::AppError::Internal(text) if text == KIND_REFUSED),
        "a stored key bound to vertex_ai for a pass-through route is refused too: {passthrough:?}"
    );
    assert_eq!(upstream.requests(), 0, "the fake vendor saw no request");
}

#[tokio::test]
async fn a_client_key_on_a_vertex_deployment_is_still_sent_as_the_access_token() {
    let upstream = Upstream::start(Reply::json(200, &gemini_answer())).await;
    let (target, creds, opened) = vertex_with_a_stored_api_key(&upstream);

    dispatch_vertex_chat(&creds, &target, Some(&SecretValue::new(TOKEN)))
        .await
        .unwrap();
    let seen = upstream.only_request();
    assert_eq!(
        seen.headers
            .get("authorization")
            .and_then(|v| v.to_str().ok()),
        Some(format!("Bearer {TOKEN}").as_str())
    );
    assert!(seen.headers.get("x-goog-api-key").is_none());
    assert_eq!(opened.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[test]
fn generation_config_maps_caps_stop_candidates_and_penalties() {
    let request = chat_request(json!({
        "max_completion_tokens": 50, "max_tokens": 100, "temperature": 0.5, "top_p": 0.9,
        "top_k": 40, "stop": "END", "n": 2, "seed": 7,
        "presence_penalty": 0.25, "frequency_penalty": 0.5
    }));
    assert_eq!(
        generated(&request)["generationConfig"],
        json!({
            "temperature": 0.5, "topP": 0.9, "topK": 40, "candidateCount": 2,
            "maxOutputTokens": 50, "stopSequences": ["END"], "seed": 7,
            "presencePenalty": 0.25, "frequencyPenalty": 0.5
        })
    );
    let plain: chat::Request = serde_json::from_value(
        json!({ "model": GEMINI_MODEL, "messages": [{ "role": "user", "content": "hi" }] }),
    )
    .unwrap();
    assert!(generated(&plain).get("generationConfig").is_none());
}

#[test]
fn reasoning_effort_maps_to_a_thinking_budget() {
    let budget = |effort: &str| {
        generated(&chat_request(json!({ "reasoning_effort": effort })))["generationConfig"]
            ["thinkingConfig"]
            .clone()
    };
    assert_eq!(budget("none"), json!({ "thinkingBudget": 0 }));
    assert_eq!(
        budget("low"),
        json!({ "thinkingBudget": 1024, "includeThoughts": true })
    );
    assert_eq!(budget("medium")["thinkingBudget"], json!(2048));
    assert_eq!(budget("high")["thinkingBudget"], json!(4096));
    let unknown = chat_request(json!({ "reasoning_effort": "ludicrous" }));
    assert_eq!(refused_as(&unknown).class, UpstreamErrorClass::BadRequest);
}

#[test]
fn json_schema_response_format_maps_to_response_json_schema() {
    let request = chat_request(json!({ "response_format": {
        "type": "json_schema",
        "json_schema": { "name": "r", "schema": { "type": "object", "properties": { "a": { "type": "integer" } } } }
    }}));
    let config = &generated(&request)["generationConfig"];
    assert_eq!(config["responseMimeType"], "application/json");
    assert_eq!(
        config["responseJsonSchema"],
        json!({ "type": "object", "properties": { "a": { "type": "integer" } } })
    );
    let object = chat_request(json!({ "response_format": { "type": "json_object" } }));
    assert_eq!(
        generated(&object)["generationConfig"]["responseMimeType"],
        "application/json"
    );
}

#[test]
fn tool_choice_modes_and_a_named_function() {
    let tools = json!([{ "type": "function", "function": { "name": "f", "parameters": { "type": "object" } } }]);
    let config = |choice: Value| {
        generated(&chat_request(
            json!({ "tools": tools, "tool_choice": choice }),
        ))["toolConfig"]
            .clone()
    };
    assert_eq!(
        config(json!("none")),
        json!({ "functionCallingConfig": { "mode": "NONE" } })
    );
    assert_eq!(
        config(json!("auto")),
        json!({ "functionCallingConfig": { "mode": "AUTO" } })
    );
    assert_eq!(
        config(json!({ "type": "function", "function": { "name": "f" } })),
        json!({ "functionCallingConfig": { "mode": "ANY", "allowedFunctionNames": ["f"] } })
    );
    let required_without_tools = chat_request(json!({ "tool_choice": "required" }));
    assert_eq!(
        refused_as(&required_without_tools).class,
        UpstreamErrorClass::BadRequest
    );
}

#[test]
fn web_search_options_become_google_search_grounding() {
    let request = chat_request(json!({ "web_search_options": {} }));
    assert_eq!(
        generated(&request)["tools"],
        json!([{ "googleSearch": {} }])
    );
}

#[test]
fn safety_settings_forward_in_either_spelling_and_other_shapes_are_refused() {
    let settings =
        json!([{ "category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH" }]);
    for name in ["safety_settings", "safetySettings"] {
        let request = chat_request(json!({ name: settings }));
        assert_eq!(generated(&request)["safetySettings"], settings, "{name}");
    }
    for bad in [
        json!("BLOCK_NONE"),
        json!([{ "category": "X" }]),
        json!([{ "category": "X", "threshold": 3 }]),
        json!([{ "category": "X", "threshold": "Y", "unknown": "z" }]),
    ] {
        let request = chat_request(json!({ "safety_settings": bad }));
        assert_eq!(
            refused_as(&request).class,
            UpstreamErrorClass::BadRequest,
            "{bad}"
        );
    }
    let both = chat_request(json!({ "safety_settings": settings, "safetySettings": settings }));
    assert_eq!(refused_as(&both).class, UpstreamErrorClass::BadRequest);
}

#[test]
fn thought_signature_round_trips_only_with_the_gemini_tag() {
    let (response, _) = read(&tool_answer());
    let message = serde_json::to_value(&response.choices[0].message).unwrap();
    let call_signature = &message["tool_calls"][0]["extra_content"]["google"]["thought_signature"];
    assert_eq!(call_signature, &json!(format!("{SIGNATURE_PREFIX}sigCALL")));
    assert_eq!(
        message["thinking_blocks"][0]["signature"],
        json!(format!("{SIGNATURE_PREFIX}sigTXT"))
    );

    let next = |assistant: Value| -> Value {
        let request: chat::Request = serde_json::from_value(json!({
            "model": GEMINI_MODEL,
            "messages": [
                { "role": "user", "content": "weather?" },
                assistant,
                { "role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": "{\"t\":1}" }
            ]
        }))
        .unwrap();
        generated(&request)["contents"][1]["parts"].clone()
    };
    let replayed = next(message.clone());
    assert_eq!(replayed[0]["text"], "Checking.");
    assert_eq!(replayed[0]["thoughtSignature"], "sigTXT");
    assert_eq!(replayed[1]["functionCall"]["name"], "get_weather");
    assert_eq!(replayed[1]["thoughtSignature"], "sigCALL");

    let mut foreign = message.clone();
    foreign["tool_calls"][0]["extra_content"]["google"]["thought_signature"] = json!("sigCALL");
    foreign["thinking_blocks"][0]["signature"] = json!("anthropic-signature");
    let stripped = next(foreign);
    assert!(stripped[0].get("thoughtSignature").is_none(), "{stripped}");
    assert!(stripped[1].get("thoughtSignature").is_none(), "{stripped}");
}

// ---- The response direction ----

#[test]
fn a_text_answer_is_read_in_camel_and_snake_case() {
    let (response, usage) = read(&gemini_answer());
    let choice = &response.choices[0];
    assert_eq!(
        choice.message.content.value().map(String::as_str),
        Some("Hello there")
    );
    assert_eq!(choice.message.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(
        choice.finish_reason.value().map(String::as_str),
        Some("stop")
    );
    assert_eq!(response.id, "chatcmpl-abc123");
    assert_eq!(response.model, GEMINI_MODEL);
    let wire = response.usage.value().unwrap();
    assert_eq!(
        (
            wire.prompt_tokens,
            wire.completion_tokens,
            wire.total_tokens
        ),
        (Some(13), Some(12), Some(29))
    );
    assert_eq!(
        wire.prompt_tokens_details
            .as_ref()
            .and_then(|d| d.cached_tokens),
        Some(4)
    );
    assert_eq!(
        wire.completion_tokens_details
            .as_ref()
            .and_then(|d| d.reasoning_tokens),
        Some(7)
    );
    assert_eq!(
        usage,
        Usage {
            input_uncached: 9,
            cache_read: 4,
            output_text: 5,
            output_reasoning: 7,
            requests: 1,
            usage_source: UsageSource::Upstream,
            ..Usage::default()
        }
    );

    let (snake, snake_usage) = read(&gemini_answer_snake());
    assert_eq!(
        serde_json::to_value(&snake).unwrap(),
        serde_json::to_value(&response).unwrap()
    );
    assert_eq!(snake_usage, usage);
}

#[test]
fn prompt_modalities_are_split_out_of_the_input_only_when_nothing_is_cached() {
    let answer = |cached: u64| {
        json!({
            "candidates": [{ "content": { "parts": [{ "text": "ok" }] }, "finishReason": "STOP" }],
            "usageMetadata": {
                "promptTokenCount": 364, "cachedContentTokenCount": cached, "candidatesTokenCount": 2,
                "promptTokensDetails": [
                    { "modality": "TEXT", "tokenCount": 6 },
                    { "modality": "IMAGE", "tokenCount": 258 },
                    { "modality": "AUDIO", "tokenCount": 100 }
                ]
            }
        })
    };
    let (_, usage) = read(&answer(0));
    assert_eq!(
        (usage.input_uncached, usage.image_in, usage.audio_in),
        (6, 258, 100)
    );
    let (_, cached) = read(&answer(64));
    assert_eq!(
        (
            cached.input_uncached,
            cached.cache_read,
            cached.image_in,
            cached.audio_in
        ),
        (300, 64, 0, 0)
    );
}

#[test]
fn inconsistent_usage_settles_on_the_estimate() {
    let answer = json!({
        "candidates": [{ "content": { "parts": [{ "text": "ok" }] }, "finishReason": "STOP" }],
        "usageMetadata": { "promptTokenCount": 3, "cachedContentTokenCount": 9 }
    });
    assert_eq!(read(&answer).1, Usage::estimated());
    let absent = json!({ "candidates": [{ "content": { "parts": [{ "text": "ok" }] } }] });
    assert_eq!(read(&absent).1, Usage::estimated());
}

#[test]
fn grounding_server_tool_counted() {
    let answer = json!({
        "candidates": [{
            "content": { "parts": [{ "text": "Paris." }] }, "finishReason": "STOP",
            "groundingMetadata": { "webSearchQueries": ["capital of france", "paris population"] }
        }],
        "usageMetadata": { "promptTokenCount": 9, "candidatesTokenCount": 2 }
    });
    let (_, usage) = read(&answer);
    let kind = ServerToolKind::WebSearch {
        tier: SearchTier::Medium,
    };
    assert_eq!(usage.server_tool_calls, BTreeMap::from([(kind, 2)]));

    let mut snake = answer.clone();
    let candidate = snake["candidates"][0].as_object_mut().unwrap();
    candidate.remove("groundingMetadata");
    candidate.insert(
        "grounding_metadata".to_owned(),
        json!({ "web_search_queries": ["capital of france", "paris population"] }),
    );
    assert_eq!(
        read(&snake).1.server_tool_calls,
        BTreeMap::from([(kind, 2)])
    );

    let ungrounded = json!({
        "candidates": [{ "content": { "parts": [{ "text": "x" }] }, "groundingMetadata": {} }],
        "usageMetadata": { "promptTokenCount": 1 }
    });
    assert!(read(&ungrounded).1.server_tool_calls.is_empty());
}

#[test]
fn finish_reason_maps_filters_length_and_tool_calls() {
    for (google, tool_calls, chat) in [
        ("STOP", false, "stop"),
        ("STOP", true, "tool_calls"),
        ("MAX_TOKENS", false, "length"),
        ("MAX_TOKENS", true, "length"),
        ("SAFETY", false, "content_filter"),
        ("SAFETY", true, "content_filter"),
        ("RECITATION", false, "content_filter"),
        ("BLOCKLIST", false, "content_filter"),
        ("PROHIBITED_CONTENT", false, "content_filter"),
        ("SPII", false, "content_filter"),
        ("IMAGE_SAFETY", false, "content_filter"),
        ("MALFORMED_FUNCTION_CALL", false, "stop"),
        ("OTHER", false, "stop"),
        ("FINISH_REASON_UNSPECIFIED", false, "stop"),
    ] {
        assert_eq!(
            finish_reason(Some(google), tool_calls),
            chat,
            "{google} {tool_calls}"
        );
    }
    assert_eq!(finish_reason(None, false), "stop");

    let answer = json!({
        "candidates": [{ "content": { "parts": [{ "text": "cut" }] }, "finishReason": "MAX_TOKENS" }],
        "usageMetadata": { "promptTokenCount": 1, "candidatesTokenCount": 1 }
    });
    assert_eq!(
        read(&answer).0.choices[0]
            .finish_reason
            .value()
            .map(String::as_str),
        Some("length")
    );
}

#[test]
fn a_blocked_prompt_is_one_empty_content_filter_choice() {
    let answer = json!({
        "promptFeedback": { "blockReason": "SAFETY" },
        "usageMetadata": { "promptTokenCount": 5, "totalTokenCount": 5 }
    });
    let (response, usage) = read(&answer);
    assert_eq!(response.choices.len(), 1);
    assert_eq!(
        response.choices[0]
            .finish_reason
            .value()
            .map(String::as_str),
        Some("content_filter")
    );
    assert_eq!(
        response.choices[0]
            .message
            .content
            .value()
            .map(String::as_str),
        Some("")
    );
    assert_eq!(usage.input_uncached, 5);

    let empty = from_response(b"{}", GEMINI_MODEL, &FixedClock, &Ulids).unwrap_err();
    assert_eq!(empty.class, UpstreamErrorClass::Server);
}

#[test]
fn function_calls_become_tool_calls_with_generated_ids() {
    let (response, _) = read(&tool_answer());
    let message = &response.choices[0].message;
    let calls = message.tool_calls.as_ref().unwrap();
    assert_eq!(calls.len(), 1);
    assert!(calls[0].id.starts_with("call_"));
    assert_eq!(calls[0].function.name, "get_weather");
    assert_eq!(
        serde_json::from_str::<Value>(&calls[0].function.arguments).unwrap(),
        json!({ "city": "Paris" })
    );
    assert_eq!(
        response.choices[0]
            .finish_reason
            .value()
            .map(String::as_str),
        Some("tool_calls")
    );
}

#[test]
fn an_error_object_in_a_body_is_a_classified_failure() {
    let body =
        json!({ "error": { "code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED" } });
    let error = from_response(
        body.to_string().as_bytes(),
        GEMINI_MODEL,
        &FixedClock,
        &Ulids,
    )
    .unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::RateLimited);
    assert_eq!(error.provider_code.as_deref(), Some("RESOURCE_EXHAUSTED"));
    assert!(error.sent);
    let garbage = from_response(b"not json", GEMINI_MODEL, &FixedClock, &Ulids).unwrap_err();
    assert_eq!(garbage.class, UpstreamErrorClass::Server);
}

// ---- Vertex AI addressing ----

#[test]
fn vertex_claude_publisher_path() {
    assert_eq!(
        publisher_path(
            "my-proj",
            "us-east5",
            "anthropic",
            "claude-sonnet-4-5@20250929",
            "rawPredict"
        )
        .unwrap(),
        "/v1/projects/my-proj/locations/us-east5/publishers/anthropic/models/claude-sonnet-4-5@20250929:rawPredict"
    );
    assert_eq!(
        publisher_path(
            "p",
            "global",
            "google",
            "gemini-2.5-flash",
            "streamGenerateContent"
        )
        .unwrap(),
        "/v1/projects/p/locations/global/publishers/google/models/gemini-2.5-flash:streamGenerateContent"
    );
    let claude = Target::vertex("http://127.0.0.1:1", "claude-sonnet-4-5@20250929", &[]);
    assert_eq!(publisher_of(&claude.view()), Publisher::Anthropic);
    let gemini = Target::vertex("http://127.0.0.1:1", GEMINI_MODEL, &[]);
    assert_eq!(publisher_of(&gemini.view()), Publisher::Google);
    let explicit = Target::vertex(
        "http://127.0.0.1:1",
        "my-tuned-model",
        &[("publisher", "Anthropic")],
    );
    assert_eq!(publisher_of(&explicit.view()), Publisher::Anthropic);
    let other = Target::vertex("http://127.0.0.1:1", "llama", &[("publisher", "meta")]);
    assert_eq!(
        publisher_of(&other.view()),
        Publisher::Other("meta".to_owned())
    );
}

#[test]
fn vertex_location_project_and_model_are_validated() {
    for (project, location) in [
        ("a/b", "us-central1"),
        ("", "us-central1"),
        ("p", "US-CENTRAL1"),
        ("p", "a/b"),
        ("p", ""),
        ("p", "-x"),
    ] {
        let error = publisher_path(project, location, "google", "m", "predict").unwrap_err();
        assert_eq!(
            (error.class, error.sent),
            (UpstreamErrorClass::Server, false),
            "{project} {location}"
        );
    }
    let error = publisher_path("p", "eu", "google", "a/b", "predict").unwrap_err();
    assert_eq!(error.class, UpstreamErrorClass::BadRequest);
    assert!(publisher_path("example.com:p", "europe-west4", "google", "m", "predict").is_ok());
}

#[test]
fn vertex_claude_body_has_the_vertex_version_and_no_model() {
    let request: messages::Request = serde_json::from_value(json!({
        "model": CLAUDE_MODEL, "max_tokens": 32, "stream": true,
        "messages": [{ "role": "user", "content": "hi" }],
        "temperature": 0.2, "anthropic_version": "2023-06-01", "service_tier": "auto"
    }))
    .unwrap();
    let body: Value = serde_json::from_slice(
        &claude_body(&request, false, &["service_tier".to_owned()], &[]).unwrap(),
    )
    .unwrap();
    assert_eq!(body["anthropic_version"], vertex::ANTHROPIC_VERSION);
    assert!(body.get("model").is_none());
    assert!(
        body.get("stream").is_none(),
        "a non-streaming call sends no stream field"
    );
    assert!(
        body.get("service_tier").is_none(),
        "a dropped parameter is left out"
    );
    assert_eq!(body["max_tokens"], 32);
    assert_eq!(body["temperature"], 0.2);
    let streamed: Value =
        serde_json::from_slice(&claude_body(&request, true, &[], &[]).unwrap()).unwrap();
    assert_eq!(streamed["stream"], true);
}

// ---- Embeddings ----

fn embed_request(extra: Value) -> embeddings::Request {
    let mut body = json!({ "model": EMBED_MODEL, "input": ["one", "two"] });
    if let (Some(base), Some(extra)) = (body.as_object_mut(), extra.as_object()) {
        base.extend(extra.clone());
    }
    serde_json::from_value(body).unwrap()
}

#[test]
fn embeddings_bodies_for_gemini_and_vertex() {
    let request = embed_request(json!({ "dimensions": 256, "task_type": "RETRIEVAL_QUERY" }));
    let (gemini, count) = gemini_body(&request, "gemini-embedding-001").unwrap();
    assert_eq!(count, 2);
    assert_eq!(
        serde_json::from_slice::<Value>(&gemini).unwrap(),
        json!({ "requests": [
            { "model": "models/gemini-embedding-001", "content": { "parts": [{ "text": "one" }] },
              "taskType": "RETRIEVAL_QUERY", "outputDimensionality": 256 },
            { "model": "models/gemini-embedding-001", "content": { "parts": [{ "text": "two" }] },
              "taskType": "RETRIEVAL_QUERY", "outputDimensionality": 256 }
        ]})
    );
    let (vertex, count) = vertex_body(&request).unwrap();
    assert_eq!(count, 2);
    assert_eq!(
        serde_json::from_slice::<Value>(&vertex).unwrap(),
        json!({
            "instances": [
                { "content": "one", "task_type": "RETRIEVAL_QUERY" },
                { "content": "two", "task_type": "RETRIEVAL_QUERY" }
            ],
            "parameters": { "autoTruncate": false, "outputDimensionality": 256 }
        })
    );
    let tokens: embeddings::Request =
        serde_json::from_value(json!({ "model": EMBED_MODEL, "input": [1, 2, 3] })).unwrap();
    assert_eq!(
        vertex_body(&tokens).unwrap_err().class,
        UpstreamErrorClass::BadRequest
    );
    let bad_task = embed_request(json!({ "task_type": "lower; drop" }));
    assert_eq!(
        vertex_body(&bad_task).unwrap_err().class,
        UpstreamErrorClass::BadRequest
    );
}

#[test]
fn embeddings_answers_are_read_with_their_usage() {
    let gemini = json!({ "embeddings": [{ "values": [0.5, 0.25] }, { "values": [1.0, 2.0] }],
                         "usageMetadata": { "promptTokenCount": 7 } });
    let (response, usage) = gemini_response(gemini.to_string().as_bytes(), "m", 2, false).unwrap();
    assert_eq!(response.data.len(), 2);
    assert_eq!(usage.input_uncached, 7);
    assert_eq!(response.usage.prompt_tokens, Some(7));
    let no_usage = json!({ "embeddings": [{ "values": [0.5] }] });
    assert_eq!(
        gemini_response(no_usage.to_string().as_bytes(), "m", 1, false)
            .unwrap()
            .1,
        Usage::estimated()
    );
    assert_eq!(
        gemini_response(no_usage.to_string().as_bytes(), "m", 2, false)
            .unwrap_err()
            .class,
        UpstreamErrorClass::Server,
        "a vector per input"
    );

    let vertex = json!({ "predictions": [
        { "embeddings": { "values": [0.5, 0.25], "statistics": { "truncated": false, "token_count": 4 } } },
        { "embeddings": { "values": [1.0, 2.0], "statistics": { "truncated": false, "token_count": 6 } } }
    ]});
    let (response, usage) = vertex_response(vertex.to_string().as_bytes(), "m", 2, true).unwrap();
    assert_eq!(usage.input_uncached, 10);
    assert!(matches!(
        response.data[0].embedding,
        embeddings::Vector::Base64(_)
    ));
    let partial = json!({ "predictions": [{ "embeddings": { "values": [1.0] } }] });
    assert_eq!(
        vertex_response(partial.to_string().as_bytes(), "m", 1, false)
            .unwrap()
            .1,
        Usage::estimated()
    );
}

// ---- The adapters against a capturing upstream ----

fn text_of(response: &chat::Response) -> String {
    response.choices[0]
        .message
        .content
        .value()
        .cloned()
        .unwrap_or_default()
}

fn complete<R, C>(outcome: Result<Outcome<R, C>, UpstreamError>) -> (R, Usage) {
    match outcome {
        Ok(Outcome::Complete(response, usage)) => (response, usage),
        Ok(Outcome::Stream(_)) => panic!("a stream, not a response"),
        Err(error) => panic!("the call failed: {error:?}"),
    }
}

async fn items<R, C: Send + 'static>(
    outcome: Result<Outcome<R, C>, UpstreamError>,
) -> Vec<Result<StreamItem<C>, UpstreamError>> {
    match outcome {
        Ok(Outcome::Stream(stream)) => stream.collect().await,
        Ok(Outcome::Complete(..)) => panic!("a response, not a stream"),
        Err(error) => panic!("the call failed: {error:?}"),
    }
}

#[tokio::test]
async fn gemini_chat_sends_the_api_key_header_to_the_models_path() {
    let upstream = Upstream::start(Reply::json(200, &gemini_answer())).await;
    let target = Target::gemini(&upstream.base());
    let adapter = GeminiAdapter::new(deps());
    let creds = api_key();
    let (view, span) = (target.view(), tracing::Span::none());
    let request = chat_request(json!({ "messages": [
        { "role": "system", "content": "Be brief." }, { "role": "user", "content": "hi" }
    ]}));
    let (response, usage) = complete(adapter.chat(call(request, &view, &creds, &span)).await);
    assert_eq!(text_of(&response), "Hello there");
    assert_eq!(usage.output_text, 5);

    let seen = upstream.only_request();
    assert_eq!(
        seen.path,
        format!("/v1beta/models/{GEMINI_MODEL}:generateContent")
    );
    assert_eq!(seen.query, None);
    assert_eq!(
        seen.headers
            .get("x-goog-api-key")
            .and_then(|v| v.to_str().ok()),
        Some(API_KEY)
    );
    assert!(seen.headers.get("authorization").is_none());
    assert_eq!(
        seen.body["systemInstruction"]["parts"][0]["text"],
        "Be brief."
    );
    assert!(seen.body.get("model").is_none(), "the model is in the path");
}

#[tokio::test]
async fn vertex_gemini_chat_posts_to_the_project_and_location_with_a_bearer_token() {
    let upstream = Upstream::start(Reply::json(200, &gemini_answer())).await;
    let target = Target::vertex(
        &upstream.base(),
        GEMINI_MODEL,
        &[("location", "europe-west4")],
    );
    let adapter = VertexAdapter::new(deps());
    let creds = bearer();
    let (view, span) = (target.view(), tracing::Span::none());
    complete(
        adapter
            .chat(call(chat_request(json!({})), &view, &creds, &span))
            .await,
    );

    let seen = upstream.only_request();
    assert_eq!(
        seen.path,
        format!(
            "/v1/projects/proj-1/locations/europe-west4/publishers/google/models/{GEMINI_MODEL}:generateContent"
        )
    );
    assert_eq!(
        seen.headers
            .get("authorization")
            .and_then(|v| v.to_str().ok()),
        Some(format!("Bearer {TOKEN}").as_str())
    );
    assert!(seen.headers.get("x-goog-api-key").is_none());
}

#[tokio::test]
async fn a_deployment_without_a_project_fails_before_anything_is_sent() {
    let upstream = Upstream::start(Reply::json(200, &gemini_answer())).await;
    let mut deployment = row(
        "vertex_ai",
        &upstream.base(),
        GEMINI_MODEL,
        &[("location", "us-central1")],
    );
    deployment.params.unsupported_params = UnsupportedPolicy::Reject;
    let target = Target::of(deployment);
    let adapter = VertexAdapter::new(deps());
    let creds = bearer();
    let (view, span) = (target.view(), tracing::Span::none());
    let error = adapter
        .chat(call(chat_request(json!({})), &view, &creds, &span))
        .await
        .err()
        .unwrap();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, false)
    );
    assert_eq!(upstream.requests(), 0);
}

fn sse(chunks: &[Value]) -> Vec<String> {
    chunks
        .iter()
        .map(|chunk| format!("data: {chunk}"))
        .collect()
}

fn text_chunk(text: &str, finish: Option<&str>, usage: bool) -> Value {
    let mut chunk = json!({
        "candidates": [{ "content": { "role": "model", "parts": [{ "text": text }] }, "index": 0 }],
        "modelVersion": GEMINI_MODEL, "responseId": "r1"
    });
    if let Some(reason) = finish {
        chunk["candidates"][0]["finishReason"] = json!(reason);
    }
    if usage {
        chunk["usageMetadata"] =
            json!({ "promptTokenCount": 11, "candidatesTokenCount": 3, "totalTokenCount": 14 });
    }
    chunk
}

#[tokio::test]
async fn stream_concatenates_parts_and_ends_with_usage() {
    let frames = sse(&[
        text_chunk("Hel", None, false),
        text_chunk("lo ", None, false),
        text_chunk("world", Some("STOP"), true),
    ]);
    let upstream = Upstream::start(Reply::sse(&frames)).await;
    let target = Target::gemini(&upstream.base());
    let adapter = GeminiAdapter::new(deps());
    let creds = api_key();
    let (view, span) = (target.view(), tracing::Span::none());
    let request = chat_request(json!({ "stream": true }));
    let items = items(adapter.chat(call(request, &view, &creds, &span)).await).await;

    let mut text = String::new();
    let mut roles = 0;
    let mut finishes = Vec::new();
    let mut final_usage = None;
    for item in items {
        match item.unwrap() {
            StreamItem::Event(chunk) => {
                for choice in chunk.choices {
                    text.push_str(choice.delta.content.value().map_or("", String::as_str));
                    roles += usize::from(choice.delta.role.value().is_some());
                    finishes.push(choice.finish_reason.value().cloned());
                }
            }
            StreamItem::Usage(usage) => final_usage = Some(usage),
        }
    }
    assert_eq!(text, "Hello world");
    assert_eq!(roles, 1, "the role is sent once");
    assert_eq!(finishes, vec![None, None, Some("stop".to_owned())]);
    let usage = final_usage.unwrap();
    assert_eq!(
        (usage.input_uncached, usage.output_text, usage.requests),
        (11, 3, 1)
    );

    let seen = upstream.only_request();
    assert_eq!(
        seen.path,
        format!("/v1beta/models/{GEMINI_MODEL}:streamGenerateContent")
    );
    assert_eq!(seen.query.as_deref(), Some("alt=sse"));
}

#[tokio::test]
async fn a_stream_cut_before_a_finish_reason_and_an_error_frame_end_in_failures() {
    let target_for = |upstream: &Upstream| Target::gemini(&upstream.base());
    let run = |frames: Vec<String>| async move {
        let upstream = Upstream::start(Reply::sse(&frames)).await;
        let target = target_for(&upstream);
        let adapter = GeminiAdapter::new(deps());
        let creds = api_key();
        let (view, span) = (target.view(), tracing::Span::none());
        let request = chat_request(json!({ "stream": true }));
        items(adapter.chat(call(request, &view, &creds, &span)).await).await
    };
    let cut = run(sse(&[text_chunk("partial", None, false)])).await;
    let last = cut.last().unwrap().as_ref().unwrap_err();
    assert_eq!(
        (last.class, last.sent),
        (UpstreamErrorClass::Connection, true)
    );

    let error = run(sse(&[
        text_chunk("a", None, false),
        json!({ "error": { "code": 503, "message": "busy", "status": "UNAVAILABLE" } }),
    ]))
    .await;
    let last = error.last().unwrap().as_ref().unwrap_err();
    assert_eq!(last.class, UpstreamErrorClass::Overloaded);
    assert_eq!(last.provider_code.as_deref(), Some("UNAVAILABLE"));
}

#[tokio::test]
async fn grounding_queries_in_repeated_stream_chunks_are_counted_once() {
    let mut first = text_chunk("a", None, false);
    first["candidates"][0]["groundingMetadata"] = json!({ "webSearchQueries": ["q1", "q2"] });
    let mut last = text_chunk("b", Some("STOP"), true);
    last["candidates"][0]["groundingMetadata"] = json!({ "webSearchQueries": ["q1", "q2"] });
    let upstream = Upstream::start(Reply::sse(&sse(&[first, last]))).await;
    let target = Target::gemini(&upstream.base());
    let adapter = GeminiAdapter::new(deps());
    let creds = api_key();
    let (view, span) = (target.view(), tracing::Span::none());
    let request = chat_request(json!({ "stream": true }));
    let items = items(adapter.chat(call(request, &view, &creds, &span)).await).await;
    let usage = items
        .into_iter()
        .filter_map(|item| match item.unwrap() {
            StreamItem::Usage(usage) => Some(usage),
            StreamItem::Event(_) => None,
        })
        .next()
        .unwrap();
    let kind = ServerToolKind::WebSearch {
        tier: SearchTier::Medium,
    };
    assert_eq!(usage.server_tool_calls, BTreeMap::from([(kind, 2)]));
}

#[tokio::test]
async fn upstream_failures_are_classified_with_their_google_status() {
    let run = |status: u16, body: Value, headers: Vec<(&'static str, &'static str)>| async move {
        let mut reply = Reply::json(status, &body);
        reply.headers = headers;
        let upstream = Upstream::start(reply).await;
        let target = Target::gemini(&upstream.base());
        let adapter = GeminiAdapter::new(deps());
        let creds = api_key();
        let (view, span) = (target.view(), tracing::Span::none());
        adapter
            .chat(call(chat_request(json!({})), &view, &creds, &span))
            .await
            .err()
            .unwrap()
    };
    let limited = run(
        429,
        json!({ "error": { "code": 429, "message": "q", "status": "RESOURCE_EXHAUSTED" } }),
        vec![("retry-after", "7")],
    )
    .await;
    assert_eq!(limited.class, UpstreamErrorClass::RateLimited);
    assert_eq!(limited.status, Some(429));
    assert_eq!(limited.provider_code.as_deref(), Some("RESOURCE_EXHAUSTED"));
    assert_eq!(limited.retry_after, Some(Duration::from_secs(7)));
    assert!(limited.sent);

    let denied = run(
        403,
        json!({ "error": { "code": 403, "status": "PERMISSION_DENIED" } }),
        vec![],
    )
    .await;
    assert_eq!(denied.class, UpstreamErrorClass::Auth);
    let missing = run(404, json!({ "oops": true }), vec![]).await;
    assert_eq!(missing.class, UpstreamErrorClass::NotFound);
    assert_eq!(missing.provider_code.as_deref(), Some("model_not_found"));
    let bad = run(
        400,
        json!([{ "error": { "code": 400, "status": "INVALID_ARGUMENT" } }]),
        vec![],
    )
    .await;
    assert_eq!(bad.class, UpstreamErrorClass::BadRequest);
    assert_eq!(bad.provider_code.as_deref(), Some("INVALID_ARGUMENT"));
    let busy = run(
        503,
        json!({ "error": { "code": 503, "status": "UNAVAILABLE" } }),
        vec![],
    )
    .await;
    assert_eq!(busy.class, UpstreamErrorClass::Overloaded);
}

#[tokio::test]
async fn unsupported_chat_parameters_follow_the_deployment_policy() {
    let upstream = Upstream::start(Reply::json(200, &gemini_answer())).await;
    let mut deployment = row("gemini", &upstream.base(), GEMINI_MODEL, &[]);
    deployment.params.unsupported_params = UnsupportedPolicy::Reject;
    let rejecting = Target::of(deployment);
    let adapter = GeminiAdapter::new(deps());
    let creds = api_key();
    let span = tracing::Span::none();
    let view = rejecting.view();
    let request = chat_request(json!({ "logit_bias": { "1": 2 } }));
    let error = adapter
        .chat(call(request.clone(), &view, &creds, &span))
        .await
        .err()
        .unwrap();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert_eq!(upstream.requests(), 0);

    let mut lenient = row("gemini", &upstream.base(), GEMINI_MODEL, &[]);
    lenient.params.unsupported_params = UnsupportedPolicy::Drop;
    let dropping = Target::of(lenient);
    let view = dropping.view();
    complete(adapter.chat(call(request, &view, &creds, &span)).await);
    assert!(upstream.only_request().body.get("logit_bias").is_none());
}

fn claude_answer() -> Value {
    json!({
        "id": "msg_01", "type": "message", "role": "assistant", "model": "claude-haiku-4-5@20251001",
        "content": [{ "type": "text", "text": "Hi" }],
        "stop_reason": "end_turn", "stop_sequence": null,
        "usage": { "input_tokens": 12, "output_tokens": 6, "cache_read_input_tokens": 3 }
    })
}

fn messages_request(stream: bool) -> messages::Request {
    serde_json::from_value(json!({
        "model": CLAUDE_MODEL, "max_tokens": 32, "stream": stream,
        "messages": [{ "role": "user", "content": "hi" }]
    }))
    .unwrap()
}

#[tokio::test]
async fn vertex_claude_messages_posts_raw_predict() {
    let upstream = Upstream::start(Reply::json(200, &claude_answer())).await;
    let target = Target::vertex(
        &upstream.base(),
        "claude-haiku-4-5@20251001",
        &[("location", "us-east5")],
    );
    let adapter = VertexAdapter::new(deps());
    let creds = bearer();
    let (view, span) = (target.view(), tracing::Span::none());
    let (response, usage) = complete(
        adapter
            .messages(call(messages_request(false), &view, &creds, &span))
            .await,
    );
    assert_eq!(response.role, "assistant");
    assert_eq!(
        (usage.input_uncached, usage.output_text, usage.cache_read),
        (12, 6, 3)
    );

    let seen = upstream.only_request();
    assert_eq!(
        seen.path,
        "/v1/projects/proj-1/locations/us-east5/publishers/anthropic/models/claude-haiku-4-5@20251001:rawPredict"
    );
    assert_eq!(seen.body["anthropic_version"], vertex::ANTHROPIC_VERSION);
    assert!(seen.body.get("model").is_none());
    assert!(seen.body.get("stream").is_none());
}

fn claude_events() -> Vec<String> {
    let events = [
        (
            "message_start",
            json!({ "type": "message_start", "message": {
            "id": "msg_01", "type": "message", "role": "assistant", "model": "claude-haiku-4-5@20251001",
            "content": [], "stop_reason": null, "stop_sequence": null,
            "usage": { "input_tokens": 12, "output_tokens": 1 } } }),
        ),
        (
            "content_block_start",
            json!({ "type": "content_block_start", "index": 0,
            "content_block": { "type": "text", "text": "" } }),
        ),
        (
            "content_block_delta",
            json!({ "type": "content_block_delta", "index": 0,
            "delta": { "type": "text_delta", "text": "Hi" } }),
        ),
        (
            "content_block_delta",
            json!({ "type": "content_block_delta", "index": 0,
            "delta": { "type": "text_delta", "text": " there" } }),
        ),
        (
            "content_block_stop",
            json!({ "type": "content_block_stop", "index": 0 }),
        ),
        (
            "message_delta",
            json!({ "type": "message_delta",
            "delta": { "stop_reason": "end_turn", "stop_sequence": null }, "usage": { "output_tokens": 6 } }),
        ),
        ("message_stop", json!({ "type": "message_stop" })),
    ];
    events
        .iter()
        .map(|(name, data)| format!("event: {name}\ndata: {data}"))
        .collect()
}

#[tokio::test]
async fn vertex_claude_stream_events_and_usage() {
    let upstream = Upstream::start(Reply::sse(&claude_events())).await;
    let target = Target::vertex(&upstream.base(), "claude-haiku-4-5@20251001", &[]);
    let adapter = VertexAdapter::new(deps());
    let creds = bearer();
    let (view, span) = (target.view(), tracing::Span::none());
    let all = items(
        adapter
            .messages(call(messages_request(true), &view, &creds, &span))
            .await,
    )
    .await;
    let mut deltas = String::new();
    let mut usage = None;
    let mut events = 0;
    for item in all {
        match item.unwrap() {
            StreamItem::Event(messages::StreamEvent::ContentBlockDelta(delta)) => {
                if let messages::Delta::Text(text) = &delta.delta {
                    deltas.push_str(&text.text);
                }
                events += 1;
            }
            StreamItem::Event(_) => events += 1,
            StreamItem::Usage(u) => usage = Some(u),
        }
    }
    assert_eq!(deltas, "Hi there");
    assert_eq!(events, 7);
    let usage = usage.unwrap();
    assert_eq!((usage.input_uncached, usage.output_text), (12, 6));
    assert!(upstream.only_request().path.ends_with(":streamRawPredict"));
}

#[tokio::test]
async fn vertex_claude_stream_without_message_stop_is_truncated() {
    let mut events = claude_events();
    events.pop();
    let upstream = Upstream::start(Reply::sse(&events)).await;
    let target = Target::vertex(&upstream.base(), "claude-haiku-4-5@20251001", &[]);
    let adapter = VertexAdapter::new(deps());
    let creds = bearer();
    let (view, span) = (target.view(), tracing::Span::none());
    let all = items(
        adapter
            .messages(call(messages_request(true), &view, &creds, &span))
            .await,
    )
    .await;
    let last = all.last().unwrap().as_ref().unwrap_err();
    assert_eq!(
        (last.class, last.sent),
        (UpstreamErrorClass::Connection, true)
    );
}

#[tokio::test]
async fn vertex_claude_count_tokens_uses_the_count_tokens_model_path() {
    let upstream = Upstream::start(Reply::json(200, &json!({ "input_tokens": 42 }))).await;
    let target = Target::vertex(&upstream.base(), "claude-haiku-4-5@20251001", &[]);
    let adapter = VertexAdapter::new(deps());
    let creds = bearer();
    let (view, span) = (target.view(), tracing::Span::none());
    let request: messages::CountTokensRequest = serde_json::from_value(json!({
        "model": "client-name", "messages": [{ "role": "user", "content": "hi" }]
    }))
    .unwrap();
    let response = adapter
        .count_tokens(call(request, &view, &creds, &span))
        .await
        .unwrap();
    assert_eq!(response.input_tokens, 42);
    let seen = upstream.only_request();
    assert_eq!(
        seen.path,
        "/v1/projects/proj-1/locations/us-central1/publishers/anthropic/models/count-tokens:rawPredict"
    );
    assert_eq!(
        seen.body["model"], "claude-haiku-4-5@20251001",
        "the deployment's model, not the client's"
    );
}

#[tokio::test]
async fn embeddings_go_to_their_endpoints_and_a_wrong_publisher_is_refused() {
    let gemini_answer = json!({ "embeddings": [{ "values": [0.5] }, { "values": [0.25] }] });
    let upstream = Upstream::start(Reply::json(200, &gemini_answer)).await;
    let target = Target::of(row("gemini", &upstream.base(), "gemini-embedding-001", &[]));
    let creds = api_key();
    let (view, span) = (target.view(), tracing::Span::none());
    let adapter = GeminiAdapter::new(deps());
    let (response, _) = adapter
        .embed(call(embed_request(json!({})), &view, &creds, &span))
        .await
        .unwrap();
    assert_eq!(response.data.len(), 2);
    assert_eq!(
        upstream.only_request().path,
        "/v1beta/models/gemini-embedding-001:batchEmbedContents"
    );

    let vertex_answer = json!({ "predictions": [
        { "embeddings": { "values": [0.5], "statistics": { "token_count": 2 } } },
        { "embeddings": { "values": [0.25], "statistics": { "token_count": 3 } } }
    ]});
    let upstream = Upstream::start(Reply::json(200, &vertex_answer)).await;
    let target = Target::vertex(&upstream.base(), EMBED_MODEL, &[]);
    let creds = bearer();
    let (view, span) = (target.view(), tracing::Span::none());
    let adapter = VertexAdapter::new(deps());
    let (_, usage) = adapter
        .embed(call(embed_request(json!({})), &view, &creds, &span))
        .await
        .unwrap();
    assert_eq!(usage.input_uncached, 5);
    assert_eq!(
        upstream.only_request().path,
        format!(
            "/v1/projects/proj-1/locations/us-central1/publishers/google/models/{EMBED_MODEL}:predict"
        )
    );

    let claude = Target::vertex(&upstream.base(), "claude-haiku-4-5@20251001", &[]);
    let view = claude.view();
    let error = adapter
        .embed(call(embed_request(json!({})), &view, &creds, &span))
        .await
        .unwrap_err();
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::BadRequest, false)
    );
}

#[tokio::test]
async fn credentials_that_are_not_a_key_or_token_are_refused() {
    let upstream = Upstream::start(Reply::json(200, &gemini_answer())).await;
    let target = Target::gemini(&upstream.base());
    let adapter = GeminiAdapter::new(deps());
    let creds = ResolvedCredentials::AzureAd(SecretValue::new("x"));
    let (view, span) = (target.view(), tracing::Span::none());
    let error = adapter
        .chat(call(chat_request(json!({})), &view, &creds, &span))
        .await
        .err()
        .unwrap();
    assert_eq!((error.class, error.sent), (UpstreamErrorClass::Auth, false));
}

// ---- Capabilities and the cost bound ----

#[test]
fn capabilities_follow_the_publisher_and_the_model() {
    let gemini = GeminiAdapter::new(deps());
    let target = Target::gemini("http://127.0.0.1:1");
    let caps = gemini.capabilities(&target.view());
    assert!(caps.native.contains(Protocol::Chat) && caps.native.contains(Protocol::Embeddings));
    assert!(!caps.native.contains(Protocol::Messages));
    assert_eq!(caps.max_batch, Some(gemini::MAX_EMBEDDINGS_BATCH));
    assert!(!caps.count_tokens_native);
    for name in [
        "safety_settings",
        "n",
        "tools",
        "reasoning_effort",
        "web_search_options",
    ] {
        assert!(caps.params.supported.contains(name), "{name}");
    }
    assert!(!caps.params.supported.contains("logit_bias"));
    assert_eq!(
        gemini.proven_zero_statuses(&target.view()),
        [400u16, 402, 403, 404, 429].into_iter().collect()
    );

    let vertex = VertexAdapter::new(deps());
    let claude = Target::vertex("http://127.0.0.1:1", "claude-haiku-4-5@20251001", &[]);
    let caps = vertex.capabilities(&claude.view());
    assert!(caps.native.contains(Protocol::Messages) && !caps.native.contains(Protocol::Chat));
    assert!(caps.count_tokens_native && caps.assistant_prefill);
    let google = Target::vertex("http://127.0.0.1:1", GEMINI_MODEL, &[]);
    let caps = vertex.capabilities(&google.view());
    assert!(caps.native.contains(Protocol::Chat) && !caps.native.contains(Protocol::Messages));
    assert!(!caps.count_tokens_native);
    assert_eq!(caps.max_batch, Some(vertex::MAX_EMBEDDINGS_BATCH));
    let single = Target::vertex("http://127.0.0.1:1", "gemini-embedding-001", &[]);
    assert_eq!(vertex.capabilities(&single.view()).max_batch, Some(1));
    let other = Target::vertex("http://127.0.0.1:1", "llama", &[("publisher", "meta")]);
    assert!(vertex.capabilities(&other.view()).native.is_empty());

    let ports = VertexAdapter::new(deps()).ports();
    assert!(ports.chat.is_some() && ports.messages.is_some() && ports.embeddings.is_some());
    assert!(ports.count_tokens.is_some() && ports.responses.is_none());
    let ports = GeminiAdapter::new(deps()).ports();
    assert!(ports.chat.is_some() && ports.embeddings.is_some());
    assert!(ports.messages.is_none() && ports.count_tokens.is_none());
    assert_eq!(
        ports.provider().id(),
        ProviderId(gemini::PROVIDER_ID.to_owned())
    );
}

fn frozen_chat(body: Value, images: bool, n: u32) -> FrozenRequest {
    FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Chat(serde_json::from_value(body).unwrap()),
        raw: bytes::Bytes::new(),
        input_tokens: None,
        n,
        has_images: images,
        image_count: u32::from(images),
        tool_schema_bytes: 0,
        streaming: false,
    }
}

fn units_of(bound: &UpperBound) -> (Option<Quantity>, Option<Quantity>) {
    let find = |wanted: Meter| bound.units.get(&wanted).cloned();
    (
        find(Meter::Input(InputUnit::Token(TokenKind::Text))),
        find(Meter::Output(OutputUnit::Token(TokenKind::Text))),
    )
}

fn plain() -> Value {
    json!({ "model": GEMINI_MODEL, "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 100 })
}

#[test]
fn the_gemini_bound_is_the_window_in_and_the_cap_times_n_out() {
    let adapter = GeminiAdapter::new(deps());
    let target = Target::gemini("http://127.0.0.1:1");
    let bound = |request: &FrozenRequest| adapter.bound(&target.view(), request, &price());
    let (input, output) = units_of(&bound(&frozen_chat(plain(), false, 1)).unwrap());
    assert_eq!(
        input,
        Some(Quantity::from_u64(1_048_576)),
        "the catalog's context window"
    );
    assert_eq!(output, Some(Quantity::from_u64(100)));
    let (_, output) = units_of(&bound(&frozen_chat(plain(), false, 3)).unwrap());
    assert_eq!(output, Some(Quantity::from_u64(300)), "cap times n");

    let uncapped =
        json!({ "model": GEMINI_MODEL, "messages": [{ "role": "user", "content": "hi" }] });
    let (_, output) = units_of(&bound(&frozen_chat(uncapped, false, 1)).unwrap());
    assert_eq!(
        output,
        Some(Quantity::from_u64(65_535)),
        "the model's own output limit"
    );

    let image = bound(&frozen_chat(plain(), true, 1)).unwrap_err();
    assert_eq!((image.unit, image.reason), ("image_in", "unbounded"));
    let mut search = plain();
    search["web_search_options"] = json!({});
    let grounded = bound(&frozen_chat(search, false, 1)).unwrap_err();
    assert_eq!(
        (grounded.unit, grounded.reason),
        ("server_tool_calls", "unbounded")
    );
    let stranger = row(
        "gemini",
        "http://127.0.0.1:1",
        "no-such-model-anywhere",
        &[],
    );
    let stranger = Target::of(stranger);
    let missing = adapter
        .bound(&stranger.view(), &frozen_chat(plain(), false, 1), &price())
        .unwrap_err();
    assert_eq!((missing.unit, missing.reason), ("cost", "price_missing"));
}

#[test]
fn thinking_is_in_the_cap_on_the_gemini_api_and_unboundable_on_vertex() {
    let mut thinking = plain();
    thinking["reasoning_effort"] = json!("high");
    let gemini = GeminiAdapter::new(deps());
    let target = Target::gemini("http://127.0.0.1:1");
    assert!(
        gemini
            .bound(
                &target.view(),
                &frozen_chat(thinking.clone(), false, 1),
                &price()
            )
            .is_ok()
    );
    assert!(
        gemini
            .bound(&target.view(), &frozen_chat(plain(), false, 1), &price())
            .is_ok()
    );

    let vertex = VertexAdapter::new(deps());
    let target = Target::vertex("http://127.0.0.1:1", GEMINI_MODEL, &[]);
    for body in [thinking, plain()] {
        let error = vertex
            .bound(&target.view(), &frozen_chat(body, false, 1), &price())
            .unwrap_err();
        assert_eq!(
            (error.unit, error.reason),
            ("output_reasoning", "reasoning_not_in_cap")
        );
    }
}

#[test]
fn the_vertex_claude_bound_counts_input_with_the_margin_and_caps_output() {
    let adapter = VertexAdapter::new(deps());
    let target = Target::vertex("http://127.0.0.1:1", CLAUDE_MODEL, &[]);
    let request = |input_tokens: Option<u64>, images: bool| FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Messages(messages_request(false)),
        raw: bytes::Bytes::new(),
        input_tokens,
        n: 1,
        has_images: images,
        image_count: u32::from(images),
        tool_schema_bytes: 0,
        streaming: false,
    };
    let bound = |request: &FrozenRequest| adapter.bound(&target.view(), request, &price());
    let any_input = |bound: &UpperBound| {
        bound
            .units
            .iter()
            .find(|(meter, _)| matches!(meter, Meter::Input(_) | Meter::CacheWrite { .. }))
            .map(|(_, quantity)| *quantity)
    };
    let counted = bound(&request(Some(1000), false)).unwrap();
    let input = any_input(&counted);
    let output = counted
        .units
        .iter()
        .find(|(meter, _)| matches!(meter, Meter::Output(_)))
        .map(|(_, quantity)| *quantity);
    assert_eq!(
        input,
        Some(Quantity::from_u64(1100)),
        "1000 counted plus the 10 percent margin"
    );
    assert_eq!(output, Some(Quantity::from_u64(32)));
    let window = any_input(&bound(&request(None, false)).unwrap());
    assert!(window > input, "without a count, the context window");
    let image = bound(&request(None, true)).unwrap_err();
    assert_eq!((image.unit, image.reason), ("image_in", "unbounded"));
    assert!(
        bound(&request(Some(500), true)).is_ok(),
        "a count includes the images"
    );
}

#[test]
fn the_embeddings_bound_is_the_window_per_input() {
    let adapter = VertexAdapter::new(deps());
    let target = Target::vertex("http://127.0.0.1:1", EMBED_MODEL, &[]);
    let request = |input: Value| FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Embeddings(
            serde_json::from_value(json!({ "model": EMBED_MODEL, "input": input })).unwrap(),
        ),
        raw: bytes::Bytes::new(),
        input_tokens: None,
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    };
    let bound = |input: Value| {
        adapter
            .bound(&target.view(), &request(input), &price())
            .unwrap()
    };
    let (one, output) = units_of(&bound(json!("a")));
    assert_eq!(one, Some(Quantity::from_u64(2048)));
    assert!(output.is_none() || output == Some(Quantity::from_u64(0)));
    let (three, _) = units_of(&bound(json!(["a", "b", "c"])));
    assert_eq!(three, Some(Quantity::from_u64(6144)));
}

#[test]
fn a_protocol_the_adapter_does_not_serve_is_unboundable() {
    let adapter = GeminiAdapter::new(deps());
    let target = Target::gemini("http://127.0.0.1:1");
    let request = FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Messages(messages_request(false)),
        raw: bytes::Bytes::new(),
        input_tokens: None,
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    };
    let error = adapter
        .bound(&target.view(), &request, &price())
        .unwrap_err();
    assert_eq!(
        (error.unit, error.reason),
        ("output_text", "protocol_not_served")
    );
}

// ---- Betas of Claude on Vertex (design 8.23.19) ----

const VERTEX_BETAS_ASKED: &str = "computer-use-2025-01-24, advanced-tool-use-2025-11-20, \
     compact-2026-09-04, inline-tools-2026-09-15, effort-2025-11-24, not-in-the-catalog";

fn vertex_with_catalog() -> VertexAdapter {
    VertexAdapter::new(deps()).with_betas(super::anthropic::embedded_placements())
}

async fn vertex_claude_seen(
    adapter: &VertexAdapter,
    provider: &[(&str, &str)],
    forward_beta_header: bool,
    client_beta: Option<&str>,
    request: messages::Request,
) -> Captured {
    let upstream = Upstream::start(Reply::json(200, &claude_answer())).await;
    let mut target = Target::vertex(&upstream.base(), "claude-haiku-4-5@20251001", provider);
    if forward_beta_header {
        target
            .row
            .params
            .forward_headers
            .insert("anthropic-beta".to_owned());
    }
    let creds = bearer();
    let (view, span) = (target.view(), tracing::Span::none());
    let mut c = call(request, &view, &creds, &span);
    c.client_headers.anthropic_beta = client_beta.map(str::to_owned);
    complete(adapter.messages(c).await);
    upstream.only_request()
}

fn beta_header(seen: &Captured) -> Option<String> {
    seen.headers
        .get("anthropic-beta")
        .map(|v| v.to_str().unwrap().to_owned())
}

#[tokio::test]
async fn vertex_claude_sends_header_only_betas_in_the_header_and_the_rest_in_both() {
    let seen = vertex_claude_seen(
        &vertex_with_catalog(),
        &[("anthropic_beta", VERTEX_BETAS_ASKED)],
        false,
        None,
        messages_request(false),
    )
    .await;
    assert_eq!(
        beta_header(&seen).as_deref(),
        Some(
            "compact-2026-09-04,computer-use-2025-01-24,inline-tools-2026-09-15,\
             tool-search-tool-2025-10-19"
        ),
        "null and unknown betas are dropped; the header carries every placed beta"
    );
    assert_eq!(
        seen.body["anthropic_beta"],
        json!(["computer-use-2025-01-24", "tool-search-tool-2025-10-19"]),
        "header-only betas stay out of the body"
    );
}

#[tokio::test]
async fn vertex_claude_without_a_catalog_sends_no_beta() {
    let seen = vertex_claude_seen(
        &VertexAdapter::new(deps()),
        &[("anthropic_beta", VERTEX_BETAS_ASKED)],
        false,
        None,
        messages_request(false),
    )
    .await;
    assert_eq!(beta_header(&seen), None);
    assert!(seen.body.get("anthropic_beta").is_none());
}

#[tokio::test]
async fn vertex_claude_client_beta_header_needs_forward_headers_and_stays_narrowed() {
    let closed = vertex_claude_seen(
        &vertex_with_catalog(),
        &[],
        false,
        Some("computer-use-2025-01-24"),
        messages_request(false),
    )
    .await;
    assert_eq!(beta_header(&closed), None);
    assert!(closed.body.get("anthropic_beta").is_none());

    let open = vertex_claude_seen(
        &vertex_with_catalog(),
        &[],
        true,
        Some("computer-use-2025-01-24, effort-2025-11-24, not-in-the-catalog"),
        messages_request(false),
    )
    .await;
    assert_eq!(
        beta_header(&open).as_deref(),
        Some("computer-use-2025-01-24")
    );
    assert_eq!(
        open.body["anthropic_beta"],
        json!(["computer-use-2025-01-24"])
    );
}

#[tokio::test]
async fn vertex_claude_client_body_beta_field_is_replaced_by_the_catalog_list() {
    let mut request = serde_json::to_value(messages_request(false)).unwrap();
    request["anthropic_beta"] = json!(["effort-2025-11-24"]);
    let seen = vertex_claude_seen(
        &vertex_with_catalog(),
        &[],
        false,
        None,
        serde_json::from_value(request).unwrap(),
    )
    .await;
    assert!(seen.body.get("anthropic_beta").is_none(), "{:?}", seen.body);
    assert_eq!(beta_header(&seen), None);
}
