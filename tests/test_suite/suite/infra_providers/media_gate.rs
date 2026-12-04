//! Every request path that reaches an upstream with the gateway's credential applies one media
//! gate: a client's URL other than `https` or an inline `data:` URL, and any file id, never reach
//! the upstream (design §7.3.8 #6 to #7, ruling E-T38-1). The table drives each entry of each
//! adapter that forwards client content: a refused reference is the tenant's `BadRequest` and
//! nothing is sent. The adapters that convert content themselves and accept inline data only
//! (ollama, gemini, the Bedrock Converse chat) have their own refusals tested with them.

use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_domain::cost::catalog::CatalogEntry;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_providers_anthropic::{AnthropicAdapter, AnthropicDeps, BetaPolicy};
use litellm_infra_providers_aws::{BedrockAdapter, BedrockDeps};
use litellm_infra_providers_azure_ai::AzureAiAdapter;
use litellm_infra_providers_core::adapter::CompatDeps;
use litellm_infra_providers_google::GoogleDeps;
use litellm_infra_providers_google::vertex::VertexAdapter;
use litellm_infra_providers_native::cohere::{CohereAdapter, CohereDeps};
use litellm_infra_providers_openai::OpenAiAdapter;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, ChatProvider, CountTokensProvider, DeploymentView, MessagesProvider, PriceLookup,
    ProviderId, ResolvedCredentials, ResponsesProvider, UpstreamError,
};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;

const KEY: &str = "gateway-key";
const UNUSED: &str = "http://127.0.0.1:9";
const CLAUDE: &str = "claude-sonnet-4-5";

struct NoPrices;

impl PriceLookup for NoPrices {
    fn model(&self, _: &PriceVersion, _: &ProviderId, _: &str) -> Option<Arc<CatalogEntry>> {
        None
    }
}

struct EpochClock;

impl Clock for EpochClock {
    fn now(&self) -> jiff::Timestamp {
        jiff::Timestamp::UNIX_EPOCH
    }
}

struct Ulids;

impl IdGen for Ulids {
    fn ulid(&self) -> Ulid {
        Ulid::new()
    }
}

fn http() -> HttpClients {
    HttpClients::new(HttpConfig::default()).unwrap()
}

fn policy() -> UrlPolicy {
    UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse().unwrap()])
}

fn compat_deps() -> CompatDeps {
    CompatDeps {
        http: http(),
        global_policy: policy(),
        quirks: litellm_infra_providers_compat::quirks::builtin_registry(),
        prices: Arc::new(NoPrices),
        clock: Arc::new(EpochClock),
        estimate_margin_permille: 100,
        ids: Arc::new(litellm_app::UlidGen),
    }
}

fn row(model: &str) -> DeploymentRow {
    DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org: None,
        provider: "p".to_owned(),
        endpoint: Endpoint::Url {
            base_url: Url::parse(UNUSED).unwrap(),
        },
        upstream_model: model.to_owned(),
        protocol: None,
        weight: 1,
        region: None,
        tags: Vec::new(),
        params: DeploymentParams::default(),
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

macro_rules! with_call {
    ($model:expr, $creds:expr, $request:expr, |$call:ident| $run:expr) => {{
        let row = row($model);
        let base = Url::parse(UNUSED).unwrap();
        let view = DeploymentView {
            row: &row,
            captured_model: None,
            base_url: &base,
            provider_params: &row.params.provider,
            flags: None,
        };
        let span = tracing::Span::none();
        let creds: ResolvedCredentials = $creds;
        let $call = Call {
            request: serde_json::from_value($request).unwrap(),
            deployment: &view,
            credentials: &creds,
            timeouts: Timeouts::default(),
            request_budget: Instant::now() + Duration::from_secs(30),
            cancel: CancellationToken::new(),
            span: &span,
            attempt_index: 0,
            session_id: None,
            client_headers: litellm_ports::provider::ClientHeaders::default(),
        };
        $run.await.map(|_| ())
    }};
}

#[derive(Clone, Copy)]
enum Shape {
    /// An OpenAI chat `messages` content part.
    Chat,
    /// An OpenAI Responses `input` content part.
    Responses,
    /// An Anthropic Messages content block.
    Messages,
}

type Entry = fn(Value) -> BoxFuture<'static, Result<(), UpstreamError>>;

fn chat_body(part: Value) -> Value {
    json!({"model": "x", "messages": [{"role": "user", "content": [{"type": "text", "text": "look"}, part]}]})
}

fn messages_body(part: Value) -> Value {
    json!({"model": "x", "max_tokens": 64,
           "messages": [{"role": "user", "content": [{"type": "text", "text": "look"}, part]}]})
}

fn count_body(part: Value) -> Value {
    json!({"model": "x", "messages": [{"role": "user", "content": [{"type": "text", "text": "look"}, part]}]})
}

fn responses_body(part: Value) -> Value {
    json!({"model": "x", "input": [{"role": "user", "content": [part]}]})
}

fn openai_chat(part: Value) -> BoxFuture<'static, Result<(), UpstreamError>> {
    Box::pin(async move {
        let adapter = OpenAiAdapter::openai(&compat_deps()).unwrap();
        let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
        with_call!("gpt-4o", creds, chat_body(part), |c| adapter.chat(c))
    })
}

fn openai_responses(part: Value) -> BoxFuture<'static, Result<(), UpstreamError>> {
    Box::pin(async move {
        let adapter = OpenAiAdapter::openai(&compat_deps()).unwrap();
        let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
        with_call!("gpt-5", creds, responses_body(part), |c| adapter
            .responses(c))
    })
}

fn azure_ai_chat(part: Value) -> BoxFuture<'static, Result<(), UpstreamError>> {
    Box::pin(async move {
        let adapter = AzureAiAdapter::new(&compat_deps()).unwrap();
        let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
        with_call!("gpt-4o", creds, chat_body(part), |c| adapter.chat(c))
    })
}

fn azure_ai_messages(part: Value) -> BoxFuture<'static, Result<(), UpstreamError>> {
    Box::pin(async move {
        let adapter = AzureAiAdapter::new(&compat_deps()).unwrap();
        let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
        with_call!(CLAUDE, creds, messages_body(part), |c| adapter.messages(c))
    })
}

fn azure_ai_count_tokens(part: Value) -> BoxFuture<'static, Result<(), UpstreamError>> {
    Box::pin(async move {
        let adapter = AzureAiAdapter::new(&compat_deps()).unwrap();
        let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
        with_call!(CLAUDE, creds, count_body(part), |c| adapter.count_tokens(c))
    })
}

fn anthropic() -> AnthropicAdapter {
    AnthropicAdapter::new(AnthropicDeps {
        http: http(),
        global_policy: policy(),
        prices: Arc::new(NoPrices),
        clock: Arc::new(EpochClock),
        betas: BetaPolicy::default(),
        estimate_margin_permille: 100,
    })
}

fn anthropic_chat(part: Value) -> BoxFuture<'static, Result<(), UpstreamError>> {
    Box::pin(async move {
        let adapter = anthropic();
        let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
        let mut body = chat_body(part);
        body["max_tokens"] = json!(64);
        with_call!(CLAUDE, creds, body, |c| adapter.chat(c))
    })
}

fn anthropic_messages(part: Value) -> BoxFuture<'static, Result<(), UpstreamError>> {
    Box::pin(async move {
        let adapter = anthropic();
        let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
        with_call!(CLAUDE, creds, messages_body(part), |c| adapter.messages(c))
    })
}

fn anthropic_count_tokens(part: Value) -> BoxFuture<'static, Result<(), UpstreamError>> {
    Box::pin(async move {
        let adapter = anthropic();
        let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
        with_call!(CLAUDE, creds, count_body(part), |c| adapter.count_tokens(c))
    })
}

fn bedrock() -> BedrockAdapter {
    BedrockAdapter::new(BedrockDeps {
        http: http(),
        global_policy: policy(),
        prices: Arc::new(NoPrices),
        clock: Arc::new(EpochClock),
        ids: Arc::new(Ulids),
        estimate_margin_permille: 0,
    })
    .unwrap()
}

const BEDROCK_CLAUDE: &str = "anthropic.claude-3-5-sonnet-20241022-v2:0";

fn bedrock_invoke(part: Value) -> BoxFuture<'static, Result<(), UpstreamError>> {
    Box::pin(async move {
        let adapter = bedrock();
        let creds = adapter
            .credentials_for(&SecretValue::new("bedrock-api-key"))
            .unwrap();
        with_call!(BEDROCK_CLAUDE, creds, messages_body(part), |c| adapter
            .messages(c))
    })
}

fn bedrock_count_tokens(part: Value) -> BoxFuture<'static, Result<(), UpstreamError>> {
    Box::pin(async move {
        let adapter = bedrock();
        let creds = adapter
            .credentials_for(&SecretValue::new("bedrock-api-key"))
            .unwrap();
        with_call!(BEDROCK_CLAUDE, creds, count_body(part), |c| adapter
            .count_tokens(c))
    })
}

fn vertex() -> VertexAdapter {
    VertexAdapter::new(GoogleDeps {
        http: http(),
        global_policy: policy(),
        prices: Arc::new(NoPrices),
        clock: Arc::new(EpochClock),
        ids: Arc::new(Ulids),
        estimate_margin_permille: 100,
        extra_token_hosts: Vec::new(),
    })
}

fn gcp_token() -> ResolvedCredentials {
    ResolvedCredentials::GcpToken(SecretValue::new("ya29.token"))
}

fn vertex_messages(part: Value) -> BoxFuture<'static, Result<(), UpstreamError>> {
    Box::pin(async move {
        let adapter = vertex();
        with_call!(CLAUDE, gcp_token(), messages_body(part), |c| adapter
            .messages(c))
    })
}

fn vertex_count_tokens(part: Value) -> BoxFuture<'static, Result<(), UpstreamError>> {
    Box::pin(async move {
        let adapter = vertex();
        with_call!(CLAUDE, gcp_token(), count_body(part), |c| adapter
            .count_tokens(c))
    })
}

fn cohere_chat(part: Value) -> BoxFuture<'static, Result<(), UpstreamError>> {
    Box::pin(async move {
        let adapter = CohereAdapter::new(CohereDeps {
            http: http(),
            global_policy: policy(),
            prices: Arc::new(NoPrices),
            clock: Arc::new(EpochClock),
        });
        let creds = adapter.credentials_for(&SecretValue::new(KEY)).unwrap();
        with_call!("command-a-03-2025", creds, chat_body(part), |c| adapter
            .chat(c))
    })
}

fn row_of(name: &'static str, shape: Shape, entry: Entry) -> (&'static str, Shape, Entry) {
    (name, shape, entry)
}

fn table() -> Vec<(&'static str, Shape, Entry)> {
    vec![
        row_of("openai chat", Shape::Chat, openai_chat),
        row_of("openai responses", Shape::Responses, openai_responses),
        row_of("azure_ai chat", Shape::Chat, azure_ai_chat),
        row_of("azure_ai messages", Shape::Messages, azure_ai_messages),
        row_of(
            "azure_ai count_tokens",
            Shape::Messages,
            azure_ai_count_tokens,
        ),
        row_of("anthropic chat", Shape::Chat, anthropic_chat),
        row_of("anthropic messages", Shape::Messages, anthropic_messages),
        row_of(
            "anthropic count_tokens",
            Shape::Messages,
            anthropic_count_tokens,
        ),
        row_of("bedrock invoke", Shape::Messages, bedrock_invoke),
        row_of(
            "bedrock count_tokens",
            Shape::Messages,
            bedrock_count_tokens,
        ),
        row_of("vertex_ai messages", Shape::Messages, vertex_messages),
        row_of(
            "vertex_ai count_tokens",
            Shape::Messages,
            vertex_count_tokens,
        ),
        row_of("cohere chat", Shape::Chat, cohere_chat),
    ]
}

const BAD_URLS: [&str; 5] = [
    "http://169.254.169.254/latest",
    "file:///etc/passwd",
    "gs://bucket/object.png",
    "s3://bucket/object.png",
    "ftp://host/object.png",
];
const FILE_ID: &str = "file_011CNha8iCJcU1wXNR6q4V8w";

fn refused_parts(shape: Shape) -> Vec<Value> {
    match shape {
        Shape::Chat => BAD_URLS
            .iter()
            .map(|url| json!({"type": "image_url", "image_url": {"url": url}}))
            .chain([json!({"type": "file", "file": {"file_id": FILE_ID}})])
            .collect(),
        Shape::Responses => BAD_URLS
            .iter()
            .map(|url| json!({"type": "input_image", "image_url": url}))
            .chain([
                json!({"type": "input_image", "file_id": FILE_ID}),
                json!({"type": "input_file", "file_id": FILE_ID}),
            ])
            .collect(),
        Shape::Messages => BAD_URLS
            .iter()
            .map(|url| json!({"type": "image", "source": {"type": "url", "url": url}}))
            .chain([
                json!({"type": "image", "source": {"type": "file", "file_id": FILE_ID}}),
                json!({"type": "document", "source": {"type": "file", "file_id": FILE_ID}}),
            ])
            .collect(),
    }
}

fn allowed_parts(shape: Shape) -> Vec<Value> {
    match shape {
        Shape::Chat => vec![
            json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}),
            json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}),
        ],
        Shape::Responses => vec![
            json!({"type": "input_image", "image_url": "https://example.com/a.png"}),
            json!({"type": "input_image", "image_url": "data:image/png;base64,AAAA"}),
        ],
        Shape::Messages => vec![
            json!({"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}),
            json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}),
        ],
    }
}

/// An entry that does not gate would let a refused reference through to a later stage, which
/// fails with another class (or sends it); only the gate answers `BadRequest` before sending.
/// An allowed reference is never refused by the gate. Chat on Anthropic, Responses and Bedrock convert
/// or restrict content, so a part they cannot express may be a `BadRequest` of their own; the
/// allowed set is then checked by the entries that forward it unchanged.
#[tokio::test]
async fn every_request_path_that_reaches_an_upstream_gates_client_media() {
    for (name, shape, entry) in table() {
        for part in refused_parts(shape) {
            let err = entry(part.clone())
                .await
                .expect_err(&format!("{name}: {part} must be refused"));
            assert_eq!(err.class, UpstreamErrorClass::BadRequest, "{name}: {part}");
            assert!(!err.sent, "{name}: {part}");
        }
        for part in allowed_parts(shape) {
            let outcome = entry(part.clone()).await;
            let gated = outcome
                .as_ref()
                .is_err_and(|err| err.class == UpstreamErrorClass::BadRequest);
            let converts = name.starts_with("bedrock")
                || name == "anthropic chat"
                || name == "openai responses";
            assert!(
                !gated || converts,
                "{name}: {part} is allowed but was refused"
            );
        }
    }
}
