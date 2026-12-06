//! Task 35: the anthropic adapter (design §7.3.8 #4, D14): the request each protocol sends to
//! `/v1/messages` and `/v1/messages/count_tokens`, the responses and streams it reads, its
//! failure classes and its cost bound.
//!
//! No Anthropic recording exists yet (E-LIVE-1). The upstream is `Upstream`, a local server whose
//! replies these tests write (narrow D2 exception: the adapter's mapping is checked against a
//! real socket, no bytes are claimed to be recorded). Every reply that stands for the API's own
//! bytes is built from the official documentation, checked 2026-11-06, and is labelled
//! "doc example, not recorded" at its constant:
//!   STREAM_*: https://platform.claude.com/docs/en/build-with-claude/streaming
//!   USAGE_CACHE: https://platform.claude.com/docs/en/build-with-claude/prompt-caching
//! The recorded counterparts are `e2e::recorded::anthropic`; recordings replace or confirm these.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::Response;
use futures_util::StreamExt;
use ipnet::IpNet;
use litellm_domain::cost::catalog::{CatalogDocument, CatalogEntry, parse_document};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{CatalogVersionId, DeploymentId, ModelGroupId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint, UnsupportedPolicy};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::{SearchTier, ServerToolKind, Usage, UsageSource};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_providers_anthropic::{
    AnthropicAdapter, AnthropicDeps, BetaPolicy, PARAM_ANTHROPIC_BETA, PARAM_ANTHROPIC_VERSION,
    PARAM_DEFAULT_MAX_TOKENS, PROVIDER_ID,
};
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, ChatProvider, CostBoundProvider, CountTokensProvider, DeploymentView, FrozenBody,
    FrozenRequest, MessagesProvider, Outcome, PriceLookup, Protocol, Provider, ProviderId,
    ResolvedCredentials, StreamItem, UpstreamError,
};
use litellm_protocol::{chat, messages};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;

mod listing;

const MODEL: &str = "claude-sonnet-4-5";

/// doc example, not recorded. Streaming docs, "Basic streaming request" response.
const STREAM_BASIC: &str = r#"event: message_start
data: {"type": "message_start", "message": {"id": "msg_1nZdL29xx5MUA1yADyHTEsnR8uuvGzszyY", "type": "message", "role": "assistant", "content": [], "model": "claude-opus-5-5", "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": 25, "output_tokens": 1}}}

event: content_block_start
data: {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}

event: ping
data: {"type": "ping"}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "!"}}

event: content_block_stop
data: {"type": "content_block_stop", "index": 0}

event: message_delta
data: {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence":null}, "usage": {"output_tokens": 15}}

event: message_stop
data: {"type": "message_stop"}

"#;

/// doc example, not recorded. Streaming docs, "Streaming request with tool use" response, with
/// the run of text deltas shortened to two.
const STREAM_TOOL_USE: &str = r#"event: message_start
data: {"type":"message_start","message":{"id":"msg_014p7gG3wDgGV9EUtLvnow3U","type":"message","role":"assistant","model":"claude-opus-5","stop_sequence":null,"usage":{"input_tokens":472,"output_tokens":2},"content":[],"stop_reason":null}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: ping
data: {"type": "ping"}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Okay"}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":","}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_01T1x1fJ34qAmk2tNTrN7Up6","name":"get_weather","input":{}}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"location\":"}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":" \"San"}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":" Francisc"}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"o,"}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":" CA\"}"}}

event: content_block_stop
data: {"type":"content_block_stop","index":1}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":89}}

event: message_stop
data: {"type":"message_stop"}

"#;

/// doc example, not recorded. Streaming docs, "Streaming request with thinking" response, with
/// the thinking deltas shortened to two; that example carries no `usage` in `message_start` or
/// `message_delta`, so the usage of this stream is an estimate.
const STREAM_THINKING: &str = r#"event: message_start
data: {"type": "message_start", "message": {"id": "msg_01...", "type": "message", "role": "assistant", "content": [], "model": "claude-opus-5-5", "stop_reason": null, "stop_sequence": null}}

event: content_block_start
data: {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "I need to find the GCD of 1071 and 462 using the Euclidean algorithm.\n\n1071 = 2 × 462 + 147"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "\n462 = 3 × 147 + 21"}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "EqQBCgIYAhIM1gbcDa9GJwZA2b3hGgxBdjrkzLoky3dl1pkiMOYds..."}}

event: content_block_stop
data: {"type": "content_block_stop", "index": 0}

event: content_block_start
data: {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "The greatest common divisor of 1071 and 462 is **21**."}}

event: content_block_stop
data: {"type": "content_block_stop", "index": 1}

event: message_delta
data: {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}}

event: message_stop
data: {"type": "message_stop"}

"#;

/// doc example, not recorded. The `message_start` and `message_delta` lines are those of the
/// streaming docs' "Streaming request with web search tool use" response; the text block between
/// them is added to make a stream.
const STREAM_WEB_SEARCH: &str = r#"event: message_start
data: {"type":"message_start","message":{"id":"msg_01G...","type":"message","role":"assistant","model":"claude-opus-5-5","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":2679,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":3}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Found it."}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"input_tokens":10682,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":510,"server_tool_use":{"web_search_requests":1}}}

event: message_stop
data: {"type":"message_stop"}

"#;

/// doc example, not recorded. The `error` event of the streaming docs' "Error events" section,
/// after the first text delta of the basic stream.
const STREAM_OVERLOADED: &str = r#"event: message_start
data: {"type": "message_start", "message": {"id": "msg_1nZdL29xx5MUA1yADyHTEsnR8uuvGzszyY", "type": "message", "role": "assistant", "content": [], "model": "claude-opus-5-5", "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": 25, "output_tokens": 1}}}

event: content_block_delta
data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}}

event: error
data: {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}

"#;

/// doc example, not recorded. The `usage` object of the prompt caching docs' "1-hour cache
/// duration" section inside the message envelope of the streaming docs.
fn message_with_cache_usage() -> String {
    json!({
        "id": "msg_1nZdL29xx5MUA1yADyHTEsnR8uuvGzszyY",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": "Hello!"}],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {
            "input_tokens": 2048,
            "cache_read_input_tokens": 1800,
            "cache_creation_input_tokens": 248,
            "output_tokens": 503,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 148,
                "ephemeral_1h_input_tokens": 100
            }
        }
    })
    .to_string()
}

#[derive(Clone)]
enum Reply {
    Json(u16, String, Vec<(&'static str, &'static str)>),
    Sse(String),
}

fn error_body(kind: &str, message: &str) -> String {
    json!({"type": "error", "error": {"type": kind, "message": message}}).to_string()
}

#[derive(Debug, Clone)]
struct Seen {
    method: String,
    path: String,
    query: Option<String>,
    headers: BTreeMap<String, String>,
    body: Value,
}

#[derive(Default)]
struct Shared {
    requests: Mutex<Vec<Seen>>,
    replies: Mutex<Vec<Reply>>,
}

struct Upstream {
    base: Url,
    shared: Arc<Shared>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for Upstream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn answer(State(shared): State<Arc<Shared>>, req: Request) -> Response {
    let method = req.method().to_string();
    let path = req.uri().path().to_owned();
    let query = req.uri().query().map(str::to_owned);
    let headers = req
        .headers()
        .iter()
        .map(|(name, value)| {
            (
                name.as_str().to_owned(),
                value.to_str().unwrap_or_default().to_owned(),
            )
        })
        .collect();
    let bytes = axum::body::to_bytes(req.into_body(), 8 * 1024 * 1024)
        .await
        .unwrap();
    shared
        .requests
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(Seen {
            method,
            path,
            query,
            headers,
            body: serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        });
    let reply = {
        let mut replies = shared
            .replies
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if replies.len() > 1 {
            replies.remove(0)
        } else {
            replies.first().cloned().unwrap()
        }
    };
    match reply {
        Reply::Json(status, body, extra) => {
            let mut response = Response::new(Body::from(body));
            *response.status_mut() = StatusCode::from_u16(status).unwrap();
            response.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
            for (name, value) in extra {
                response
                    .headers_mut()
                    .insert(name, HeaderValue::from_static(value));
            }
            response
        }
        Reply::Sse(body) => {
            let mut response = Response::new(Body::from(body));
            response.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/event-stream"),
            );
            response
        }
    }
}

async fn upstream(replies: Vec<Reply>) -> Upstream {
    let shared = Arc::new(Shared {
        requests: Mutex::default(),
        replies: Mutex::new(replies),
    });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Router::new()
        .fallback(answer)
        .with_state(Arc::clone(&shared));
    let task = tokio::spawn(async move {
        if let Err(error) = axum::serve(listener, app).await {
            eprintln!("fake anthropic stopped: {error}");
        }
    });
    Upstream {
        base: Url::parse(&format!("http://{addr}")).unwrap(),
        shared,
        task,
    }
}

impl Upstream {
    fn seen(&self) -> Vec<Seen> {
        self.shared
            .requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn only(&self) -> Seen {
        let seen = self.seen();
        assert_eq!(seen.len(), 1, "exactly one request was sent");
        seen.into_iter().next().unwrap()
    }
}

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

fn adapter() -> AnthropicAdapter {
    AnthropicAdapter::new(AnthropicDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: UrlPolicy::with_allowed(vec!["127.0.0.0/8".parse::<IpNet>().unwrap()]),
        prices: Arc::new(RealCatalog),
        clock: Arc::new(FixedClock),
        betas: BetaPolicy::new([
            "web-search-2025-03-05".to_owned(),
            "context-management-2025-06-27".to_owned(),
        ]),
        estimate_margin_permille: 100,
    })
}

fn row(base: &Url, params: DeploymentParams) -> DeploymentRow {
    DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org: None,
        provider: PROVIDER_ID.to_owned(),
        endpoint: Endpoint::Url {
            base_url: base.clone(),
        },
        upstream_model: MODEL.to_owned(),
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

fn params(entries: &[(&str, &str)], policy: UnsupportedPolicy) -> DeploymentParams {
    DeploymentParams {
        unsupported_params: policy,
        provider: entries
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect(),
        ..DeploymentParams::default()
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

struct Target {
    adapter: AnthropicAdapter,
    row: DeploymentRow,
    base: Url,
    credentials: ResolvedCredentials,
    client_headers: litellm_ports::provider::ClientHeaders,
}

impl Target {
    fn new(up: &Upstream) -> Target {
        Target::with(up, DeploymentParams::default())
    }

    fn with(up: &Upstream, params: DeploymentParams) -> Target {
        let adapter = adapter();
        let credentials = adapter
            .credentials_for(&SecretValue::new("sk-ant-api-test".to_owned()))
            .unwrap();
        Target {
            adapter,
            row: row(&up.base, params),
            base: up.base.clone(),
            credentials,
            client_headers: litellm_ports::provider::ClientHeaders::default(),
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

    async fn chat(
        &self,
        body: Value,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        let view = self.view();
        let span = tracing::Span::none();
        self.adapter
            .chat(Call {
                client_headers: self.client_headers.clone(),
                ..call(
                    serde_json::from_value(body).unwrap(),
                    &view,
                    &self.credentials,
                    &span,
                )
            })
            .await
    }

    async fn messages(
        &self,
        body: Value,
    ) -> Result<Outcome<messages::Response, messages::StreamEvent>, UpstreamError> {
        let view = self.view();
        let span = tracing::Span::none();
        self.adapter
            .messages(Call {
                client_headers: self.client_headers.clone(),
                ..call(
                    serde_json::from_value(body).unwrap(),
                    &view,
                    &self.credentials,
                    &span,
                )
            })
            .await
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

fn complete<R, C>(outcome: Result<Outcome<R, C>, UpstreamError>) -> (R, Usage) {
    match outcome {
        Ok(Outcome::Complete(response, usage)) => (response, usage),
        Ok(Outcome::Stream(_)) => panic!("a stream, not a response"),
        Err(error) => panic!("the call failed: {error:?}"),
    }
}

fn failure<R, C>(outcome: Result<Outcome<R, C>, UpstreamError>) -> UpstreamError {
    match outcome {
        Err(error) => error,
        Ok(_) => panic!("the call succeeded"),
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

fn user(text: &str) -> Value {
    json!({ "role": "user", "content": text })
}

fn chat_body(messages: Vec<Value>) -> Value {
    json!({ "model": MODEL, "messages": messages, "max_tokens": 256 })
}

fn ok_message() -> Reply {
    Reply::Json(200, message_with_cache_usage(), Vec::new())
}

fn with(mut body: Value, key: &str, value: Value) -> Value {
    body[key] = value;
    body
}

// ---------------------------------------------------------------------------------------------
// Request direction
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn beta_header_whitelist() {
    let policy = BetaPolicy::new(["b-2".to_owned(), "a-1".to_owned()]);
    assert_eq!(
        policy.header("b-2, evil-3, a-1 ,b-2").unwrap(),
        "a-1,b-2",
        "allowed values only, once each, sorted"
    );
    assert!(policy.header("evil-3, other").is_none());
    assert!(policy.header("").is_none());
    assert!(BetaPolicy::default().header("a-1").is_none());

    let up = upstream(vec![ok_message()]).await;
    let target = Target::with(
        &up,
        params(
            &[(
                PARAM_ANTHROPIC_BETA,
                "web-search-2025-03-05, unlisted-beta, context-management-2025-06-27",
            )],
            UnsupportedPolicy::Reject,
        ),
    );
    complete(target.chat(chat_body(vec![user("hi")])).await);
    assert_eq!(
        up.only().headers.get("anthropic-beta").map(String::as_str),
        Some("context-management-2025-06-27,web-search-2025-03-05")
    );

    let none = upstream(vec![ok_message()]).await;
    let target = Target::with(
        &none,
        params(
            &[(PARAM_ANTHROPIC_BETA, "unlisted-beta")],
            UnsupportedPolicy::Reject,
        ),
    );
    complete(target.chat(chat_body(vec![user("hi")])).await);
    assert!(!none.only().headers.contains_key("anthropic-beta"));
}

#[tokio::test]
async fn messages_native_sends_the_request_as_is() {
    let up = upstream(vec![ok_message()]).await;
    let target = Target::new(&up);
    let signature = "EqQBCgIYAhIM1gbcDa9GJwZA2b3hGgxBdjrkzLoky3dl1pkiMOYds...";
    let request = json!({
        "model": "client-name",
        "max_tokens": 64,
        "system": "be brief",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hmm", "signature": signature},
                {"type": "text", "text": "hello", "cache_control": {"type": "ephemeral", "ttl": "1h"}}
            ]},
            {"role": "user", "content": "again"}
        ],
        "top_k": 5,
        "future_field": {"a": 1}
    });
    complete(target.messages(request).await);
    let seen = up.only();
    assert_eq!(seen.path, "/v1/messages");
    assert_eq!(
        seen.headers.get("x-api-key").map(String::as_str),
        Some("sk-ant-api-test")
    );
    assert_eq!(
        seen.headers.get("anthropic-version").map(String::as_str),
        Some("2023-06-01")
    );
    assert_eq!(
        seen.headers.get("content-type").map(String::as_str),
        Some("application/json")
    );
    assert!(!seen.headers.contains_key("authorization"));
    assert_eq!(
        seen.body["model"], MODEL,
        "the deployment's model, not the client's"
    );
    assert_eq!(seen.body["system"], "be brief");
    assert_eq!(seen.body["top_k"], 5);
    assert_eq!(seen.body["future_field"], json!({"a": 1}));
    let assistant = &seen.body["messages"][1]["content"];
    assert_eq!(assistant[0]["signature"], signature);
    assert_eq!(
        assistant[1]["cache_control"],
        json!({"type": "ephemeral", "ttl": "1h"})
    );
}

#[tokio::test]
async fn base_url_with_v1_suffix_posts_to_one_v1() {
    let up = upstream(vec![ok_message()]).await;
    let mut target = Target::new(&up);
    target.base = up.base.join("v1/").unwrap();
    complete(target.chat(chat_body(vec![user("hi")])).await);
    assert_eq!(up.only().path, "/v1/messages");
}

#[tokio::test]
async fn oauth_token_is_a_bearer_and_a_key_is_x_api_key() {
    let adapter = adapter();
    let key = adapter
        .credentials_for(&SecretValue::new("sk-ant-api03-abc".to_owned()))
        .unwrap();
    let oauth = adapter
        .credentials_for(&SecretValue::new("Bearer sk-ant-oat01-abc".to_owned()))
        .unwrap();
    assert!(matches!(&key, ResolvedCredentials::Header { name, .. } if name == "x-api-key"));
    match oauth {
        ResolvedCredentials::Header { name, value } => {
            assert_eq!(name, "authorization");
            assert_eq!(value.expose(), "Bearer sk-ant-oat01-abc");
        }
        other => panic!("unexpected credentials {other:?}"),
    }
    assert!(
        adapter
            .credentials_for(&SecretValue::new("  ".to_owned()))
            .is_none()
    );
}

#[tokio::test]
async fn chat_native_maps_system_and_tools() {
    let up = upstream(vec![ok_message()]).await;
    let target = Target::new(&up);
    let body = json!({
        "model": MODEL,
        "max_tokens": 128,
        "temperature": 0.5,
        "stop": "END",
        "user": "u-1",
        "messages": [
            {"role": "system", "content": "You are terse."},
            {"role": "developer", "content": [{"type": "text", "text": "No markdown."}]},
            {"role": "user", "content": [
                {"type": "text", "text": "weather?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ]}
        ],
        "tools": [{"type": "function", "function": {
            "name": "get_weather",
            "description": "Get the weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        }}],
        "tool_choice": "required",
        "parallel_tool_calls": false
    });
    complete(target.chat(body).await);
    let sent = up.only().body;
    assert_eq!(
        sent["system"],
        json!([
            {"type": "text", "text": "You are terse."},
            {"type": "text", "text": "No markdown."}
        ])
    );
    assert_eq!(
        sent["messages"],
        json!([{"role": "user", "content": [
            {"type": "text", "text": "weather?"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
        ]}])
    );
    assert_eq!(
        sent["tools"],
        json!([{
            "name": "get_weather",
            "description": "Get the weather",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        }])
    );
    assert_eq!(
        sent["tool_choice"],
        json!({"type": "any", "disable_parallel_tool_use": true})
    );
    assert_eq!(sent["max_tokens"], 128);
    assert_eq!(sent["temperature"], 0.5);
    assert_eq!(sent["stop_sequences"], json!(["END"]));
    assert_eq!(sent["metadata"], json!({"user_id": "u-1"}));
    assert_eq!(sent["model"], MODEL);
}

#[tokio::test]
async fn chat_maps_tool_calls_and_results() {
    let up = upstream(vec![ok_message()]).await;
    let target = Target::new(&up);
    let body = chat_body(vec![
        user("two cities"),
        json!({"role": "assistant", "content": null, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "w", "arguments": "{\"c\":\"A\"}"}},
            {"id": "call:2 odd", "type": "function", "function": {"name": "w", "arguments": ""}}
        ]}),
        json!({"role": "tool", "tool_call_id": "call_1", "content": "sunny"}),
        json!({"role": "tool", "tool_call_id": "call:2 odd", "content": [{"type": "text", "text": "rain"}]}),
        user("thanks"),
    ]);
    complete(target.chat(body).await);
    let sent = up.only().body;
    let messages = sent["messages"].as_array().unwrap();
    assert_eq!(
        messages.len(),
        3,
        "tool results and the next user text are one user turn"
    );
    let calls = &messages[1]["content"];
    assert_eq!(
        calls[0],
        json!({"type": "tool_use", "id": "call_1", "name": "w", "input": {"c": "A"}})
    );
    let renamed = calls[1]["id"].as_str().unwrap().to_owned();
    assert!(renamed.starts_with("toolu_") && renamed != "call:2 odd");
    assert_eq!(calls[1]["input"], json!({}));
    let results = &messages[2]["content"];
    assert_eq!(
        results[0],
        json!({"type": "tool_result", "tool_use_id": "call_1", "content": "sunny"})
    );
    assert_eq!(
        results[1]["tool_use_id"], renamed,
        "the result names the renamed call"
    );
    assert_eq!(
        results[1]["content"],
        json!([{"type": "text", "text": "rain"}])
    );
    assert_eq!(results[2], json!({"type": "text", "text": "thanks"}));
}

#[tokio::test]
async fn chat_maps_thinking_and_cache_control() {
    let up = upstream(vec![ok_message()]).await;
    let target = Target::new(&up);
    let body = json!({
        "model": MODEL,
        "max_tokens": 8192,
        "temperature": 0.2,
        "top_p": 0.9,
        "reasoning_effort": "high",
        "messages": [
            {"role": "system", "content": [
                {"type": "text", "text": "cached system", "cache_control": {"type": "ephemeral", "ttl": "1h"}}
            ]},
            user("q"),
            {"role": "assistant", "content": "a", "thinking_blocks": [
                {"type": "thinking", "thinking": "step", "signature": "SIG=="},
                {"type": "thinking", "thinking": "unsigned"},
                {"type": "redacted_thinking", "data": "REDACTED=="}
            ]},
            user("next")
        ],
        "tools": [{"type": "function", "cache_control": {"type": "ephemeral"},
                   "function": {"name": "t", "parameters": {"type": "object"}}}]
    });
    complete(target.chat(body).await);
    let sent = up.only().body;
    assert_eq!(
        sent["system"][0]["cache_control"],
        json!({"type": "ephemeral", "ttl": "1h"})
    );
    assert_eq!(
        sent["tools"][0]["cache_control"],
        json!({"type": "ephemeral"})
    );
    assert_eq!(
        sent["messages"][1]["content"],
        json!([
            {"type": "thinking", "thinking": "step", "signature": "SIG=="},
            {"type": "redacted_thinking", "data": "REDACTED=="},
            {"type": "text", "text": "a"}
        ]),
        "signed and redacted thinking come back unchanged and first, unsigned thinking is not sent"
    );
    assert_eq!(
        sent["thinking"],
        json!({"type": "enabled", "budget_tokens": 4096})
    );
    assert!(sent.get("temperature").is_none() && sent.get("top_p").is_none());
}

#[tokio::test]
async fn chat_thinking_budget_stays_under_the_cap_and_forced_tools_are_refused() {
    let up = upstream(vec![ok_message()]).await;
    let target = Target::new(&up);
    let small = with(
        with(chat_body(vec![user("q")]), "max_tokens", json!(2000)),
        "reasoning_effort",
        json!("high"),
    );
    complete(target.chat(small).await);
    assert_eq!(up.only().body["thinking"]["budget_tokens"], 1999);

    let too_small = with(
        with(chat_body(vec![user("q")]), "max_tokens", json!(1000)),
        "reasoning_effort",
        json!("low"),
    );
    assert_eq!(
        failure(target.chat(too_small).await).class,
        UpstreamErrorClass::BadRequest
    );

    let forced = json!({
        "model": MODEL, "max_tokens": 4096, "reasoning_effort": "medium",
        "messages": [user("q")], "tool_choice": "required",
        "tools": [{"type": "function", "function": {"name": "t"}}]
    });
    assert_eq!(
        failure(target.chat(forced).await).class,
        UpstreamErrorClass::BadRequest
    );
    assert_eq!(up.seen().len(), 1, "refusals send nothing");
}

#[tokio::test]
async fn chat_max_tokens_is_required_and_defaults_from_the_deployment() {
    let up = upstream(vec![ok_message()]).await;
    let target = Target::new(&up);
    let bare = json!({ "model": MODEL, "messages": [user("q")] });
    let error = failure(target.chat(bare.clone()).await);
    assert_eq!(error.class, UpstreamErrorClass::BadRequest);
    assert!(!error.sent);
    assert!(up.seen().is_empty(), "no cap, nothing sent");

    let defaulted = Target::with(
        &up,
        params(
            &[(PARAM_DEFAULT_MAX_TOKENS, "777")],
            UnsupportedPolicy::Reject,
        ),
    );
    complete(defaulted.chat(bare).await);
    assert_eq!(up.only().body["max_tokens"], 777);

    let both = upstream(vec![ok_message()]).await;
    let defaulted = Target::with(
        &both,
        params(
            &[(PARAM_DEFAULT_MAX_TOKENS, "777")],
            UnsupportedPolicy::Reject,
        ),
    );
    let request = json!({ "model": MODEL, "messages": [user("q")], "max_tokens": 50, "max_completion_tokens": 60 });
    complete(defaulted.chat(request).await);
    assert_eq!(
        both.only().body["max_tokens"],
        60,
        "the request's cap wins, max_completion_tokens first"
    );
}

#[tokio::test]
async fn chat_refuses_what_messages_cannot_express() {
    let up = upstream(vec![ok_message()]).await;
    let target = Target::new(&up);
    let cases = [
        with(chat_body(vec![user("q")]), "n", json!(2)),
        with(chat_body(vec![user("q")]), "seed", json!(7)),
        with(chat_body(vec![user("q")]), "logprobs", json!(true)),
        with(
            chat_body(vec![user("q")]),
            "response_format",
            json!({"type": "json_object"}),
        ),
        with(
            chat_body(vec![user("q")]),
            "tool_choice",
            json!({"type": "allowed_tools"}),
        ),
        chat_body(vec![json!({"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": "AA", "format": "wav"}}
        ]})]),
        chat_body(vec![json!({"role": "assistant", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "f", "arguments": "[1]"}}
        ]})]),
        chat_body(vec![json!({"role": "tool", "content": "x"})]),
    ];
    for case in cases {
        let error = failure(target.chat(case.clone()).await);
        assert_eq!(error.class, UpstreamErrorClass::BadRequest, "{case}");
        assert!(!error.sent);
    }
    assert!(up.seen().is_empty());

    let dropping = Target::with(&up, params(&[], UnsupportedPolicy::Drop));
    complete(
        dropping
            .chat(with(chat_body(vec![user("q")]), "seed", json!(7)))
            .await,
    );
    assert!(
        up.only().body.get("seed").is_none(),
        "drop sends the request without it"
    );
    let n = failure(
        dropping
            .chat(with(chat_body(vec![user("q")]), "n", json!(2)))
            .await,
    );
    assert_eq!(
        n.class,
        UpstreamErrorClass::BadRequest,
        "n is refused under every policy"
    );
}

#[tokio::test]
async fn chat_response_format_json_schema_is_native_structured_output() {
    let up = upstream(vec![ok_message()]).await;
    let target = Target::new(&up);
    let body = with(
        chat_body(vec![user("q")]),
        "response_format",
        json!({"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object"}}}),
    );
    complete(target.chat(body).await);
    assert_eq!(
        up.only().body["output_config"],
        json!({"format": {"type": "json_schema", "schema": {"type": "object"}}})
    );
}

#[tokio::test]
async fn count_tokens_posts_to_the_count_endpoint() {
    let up = upstream(vec![Reply::Json(
        200,
        json!({"input_tokens": 14}).to_string(),
        Vec::new(),
    )])
    .await;
    let target = Target::new(&up);
    let view = target.view();
    let span = tracing::Span::none();
    let request: messages::CountTokensRequest = serde_json::from_value(
        json!({"model": "client", "messages": [user("hello")], "system": "s"}),
    )
    .unwrap();
    let response = target
        .adapter
        .count_tokens(call(request, &view, &target.credentials, &span))
        .await
        .unwrap();
    assert_eq!(response.input_tokens, 14);
    let seen = up.only();
    assert_eq!(seen.path, "/v1/messages/count_tokens");
    assert_eq!(seen.body["model"], MODEL);
    assert!(seen.body.get("max_tokens").is_none());
}

#[tokio::test]
async fn capabilities_declare_messages_chat_and_native_counting() {
    let up = upstream(vec![ok_message()]).await;
    let target = Target::new(&up);
    let caps = target.adapter.capabilities(&target.view());
    assert!(caps.native.contains(Protocol::Messages) && caps.native.contains(Protocol::Chat));
    assert!(!caps.native.contains(Protocol::Embeddings));
    assert!(caps.count_tokens_native && caps.assistant_prefill);
    assert_eq!(
        caps.usage_source.get(&Protocol::Messages),
        Some(&UsageSource::Upstream)
    );
    let zero = target.adapter.proven_zero_statuses(&target.view());
    assert_eq!(
        zero,
        [400, 401, 402, 403, 404, 409, 413, 429]
            .into_iter()
            .collect()
    );
}

// ---------------------------------------------------------------------------------------------
// Response direction (doc examples, not recorded)
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn usage_cache_write_meters_doc_example() {
    let up = upstream(vec![ok_message()]).await;
    let target = Target::new(&up);
    let (_, usage) = complete(
        target
            .messages(json!({
                "model": MODEL, "max_tokens": 8, "messages": [user("hi")]
            }))
            .await,
    );
    assert_eq!(usage.input_uncached, 2048);
    assert_eq!(usage.cache_read, 1800);
    assert_eq!(usage.cache_write_5m, 148);
    assert_eq!(usage.cache_write_1h, 100);
    assert_eq!(usage.output_text, 503);
    assert_eq!(usage.requests, 1);
    assert_eq!(usage.usage_source, UsageSource::Upstream);
}

#[tokio::test]
async fn chat_response_maps_content_usage_and_finish() {
    let up = upstream(vec![Reply::Json(
        200,
        json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [
                {"type": "thinking", "thinking": "step", "signature": "SIG=="},
                {"type": "text", "text": "Let me look."},
                {"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"location": "SF"}}
            ],
            "stop_reason": "tool_use", "stop_sequence": null,
            "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "cache_creation_input_tokens": 3, "output_tokens": 7}
        })
        .to_string(),
        Vec::new(),
    )])
    .await;
    let target = Target::new(&up);
    let (response, usage) = complete(target.chat(chat_body(vec![user("q")])).await);
    let choice = response.choices.first().unwrap();
    assert_eq!(
        choice.finish_reason.value().map(String::as_str),
        Some("tool_calls")
    );
    assert_eq!(
        choice.message.content.value().map(String::as_str),
        Some("Let me look.")
    );
    assert_eq!(choice.message.reasoning_content.as_deref(), Some("step"));
    let call = choice.message.tool_calls.as_ref().unwrap().first().unwrap();
    assert_eq!(
        (call.id.as_str(), call.function.name.as_str()),
        ("toolu_01", "get_weather")
    );
    assert_eq!(
        serde_json::from_str::<Value>(&call.function.arguments).unwrap(),
        json!({"location": "SF"})
    );
    let wire = response.usage.value().unwrap();
    assert_eq!(
        wire.prompt_tokens,
        Some(18),
        "input plus cache read plus cache write"
    );
    assert_eq!(wire.completion_tokens, Some(7));
    assert_eq!(wire.total_tokens, Some(25));
    assert_eq!(
        wire.prompt_tokens_details.as_ref().unwrap().cached_tokens,
        Some(5)
    );
    assert_eq!(
        (usage.input_uncached, usage.cache_read, usage.cache_write_5m),
        (10, 5, 3)
    );
    let signed = serde_json::to_value(choice.message.thinking_blocks.as_ref().unwrap()).unwrap();
    assert_eq!(signed[0]["signature"], "SIG==");
}

fn event_types(items: &[Result<StreamItem<messages::StreamEvent>, UpstreamError>]) -> Vec<String> {
    items
        .iter()
        .map(|item| match item {
            Ok(StreamItem::Event(event)) => serde_json::to_value(event).unwrap()["type"]
                .as_str()
                .unwrap()
                .to_owned(),
            Ok(StreamItem::Usage(_)) => "usage".to_owned(),
            Err(_) => "error".to_owned(),
        })
        .collect()
}

fn stream_request() -> Value {
    json!({ "model": MODEL, "max_tokens": 64, "messages": [user("hi")], "stream": true })
}

#[tokio::test]
async fn stream_messages_events_in_order_then_cumulative_usage() {
    let up = upstream(vec![Reply::Sse(STREAM_BASIC.to_owned())]).await;
    let target = Target::new(&up);
    let items = items(target.messages(stream_request()).await).await;
    assert_eq!(
        event_types(&items),
        [
            "message_start",
            "content_block_start",
            "ping",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
            "usage"
        ]
    );
    let Some(Ok(StreamItem::Usage(usage))) = items.last() else {
        panic!("usage is last");
    };
    assert_eq!(
        (usage.input_uncached, usage.output_text),
        (25, 15),
        "message_delta's count replaces message_start's"
    );
    assert_eq!(
        up.only().headers.get("accept").map(String::as_str),
        Some("text/event-stream")
    );
}

#[tokio::test]
async fn stream_events_after_message_stop_are_never_read() {
    let tail = format!(
        "{STREAM_BASIC}event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"late\"}}}}\n\n"
    );
    let up = upstream(vec![Reply::Sse(tail)]).await;
    let target = Target::new(&up);
    let types = event_types(&items(target.messages(stream_request()).await).await);
    assert_eq!(types.iter().filter(|t| *t == "message_stop").count(), 1);
    assert_eq!(types.last().map(String::as_str), Some("usage"));
    assert_eq!(types.len(), 9);
}

#[tokio::test]
async fn stream_order_violations_end_in_a_failure() {
    let before_start = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"x\"}}\n\n";
    let up = upstream(vec![Reply::Sse(before_start.to_owned())]).await;
    let got = items(Target::new(&up).messages(stream_request()).await).await;
    let Some(Err(error)) = got.last() else {
        panic!("a delta before message_start is a failure");
    };
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Server, true)
    );
    assert_eq!(got.len(), 1);

    let twice = STREAM_BASIC.replace(
        "event: ping",
        &format!(
            "event: message_start\ndata: {}\n\nevent: ping",
            STREAM_BASIC
                .lines()
                .nth(1)
                .unwrap()
                .trim_start_matches("data: ")
        ),
    );
    let up = upstream(vec![Reply::Sse(twice)]).await;
    let got = items(Target::new(&up).messages(stream_request()).await).await;
    assert!(matches!(got.last(), Some(Err(error)) if error.class == UpstreamErrorClass::Server));

    let cut = STREAM_BASIC
        .split("event: message_stop")
        .next()
        .unwrap()
        .to_owned();
    let up = upstream(vec![Reply::Sse(cut)]).await;
    let got = items(Target::new(&up).messages(stream_request()).await).await;
    let Some(Err(error)) = got.last() else {
        panic!("a stream that ends without message_stop is a failure");
    };
    assert_eq!(
        (error.class, error.sent),
        (UpstreamErrorClass::Connection, true)
    );
    assert!(!event_types(&got).contains(&"usage".to_owned()));
}

#[tokio::test]
async fn stream_error_event_is_an_overloaded_failure() {
    let up = upstream(vec![Reply::Sse(STREAM_OVERLOADED.to_owned())]).await;
    let got = items(Target::new(&up).messages(stream_request()).await).await;
    assert_eq!(
        event_types(&got),
        ["message_start", "content_block_delta", "error"]
    );
    let Some(Err(error)) = got.last() else {
        panic!("the error event ends the stream");
    };
    assert_eq!(error.class, UpstreamErrorClass::Overloaded);
    assert_eq!(error.provider_code.as_deref(), Some("overloaded_error"));
    assert!(error.sent);
}

#[tokio::test]
async fn stream_web_search_usage_counts_the_searches() {
    let up = upstream(vec![Reply::Sse(STREAM_WEB_SEARCH.to_owned())]).await;
    let got = items(Target::new(&up).messages(stream_request()).await).await;
    let Some(Ok(StreamItem::Usage(usage))) = got.last() else {
        panic!("usage is last");
    };
    assert_eq!((usage.input_uncached, usage.output_text), (10682, 510));
    assert_eq!(
        usage.server_tool_calls.get(&ServerToolKind::WebSearch {
            tier: SearchTier::Medium
        }),
        Some(&1)
    );
}

#[tokio::test]
async fn stream_without_usage_settles_on_an_estimate() {
    let up = upstream(vec![Reply::Sse(STREAM_THINKING.to_owned())]).await;
    let got = items(Target::new(&up).messages(stream_request()).await).await;
    let Some(Ok(StreamItem::Usage(usage))) = got.last() else {
        panic!("usage is last");
    };
    assert_eq!(usage.usage_source, UsageSource::Estimated);
}

#[tokio::test]
async fn stream_chat_tool_use_chunks() {
    let up = upstream(vec![Reply::Sse(STREAM_TOOL_USE.to_owned())]).await;
    let got = items(
        Target::new(&up)
            .chat(with(chat_body(vec![user("q")]), "stream", json!(true)))
            .await,
    )
    .await;
    let chunks: Vec<&chat::Chunk> = got
        .iter()
        .filter_map(|item| match item {
            Ok(StreamItem::Event(chunk)) => Some(chunk),
            _ => None,
        })
        .collect();
    let first = chunks.first().unwrap();
    assert_eq!(
        first.choices[0].delta.role.value().map(String::as_str),
        Some("assistant")
    );
    assert_eq!(first.id.as_deref(), Some("msg_014p7gG3wDgGV9EUtLvnow3U"));
    let text: String = chunks
        .iter()
        .filter_map(|c| c.choices[0].delta.content.value().cloned())
        .collect();
    assert_eq!(text, "Okay,");
    let calls: Vec<&chat::ToolCallDelta> = chunks
        .iter()
        .flat_map(|c| c.choices[0].delta.tool_calls.iter().flatten())
        .collect();
    let opening = calls.first().unwrap();
    assert_eq!(opening.index, 0);
    assert_eq!(
        opening.id.as_deref(),
        Some("toolu_01T1x1fJ34qAmk2tNTrN7Up6")
    );
    assert_eq!(
        opening.function.as_ref().unwrap().name.as_deref(),
        Some("get_weather")
    );
    assert!(calls.iter().skip(1).all(|c| c.id.is_none() && c.index == 0));
    let arguments: String = calls
        .iter()
        .filter_map(|c| c.function.as_ref()?.arguments.clone())
        .collect();
    assert_eq!(
        serde_json::from_str::<Value>(&arguments).unwrap(),
        json!({"location": "San Francisco, CA"})
    );
    let last = chunks.last().unwrap();
    assert_eq!(
        last.choices[0].finish_reason.value().map(String::as_str),
        Some("tool_calls")
    );
    let Some(Ok(StreamItem::Usage(usage))) = got.last() else {
        panic!("usage is last");
    };
    assert_eq!((usage.input_uncached, usage.output_text), (472, 89));
}

#[tokio::test]
async fn stream_chat_thinking_chunks_keep_the_signature() {
    let up = upstream(vec![Reply::Sse(STREAM_THINKING.to_owned())]).await;
    let got = items(
        Target::new(&up)
            .chat(with(chat_body(vec![user("q")]), "stream", json!(true)))
            .await,
    )
    .await;
    let deltas: Vec<&chat::Delta> = got
        .iter()
        .filter_map(|item| match item {
            Ok(StreamItem::Event(chunk)) => chunk.choices.first().map(|c| &c.delta),
            _ => None,
        })
        .collect();
    let reasoning: String = deltas
        .iter()
        .filter_map(|d| d.reasoning_content.clone())
        .collect();
    assert!(
        reasoning.starts_with("I need to find the GCD")
            && reasoning.ends_with("462 = 3 × 147 + 21")
    );
    let signatures: Vec<Value> = deltas
        .iter()
        .filter_map(|d| d.thinking_blocks.as_ref())
        .map(|blocks| serde_json::to_value(blocks).unwrap())
        .collect();
    assert_eq!(
        signatures[0][0]["signature"],
        "EqQBCgIYAhIM1gbcDa9GJwZA2b3hGgxBdjrkzLoky3dl1pkiMOYds..."
    );
    let text: String = deltas
        .iter()
        .filter_map(|d| d.content.value().cloned())
        .collect();
    assert_eq!(
        text,
        "The greatest common divisor of 1071 and 462 is **21**."
    );
}

// ---------------------------------------------------------------------------------------------
// Failures
// ---------------------------------------------------------------------------------------------

#[tokio::test]
async fn error_statuses_are_classified() {
    type StatusCase = (
        u16,
        String,
        Vec<(&'static str, &'static str)>,
        UpstreamErrorClass,
        Option<&'static str>,
    );
    let cases: [StatusCase; 8] = [
        (
            401,
            error_body("authentication_error", "invalid x-api-key"),
            vec![],
            UpstreamErrorClass::Auth,
            Some("authentication_error"),
        ),
        (
            400,
            error_body(
                "invalid_request_error",
                "prompt is too long: 250000 tokens > 200000 maximum",
            ),
            vec![],
            UpstreamErrorClass::ContextWindow,
            Some("invalid_request_error"),
        ),
        (
            400,
            error_body("invalid_request_error", "max_tokens: Field required"),
            vec![],
            UpstreamErrorClass::BadRequest,
            Some("invalid_request_error"),
        ),
        (
            404,
            error_body("not_found_error", "model: nope"),
            vec![],
            UpstreamErrorClass::NotFound,
            Some("not_found_error"),
        ),
        (
            429,
            error_body("rate_limit_error", "slow down"),
            vec![("retry-after", "7")],
            UpstreamErrorClass::RateLimited,
            Some("rate_limit_error"),
        ),
        (
            529,
            error_body("overloaded_error", "Overloaded"),
            vec![],
            UpstreamErrorClass::Overloaded,
            Some("overloaded_error"),
        ),
        (
            500,
            error_body("api_error", "oops"),
            vec![],
            UpstreamErrorClass::Server,
            Some("api_error"),
        ),
        (
            502,
            "<html>bad gateway</html>".to_owned(),
            vec![],
            UpstreamErrorClass::Server,
            None,
        ),
    ];
    for (status, body, extra, class, code) in cases {
        let up = upstream(vec![Reply::Json(status, body, extra.clone())]).await;
        let error = failure(
            Target::new(&up)
                .messages(json!({
                    "model": MODEL, "max_tokens": 8, "messages": [user("hi")]
                }))
                .await,
        );
        assert_eq!(error.class, class, "status {status}");
        assert_eq!(error.status, Some(status));
        assert_eq!(error.provider_code.as_deref(), code);
        assert!(error.sent);
        if status == 429 {
            assert_eq!(error.retry_after, Some(Duration::from_secs(7)));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The cost bound
// ---------------------------------------------------------------------------------------------

fn price() -> PriceVersion {
    PriceVersion {
        catalog: CatalogVersionId::new(Ulid::new()),
        overrides: OverridesRevision(1),
    }
}

fn frozen_messages(extra: Value, input_tokens: Option<u64>) -> FrozenRequest {
    let mut body = json!({"model": MODEL, "max_tokens": 1000, "messages": [user("hi")]});
    if let (Value::Object(target), Value::Object(more)) = (&mut body, extra) {
        target.extend(more);
    }
    FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Messages(serde_json::from_value(body).unwrap()),
        raw: bytes::Bytes::new(),
        input_tokens,
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    }
}

fn bound_of(
    target: &Target,
    request: &FrozenRequest,
) -> Result<litellm_domain::money::Money, litellm_domain::cost::bound::Unboundable> {
    target
        .adapter
        .bound(&target.view(), request, &price())
        .map(|bound| bound.amount)
}

#[tokio::test]
async fn cost_bound_counts_with_a_margin_else_uses_the_window() {
    let up = upstream(vec![ok_message()]).await;
    let target = Target::new(&up);
    let window = bound_of(&target, &frozen_messages(json!({}), None)).unwrap();
    let counted = bound_of(&target, &frozen_messages(json!({}), Some(1000))).unwrap();
    let doubled = bound_of(&target, &frozen_messages(json!({}), Some(2000))).unwrap();
    assert!(
        counted < window,
        "a count is tighter than the context window"
    );
    assert!(counted < doubled);

    let remote = json!({"messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}
    ]}]});
    let url_image = bound_of(&target, &frozen_messages(remote, Some(1000))).unwrap();
    assert_eq!(
        url_image, window,
        "input count_tokens cannot read falls back to the window"
    );

    let inline = json!({"messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    ]}]});
    assert_eq!(
        bound_of(&target, &frozen_messages(inline, Some(1000))).unwrap(),
        counted
    );
}

#[tokio::test]
async fn cost_bound_output_is_the_cap_the_call_sends() {
    let up = upstream(vec![ok_message()]).await;
    let target = Target::new(&up);
    let small = bound_of(
        &target,
        &frozen_messages(json!({"max_tokens": 100}), Some(500)),
    )
    .unwrap();
    let large = bound_of(
        &target,
        &frozen_messages(json!({"max_tokens": 5000}), Some(500)),
    )
    .unwrap();
    assert!(small < large);

    let chat_request = |body: Value| FrozenRequest {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        body: FrozenBody::Chat(serde_json::from_value(body).unwrap()),
        raw: bytes::Bytes::new(),
        input_tokens: Some(500),
        n: 1,
        has_images: false,
        image_count: 0,
        tool_schema_bytes: 0,
        streaming: false,
    };
    let bare = json!({"model": MODEL, "messages": [user("q")]});
    let capped = with(bare.clone(), "max_tokens", json!(100));
    assert_eq!(bound_of(&target, &chat_request(capped)).unwrap(), small);
    let defaulted = Target::with(
        &up,
        params(
            &[(PARAM_DEFAULT_MAX_TOKENS, "100")],
            UnsupportedPolicy::Reject,
        ),
    );
    assert_eq!(bound_of(&defaulted, &chat_request(bare)).unwrap(), small);
}

#[tokio::test]
async fn cost_bound_refuses_what_it_cannot_price() {
    let up = upstream(vec![ok_message()]).await;
    let target = Target::new(&up);
    let cases = [
        json!({"tools": [{"type": "web_search_20250305", "name": "web_search"}]}),
        json!({"mcp_servers": [{"type": "url", "url": "https://example.com/mcp", "name": "m"}]}),
        json!({"container": "container_1"}),
        json!({"speed": "fast"}),
    ];
    for extra in cases {
        let error = bound_of(&target, &frozen_messages(extra.clone(), Some(100))).unwrap_err();
        assert!(
            error.unit == "server_tool_calls" || error.unit == "speed",
            "{extra}: {error}"
        );
    }
    // User ruling 2026-12-06: the unpriced speed tier is a missing price, refused under every
    // scope, and it decides a request that also declares a server tool; the tool features alone
    // are unbounded counts, refused under a hard budget only.
    for extra in [
        json!({"speed": "fast"}),
        json!({"speed": "fast", "tools": [{"type": "web_search_20250305", "name": "web_search"}]}),
    ] {
        let error = bound_of(&target, &frozen_messages(extra.clone(), Some(100))).unwrap_err();
        assert_eq!(
            (error.unit, error.reason),
            ("speed", "price_missing"),
            "{extra}"
        );
        assert!(error.refused_under_every_scope(), "{extra}");
    }
    let tool = json!({"tools": [{"type": "web_search_20250305", "name": "web_search"}]});
    let error = bound_of(&target, &frozen_messages(tool, Some(100))).unwrap_err();
    assert!(!error.refused_under_every_scope(), "{error}");
    let custom = json!({"tools": [{"name": "t", "input_schema": {"type": "object"}}]});
    bound_of(&target, &frozen_messages(custom, Some(100))).unwrap();
    bound_of(
        &target,
        &frozen_messages(json!({"speed": "standard"}), Some(100)),
    )
    .unwrap();
}

#[tokio::test]
async fn a_clients_betas_pass_only_when_the_deployment_forwards_the_header_and_the_policy_allows() {
    let client_headers = litellm_ports::provider::ClientHeaders {
        api_version: None,
        anthropic_beta: Some("web-search-2025-03-05, evil-beta".to_owned()),
    };
    let body = || json!({"model": MODEL, "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]});

    let forwarding = DeploymentParams {
        forward_headers: ["anthropic-beta".to_owned()].into(),
        ..params(
            &[(PARAM_ANTHROPIC_BETA, "context-management-2025-06-27")],
            UnsupportedPolicy::Reject,
        )
    };
    let up = upstream(vec![ok_message()]).await;
    let mut target = Target::with(&up, forwarding);
    target.client_headers = client_headers.clone();
    complete(target.messages(body()).await);
    assert_eq!(
        up.only().headers.get("anthropic-beta").map(String::as_str),
        Some("context-management-2025-06-27,web-search-2025-03-05"),
        "the client's allowed beta joins the deployment's, the unlisted one is dropped"
    );

    let silent = upstream(vec![ok_message()]).await;
    let mut target = Target::with(
        &silent,
        params(
            &[(PARAM_ANTHROPIC_BETA, "context-management-2025-06-27")],
            UnsupportedPolicy::Reject,
        ),
    );
    target.client_headers = client_headers;
    complete(target.messages(body()).await);
    assert_eq!(
        silent
            .only()
            .headers
            .get("anthropic-beta")
            .map(String::as_str),
        Some("context-management-2025-06-27"),
        "a deployment that does not forward the header ignores the client's betas"
    );
}

// ---------------------------------------------------------------------------------------------
// The deployment's `anthropic-version`
// ---------------------------------------------------------------------------------------------

fn minimal_messages() -> Value {
    json!({"model": MODEL, "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]})
}

#[tokio::test]
async fn a_deployment_sends_its_own_anthropic_version() {
    let up = upstream(vec![ok_message()]).await;
    let target = Target::with(
        &up,
        params(
            &[(PARAM_ANTHROPIC_VERSION, "2026-10-21")],
            UnsupportedPolicy::Reject,
        ),
    );
    complete(target.messages(minimal_messages()).await);
    assert_eq!(
        up.only()
            .headers
            .get("anthropic-version")
            .map(String::as_str),
        Some("2026-10-21")
    );
}

#[tokio::test]
async fn a_client_cannot_choose_the_anthropic_version() {
    let up = upstream(vec![ok_message()]).await;
    let mut target = Target::with(
        &up,
        DeploymentParams {
            forward_headers: ["anthropic-version".to_owned()].into(),
            ..DeploymentParams::default()
        },
    );
    target.client_headers = litellm_ports::provider::ClientHeaders {
        api_version: Some("2026-10-21".to_owned()),
        anthropic_beta: None,
    };
    complete(target.messages(minimal_messages()).await);
    assert_eq!(
        up.only()
            .headers
            .get("anthropic-version")
            .map(String::as_str),
        Some("2023-06-01"),
        "neither the client's api version nor a forward_headers entry reaches the header"
    );
}

#[tokio::test]
async fn an_anthropic_version_that_is_not_a_date_is_refused_before_anything_is_sent() {
    for bad in [
        "latest",
        "2026-10-2",
        "2026-13-01",
        "2026-10-32",
        "2026/10/21",
        "2026-10-21\r\nx-api-key: stolen",
        "",
    ] {
        let up = upstream(vec![ok_message()]).await;
        let target = Target::with(
            &up,
            params(&[(PARAM_ANTHROPIC_VERSION, bad)], UnsupportedPolicy::Reject),
        );
        let error = failure(target.messages(minimal_messages()).await);
        assert_eq!(error.class, UpstreamErrorClass::Server, "{bad:?}");
        assert!(!error.sent, "{bad:?}");
        assert!(
            up.seen().is_empty(),
            "{bad:?}: nothing reached the upstream"
        );
    }
}

#[tokio::test]
async fn sampling_params_are_unsupported_from_the_version_that_removed_them() {
    let up = upstream(vec![ok_message()]).await;
    let sampling = ["temperature", "top_p", "top_k"];
    for (version, removed) in [
        (None, false),
        (Some("2023-06-01"), false),
        (Some("2026-10-20"), false),
        (Some("2026-10-21"), true),
        (Some("2027-01-01"), true),
    ] {
        for protocol in [None, Some("chat")] {
            let entries: Vec<(&str, &str)> = version
                .map(|version| (PARAM_ANTHROPIC_VERSION, version))
                .into_iter()
                .collect();
            let mut target = Target::with(&up, params(&entries, UnsupportedPolicy::Drop));
            target.row.protocol = protocol.map(str::to_owned);
            let matrix = target.adapter.capabilities(&target.view()).params;
            let label = format!("{version:?} {protocol:?}");
            let dropped = matrix
                .check(&sampling, UnsupportedPolicy::Drop)
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            assert_eq!(dropped.is_empty(), !removed, "{label}");
            assert_eq!(
                matrix.check(&sampling, UnsupportedPolicy::Reject).is_err(),
                removed,
                "{label}: reject refuses before the call"
            );
            assert!(matrix.supported.contains("max_tokens"), "{label}");
        }
    }
}

/// Places betas by the embedded beta header catalog, as the gateway's snapshot does.
#[derive(Debug)]
struct EmbeddedPlacements(litellm_domain::catalog::beta_headers::Catalog);

impl litellm_ports::provider::BetaPlacements for EmbeddedPlacements {
    fn placement(
        &self,
        provider: &str,
        beta: &str,
    ) -> litellm_domain::catalog::beta_headers::Placement {
        litellm_domain::catalog::beta_headers::resolve(&self.0, provider, beta)
    }

    fn placed(&self, provider: &str, beta: &str) -> litellm_domain::catalog::beta_headers::Placed {
        litellm_domain::catalog::beta_headers::place(&self.0, provider, beta)
    }
}

#[tokio::test]
async fn beta_catalog_narrows_the_allowlist_and_never_widens_it() {
    let catalog = litellm_domain::catalog::beta_headers::parse(
        litellm_infra_catalog::embedded::EMBEDDED_BETA_HEADERS,
    )
    .unwrap();
    // `bash_20241022` is null for anthropic in the catalog; `not-in-the-catalog` is not listed.
    let policy = BetaPolicy::new([
        "computer-use-2025-01-24".to_owned(),
        "bash_20241022".to_owned(),
        "not-in-the-catalog".to_owned(),
    ])
    .with_catalog(Arc::new(EmbeddedPlacements(catalog)));
    assert_eq!(
        policy
            .header("computer-use-2025-01-24, bash_20241022, not-in-the-catalog")
            .unwrap(),
        "computer-use-2025-01-24",
        "what the catalog strips is not sent although the allowlist names it"
    );
    assert!(
        policy.header("advisor-tool-2026-03-01").is_none(),
        "what the allowlist does not name is not sent although the catalog accepts it"
    );
    assert!(policy.header("bash_20241022").is_none());
}

#[tokio::test]
async fn beta_catalog_rename_is_what_the_provider_is_sent() {
    #[derive(Debug)]
    struct Renaming;
    impl litellm_ports::provider::BetaPlacements for Renaming {
        fn placement(
            &self,
            _: &str,
            beta: &str,
        ) -> litellm_domain::catalog::beta_headers::Placement {
            use litellm_domain::catalog::beta_headers::Placement;
            match beta {
                "old-1" => Placement::Mapped("new-1".to_owned()),
                "body-1" => Placement::Body,
                _ => Placement::Strip,
            }
        }

        fn placed(&self, _: &str, _: &str) -> litellm_domain::catalog::beta_headers::Placed {
            litellm_domain::catalog::beta_headers::Placed::default()
        }
    }
    let policy = BetaPolicy::new(["old-1".to_owned(), "body-1".to_owned(), "other".to_owned()])
        .with_catalog(Arc::new(Renaming));
    assert_eq!(
        policy.header("old-1, body-1, other").unwrap(),
        "body-1,new-1"
    );
}

/// The embedded beta header catalog as the placements the hosted-Claude adapters take.
pub(super) fn embedded_placements() -> Arc<dyn litellm_ports::provider::BetaPlacements> {
    let catalog = litellm_domain::catalog::beta_headers::parse(
        litellm_infra_catalog::embedded::EMBEDDED_BETA_HEADERS,
    )
    .unwrap();
    Arc::new(EmbeddedPlacements(catalog))
}
