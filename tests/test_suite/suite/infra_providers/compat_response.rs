//! Task 39: the response side of the six compat hooks (mistral, deepseek, xai, groq, fireworks_ai,
//! together_ai) and the price catalog pin of the built-in specs (D28). Upstream answers come from
//! `DocServer`, a local server that returns the fixed bodies below. Each body names its source.
//! "doc example, not recorded" means the shape and numbers follow the official page named at the
//! constant, read on 2026-11-06. "reference behaviour, not recorded" means the provider's page does
//! not show the case and the body follows the behaviour of the reference implementation
//! (`litellm/llms/<provider>/`). Recordings replace both in `e2e::recorded::compat`.

use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body as AxumBody;
use axum::extract::Request;
use axum::http::{Response, header};
use futures_util::StreamExt;
use http::HeaderMap;
use ipnet::IpNet;
use litellm_domain::cost::catalog::CatalogEntry;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::{ServiceTier, Usage, UsageSource};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_providers_compat::BUILTIN_SPECS;
use litellm_infra_providers_compat::adapter::{CompatAdapter, CompatDeps};
use litellm_infra_providers_compat::quirks::{
    CompatQuirks, QuirkCx, QuirkError, QuirkRegistry, UpstreamChunk, UpstreamResponse, UsageExtras,
    builtin_registry,
};
use litellm_infra_providers_compat::spec::{KnownIds, ProviderSpec};
use litellm_infra_providers_compat::validate::{SpecSet, validate};
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, ChatProvider, DeploymentView, EmbeddingsProvider, Outcome, PriceLookup, Protocol,
    ProtocolSet, ProviderId, ResolvedCredentials, ResponsesProvider, StreamItem, UpstreamError,
};
use litellm_protocol::{chat, completions, embeddings, responses};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json, value::RawValue};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;

const KEY: &str = "test-key";
const TOKENIZERS: [&str; 2] = litellm_infra_providers_openai::adapter::TOKENIZERS;
const INTERNAL_HOST: &str = "gpu-node-17.internal.example";

struct NoPrices;

impl PriceLookup for NoPrices {
    fn model(&self, _: &PriceVersion, _: &ProviderId, _: &str) -> Option<Arc<CatalogEntry>> {
        None
    }
}

struct FixedClock;

impl Clock for FixedClock {
    fn now(&self) -> jiff::Timestamp {
        "2026-11-06T02:00:00Z".parse().unwrap()
    }
}

fn specs() -> &'static SpecSet {
    static SET: OnceLock<SpecSet> = OnceLock::new();
    SET.get_or_init(|| {
        SpecSet::builtin(&TOKENIZERS, &litellm_infra_providers_openai::QUIRKS).unwrap()
    })
}

fn adapter(id: &str) -> CompatAdapter {
    let net: IpNet = "127.0.0.0/8".parse().unwrap();
    let deps = CompatDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: UrlPolicy::with_allowed(vec![net]),
        quirks: builtin_registry(),
        prices: Arc::new(NoPrices),
        clock: Arc::new(FixedClock),
        estimate_margin_permille: 100,
        ids: Arc::new(litellm_app::UlidGen),
    };
    CompatAdapter::new(deps, Arc::clone(specs().get(id).unwrap())).unwrap()
}

fn row(provider: &str, base_url: &str, model: &str) -> DeploymentRow {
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

struct Seen {
    body: Value,
}

/// A local upstream that records the request bodies and answers every request with one fixed
/// status and body.
struct DocServer {
    addr: SocketAddr,
    seen: Arc<Mutex<Vec<Seen>>>,
    task: tokio::task::JoinHandle<()>,
}

impl DocServer {
    async fn start(status: u16, content_type: &'static str, body: String) -> DocServer {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let app = Router::new().fallback(move |req: Request| {
            let log = Arc::clone(&log);
            let body = body.clone();
            async move {
                let bytes = axum::body::to_bytes(req.into_body(), usize::MAX)
                    .await
                    .unwrap();
                log.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(Seen {
                        body: serde_json::from_slice(&bytes).unwrap_or(Value::Null),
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

    async fn json(status: u16, body: &Value) -> DocServer {
        DocServer::start(status, "application/json", body.to_string()).await
    }

    async fn sse(frames: &[Value]) -> DocServer {
        let mut body: String = frames.iter().map(|f| format!("data: {f}\n\n")).collect();
        body.push_str("data: [DONE]\n\n");
        DocServer::start(200, "text/event-stream", body).await
    }

    fn base(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn requests(&self) -> Vec<Value> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|s| s.body.clone())
            .collect()
    }
}

impl Drop for DocServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

fn credentials(adapter: &CompatAdapter) -> ResolvedCredentials {
    adapter
        .credentials_for(None, &SecretValue::new(KEY))
        .unwrap()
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
        request_budget: Instant::now() + Duration::from_secs(30),
        cancel: CancellationToken::new(),
        span,
        attempt_index: 0,
        session_id: None,
        client_headers: litellm_ports::provider::ClientHeaders::default(),
    }
}

fn chat_request(model: &str, extra: Value) -> chat::Request {
    let mut body = json!({"model": model, "messages": [{"role": "user", "content": "hi"}]});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().cloned().unwrap_or_default());
    serde_json::from_value(body).unwrap()
}

type ChatOutcome = Result<Outcome<chat::Response, chat::Chunk>, UpstreamError>;

async fn chat_outcome(provider: &str, server: &DocServer, req: chat::Request) -> ChatOutcome {
    chat_with(&adapter(provider), provider, server, req).await
}

async fn chat_with(
    adapter: &CompatAdapter,
    provider: &str,
    server: &DocServer,
    req: chat::Request,
) -> ChatOutcome {
    let row = row(provider, &server.base(), &req.model);
    let base = Url::parse(&server.base()).unwrap();
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let creds = credentials(adapter);
    let span = tracing::Span::none();
    adapter.chat(call(req, &view, &creds, &span)).await
}

async fn complete(provider: &str, server: &DocServer, req: chat::Request) -> (Value, Usage) {
    match chat_outcome(provider, server, req).await.unwrap() {
        Outcome::Complete(resp, usage) => (serde_json::to_value(resp).unwrap(), usage),
        Outcome::Stream(_) => panic!("a stream"),
    }
}

async fn streamed(
    provider: &str,
    server: &DocServer,
    req: chat::Request,
) -> (Vec<Value>, Option<Usage>) {
    let Outcome::Stream(mut stream) = chat_outcome(provider, server, req).await.unwrap() else {
        panic!("not a stream")
    };
    let mut chunks = Vec::new();
    let mut usage = None;
    while let Some(item) = stream.next().await {
        match item.unwrap() {
            StreamItem::Event(chunk) => chunks.push(serde_json::to_value(chunk).unwrap()),
            StreamItem::Usage(u) => usage = Some(u),
        }
    }
    (chunks, usage)
}

fn completion(message: Value, finish: Value, usage: Value, extra: Value) -> Value {
    let mut body = json!({
        "id": "chatcmpl-1", "object": "chat.completion", "created": 1_793_084_842_u64,
        "model": "m",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": usage
    });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().cloned().unwrap_or_default());
    body
}

fn chunk_frame(delta: Value, finish: Value, extra: Value) -> Value {
    let mut frame = json!({
        "id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1_793_084_842_u64,
        "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]
    });
    frame
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().cloned().unwrap_or_default());
    frame
}

fn plain_usage() -> Value {
    json!({"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30})
}

fn hook_cx<'a>(spec: &'a litellm_infra_providers_compat::spec::ValidatedSpec) -> QuirkCx<'a> {
    QuirkCx {
        spec,
        protocol: Protocol::Chat,
        model: "m",
        flags: litellm_ports::provider::ModelFlags::default(),
    }
}

fn chat_response(body: Value) -> chat::Response {
    serde_json::from_value(body).unwrap()
}

fn rewritten(id: &str, resp: chat::Response) -> Value {
    let spec = specs().get(id).unwrap();
    let hook = builtin_registry().get(id).unwrap();
    let mut wrapped = UpstreamResponse::Chat(resp);
    hook.rewrite_response(&hook_cx(spec), &mut wrapped).unwrap();
    let UpstreamResponse::Chat(resp) = wrapped else {
        panic!("protocol changed")
    };
    serde_json::to_value(resp).unwrap()
}

fn rewritten_chunk(id: &str, frame: Value) -> Value {
    let spec = specs().get(id).unwrap();
    let hook = builtin_registry().get(id).unwrap();
    let mut wrapped = UpstreamChunk::Chat(serde_json::from_value::<chat::Chunk>(frame).unwrap());
    hook.rewrite_chunk(&hook_cx(spec), &mut wrapped).unwrap();
    let UpstreamChunk::Chat(chunk) = wrapped else {
        panic!("protocol changed")
    };
    serde_json::to_value(chunk).unwrap()
}

/// xAI reference behaviour, not recorded: a tool call comes back with `finish_reason: ""`
/// (`litellm/llms/xai/chat/transformation.py`, `_fix_choice_finish_reason_for_tool_calls`).
fn xai_tool_call_message() -> Value {
    json!({"role": "assistant", "content": null, "tool_calls": [{
        "id": "call_1", "type": "function",
        "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
    }]})
}

#[tokio::test]
async fn xai_empty_finish_reason_beside_tool_calls_becomes_tool_calls() {
    let server = DocServer::json(
        200,
        &completion(xai_tool_call_message(), json!(""), plain_usage(), json!({})),
    )
    .await;
    let (body, _) = complete("xai", &server, chat_request("grok-4", json!({}))).await;
    assert_eq!(body["choices"][0]["finish_reason"], json!("tool_calls"));
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        json!("get_weather")
    );
}

#[tokio::test]
async fn xai_finish_reasons_that_are_not_empty_or_have_no_tool_calls_are_kept() {
    let with_text = json!({"role": "assistant", "content": "hello"});
    let server = DocServer::json(
        200,
        &completion(with_text, json!(""), plain_usage(), json!({})),
    )
    .await;
    let (body, _) = complete("xai", &server, chat_request("grok-4", json!({}))).await;
    assert_eq!(body["choices"][0]["finish_reason"], json!(""));

    let server = DocServer::json(
        200,
        &completion(
            xai_tool_call_message(),
            json!("length"),
            plain_usage(),
            json!({}),
        ),
    )
    .await;
    let (body, _) = complete("xai", &server, chat_request("grok-4", json!({}))).await;
    assert_eq!(body["choices"][0]["finish_reason"], json!("length"));
}

#[test]
fn xai_chat_reasoning_tokens_are_folded_into_completion_tokens() {
    let usage = json!({
        "prompt_tokens": 32, "completion_tokens": 9, "total_tokens": 151,
        "completion_tokens_details": {"reasoning_tokens": 110}
    });
    let body = rewritten(
        "xai",
        chat_response(completion(
            json!({"role": "assistant", "content": "x"}),
            json!("stop"),
            usage,
            json!({}),
        )),
    );
    assert_eq!(body["usage"]["completion_tokens"], json!(119));
    assert_eq!(body["usage"]["total_tokens"], json!(151));
    assert_eq!(
        body["usage"]["completion_tokens_details"]["reasoning_tokens"],
        json!(110)
    );
}

#[test]
fn xai_chat_usage_that_already_folds_or_does_not_add_up_is_left_alone() {
    let message = json!({"role": "assistant", "content": "x"});
    for (completion_tokens, total) in [(119, 151), (9, 160)] {
        let usage = json!({
            "prompt_tokens": 32, "completion_tokens": completion_tokens, "total_tokens": total,
            "completion_tokens_details": {"reasoning_tokens": 110}
        });
        let body = rewritten(
            "xai",
            chat_response(completion(message.clone(), json!("stop"), usage, json!({}))),
        );
        assert_eq!(
            body["usage"]["completion_tokens"],
            json!(completion_tokens),
            "total {total}"
        );
    }
}

/// xAI responses reference, https://docs.x.ai/docs/api-reference (Responses example usage),
/// doc example, not recorded, read 2026-11-06: `input_tokens` 32, `output_tokens` 9,
/// `reasoning_tokens` 110 and `total_tokens` 151, so reasoning is counted beside the output.
#[test]
fn xai_responses_reasoning_tokens_are_folded_into_output_tokens() {
    let resp: responses::Response = serde_json::from_value(json!({
        "id": "resp_1", "model": "grok-4", "object": "response", "status": "completed",
        "output": [],
        "usage": {
            "input_tokens": 32, "input_tokens_details": {"cached_tokens": 8},
            "output_tokens": 9, "output_tokens_details": {"reasoning_tokens": 110},
            "total_tokens": 151
        }
    }))
    .unwrap();
    let spec = specs().get("xai").unwrap();
    let hook = builtin_registry().get("xai").unwrap();
    let cx = QuirkCx {
        spec,
        protocol: Protocol::Responses,
        model: "grok-4",
        flags: litellm_ports::provider::ModelFlags::default(),
    };
    let mut wrapped = UpstreamResponse::Responses(resp);
    let report = hook.rewrite_response(&cx, &mut wrapped).unwrap();
    let UpstreamResponse::Responses(resp) = wrapped else {
        panic!("protocol changed")
    };
    let body = serde_json::to_value(resp).unwrap();
    assert_eq!(body["usage"]["output_tokens"], json!(119));
    assert_eq!(body["usage"]["total_tokens"], json!(151));
    assert_eq!(report.rewritten, ["usage.output_tokens"]);
}

#[tokio::test]
async fn xai_stream_usage_is_folded_and_a_finish_with_tool_calls_is_fixed() {
    let usage = json!({
        "prompt_tokens": 32, "completion_tokens": 9, "total_tokens": 151,
        "completion_tokens_details": {"reasoning_tokens": 110}
    });
    let last = rewritten_chunk(
        "xai",
        json!({
            "id": "c", "object": "chat.completion.chunk", "model": "m", "choices": [],
            "usage": usage
        }),
    );
    assert_eq!(last["usage"]["completion_tokens"], json!(119));
    let finish = rewritten_chunk(
        "xai",
        chunk_frame(
            json!({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                "function": {"name": "f", "arguments": "{}"}}]}),
            json!(""),
            json!({}),
        ),
    );
    assert_eq!(finish["choices"][0]["finish_reason"], json!("tool_calls"));
    let stop = rewritten_chunk("xai", chunk_frame(json!({}), json!(""), json!({})));
    assert_eq!(stop["choices"][0]["finish_reason"], json!(""));
}

fn json_schema_request(model: &str) -> chat::Request {
    chat_request(
        model,
        json!({
            "stream": true,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "answer",
                "schema": {"type": "object", "properties": {"city": {"type": "string"}}}
            }}
        }),
    )
}

/// Groq structured outputs, https://console.groq.com/docs/structured-outputs: a model outside the
/// native list answers the forced `litellm_json_response` function. Reference behaviour, not recorded.
fn groq_json_tool_completion() -> Value {
    completion(
        json!({"role": "assistant", "content": null, "tool_calls": [{
            "id": "call_9", "type": "function",
            "function": {"name": "litellm_json_response", "arguments": "{\"city\":\"Paris\"}"}
        }]}),
        json!("tool_calls"),
        json!({"prompt_tokens": 40, "completion_tokens": 8, "total_tokens": 48}),
        json!({}),
    )
}

#[tokio::test]
async fn groq_fake_stream_restores_the_schema_answer_as_content() {
    let server = DocServer::json(200, &groq_json_tool_completion()).await;
    let (chunks, usage) = streamed(
        "groq",
        &server,
        json_schema_request("llama-3.3-70b-versatile"),
    )
    .await;
    let sent = server.requests();
    assert_eq!(
        sent[0]["stream"],
        json!(false),
        "the upstream call is unstreamed"
    );
    assert_eq!(chunks.len(), 1);
    let choice = &chunks[0]["choices"][0];
    assert_eq!(choice["delta"]["content"], json!("{\"city\":\"Paris\"}"));
    assert!(choice["delta"].get("tool_calls").is_none());
    assert_eq!(choice["finish_reason"], json!("stop"));
    let usage = usage.unwrap();
    assert_eq!((usage.input_uncached, usage.output_text), (40, 8));
}

#[tokio::test]
async fn groq_non_stream_schema_answer_is_content_and_real_tool_calls_stay() {
    let server = DocServer::json(200, &groq_json_tool_completion()).await;
    let mut req = json_schema_request("llama-3.3-70b-versatile");
    req.stream = Some(false);
    let (body, _) = complete("groq", &server, req).await;
    assert_eq!(
        body["choices"][0]["message"]["content"],
        json!("{\"city\":\"Paris\"}")
    );
    assert!(body["choices"][0]["message"].get("tool_calls").is_none());

    let real = completion(
        json!({"role": "assistant", "content": null, "tool_calls": [{
            "id": "call_2", "type": "function",
            "function": {"name": "get_weather", "arguments": "{}"}
        }]}),
        json!("tool_calls"),
        plain_usage(),
        json!({}),
    );
    let server = DocServer::json(200, &real).await;
    let (body, _) = complete(
        "groq",
        &server,
        chat_request("llama-3.3-70b-versatile", json!({})),
    )
    .await;
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        json!("get_weather")
    );
    assert_eq!(body["choices"][0]["finish_reason"], json!("tool_calls"));
}

/// Groq reasoning, https://console.groq.com/docs/reasoning, doc example, not recorded, read
/// 2026-11-06: `parsed` format puts the reasoning in `message.reasoning`. `x_groq` and the unknown
/// service tier are reference behaviour, not recorded.
#[tokio::test]
async fn groq_reasoning_tier_and_envelope_are_normalized_for_the_client() {
    let body = completion(
        json!({"role": "assistant", "content": "answer", "reasoning": "thinking it over"}),
        json!("stop"),
        plain_usage(),
        json!({"service_tier": "on_demand",
            "x_groq": {"id": "req_01", "node": INTERNAL_HOST}}),
    );
    let server = DocServer::json(200, &body).await;
    let (out, _) = complete(
        "groq",
        &server,
        chat_request("openai/gpt-oss-20b", json!({})),
    )
    .await;
    let message = &out["choices"][0]["message"];
    assert_eq!(message["reasoning_content"], json!("thinking it over"));
    assert!(message.get("reasoning").is_none());
    assert_eq!(out["service_tier"], json!("auto"));
    assert_eq!(out["x_groq"], json!({"id": "req_01"}));
    assert!(!out.to_string().contains(INTERNAL_HOST));
}

#[tokio::test]
async fn groq_stream_chunks_carry_reasoning_content_and_only_the_request_id() {
    let frames = [
        chunk_frame(
            json!({"role": "assistant", "reasoning": "step"}),
            json!(null),
            json!({"x_groq": {"id": "req_01", "node": INTERNAL_HOST}}),
        ),
        chunk_frame(json!({"content": "done"}), json!("stop"), json!({})),
    ];
    let server = DocServer::sse(&frames).await;
    let (chunks, _) = streamed(
        "groq",
        &server,
        chat_request("openai/gpt-oss-20b", json!({"stream": true})),
    )
    .await;
    assert_eq!(
        chunks[0]["choices"][0]["delta"]["reasoning_content"],
        json!("step")
    );
    assert!(chunks[0]["choices"][0]["delta"].get("reasoning").is_none());
    assert_eq!(chunks[0]["x_groq"], json!({"id": "req_01"}));
    assert!(
        !serde_json::to_string(&chunks)
            .unwrap()
            .contains(INTERNAL_HOST)
    );
}

/// DeepSeek chat completion, https://api-docs.deepseek.com/api/create-chat-completion, doc
/// example, not recorded, read 2026-11-06: `prompt_cache_hit_tokens + prompt_cache_miss_tokens =
/// prompt_tokens`. The numbers are a cache hit variant of the page's example, without
/// `prompt_tokens_details`.
fn deepseek_cached_usage() -> Value {
    json!({
        "prompt_tokens": 100, "completion_tokens": 11, "total_tokens": 111,
        "prompt_cache_hit_tokens": 64, "prompt_cache_miss_tokens": 36
    })
}

#[tokio::test]
async fn deepseek_cache_hit_and_miss_are_metered_apart() {
    let server = DocServer::json(
        200,
        &completion(
            json!({"role": "assistant", "content": "Hello!"}),
            json!("stop"),
            deepseek_cached_usage(),
            json!({}),
        ),
    )
    .await;
    let (_, usage) = complete(
        "deepseek",
        &server,
        chat_request("deepseek-chat", json!({})),
    )
    .await;
    assert_eq!((usage.cache_read, usage.input_uncached), (64, 36));
    assert_eq!(usage.output_text, 11);
}

#[test]
fn deepseek_usage_extras_name_the_cache_counters() {
    let hook = builtin_registry().get("deepseek").unwrap();
    let raw = RawValue::from_string(deepseek_cached_usage().to_string()).unwrap();
    let extras = hook.usage_extras(&raw).unwrap();
    assert_eq!(
        extras.counts.into_iter().collect::<Vec<_>>(),
        [
            ("cache_read".to_owned(), 64),
            ("input_uncached".to_owned(), 36)
        ]
    );
    let one = RawValue::from_string(json!({"prompt_cache_hit_tokens": 4}).to_string()).unwrap();
    assert!(
        hook.usage_extras(&one).unwrap().counts.is_empty(),
        "hit without miss is not a split"
    );
    let none = RawValue::from_string(plain_usage().to_string()).unwrap();
    assert!(hook.usage_extras(&none).unwrap().counts.is_empty());
    let bad = RawValue::from_string(json!({"prompt_cache_hit_tokens": "x"}).to_string()).unwrap();
    assert!(hook.usage_extras(&bad).is_err());
    let not_object = RawValue::from_string("[1]".to_owned()).unwrap();
    assert!(hook.usage_extras(&not_object).is_err());
    assert_eq!(
        specs().get("deepseek").unwrap().spec().usage.extras,
        ["cache_read", "input_uncached"]
    );
}

/// Fireworks chat completions, https://docs.fireworks.ai/api-reference/post-chatcompletions, doc
/// example, not recorded, read 2026-11-06 (the page builds its example from the schema, values
/// are illustrative): opt-in `perf_metrics`, `prompt_token_ids`, `token_ids`, `raw_output`.
fn fireworks_debug_completion() -> Value {
    completion(
        json!({"role": "assistant", "content": "Hello!"}),
        json!("stop"),
        json!({"prompt_tokens": 3, "total_tokens": 5, "completion_tokens": 2}),
        json!({
            "perf_metrics": {"server-time-to-first-token": 0.21, "node": INTERNAL_HOST},
            "prompt_token_ids": [1, 2, 3]
        }),
    )
    .as_object()
    .cloned()
    .map(|mut body| {
        body["choices"][0]["token_ids"] = json!([9906, 0]);
        body["choices"][0]["raw_output"] = json!({"completion": "Hello!"});
        Value::Object(body)
    })
    .unwrap()
}

#[tokio::test]
async fn fireworks_debug_fields_do_not_reach_the_client() {
    let server = DocServer::json(200, &fireworks_debug_completion()).await;
    let (out, _) = complete(
        "fireworks_ai",
        &server,
        chat_request(
            "accounts/fireworks/models/llama-v3p1-8b-instruct",
            json!({}),
        ),
    )
    .await;
    for name in ["perf_metrics", "prompt_token_ids"] {
        assert!(out.get(name).is_none(), "{name}");
    }
    for name in ["token_ids", "raw_output"] {
        assert!(out["choices"][0].get(name).is_none(), "{name}");
    }
    assert_eq!(out["choices"][0]["message"]["content"], json!("Hello!"));
    assert!(!out.to_string().contains(INTERNAL_HOST));
}

#[tokio::test]
async fn fireworks_stream_chunks_drop_debug_fields() {
    let mut last = chunk_frame(
        json!({"content": "!", "internal_content": {"token_ids": [1]}}),
        json!("stop"),
        json!({"perf_metrics": {"node": INTERNAL_HOST}, "prompt_token_ids": [1]}),
    );
    last["choices"][0]["token_ids"] = json!([1]);
    let server = DocServer::sse(&[last]).await;
    let (chunks, _) = streamed(
        "fireworks_ai",
        &server,
        chat_request("accounts/fireworks/models/m", json!({"stream": true})),
    )
    .await;
    let text = serde_json::to_string(&chunks).unwrap();
    for name in [
        "perf_metrics",
        "prompt_token_ids",
        "token_ids",
        "internal_content",
    ] {
        assert!(!text.contains(name), "{name}");
    }
}

#[tokio::test]
async fn fireworks_schema_sent_as_a_tool_comes_back_as_content() {
    let server = DocServer::json(200, &groq_json_tool_completion()).await;
    let req = chat_request(
        "accounts/fireworks/models/m",
        json!({
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "answer", "schema": {"type": "object"}
            }}
        }),
    );
    let (out, _) = complete("fireworks_ai", &server, req).await;
    assert_eq!(
        out["choices"][0]["message"]["content"],
        json!("{\"city\":\"Paris\"}")
    );
    assert!(out["choices"][0]["message"].get("tool_calls").is_none());
    assert_eq!(out["choices"][0]["finish_reason"], json!("stop"));
}

#[test]
fn fireworks_completions_drop_debug_fields() {
    let resp: completions::Response = serde_json::from_value(json!({
        "id": "c", "object": "text_completion", "created": 1, "model": "m",
        "choices": [{"text": "a", "index": 0, "finish_reason": "stop",
            "raw_output": {"completion": "a"}, "token_ids": [1]}],
        "perf_metrics": {"node": INTERNAL_HOST}, "prompt_token_ids": [1]
    }))
    .unwrap();
    let spec = specs().get("fireworks_ai").unwrap();
    let hook = builtin_registry().get("fireworks_ai").unwrap();
    let cx = QuirkCx {
        spec,
        protocol: Protocol::TextCompletion,
        model: "m",
        flags: litellm_ports::provider::ModelFlags::default(),
    };
    let mut wrapped = UpstreamResponse::Completions(resp);
    hook.rewrite_response(&cx, &mut wrapped).unwrap();
    let UpstreamResponse::Completions(resp) = wrapped else {
        panic!("protocol changed")
    };
    let text = serde_json::to_string(&resp).unwrap();
    for name in [
        "perf_metrics",
        "prompt_token_ids",
        "token_ids",
        "raw_output",
    ] {
        assert!(!text.contains(name), "{name}");
    }
}

/// Together reasoning, https://docs.together.ai/docs/inference/chat/reasoning, doc example, not
/// recorded, read 2026-11-06: GPT-OSS and DeepSeek V4 Pro put the text in `message.reasoning`
/// (and `delta.reasoning`), other models in `reasoning_content`.
#[tokio::test]
async fn together_reasoning_becomes_reasoning_content() {
    let server = DocServer::json(
        200,
        &completion(
            json!({"role": "assistant", "content": "9.9 is bigger than 9.11.", "reasoning": "..."}),
            json!("stop"),
            plain_usage(),
            json!({}),
        ),
    )
    .await;
    let (out, _) = complete(
        "together_ai",
        &server,
        chat_request("openai/gpt-oss-20b", json!({})),
    )
    .await;
    assert_eq!(
        out["choices"][0]["message"]["reasoning_content"],
        json!("...")
    );
    assert!(out["choices"][0]["message"].get("reasoning").is_none());

    let frames = [chunk_frame(
        json!({"reasoning": "hm"}),
        json!(null),
        json!({}),
    )];
    let server = DocServer::sse(&frames).await;
    let (chunks, _) = streamed(
        "together_ai",
        &server,
        chat_request("openai/gpt-oss-20b", json!({"stream": true})),
    )
    .await;
    assert_eq!(
        chunks[0]["choices"][0]["delta"]["reasoning_content"],
        json!("hm")
    );
    assert!(chunks[0]["choices"][0]["delta"].get("reasoning").is_none());
}

#[test]
fn together_keeps_reasoning_content_that_is_already_there() {
    let out = rewritten(
        "together_ai",
        chat_response(completion(
            json!({"role": "assistant", "content": "x", "reasoning_content": "own",
                "reasoning": "other"}),
            json!("stop"),
            plain_usage(),
            json!({}),
        )),
    );
    assert_eq!(
        out["choices"][0]["message"]["reasoning_content"],
        json!("own")
    );
    assert!(out["choices"][0]["message"].get("reasoning").is_none());
}

fn classify(id: &str, status: u16, body: &Value) -> Option<UpstreamErrorClass> {
    let spec = specs().get(id).unwrap();
    let hook = builtin_registry().get(id).unwrap();
    hook.classify_error(
        &hook_cx(spec),
        status,
        &HeaderMap::new(),
        body.to_string().as_bytes(),
    )
}

const PART_D_QUIRKS: [&str; 17] = [
    "bigmodel",
    "chatgpt",
    "deepinfra",
    "docker_model_runner",
    "friendliai",
    "github_copilot",
    "heroku",
    "hosted_vllm",
    "modelscope",
    "moonshot",
    "ovhcloud",
    "perplexity",
    "sambanova",
    "snowflake",
    "tencent",
    "text-completion-codestral",
    "zai",
];

const SIX: [&str; 6] = [
    "mistral",
    "deepseek",
    "xai",
    "groq",
    "fireworks_ai",
    "together_ai",
];

/// Reference behaviour, not recorded: the context limit text of the OpenAI-shaped providers
/// (`litellm_core_utils/exception_mapping_utils.py`, `is_error_str_context_window_exceeded`).
#[test]
fn context_window_errors_are_classified_by_code_and_known_phrases() {
    let by_message = json!({"error": {"message":
        "This model's maximum context length is 131072 tokens. However, you requested 200000"}});
    let by_code = json!({"error": {"code": "context_length_exceeded", "message": "too long"}});
    let together = json!({"error": "`inputs` tokens + `max_new_tokens` must be <= 8193."});
    for id in SIX {
        for body in [&by_message, &by_code, &together] {
            assert_eq!(
                classify(id, 400, body),
                Some(UpstreamErrorClass::ContextWindow),
                "{id} {body}"
            );
        }
    }
}

#[test]
fn other_errors_fall_back_to_the_spec_rules() {
    let generic = json!({"error": {"message": "invalid temperature"}});
    let overflow = json!({"error": {"message": "maximum context length is 10"}});
    for id in SIX {
        assert_eq!(classify(id, 400, &generic), None, "{id}");
        assert_eq!(
            classify(id, 500, &overflow),
            None,
            "{id}: only a client error is a limit"
        );
        assert_eq!(classify(id, 429, &overflow), None, "{id}");
        let spec = specs().get(id).unwrap();
        let hook = builtin_registry().get(id).unwrap();
        let raw = hook.classify_error(&hook_cx(spec), 400, &HeaderMap::new(), b"not json");
        assert_eq!(raw, None, "{id}");
    }
    let param = json!({"error": "context_length_exceeded_behavior must be one of"});
    assert_eq!(classify("together_ai", 400, &param), None);
    assert_eq!(
        classify("together_ai", 524, &json!({})),
        Some(UpstreamErrorClass::Timeout)
    );
    assert_eq!(classify("mistral", 524, &json!({})), None);
}

#[tokio::test]
async fn an_upstream_error_reaches_the_gateway_as_a_class_without_its_text() {
    let body = json!({"error": {"message": format!(
        "This model's maximum context length is 8192 tokens, served by {INTERNAL_HOST}")}});
    let server = DocServer::json(400, &body).await;
    let Err(err) = chat_outcome(
        "mistral",
        &server,
        chat_request("mistral-small-latest", json!({})),
    )
    .await
    else {
        panic!("expected an error")
    };
    assert_eq!(err.class, UpstreamErrorClass::ContextWindow);
    assert_eq!(err.status, Some(400));
    assert!(err.sent);
    assert!(!format!("{err:?}").contains(INTERNAL_HOST));
}

#[test]
fn builtin_specs_pin_every_provider_spec() {
    let ids: BTreeSet<&str> = BUILTIN_SPECS.iter().map(|(id, _)| *id).collect();
    let quirked = [
        "azure",
        "bigmodel",
        "chatgpt",
        "deepinfra",
        "docker_model_runner",
        "deepseek",
        "fireworks_ai",
        "friendliai",
        "github_copilot",
        "groq",
        "heroku",
        "hosted_vllm",
        "mistral",
        "modelscope",
        "moonshot",
        "openai",
        "ovhcloud",
        "perplexity",
        "sambanova",
        "snowflake",
        "tencent",
        "text-completion-codestral",
        "together_ai",
        "xai",
        "zai",
    ];
    assert!(quirked.iter().all(|id| ids.contains(id)));
    let config_only: BTreeSet<&str> = ids
        .iter()
        .copied()
        .filter(|id| !quirked.contains(id))
        .collect();
    for (id, text) in BUILTIN_SPECS
        .iter()
        .filter(|(id, _)| config_only.contains(id))
    {
        assert_eq!(
            ProviderSpec::from_toml(text).unwrap().family,
            litellm_infra_providers_compat::spec::Family::CompatConfig,
            "{id}"
        );
    }
    let stored = specs().stored();
    let stored_ids: BTreeSet<&str> = stored.iter().map(|s| s.spec_id.as_str()).collect();
    assert_eq!(stored_ids, ids);
    let served: BTreeSet<&str> = specs().iter().map(|s| s.spec().id.as_str()).collect();
    let expected: BTreeSet<&str> = SIX
        .iter()
        .copied()
        .chain(PART_D_QUIRKS)
        .chain(config_only.iter().copied())
        .collect();
    assert_eq!(served, expected, "openai and azure have their own adapters");
    for row in &stored {
        let registry = if builtin_registry().contains_key(row.spec_id.as_str()) {
            builtin_registry()
        } else {
            &litellm_infra_providers_openai::QUIRKS
        };
        let valid = validate(
            ProviderSpec::from_toml(&row.content).unwrap(),
            &KnownIds::default(),
            &TOKENIZERS,
            registry,
        )
        .unwrap();
        assert_eq!(row.spec_hash, valid.hash(), "{}", row.spec_id);
    }
}

#[test]
fn a_spec_change_moves_the_pinned_hash() {
    let stored = specs().stored();
    for (id, from, to) in [
        (
            "openai",
            "display_name = \"OpenAI\"",
            "display_name = \"OpenAI 2\"",
        ),
        (
            "deepseek",
            "proven_zero = [400, 401, 402, 422, 429]",
            "proven_zero = [400, 401, 402, 429]",
        ),
    ] {
        let row = stored.iter().find(|s| s.spec_id == id).unwrap();
        assert!(row.content.contains(from), "{id} lacks {from:?}");
        let registry = if builtin_registry().contains_key(id) {
            builtin_registry()
        } else {
            &litellm_infra_providers_openai::QUIRKS
        };
        let valid = validate(
            ProviderSpec::from_toml(&row.content.replacen(from, to, 1)).unwrap(),
            &KnownIds::default(),
            &TOKENIZERS,
            registry,
        )
        .unwrap();
        assert_ne!(valid.hash(), row.spec_hash, "{id}");
    }
}

/// xAI Responses usage, https://docs.x.ai/docs/api-reference (Responses example), doc example,
/// not recorded, read 2026-11-06: input 32 (8 cached), output 9, reasoning 110, total 151.
fn xai_responses_body() -> Value {
    json!({
        "id": "resp_1", "model": "grok-4", "object": "response", "status": "completed",
        "output": [],
        "usage": {
            "input_tokens": 32, "input_tokens_details": {"cached_tokens": 8},
            "output_tokens": 9, "output_tokens_details": {"reasoning_tokens": 110},
            "total_tokens": 151
        }
    })
}

#[tokio::test]
async fn xai_responses_bill_reasoning_beside_the_output() {
    let server = DocServer::json(200, &xai_responses_body()).await;
    let adapter = adapter("xai");
    let row = row("xai", &server.base(), "grok-4");
    let base = Url::parse(&server.base()).unwrap();
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let creds = credentials(&adapter);
    let span = tracing::Span::none();
    let req: responses::Request =
        serde_json::from_value(json!({"model": "grok-4", "input": "hi"})).unwrap();
    let Ok(Outcome::Complete(resp, usage)) =
        adapter.responses(call(req, &view, &creds, &span)).await
    else {
        panic!("expected a complete response")
    };
    assert_eq!(
        (
            usage.input_uncached,
            usage.cache_read,
            usage.output_text,
            usage.output_reasoning
        ),
        (24, 8, 9, 110)
    );
    assert_eq!(
        serde_json::to_value(resp).unwrap()["usage"]["output_tokens"],
        json!(119)
    );
}

#[tokio::test]
async fn xai_chat_bills_reasoning_beside_the_output_and_refuses_an_unfitting_total() {
    let usage = json!({
        "prompt_tokens": 32, "completion_tokens": 9, "total_tokens": 151,
        "completion_tokens_details": {"reasoning_tokens": 110}
    });
    let body = completion(
        json!({"role": "assistant", "content": "x"}),
        json!("stop"),
        usage,
        json!({}),
    );
    let server = DocServer::json(200, &body).await;
    let (_, usage) = complete("xai", &server, chat_request("grok-4", json!({}))).await;
    assert_eq!(
        (
            usage.input_uncached,
            usage.output_text,
            usage.output_reasoning
        ),
        (32, 9, 110)
    );

    let odd = json!({
        "prompt_tokens": 32, "completion_tokens": 9, "total_tokens": 7,
        "completion_tokens_details": {"reasoning_tokens": 110}
    });
    let server = DocServer::json(
        200,
        &completion(
            json!({"role": "assistant", "content": "x"}),
            json!("stop"),
            odd,
            json!({}),
        ),
    )
    .await;
    assert!(
        chat_outcome("xai", &server, chat_request("grok-4", json!({})))
            .await
            .is_err()
    );
}

struct Probe;

impl CompatQuirks for Probe {
    fn id(&self) -> &'static str {
        "probe"
    }

    fn protocols(&self) -> ProtocolSet {
        ProtocolSet::EMPTY
            .with(Protocol::Chat)
            .with(Protocol::Embeddings)
    }

    fn usage_extras(&self, raw: &RawValue) -> Result<UsageExtras, QuirkError> {
        let value: Value = serde_json::from_str(raw.get()).unwrap();
        let counts = value["probe"]
            .as_object()
            .map(|meters| {
                meters
                    .iter()
                    .map(|(name, count)| (name.clone(), count.as_u64().unwrap()))
                    .collect()
            })
            .unwrap_or_default();
        Ok(UsageExtras { counts })
    }
}

static PROBE: Probe = Probe;

static PROBE_QUIRKS: QuirkRegistry = phf::phf_map! { "probe" => &PROBE };

fn probe_adapter(extras: &str) -> CompatAdapter {
    let text = BUILTIN_SPECS
        .iter()
        .find(|(id, _)| *id == "mistral")
        .map(|(_, text)| {
            text.replace("id = \"mistral\"", "id = \"probe\"")
                .replace("quirks = \"mistral\"", "quirks = \"probe\"")
                .replace(
                    "mapping = \"openai_chat\"",
                    &format!("mapping = \"openai_chat\"\nextras = {extras}"),
                )
        })
        .unwrap();
    let spec = validate(
        ProviderSpec::from_toml(&text).unwrap(),
        &KnownIds::default(),
        &[],
        &PROBE_QUIRKS,
    )
    .unwrap();
    let net: IpNet = "127.0.0.0/8".parse().unwrap();
    let deps = CompatDeps {
        http: HttpClients::new(HttpConfig::default()).unwrap(),
        global_policy: UrlPolicy::with_allowed(vec![net]),
        quirks: &PROBE_QUIRKS,
        prices: Arc::new(NoPrices),
        clock: Arc::new(FixedClock),
        estimate_margin_permille: 100,
        ids: Arc::new(litellm_app::UlidGen),
    };
    CompatAdapter::new(deps, Arc::new(spec)).unwrap()
}

fn probe_body(probe: Value) -> Value {
    completion(
        json!({"role": "assistant", "content": "x"}),
        json!("stop"),
        json!({"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30, "probe": probe}),
        json!({}),
    )
}

#[tokio::test]
async fn usage_extras_of_the_hook_replace_the_meters_they_name() {
    let adapter = probe_adapter("[\"output_reasoning\", \"cache_read\"]");
    let server = DocServer::json(
        200,
        &probe_body(json!({"output_reasoning": 7, "cache_read": 3})),
    )
    .await;
    let Ok(Outcome::Complete(_, usage)) =
        chat_with(&adapter, "probe", &server, chat_request("m", json!({}))).await
    else {
        panic!("expected a complete response")
    };
    assert_eq!(
        (
            usage.input_uncached,
            usage.cache_read,
            usage.output_text,
            usage.output_reasoning
        ),
        (10, 3, 20, 7)
    );
}

#[tokio::test]
async fn usage_extras_the_spec_does_not_list_fail_closed() {
    let adapter = probe_adapter("[\"output_reasoning\"]");
    let server = DocServer::json(200, &probe_body(json!({"cache_read": 3}))).await;
    assert!(
        chat_with(&adapter, "probe", &server, chat_request("m", json!({})))
            .await
            .is_err()
    );
    let server = DocServer::json(200, &probe_body(json!({"image_in": 3}))).await;
    assert!(
        chat_with(&adapter, "probe", &server, chat_request("m", json!({})))
            .await
            .is_err()
    );
}

#[test]
fn a_spec_extra_that_is_not_a_meter_is_invalid() {
    let text = BUILTIN_SPECS
        .iter()
        .find(|(id, _)| *id == "mistral")
        .map(|(_, text)| {
            text.replace(
                "mapping = \"openai_chat\"",
                "mapping = \"openai_chat\"\nextras = [\"image_in\"]",
            )
        })
        .unwrap();
    let errors = validate(
        ProviderSpec::from_toml(&text).unwrap(),
        &KnownIds::default(),
        &[],
        builtin_registry(),
    )
    .unwrap_err();
    assert!(
        errors.iter().any(|e| e.to_string().contains("image_in")),
        "{errors:?}"
    );
}

#[tokio::test]
async fn upstream_error_codes_are_bounded_tokens_or_the_class_name() {
    let long = "a".repeat(65);
    let cases: [(Value, &str); 10] = [
        (json!("context_length_exceeded"), "context_length_exceeded"),
        (json!("rate-limit.exceeded_2"), "rate-limit.exceeded_2"),
        (json!(429), "429"),
        (json!(long), "bad_request"),
        (
            json!("https://gpu-node-17.internal.example/v1"),
            "bad_request",
        ),
        (json!("10.0.0.7:8080"), "bad_request"),
        (json!("line1\nline2"), "bad_request"),
        (json!("bad\u{7}code"), "bad_request"),
        (json!("caf\u{e9}"), "bad_request"),
        (json!(""), "bad_request"),
    ];
    for (code, expected) in cases {
        let server = DocServer::json(400, &json!({"error": {"code": code, "message": "x"}})).await;
        let Err(err) = chat_outcome(
            "mistral",
            &server,
            chat_request("mistral-small-latest", json!({})),
        )
        .await
        else {
            panic!("expected an error")
        };
        assert_eq!(err.provider_code.as_deref(), Some(expected), "{code}");
    }
    let server = DocServer::json(400, &json!({"error": {"message": "no code"}})).await;
    let Err(err) = chat_outcome(
        "mistral",
        &server,
        chat_request("mistral-small-latest", json!({})),
    )
    .await
    else {
        panic!("expected an error")
    };
    assert_eq!(err.provider_code, None);
}

/// Mistral reasoning, https://docs.mistral.ai/capabilities/reasoning/, doc example (reconstructed
/// from the page's prose, which describes `content` as a list of `thinking` and `text` chunks),
/// not recorded, read 2026-11-06.
fn magistral_message() -> Value {
    json!({"role": "assistant", "content": [
        {"type": "thinking", "thinking": [{"type": "text", "text": "let me "}, {"type": "text", "text": "think"}]},
        {"type": "text", "text": "The answer"}, {"type": "text", "text": " is 4."}
    ]})
}

#[tokio::test]
async fn mistral_content_parts_become_text_and_reasoning_content() {
    let server = DocServer::json(
        200,
        &completion(magistral_message(), json!("stop"), plain_usage(), json!({})),
    )
    .await;
    let (out, _) = complete(
        "mistral",
        &server,
        chat_request("magistral-medium-latest", json!({})),
    )
    .await;
    let message = &out["choices"][0]["message"];
    assert_eq!(message["content"], json!("The answer is 4."));
    assert_eq!(message["reasoning_content"], json!("let me think"));
}

#[tokio::test]
async fn mistral_stream_content_parts_follow_the_three_phases() {
    let frames = [
        chunk_frame(
            json!({"role": "assistant", "content": [
                {"type": "thinking", "thinking": [{"type": "text", "text": "hm"}]}]}),
            json!(null),
            json!({}),
        ),
        chunk_frame(
            json!({"content": [
                {"type": "thinking", "thinking": [{"type": "text", "text": "!"}]},
                {"type": "text", "text": "Four"}]}),
            json!(null),
            json!({}),
        ),
        chunk_frame(json!({"content": " it is"}), json!("stop"), json!({})),
    ];
    let server = DocServer::sse(&frames).await;
    let (chunks, _) = streamed(
        "mistral",
        &server,
        chat_request("magistral-medium-latest", json!({"stream": true})),
    )
    .await;
    let delta = |i: usize, key: &str| chunks[i]["choices"][0]["delta"][key].clone();
    assert_eq!(delta(0, "reasoning_content"), json!("hm"));
    assert_eq!(delta(1, "reasoning_content"), json!("!"));
    assert_eq!(delta(1, "content"), json!("Four"));
    assert_eq!(delta(2, "content"), json!(" it is"));
}

#[tokio::test]
async fn mistral_content_part_types_outside_the_allow_list_are_refused() {
    for part in [
        json!({"type": "reference", "reference_ids": [1]}),
        json!({"type": "text"}),
        json!({"type": "thinking", "thinking": "plain"}),
        json!({"type": "thinking", "thinking": [{"type": "image_url"}]}),
        json!("bare string"),
    ] {
        let message = json!({"role": "assistant", "content": [part]});
        let server = DocServer::json(
            200,
            &completion(message, json!("stop"), plain_usage(), json!({})),
        )
        .await;
        assert!(
            chat_outcome(
                "mistral",
                &server,
                chat_request("magistral-medium-latest", json!({}))
            )
            .await
            .is_err(),
            "{part}"
        );
    }
}

#[tokio::test]
async fn other_providers_do_not_read_content_parts() {
    let server = DocServer::json(
        200,
        &completion(magistral_message(), json!("stop"), plain_usage(), json!({})),
    )
    .await;
    assert!(
        chat_outcome(
            "groq",
            &server,
            chat_request("openai/gpt-oss-20b", json!({}))
        )
        .await
        .is_err()
    );
}

#[tokio::test]
async fn a_tenant_tool_with_the_reserved_name_is_refused_before_any_request() {
    let tools = json!([{"type": "function", "function": {"name": "litellm_json_response", "parameters": {}}}]);
    for provider in ["groq", "fireworks_ai"] {
        let server = DocServer::json(200, &groq_json_tool_completion()).await;
        let result = chat_outcome(
            provider,
            &server,
            chat_request("accounts/fireworks/models/m", json!({"tools": tools})),
        )
        .await;
        let Err(err) = result else {
            panic!("{provider}: expected a refusal")
        };
        assert_eq!(err.class, UpstreamErrorClass::BadRequest, "{provider}");
        assert!(!err.sent, "{provider}");
        assert!(server.requests().is_empty(), "{provider}");
    }
}

#[tokio::test]
async fn fireworks_streamed_schema_tool_is_sent_unstreamed_and_restored_as_content() {
    let server = DocServer::json(200, &groq_json_tool_completion()).await;
    let req = chat_request(
        "accounts/fireworks/models/m",
        json!({
            "stream": true,
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "answer", "schema": {"type": "object"}}}
        }),
    );
    let (chunks, usage) = streamed("fireworks_ai", &server, req).await;
    assert_eq!(server.requests()[0]["stream"], json!(false));
    assert_eq!(chunks.len(), 1);
    let choice = &chunks[0]["choices"][0];
    assert_eq!(choice["delta"]["content"], json!("{\"city\":\"Paris\"}"));
    assert!(choice["delta"].get("tool_calls").is_none());
    assert_eq!(choice["finish_reason"], json!("stop"));
    assert_eq!(usage.unwrap().output_text, 8);
}

#[tokio::test]
async fn a_real_tool_call_survives_beside_a_response_format_tool_request() {
    let real = completion(
        json!({"role": "assistant", "content": null, "tool_calls": [{
            "id": "call_2", "type": "function",
            "function": {"name": "get_weather", "arguments": "{}"}}]}),
        json!("tool_calls"),
        plain_usage(),
        json!({}),
    );
    let server = DocServer::json(200, &real).await;
    let req = chat_request(
        "accounts/fireworks/models/m",
        json!({
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "answer", "schema": {"type": "object"}}}
        }),
    );
    let (out, _) = complete("fireworks_ai", &server, req).await;
    assert_eq!(
        out["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        json!("get_weather")
    );
    assert_eq!(out["choices"][0]["finish_reason"], json!("tool_calls"));
}

fn tier_of_completion(extra: Value, usage: Value) -> Value {
    completion(
        json!({"role": "assistant", "content": "hi"}),
        json!("stop"),
        usage,
        extra,
    )
}

async fn billed_json(body: Value) -> Usage {
    let server = DocServer::start(200, "application/json", body.to_string()).await;
    complete("mistral", &server, chat_request("m", json!({})))
        .await
        .1
}

#[tokio::test]
async fn unknown_tier_in_a_billed_response_settles_estimated_at_the_highest_tier_not_malformed() {
    let usage = billed_json(tier_of_completion(
        json!({"service_tier": "scale"}),
        plain_usage(),
    ))
    .await;
    assert_eq!(usage.service_tier, ServiceTier::Priority);
    assert_eq!(usage.usage_source, UsageSource::Estimated);
    assert_eq!((usage.input_uncached, usage.output_text), (10, 20));
}

#[tokio::test]
async fn tier_is_read_from_the_response_top_level_not_usage() {
    let mut inside = plain_usage();
    inside["service_tier"] = json!("priority");
    for (top, expected) in [
        ("default", ServiceTier::Standard),
        ("flex", ServiceTier::Flex),
    ] {
        let usage = billed_json(tier_of_completion(
            json!({"service_tier": top}),
            inside.clone(),
        ))
        .await;
        assert_eq!(usage.service_tier, expected, "{top}");
        assert_eq!(usage.usage_source, UsageSource::Upstream);
    }
}

#[tokio::test]
async fn stream_takes_the_first_non_null_chunk_tier() {
    let frames = [
        chunk_frame(
            json!({"role": "assistant"}),
            Value::Null,
            json!({"service_tier": null}),
        ),
        chunk_frame(
            json!({"content": "hi"}),
            Value::Null,
            json!({"service_tier": "flex"}),
        ),
        chunk_frame(
            json!({}),
            json!("stop"),
            json!({"service_tier": "priority"}),
        ),
        json!({
            "id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1_793_084_842_u64,
            "model": "m", "choices": [], "usage": plain_usage()
        }),
    ];
    let mut body: String = frames
        .iter()
        .map(|frame| format!("data: {frame}\n\n"))
        .collect();
    body.push_str("data: [DONE]\n\n");
    let server = DocServer::start(200, "text/event-stream", body).await;
    let (_, usage) = streamed(
        "fireworks_ai",
        &server,
        chat_request("m", json!({"stream": true})),
    )
    .await;
    assert_eq!(usage.unwrap().service_tier, ServiceTier::Flex);
}

async fn responses_usage(
    provider: &str,
    server: &DocServer,
    stream: bool,
) -> Result<Usage, UpstreamError> {
    let adapter = adapter(provider);
    let row = row(provider, &server.base(), "m");
    let base = Url::parse(&server.base()).unwrap();
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let creds = credentials(&adapter);
    let span = tracing::Span::none();
    let req: responses::Request =
        serde_json::from_value(json!({"model": "m", "input": "hi", "stream": stream})).unwrap();
    match adapter.responses(call(req, &view, &creds, &span)).await? {
        Outcome::Complete(_, usage) => Ok(usage),
        Outcome::Stream(mut events) => {
            let mut usage = None;
            while let Some(item) = events.next().await {
                if let StreamItem::Usage(u) = item? {
                    usage = Some(u);
                }
            }
            Ok(usage.expect("a stream ends with its usage"))
        }
    }
}

fn responses_body_with(usage: &Value) -> Value {
    json!({
        "id": "resp_1", "model": "m", "object": "response", "status": "completed",
        "output": [], "usage": usage
    })
}

async fn responses_server(usage: &Value, stream: bool) -> DocServer {
    let body = responses_body_with(usage);
    if stream {
        DocServer::sse(&[json!({"type": "response.completed", "response": body})]).await
    } else {
        DocServer::json(200, &body).await
    }
}

fn doc_named_usage() -> Value {
    json!({"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30})
}

fn responses_named_usage() -> Value {
    json!({"input_tokens": 10, "output_tokens": 20, "total_tokens": 30})
}

#[tokio::test]
async fn fireworks_responses_usage_under_other_field_names_settles_estimated() {
    for stream in [false, true] {
        let server = responses_server(&doc_named_usage(), stream).await;
        let usage = responses_usage("fireworks_ai", &server, stream)
            .await
            .unwrap();
        assert_eq!(
            usage.usage_source,
            UsageSource::Estimated,
            "stream {stream}"
        );
        assert_eq!(usage.input_uncached, 0, "stream {stream}");
    }
}

#[tokio::test]
async fn fireworks_responses_usage_in_the_responses_shape_is_read() {
    for stream in [false, true] {
        let server = responses_server(&responses_named_usage(), stream).await;
        let usage = responses_usage("fireworks_ai", &server, stream)
            .await
            .unwrap();
        assert_eq!(
            (usage.usage_source, usage.input_uncached, usage.output_text),
            (UsageSource::Upstream, 10, 20),
            "stream {stream}"
        );
    }
}

#[tokio::test]
async fn a_spec_without_the_estimated_opt_in_refuses_unreadable_responses_usage() {
    for stream in [false, true] {
        let server = responses_server(&doc_named_usage(), stream).await;
        let err = responses_usage("xai", &server, stream).await.unwrap_err();
        assert_eq!(err.class, UpstreamErrorClass::Server, "stream {stream}");
    }
}

#[tokio::test]
async fn fireworks_unreadable_chat_usage_settles_estimated_and_other_specs_refuse() {
    let body = completion(
        json!({"role": "assistant", "content": "x"}),
        json!("stop"),
        json!({"prompt_tokens": 10, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 99}}),
        json!({}),
    );
    let server = DocServer::json(200, &body).await;
    let (_, usage) = complete("fireworks_ai", &server, chat_request("m", json!({}))).await;
    assert_eq!(usage.usage_source, UsageSource::Estimated);
    let err = chat_outcome("groq", &server, chat_request("m", json!({})))
        .await
        .expect_err("groq keeps refusing unreadable usage");
    assert_eq!(err.class, UpstreamErrorClass::Server);
}

async fn embeddings_usage(provider: &str, server: &DocServer) -> Result<Usage, UpstreamError> {
    let adapter = adapter(provider);
    let row = row(provider, &server.base(), "m");
    let base = Url::parse(&server.base()).unwrap();
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let creds = credentials(&adapter);
    let span = tracing::Span::none();
    let req: embeddings::Request =
        serde_json::from_value(json!({"model": "m", "input": "hi"})).unwrap();
    let (_, usage) = adapter.embed(call(req, &view, &creds, &span)).await?;
    Ok(usage)
}

fn embeddings_body(usage: &Value) -> Value {
    json!({
        "object": "list", "model": "m",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.5, 0.25]}],
        "usage": usage
    })
}

#[tokio::test]
async fn fireworks_embeddings_usage_without_prompt_tokens_settles_estimated_and_mistral_refuses() {
    let unreadable = embeddings_body(&json!({"total_tokens": 5}));
    let server = DocServer::json(200, &unreadable).await;
    let usage = embeddings_usage("fireworks_ai", &server).await.unwrap();
    assert_eq!(usage.usage_source, UsageSource::Estimated);
    let err = embeddings_usage("mistral", &server).await.unwrap_err();
    assert_eq!(err.class, UpstreamErrorClass::Server);
    let readable = embeddings_body(&json!({"prompt_tokens": 5, "total_tokens": 5}));
    let server = DocServer::json(200, &readable).await;
    let usage = embeddings_usage("fireworks_ai", &server).await.unwrap();
    assert_eq!(
        (usage.usage_source, usage.input_uncached),
        (UsageSource::Upstream, 5)
    );
}
