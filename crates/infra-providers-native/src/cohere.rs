//! `CohereAdapter`: Cohere's v2 API (design §7.3.8 #9, D13). Chat is `POST /v2/chat`, embeddings
//! `POST /v2/embed`; streams are server-sent events with typed events. The v2 chat request is
//! close to the OpenAI shape, but a tool result is a `tool` message, the text an assistant writes
//! before its tool calls is `tool_plan`, a tool choice is `REQUIRED` or `NONE`, `top_p` is `p`
//! and the stop list is `stop_sequences`. Citations become `url_citation` annotations. Usage is
//! `usage.billed_units` (authoritative over `usage.tokens`, §6.4); a stream whose `message-end`
//! carries no usage settles on the gateway's estimate. The api key belongs to the deployment's
//! owner: a call without one is refused and nothing is read from the host. Client media is
//! inline `data:` or https only. Embeddings take at most 96 texts per call (`max_batch`). Every
//! request goes through `Transport` (§8.14).

mod rerank;

use std::collections::BTreeSet;
use std::sync::Arc;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::{self, BoxStream};
use futures_util::{Stream, StreamExt};
use http::header::AUTHORIZATION;
use http::{HeaderMap, HeaderName, HeaderValue};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BilledUnits, BoundInputs, PRICE_MISSING, Unboundable, UpperBound, output_cap,
    price_upper_bound, require_prices, token_bound_usage,
};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::normalize::CohereBilledUnits;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_infra_http::{HttpClients, UrlPolicy};
use litellm_infra_providers_core::deadline::stream_by;
use litellm_infra_providers_core::media::gate_content;
use litellm_infra_providers_core::send::{Outbound, Sender};
use litellm_infra_providers_core::stream::{Frame, sse_frames};
use litellm_infra_providers_core::transport::PodRoute;
use litellm_ports::clock::Clock;
use litellm_ports::provider::{
    Call, CallResult, Capabilities, ChatProvider, CostBoundProvider, DeploymentView,
    EmbeddingsProvider, FrozenBody, FrozenRequest, Outcome, ParamMatrix, PriceLookup, Protocol,
    ProtocolSet, Provider, ProviderId, ProviderPorts, ResolvedCredentials, StreamItem,
    UpstreamError, upstream_model_of,
};
use litellm_protocol::{Extra, Nullable, chat, embeddings};
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

pub const PROVIDER_ID: &str = "cohere";
/// Most texts one embed call may carry (the v2 reference).
pub const EMBED_MAX_BATCH: u32 = 96;
/// Largest non-streaming response body read.
pub const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
/// Deployment parameter: the `thinking.token_budget` sent when a request turns reasoning on.
pub const PARAM_THINKING_TOKEN_BUDGET: &str = "thinking_token_budget";
/// Deployment parameter: the `input_type` of an embed call that names none.
pub const PARAM_EMBEDDING_INPUT_TYPE: &str = "embedding_input_type";
const DEFAULT_INPUT_TYPE: &str = "search_document";
const CHAT_PATH: &str = "/v2/chat";
const EMBED_PATH: &str = "/v2/embed";
const V2_SUFFIX: &str = "/v2";
const BEARER_PREFIX: &str = "Bearer ";
const MEDIA_GATE: &str = "cohere";
const REASONING: &str = "reasoning";
const OBJECT_COMPLETION: &str = "chat.completion";
const OBJECT_CHUNK: &str = "chat.completion.chunk";
const OBJECT_LIST: &str = "list";
const OBJECT_EMBEDDING: &str = "embedding";
const ASSISTANT: &str = "assistant";
const INPUT_TYPES: [&str; 5] = [
    "search_document",
    "search_query",
    "classification",
    "clustering",
    "image",
];
const TRUNCATIONS: [&str; 3] = ["NONE", "START", "END"];
/// Request fields the gateway answers itself; none of them reaches the upstream.
const GATEWAY_LEVEL: [&str; 5] = [
    "stream_options",
    "user",
    "store",
    "metadata",
    "service_tier",
];
/// Parameters the adapter forwards, in the names of the OpenAI request or Cohere's own.
const FORWARDED: [&str; 22] = [
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "stream",
    "tools",
    "tool_choice",
    "response_format",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "reasoning_effort",
    "documents",
    "citation_options",
    "safety_mode",
    "strict_tools",
    "encoding_format",
    "dimensions",
    "input_type",
    "truncate",
];
/// Statuses that reject a request before it runs (the v2 reference's 4xx list less 498, a
/// guardrail verdict that may follow generation). 498 is a `BadRequest` like any other 4xx, the
/// class the Python reference gives it (`exception_mapping_utils.py`: 400 and 498 raise
/// `BadRequestError`).
const PROVEN_ZERO: [u16; 6] = [400, 401, 403, 404, 422, 429];

/// What every adapter of one gateway shares.
#[derive(Clone)]
pub struct CohereDeps {
    pub http: HttpClients,
    /// The URL policy of gateway-wide deployments; an organization's deployment reaches public
    /// addresses only.
    pub global_policy: UrlPolicy,
    pub prices: Arc<dyn PriceLookup>,
    pub clock: Arc<dyn Clock>,
}

pub struct CohereAdapter {
    deps: CohereDeps,
    sender: Sender,
}

fn code_of(status: u16, _headers: &HeaderMap, _body: &[u8]) -> Option<String> {
    (status == 404).then(|| "model_not_found".to_owned())
}

impl CohereAdapter {
    pub fn new(deps: CohereDeps) -> CohereAdapter {
        let sender = Sender::new(
            deps.http.clone(),
            deps.global_policy.clone(),
            Arc::clone(&deps.clock),
            Vec::new(),
            code_of,
        );
        CohereAdapter { deps, sender }
    }

    /// Chat and embeddings are native. Messages and Responses calls reach it through the
    /// pipeline's bridges.
    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        ProviderPorts {
            chat: Some(Arc::clone(&adapter) as Arc<dyn ChatProvider>),
            messages: None,
            responses: None,
            completions: None,
            embeddings: Some(Arc::clone(&adapter) as Arc<dyn EmbeddingsProvider>),
            count_tokens: None,
            models: None,
            families: litellm_ports::provider::FamilyPorts {
                rerank: Some(
                    Arc::clone(&adapter) as Arc<dyn litellm_ports::provider::RerankProvider>
                ),
                ..litellm_ports::provider::FamilyPorts::default()
            },
            bound: adapter,
        }
    }

    /// The credentials of `key`: a bearer token.
    pub fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        let raw = key.expose().trim();
        if raw.is_empty() {
            return None;
        }
        let token = raw.strip_prefix(BEARER_PREFIX).unwrap_or(raw);
        Some(ResolvedCredentials::Header {
            name: AUTHORIZATION,
            value: SecretValue::new(format!("{BEARER_PREFIX}{token}")),
        })
    }
}

/// A failure before anything was sent.
fn refused(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

fn sent_failure(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        sent: true,
        ..refused(class)
    }
}

/// The upstream answered with bytes that are not the protocol's shape.
fn malformed() -> UpstreamError {
    sent_failure(UpstreamErrorClass::Server)
}

/// The upstream closed the connection cleanly before the event that ends a stream.
fn truncated() -> UpstreamError {
    sent_failure(UpstreamErrorClass::Connection)
}

/// A request the gateway cannot express to Cohere; the tenant's `BadRequest`.
fn unexpressible(what: &'static str) -> UpstreamError {
    tracing::debug!(what, "cohere_request_not_expressible");
    refused(UpstreamErrorClass::BadRequest)
}

/// A deployment configured in a way no request can be served with; the operator's fault.
fn misconfigured(what: &'static str) -> UpstreamError {
    tracing::error!(what, "cohere_deployment_misconfigured");
    refused(UpstreamErrorClass::Server)
}

// ---------------------------------------------------------------------------------------------
// The request direction
// ---------------------------------------------------------------------------------------------

fn matrix() -> ParamMatrix {
    ParamMatrix {
        supported: FORWARDED.iter().map(|name| (*name).to_owned()).collect(),
    }
}

/// The names of the parameters of a request that reach the upstream or ask for something the
/// adapter cannot do; the gateway-level fields are left out. `n = 1` is the default.
fn present_params(named: &[(&'static str, bool)], extra: &Extra, n: Option<u32>) -> Vec<String> {
    named
        .iter()
        .filter(|(_, set)| *set)
        .map(|(name, _)| (*name).to_owned())
        .chain(extra.keys().cloned())
        .chain((n.is_some_and(|n| n != 1)).then(|| "n".to_owned()))
        .filter(|name| !GATEWAY_LEVEL.contains(&name.as_str()))
        .collect()
}

/// Refuses an unsupported parameter under the `reject` policy; under `drop` the parameter is
/// simply not forwarded (the mapping below never reads it).
fn check_params(params: &[String], d: &DeploymentView<'_>) -> Result<(), UpstreamError> {
    let names: Vec<&str> = params.iter().map(String::as_str).collect();
    matrix()
        .check(&names, d.row.params.unsupported_params)
        .map(drop)
        .map_err(|unsupported| {
            tracing::debug!(param = %unsupported.name, "cohere_parameter_refused");
            refused(UpstreamErrorClass::BadRequest)
        })
}

fn chat_params(req: &chat::Request) -> Vec<String> {
    present_params(
        &[
            ("temperature", req.temperature.is_some()),
            ("top_p", req.top_p.is_some()),
            ("max_tokens", req.max_tokens.is_some()),
            ("max_completion_tokens", req.max_completion_tokens.is_some()),
            ("stop", req.stop.is_some()),
            ("stream", req.stream.is_some()),
            ("tools", req.tools.is_some()),
            ("tool_choice", req.tool_choice.is_some()),
            ("parallel_tool_calls", req.parallel_tool_calls.is_some()),
            ("response_format", req.response_format.is_some()),
            ("seed", req.seed.is_some()),
            ("reasoning_effort", req.reasoning_effort.is_some()),
            ("logprobs", req.logprobs.is_some()),
            ("top_logprobs", req.top_logprobs.is_some()),
            ("logit_bias", req.logit_bias.is_some()),
            ("presence_penalty", req.presence_penalty.is_some()),
            ("frequency_penalty", req.frequency_penalty.is_some()),
            ("modalities", req.modalities.is_some()),
            ("audio", req.audio.is_some()),
            ("prediction", req.prediction.is_some()),
            ("web_search_options", req.web_search_options.is_some()),
        ],
        &req.extra,
        req.n,
    )
}

fn smaller(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// The deployment's `thinking.token_budget`.
fn thinking_budget(d: &DeploymentView<'_>) -> Result<Option<u64>, UpstreamError> {
    d.provider_params
        .get(PARAM_THINKING_TOKEN_BUDGET)
        .map(|raw| {
            raw.parse::<u64>()
                .map_err(|_| misconfigured("invalid_thinking_token_budget"))
        })
        .transpose()
}

fn thinking_of(
    effort: Option<&str>,
    d: &DeploymentView<'_>,
) -> Result<Option<Value>, UpstreamError> {
    match effort {
        None => Ok(None),
        Some("none") => Ok(Some(json!({"type": "disabled"}))),
        Some(_) => {
            let mut thinking = Map::new();
            thinking.insert("type".to_owned(), json!("enabled"));
            if let Some(budget) = thinking_budget(d)? {
                thinking.insert("token_budget".to_owned(), json!(budget));
            }
            Ok(Some(Value::Object(thinking)))
        }
    }
}

fn function_tool(tool: &chat::Tool) -> Result<(String, Value), UpstreamError> {
    let function = match (tool.kind.as_str(), tool.function.as_ref()) {
        ("function", Some(function)) => function,
        _ => return Err(unexpressible("tool_type")),
    };
    let parameters = match &function.parameters {
        Some(raw) => {
            serde_json::from_str(raw.get()).map_err(|_| unexpressible("tool_parameters"))?
        }
        None => json!({"type": "object", "properties": {}}),
    };
    let mut wire = Map::new();
    wire.insert("name".to_owned(), json!(function.name));
    if let Some(description) = &function.description {
        wire.insert("description".to_owned(), json!(description));
    }
    wire.insert("parameters".to_owned(), parameters);
    Ok((
        function.name.clone(),
        json!({"type": "function", "function": wire}),
    ))
}

/// The tools and the tool choice: Cohere takes `REQUIRED` or `NONE`, so a named function is
/// `REQUIRED` over only that function.
fn tools_and_choice(
    req: &chat::Request,
) -> Result<(Option<Vec<Value>>, Option<&'static str>), UpstreamError> {
    let tools = req
        .tools
        .as_deref()
        .map(|tools| {
            tools
                .iter()
                .map(function_tool)
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?;
    let Some(choice) = &req.tool_choice else {
        return Ok((tools.map(values), None));
    };
    match choice {
        chat::ToolChoice::Mode(mode) if mode == "auto" => Ok((tools.map(values), None)),
        chat::ToolChoice::Mode(mode) if mode == "required" => {
            Ok((tools.map(values), Some("REQUIRED")))
        }
        chat::ToolChoice::Mode(mode) if mode == "none" => Ok((tools.map(values), Some("NONE"))),
        chat::ToolChoice::Named(named) => {
            let wanted = &named.function.name;
            let only: Vec<Value> = tools
                .into_iter()
                .flatten()
                .filter(|(name, _)| name == wanted)
                .map(|(_, tool)| tool)
                .collect();
            if only.is_empty() {
                return Err(unexpressible("tool_choice_names_no_tool"));
            }
            Ok((Some(only), Some("REQUIRED")))
        }
        _ => Err(unexpressible("tool_choice")),
    }
}

fn values(tools: Vec<(String, Value)>) -> Vec<Value> {
    tools.into_iter().map(|(_, tool)| tool).collect()
}

fn response_format(format: Option<&chat::ResponseFormat>) -> Result<Option<Value>, UpstreamError> {
    let Some(format) = format else {
        return Ok(None);
    };
    match format.kind.as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some(json!({"type": "json_object"}))),
        "json_schema" => {
            let schema = format
                .json_schema
                .as_ref()
                .and_then(|schema| schema.schema.as_ref())
                .ok_or_else(|| unexpressible("json_schema_missing"))?;
            let schema: Value = serde_json::from_str(schema.get())
                .map_err(|_| unexpressible("json_schema_unreadable"))?;
            Ok(Some(json!({"type": "json_object", "json_schema": schema})))
        }
        _ => Err(unexpressible("response_format")),
    }
}

fn stop_list(stop: Option<&chat::Stop>) -> Option<Vec<String>> {
    stop.map(|stop| match stop {
        chat::Stop::One(one) => vec![one.clone()],
        chat::Stop::Many(many) => many.clone(),
    })
}

fn message_text(content: Option<chat::Content>) -> Result<String, UpstreamError> {
    match content {
        None => Ok(String::new()),
        Some(chat::Content::Text(text)) => Ok(text),
        Some(chat::Content::Parts(parts)) => parts
            .into_iter()
            .map(|part| match part {
                chat::ContentPart::Text { text, .. } => Ok(text),
                chat::ContentPart::Refusal { refusal, .. } => Ok(refusal),
                _ => Err(unexpressible("content_part")),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|texts| texts.concat()),
    }
}

fn user_content(content: Option<chat::Content>) -> Result<Value, UpstreamError> {
    match content {
        None => Ok(json!("")),
        Some(chat::Content::Text(text)) => Ok(json!(text)),
        Some(chat::Content::Parts(parts)) => parts
            .into_iter()
            .map(|part| match part {
                chat::ContentPart::Text { text, .. } => Ok(json!({"type": "text", "text": text})),
                chat::ContentPart::ImageUrl { image_url, .. } => Ok(image_block(&image_url)),
                _ => Err(unexpressible("content_part")),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Value::Array),
    }
}

fn image_block(media: &chat::MediaUrl) -> Value {
    let (url, detail) = match media {
        chat::MediaUrl::Url(url) => (url.as_str(), None),
        chat::MediaUrl::Params(params) => (params.url.as_str(), params.detail.as_deref()),
    };
    let mut image = Map::new();
    image.insert("url".to_owned(), json!(url));
    if let Some(detail) = detail {
        image.insert("detail".to_owned(), json!(detail));
    }
    json!({"type": "image_url", "image_url": image})
}

fn wire_tool_calls(calls: &[chat::ToolCall]) -> Vec<Value> {
    calls
        .iter()
        .map(|call| {
            json!({
                "id": call.id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments},
            })
        })
        .collect()
}

fn assistant_message(message: &chat::Message, text: String) -> Value {
    let mut wire = Map::new();
    wire.insert("role".to_owned(), json!(ASSISTANT));
    let calls = message.tool_calls.as_deref().unwrap_or_default();
    let reasoning = message
        .reasoning_content
        .as_deref()
        .filter(|reasoning| !reasoning.is_empty());
    if !calls.is_empty() {
        wire.insert("tool_calls".to_owned(), json!(wire_tool_calls(calls)));
        if !text.is_empty() {
            wire.insert("tool_plan".to_owned(), json!(text));
        }
        if let Some(reasoning) = reasoning {
            wire.insert(
                "content".to_owned(),
                json!([{"type": "thinking", "thinking": reasoning}]),
            );
        }
        return Value::Object(wire);
    }
    let content = match reasoning {
        None => json!(text),
        Some(reasoning) => {
            let mut blocks = vec![json!({"type": "thinking", "thinking": reasoning})];
            if !text.is_empty() {
                blocks.push(json!({"type": "text", "text": text}));
            }
            json!(blocks)
        }
    };
    wire.insert("content".to_owned(), content);
    Value::Object(wire)
}

fn wire_message(message: &chat::Message) -> Result<Value, UpstreamError> {
    let content = message
        .parsed_content()
        .map_err(|_| unexpressible("content"))?;
    match message.role.as_str() {
        "system" | "developer" => Ok(json!({"role": "system", "content": message_text(content)?})),
        "user" => Ok(json!({"role": "user", "content": user_content(content)?})),
        "assistant" => Ok(assistant_message(message, message_text(content)?)),
        "tool" => {
            let id = message
                .tool_call_id
                .as_deref()
                .ok_or_else(|| unexpressible("tool_call_id_missing"))?;
            Ok(json!({"role": "tool", "tool_call_id": id, "content": message_text(content)?}))
        }
        _ => Err(unexpressible("message_role")),
    }
}

fn top_k(extra: &Extra) -> Result<Option<u64>, UpstreamError> {
    extra
        .get("top_k")
        .map(|value| value.as_u64().ok_or_else(|| unexpressible("top_k")))
        .transpose()
}

fn insert_some<T: serde::Serialize>(body: &mut Map<String, Value>, name: &str, value: Option<T>) {
    if let Some(value) = value {
        body.insert(name.to_owned(), json!(value));
    }
}

/// The `/v2/chat` body of `req`.
pub(crate) fn chat_body(
    req: &chat::Request,
    model: &str,
    d: &DeploymentView<'_>,
) -> Result<Value, UpstreamError> {
    gate_content(MEDIA_GATE, &req.messages)?;
    check_params(&chat_params(req), d)?;
    let messages = req
        .messages
        .iter()
        .map(wire_message)
        .collect::<Result<Vec<_>, _>>()?;
    let (tools, choice) = tools_and_choice(req)?;
    let mut body = Map::new();
    body.insert("model".to_owned(), json!(model));
    body.insert("messages".to_owned(), Value::Array(messages));
    body.insert("stream".to_owned(), json!(req.stream == Some(true)));
    insert_some(&mut body, "tools", tools);
    insert_some(&mut body, "tool_choice", choice);
    insert_some(
        &mut body,
        "response_format",
        response_format(req.response_format.as_ref())?,
    );
    insert_some(
        &mut body,
        "max_tokens",
        smaller(req.max_completion_tokens, req.max_tokens),
    );
    insert_some(&mut body, "temperature", req.temperature);
    insert_some(&mut body, "p", req.top_p);
    insert_some(&mut body, "k", top_k(&req.extra)?);
    insert_some(&mut body, "seed", req.seed);
    insert_some(&mut body, "frequency_penalty", req.frequency_penalty);
    insert_some(&mut body, "presence_penalty", req.presence_penalty);
    insert_some(&mut body, "stop_sequences", stop_list(req.stop.as_ref()));
    insert_some(
        &mut body,
        "thinking",
        thinking_of(req.reasoning_effort.as_deref(), d)?,
    );
    for name in [
        "documents",
        "citation_options",
        "safety_mode",
        "strict_tools",
    ] {
        insert_some(&mut body, name, req.extra.get(name));
    }
    Ok(Value::Object(body))
}

fn extra_choice(
    extra: &Extra,
    name: &'static str,
    allowed: &[&str],
) -> Result<Option<String>, UpstreamError> {
    extra
        .get(name)
        .map(|value| {
            value
                .as_str()
                .filter(|choice| allowed.contains(choice))
                .map(str::to_owned)
                .ok_or_else(|| unexpressible(name))
        })
        .transpose()
}

fn embed_params(req: &embeddings::Request) -> Vec<String> {
    present_params(
        &[
            ("encoding_format", req.encoding_format.is_some()),
            ("dimensions", req.dimensions.is_some()),
        ],
        &req.extra,
        None,
    )
}

fn texts_of(input: &embeddings::Input) -> Result<Vec<&str>, UpstreamError> {
    match input {
        embeddings::Input::Text(text) => Ok(vec![text.as_str()]),
        embeddings::Input::Texts(texts) => Ok(texts.iter().map(String::as_str).collect()),
        embeddings::Input::Tokens(_) | embeddings::Input::TokenArrays(_) => {
            Err(unexpressible("embedding_token_input"))
        }
    }
}

/// The `/v2/embed` body of `req` and the number of texts it carries.
pub(crate) fn embed_body(
    req: &embeddings::Request,
    model: &str,
    d: &DeploymentView<'_>,
) -> Result<(Value, usize), UpstreamError> {
    check_params(&embed_params(req), d)?;
    let texts = texts_of(&req.input)?;
    if texts.is_empty() || texts.len() > EMBED_MAX_BATCH as usize {
        return Err(unexpressible("embedding_batch_size"));
    }
    let input_type = match extra_choice(&req.extra, "input_type", &INPUT_TYPES)? {
        Some(choice) => choice,
        None => d
            .provider_params
            .get(PARAM_EMBEDDING_INPUT_TYPE)
            .map_or_else(
                || Ok(DEFAULT_INPUT_TYPE.to_owned()),
                |configured| {
                    INPUT_TYPES
                        .contains(&configured.as_str())
                        .then(|| configured.clone())
                        .ok_or_else(|| misconfigured("invalid_embedding_input_type"))
                },
            )?,
    };
    let kind = match req.encoding_format {
        Some(embeddings::EncodingFormat::Base64) => "base64",
        _ => "float",
    };
    let mut body = Map::new();
    body.insert("model".to_owned(), json!(model));
    body.insert("texts".to_owned(), json!(texts));
    body.insert("input_type".to_owned(), json!(input_type));
    body.insert("embedding_types".to_owned(), json!([kind]));
    insert_some(&mut body, "output_dimension", req.dimensions);
    insert_some(
        &mut body,
        "truncate",
        extra_choice(&req.extra, "truncate", &TRUNCATIONS)?,
    );
    let count = texts.len();
    Ok((Value::Object(body), count))
}

// ---------------------------------------------------------------------------------------------
// The response direction
// ---------------------------------------------------------------------------------------------

#[derive(Deserialize)]
struct WireFunction {
    name: String,
    #[serde(default)]
    arguments: Option<String>,
}

#[derive(Deserialize)]
struct WireCall {
    id: String,
    function: WireFunction,
}

#[derive(Deserialize)]
struct WireContent {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    thinking: Option<String>,
}

#[derive(Deserialize, Default)]
struct WireMessage {
    #[serde(default)]
    content: Option<Vec<WireContent>>,
    #[serde(default)]
    tool_plan: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<WireCall>>,
    #[serde(default)]
    citations: Option<Vec<Value>>,
}

#[derive(Deserialize, Default)]
struct WireUsage {
    #[serde(default)]
    billed_units: Option<Value>,
    #[serde(default)]
    tokens: Option<Value>,
}

#[derive(Deserialize)]
struct WireChat {
    id: String,
    #[serde(default)]
    finish_reason: Option<String>,
    message: WireMessage,
    #[serde(default)]
    usage: Option<WireUsage>,
}

/// What a response copies from the call: the model asked for and the time it was answered.
struct Meta {
    model: String,
    created: u64,
}

impl Meta {
    fn new(deps: &CohereDeps, model: &str) -> Meta {
        Meta {
            model: model.to_owned(),
            created: u64::try_from(deps.clock.now().as_second()).unwrap_or_default(),
        }
    }
}

/// The OpenAI finish reason of a Cohere one. `ERROR` and `TIMEOUT` mean the generation did not
/// finish: they are failures of an upstream that had accepted the request.
fn finish_reason(reason: Option<&str>) -> Result<&'static str, UpstreamError> {
    match reason {
        Some("COMPLETE" | "STOP_SEQUENCE") => Ok("stop"),
        Some("MAX_TOKENS") => Ok("length"),
        Some("TOOL_CALL") => Ok("tool_calls"),
        Some("TIMEOUT") => Err(sent_failure(UpstreamErrorClass::Timeout)),
        Some("ERROR") => Err(sent_failure(UpstreamErrorClass::Server)),
        _ => Err(malformed()),
    }
}

fn count_of(units: &Value, name: &str) -> Option<u64> {
    units.get(name).and_then(Value::as_u64)
}

/// The usage `billed_units` reports (authoritative, §6.4), with the search units of RAG as
/// service units; none reported is the gateway's estimate.
fn usage_of(usage: Option<&WireUsage>) -> Usage {
    let Some(units) = usage.and_then(|usage| usage.billed_units.as_ref()) else {
        return Usage::estimated();
    };
    let normalized = serde_json::from_value::<CohereBilledUnits>(units.clone())
        .map_err(|error| error.to_string())
        .and_then(|billed| billed.normalize().map_err(|error| error.to_string()));
    match normalized {
        Ok(mut usage) => {
            if let Some(searches) = count_of(units, "search_units").filter(|n| *n > 0) {
                usage.service.insert(
                    ServiceUnit::SearchQueries { tier: None },
                    Quantity::from_u64(searches),
                );
            }
            usage
        }
        Err(error) => {
            tracing::warn!(%error, "cohere_usage_not_normalizable");
            Usage::estimated()
        }
    }
}

/// The OpenAI usage numbers: the billed tokens, else the processed ones.
fn wire_usage(usage: Option<&WireUsage>) -> Option<chat::Usage> {
    let usage = usage?;
    let pick = |name: &str| {
        [usage.billed_units.as_ref(), usage.tokens.as_ref()]
            .into_iter()
            .flatten()
            .find_map(|units| count_of(units, name))
    };
    let (input, output) = (pick("input_tokens")?, pick("output_tokens")?);
    Some(chat::Usage {
        prompt_tokens: Some(input),
        completion_tokens: Some(output),
        total_tokens: input.checked_add(output),
        ..chat::Usage::default()
    })
}

/// One annotation per document source of every citation, the way the reference maps them: a
/// source without a URL is named `source:<id>`; a tool source carries no document and is skipped.
fn annotations_of(citations: &[Value]) -> Vec<Value> {
    citations
        .iter()
        .flat_map(|citation| {
            let start = citation.get("start").and_then(Value::as_u64).unwrap_or(0);
            let end = citation.get("end").and_then(Value::as_u64).unwrap_or(0);
            citation
                .get("sources")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter(|source| {
                    source.get("type").and_then(Value::as_str) == Some("document")
                        && source.get("document").is_some()
                })
                .map(move |source| {
                    let title = source
                        .get("document")
                        .and_then(|document| document.get("title"))
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    let id = source
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    let url = source
                        .get("url")
                        .and_then(Value::as_str)
                        .map_or_else(|| format!("source:{id}"), str::to_owned);
                    json!({
                        "type": "url_citation",
                        "url_citation": {
                            "start_index": start,
                            "end_index": end,
                            "title": title,
                            "url": url,
                        },
                    })
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

fn with_annotations(annotations: Vec<Value>) -> Extra {
    let mut extra = Extra::new();
    if !annotations.is_empty() {
        extra.insert("annotations".to_owned(), Value::Array(annotations));
    }
    extra
}

fn chat_response(bytes: &[u8], meta: &Meta) -> Result<(chat::Response, Usage), UpstreamError> {
    let wire: WireChat = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let finish = finish_reason(wire.finish_reason.as_deref())?;
    let message = wire.message;
    let blocks = message.content.unwrap_or_default();
    let text: String = blocks.iter().filter_map(|b| b.text.as_deref()).collect();
    let thinking: String = blocks
        .iter()
        .filter_map(|b| b.thinking.as_deref())
        .collect();
    let tool_calls: Vec<chat::ToolCall> = message
        .tool_calls
        .unwrap_or_default()
        .into_iter()
        .map(|call| chat::ToolCall {
            id: call.id,
            kind: "function".to_owned(),
            function: chat::FunctionCall {
                name: call.function.name,
                arguments: call.function.arguments.unwrap_or_default(),
                extra: Extra::new(),
            },
            extra: Extra::new(),
        })
        .collect();
    let content = if text.is_empty() {
        message.tool_plan.filter(|plan| !plan.is_empty())
    } else {
        Some(text)
    };
    let annotations = annotations_of(&message.citations.unwrap_or_default());
    let usage = wire.usage.unwrap_or_default();
    let assistant = chat::AssistantMessage {
        role: ASSISTANT.to_owned(),
        content: content.map_or(Nullable::Null, Nullable::Value),
        refusal: Nullable::Absent,
        tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
        reasoning_content: (!thinking.is_empty()).then_some(thinking),
        thinking_blocks: None,
        extra: with_annotations(annotations),
    };
    let response = chat::Response {
        id: wire.id,
        object: OBJECT_COMPLETION.to_owned(),
        created: meta.created,
        model: meta.model.clone(),
        choices: vec![chat::Choice {
            index: 0,
            message: assistant,
            finish_reason: Nullable::Value(finish.to_owned()),
            logprobs: Nullable::Absent,
            extra: Extra::new(),
        }],
        usage: wire_usage(Some(&usage)).map_or(Nullable::Absent, Nullable::Value),
        system_fingerprint: Nullable::Absent,
        service_tier: Nullable::Absent,
        extra: Extra::new(),
    };
    Ok((response, usage_of(Some(&usage))))
}

#[derive(Deserialize)]
struct EmbedMeta {
    #[serde(default)]
    billed_units: Option<Value>,
}

#[derive(Deserialize)]
struct EmbedReply {
    embeddings: Map<String, Value>,
    #[serde(default)]
    meta: Option<EmbedMeta>,
}

fn embed_usage(meta: Option<&EmbedMeta>) -> Result<(u64, Usage), UpstreamError> {
    let units = meta
        .and_then(|meta| meta.billed_units.as_ref())
        .ok_or_else(malformed)?;
    let billed: CohereBilledUnits =
        serde_json::from_value(units.clone()).map_err(|_| malformed())?;
    let mut usage = billed.normalize().map_err(|_| malformed())?;
    usage.requests = 1;
    let input = count_of(units, "input_tokens").ok_or_else(malformed)?;
    Ok((input, usage))
}

fn vectors_of(
    reply: &EmbedReply,
    kind: &str,
    count: usize,
) -> Result<Vec<embeddings::Vector>, UpstreamError> {
    let raw = reply.embeddings.get(kind).ok_or_else(malformed)?;
    let vectors = match kind {
        "base64" => serde_json::from_value::<Vec<String>>(raw.clone()).map(|items| {
            items
                .into_iter()
                .map(embeddings::Vector::Base64)
                .collect::<Vec<_>>()
        }),
        _ => serde_json::from_value::<Vec<Vec<f64>>>(raw.clone()).map(|items| {
            items
                .into_iter()
                .map(embeddings::Vector::Floats)
                .collect::<Vec<_>>()
        }),
    }
    .map_err(|_| malformed())?;
    if vectors.len() != count {
        return Err(malformed());
    }
    Ok(vectors)
}

fn embed_response(
    bytes: &[u8],
    model: &str,
    count: usize,
    base64: bool,
) -> Result<(embeddings::Response, Usage), UpstreamError> {
    let reply: EmbedReply = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let vectors = vectors_of(&reply, if base64 { "base64" } else { "float" }, count)?;
    let (input, usage) = embed_usage(reply.meta.as_ref())?;
    let data = vectors
        .into_iter()
        .zip(0u32..)
        .map(|(embedding, index)| embeddings::Embedding {
            object: OBJECT_EMBEDDING.to_owned(),
            index,
            embedding,
            extra: Extra::new(),
        })
        .collect();
    let response = embeddings::Response {
        object: OBJECT_LIST.to_owned(),
        data,
        model: model.to_owned(),
        usage: embeddings::Usage {
            prompt_tokens: Some(input),
            total_tokens: Some(input),
            extra: Extra::new(),
        },
        extra: Extra::new(),
    };
    Ok((response, usage))
}

// ---------------------------------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------------------------------

fn chunk_of(
    meta: &Meta,
    id: Option<&str>,
    delta: chat::Delta,
    finish: Option<&str>,
) -> chat::Chunk {
    chat::Chunk {
        id: id.map(str::to_owned),
        object: Some(OBJECT_CHUNK.to_owned()),
        created: Some(meta.created),
        model: Some(meta.model.clone()),
        choices: vec![chat::ChunkChoice {
            index: 0,
            delta,
            finish_reason: finish.map_or(Nullable::Absent, |reason| {
                Nullable::Value(reason.to_owned())
            }),
            logprobs: Nullable::Absent,
            extra: Extra::new(),
        }],
        usage: Nullable::Absent,
        system_fingerprint: Nullable::Absent,
        service_tier: Nullable::Absent,
        extra: Extra::new(),
    }
}

fn text_delta(text: &str) -> chat::Delta {
    chat::Delta {
        content: Nullable::Value(text.to_owned()),
        ..chat::Delta::default()
    }
}

fn tool_delta(
    index: u32,
    id: Option<&str>,
    name: Option<&str>,
    arguments: Option<&str>,
) -> chat::Delta {
    chat::Delta {
        tool_calls: Some(vec![chat::ToolCallDelta {
            index,
            id: id.map(str::to_owned),
            kind: id.map(|_| "function".to_owned()),
            function: Some(chat::FunctionCallDelta {
                name: name.map(str::to_owned),
                arguments: arguments.map(str::to_owned),
                extra: Extra::new(),
            }),
            extra: Extra::new(),
        }]),
        ..chat::Delta::default()
    }
}

fn str_at<'a>(event: &'a Value, path: &[&str]) -> Option<&'a str> {
    path.iter()
        .try_fold(event, |value, key| value.get(*key))
        .and_then(Value::as_str)
}

fn index_of(event: &Value) -> Result<u32, UpstreamError> {
    event
        .get("index")
        .and_then(Value::as_u64)
        .and_then(|index| u32::try_from(index).ok())
        .ok_or_else(malformed)
}

/// What one event of the stream turns into.
enum Translated {
    Skip,
    Chunk(Box<chat::Chunk>),
    End(Box<chat::Chunk>, Usage),
}

/// What a stream remembers between its events.
#[derive(Default)]
struct StreamIds {
    id: Option<String>,
}

fn chunk_event(meta: &Meta, state: &StreamIds, delta: chat::Delta) -> Translated {
    Translated::Chunk(Box::new(chunk_of(meta, state.id.as_deref(), delta, None)))
}

fn translate(
    state: &mut StreamIds,
    meta: &Meta,
    event: &Value,
) -> Result<Translated, UpstreamError> {
    let kind = event
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(malformed)?;
    let message = ["delta", "message"];
    match kind {
        "message-start" => {
            state.id = event.get("id").and_then(Value::as_str).map(str::to_owned);
            let delta = chat::Delta {
                role: Nullable::Value(ASSISTANT.to_owned()),
                content: Nullable::Value(String::new()),
                ..chat::Delta::default()
            };
            Ok(chunk_event(meta, state, delta))
        }
        "content-delta" => {
            let content = [&message[..], &["content"]].concat();
            if let Some(text) = str_at(event, &[&content[..], &["text"]].concat()) {
                return Ok(chunk_event(meta, state, text_delta(text)));
            }
            let thinking =
                str_at(event, &[&content[..], &["thinking"]].concat()).ok_or_else(malformed)?;
            Ok(chunk_event(
                meta,
                state,
                chat::Delta {
                    reasoning_content: Some(thinking.to_owned()),
                    ..chat::Delta::default()
                },
            ))
        }
        "tool-plan-delta" => {
            let plan =
                str_at(event, &[&message[..], &["tool_plan"]].concat()).ok_or_else(malformed)?;
            Ok(chunk_event(meta, state, text_delta(plan)))
        }
        "tool-call-start" => {
            let call = [&message[..], &["tool_calls"]].concat();
            let id = str_at(event, &[&call[..], &["id"]].concat()).ok_or_else(malformed)?;
            let name = str_at(event, &[&call[..], &["function", "name"]].concat())
                .ok_or_else(malformed)?;
            let arguments =
                str_at(event, &[&call[..], &["function", "arguments"]].concat()).unwrap_or("");
            Ok(chunk_event(
                meta,
                state,
                tool_delta(index_of(event)?, Some(id), Some(name), Some(arguments)),
            ))
        }
        "tool-call-delta" => {
            let call = [&message[..], &["tool_calls", "function", "arguments"]].concat();
            let arguments = str_at(event, &call).ok_or_else(malformed)?;
            Ok(chunk_event(
                meta,
                state,
                tool_delta(index_of(event)?, None, None, Some(arguments)),
            ))
        }
        "citation-start" => {
            let citation = event
                .get("delta")
                .and_then(|delta| delta.get("message"))
                .and_then(|message| message.get("citations"))
                .ok_or_else(malformed)?;
            let delta = chat::Delta {
                extra: with_annotations(annotations_of(std::slice::from_ref(citation))),
                ..chat::Delta::default()
            };
            Ok(chunk_event(meta, state, delta))
        }
        "message-end" => {
            let delta = event.get("delta").ok_or_else(malformed)?;
            let finish = finish_reason(delta.get("finish_reason").and_then(Value::as_str))?;
            let usage: Option<WireUsage> = delta
                .get("usage")
                .map(|raw| serde_json::from_value(raw.clone()).map_err(|_| malformed()))
                .transpose()?;
            let last = chunk_of(
                meta,
                state.id.as_deref(),
                chat::Delta::default(),
                Some(finish),
            );
            Ok(Translated::End(Box::new(last), usage_of(usage.as_ref())))
        }
        _ => Ok(Translated::Skip),
    }
}

enum Stage {
    Reading,
    /// `message-end` was forwarded; the stream's usage is next.
    Usage(Usage),
    Over,
}

struct StreamState {
    frames: BoxStream<'static, Result<Frame, UpstreamError>>,
    meta: Meta,
    ids: StreamIds,
    stage: Stage,
}

/// The chunks of `frames` and, after `message-end`, the usage it reports. Nothing after
/// `message-end` is read.
fn events(
    frames: BoxStream<'static, Result<Frame, UpstreamError>>,
    meta: Meta,
) -> impl Stream<Item = Result<StreamItem<chat::Chunk>, UpstreamError>> + Send + 'static {
    let state = StreamState {
        frames,
        meta,
        ids: StreamIds::default(),
        stage: Stage::Reading,
    };
    stream::unfold(Some(state), |state| async move {
        let mut state = state?;
        match std::mem::replace(&mut state.stage, Stage::Over) {
            Stage::Over => None,
            Stage::Usage(usage) => Some((Ok(StreamItem::Usage(usage)), None)),
            Stage::Reading => match next_chunk(&mut state).await {
                Ok(item) => Some((Ok(item), Some(state))),
                Err(error) => Some((Err(error), None)),
            },
        }
    })
}

async fn next_chunk(state: &mut StreamState) -> Result<StreamItem<chat::Chunk>, UpstreamError> {
    loop {
        let data = match state.frames.next().await {
            None => return Err(truncated()),
            Some(Err(error)) => return Err(error),
            Some(Ok(Frame::Sse(event))) => event.data,
            Some(Ok(_)) => return Err(malformed()),
        };
        if data.trim().is_empty() {
            continue;
        }
        let event: Value = serde_json::from_str(&data).map_err(|_| malformed())?;
        match translate(&mut state.ids, &state.meta, &event)? {
            Translated::Skip => {}
            Translated::Chunk(chunk) => {
                state.stage = Stage::Reading;
                return Ok(StreamItem::Event(*chunk));
            }
            Translated::End(chunk, usage) => {
                state.stage = Stage::Usage(usage);
                return Ok(StreamItem::Event(*chunk));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Sending
// ---------------------------------------------------------------------------------------------

fn endpoint(base: &Url, path: &str) -> Url {
    let mut url = base.clone();
    let root = base.path().trim_end_matches('/');
    let root = root.strip_suffix(V2_SUFFIX).unwrap_or(root);
    url.set_path(&format!("{root}{path}"));
    url
}

/// The bearer header of the call; a call without a credential of its own is refused, never given
/// the host's.
fn authorize(credentials: &ResolvedCredentials) -> Result<HeaderMap, UpstreamError> {
    let ResolvedCredentials::Header { name, value } = credentials else {
        tracing::error!("cohere_call_without_credentials");
        return Err(refused(UpstreamErrorClass::Auth));
    };
    let mut value =
        HeaderValue::from_str(value.expose()).map_err(|_| refused(UpstreamErrorClass::Auth))?;
    value.set_sensitive(true);
    let mut headers = HeaderMap::new();
    headers.insert(HeaderName::clone(name), value);
    Ok(headers)
}

impl CohereAdapter {
    fn post(
        &self,
        call_deployment: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
        route: PodRoute<'_>,
        path: &str,
        body: &Value,
        streaming: bool,
    ) -> Result<Outbound, UpstreamError> {
        let bytes = serde_json::to_vec(body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let url = endpoint(call_deployment.base_url, path);
        self.sender.post(
            call_deployment,
            route,
            &url,
            authorize(credentials)?,
            Bytes::from(bytes),
            streaming,
        )
    }

    async fn chat_call(
        &self,
        call: Call<'_, chat::Request>,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        let d = call.deployment;
        let model = upstream_model_of(d.row, d.captured_model);
        let body = chat_body(&call.request, &model, d)?;
        let streaming = call.request.stream == Some(true);
        let out = self.post(
            d,
            call.credentials,
            PodRoute::of(&call),
            CHAT_PATH,
            &body,
            streaming,
        )?;
        let meta = Meta::new(&self.deps, &model);
        if !streaming {
            let bytes = self
                .sender
                .exchange(out, &call.timeouts, call.request_budget, MAX_RESPONSE_BYTES)
                .await?;
            let (response, usage) = chat_response(&bytes, &meta)?;
            return Ok(Outcome::Complete(response, usage));
        }
        let (response, first_by) = self
            .sender
            .open(out, &call.timeouts, call.request_budget)
            .await?;
        let frames = sse_frames(response.into_stream()).boxed();
        Ok(Outcome::Stream(
            stream_by(
                events(frames, meta),
                first_by,
                call.timeouts.idle,
                |item| matches!(item, StreamItem::Event(chunk) if chunk.carries_content()),
            )
            .boxed(),
        ))
    }

    async fn embed_call(
        &self,
        call: Call<'_, embeddings::Request>,
    ) -> Result<(embeddings::Response, Usage), UpstreamError> {
        let d = call.deployment;
        let model = upstream_model_of(d.row, d.captured_model);
        let (body, count) = embed_body(&call.request, &model, d)?;
        let base64 = call.request.encoding_format == Some(embeddings::EncodingFormat::Base64);
        let out = self.post(
            d,
            call.credentials,
            PodRoute::of(&call),
            EMBED_PATH,
            &body,
            false,
        )?;
        let bytes = self
            .sender
            .exchange(out, &call.timeouts, call.request_budget, MAX_RESPONSE_BYTES)
            .await?;
        embed_response(&bytes, &model, count, base64)
    }
}

// ---------------------------------------------------------------------------------------------
// The provider ports
// ---------------------------------------------------------------------------------------------

impl Provider for CohereAdapter {
    fn credentials_for(
        &self,
        key: &litellm_util::secret::SecretValue,
    ) -> Option<litellm_ports::provider::ResolvedCredentials> {
        Self::credentials_for(self, key)
    }

    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        let native = ProtocolSet::EMPTY
            .with(Protocol::Chat)
            .with(Protocol::Embeddings);
        Capabilities {
            native,
            params: matrix(),
            usage_source: native
                .iter()
                .map(|protocol| (protocol, UsageSource::Upstream))
                .collect(),
            max_batch: Some(EMBED_MAX_BATCH),
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }

    fn proven_zero_statuses(&self, _: &DeploymentView<'_>) -> BTreeSet<u16> {
        PROVEN_ZERO.into_iter().collect()
    }
}

impl ChatProvider for CohereAdapter {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat::Request>,
    ) -> CallResult<'a, chat::Response, chat::Chunk> {
        Box::pin(self.chat_call(call))
    }
}

impl EmbeddingsProvider for CohereAdapter {
    fn embed<'a>(
        &'a self,
        call: Call<'a, embeddings::Request>,
    ) -> BoxFuture<'a, Result<(embeddings::Response, Usage), UpstreamError>> {
        Box::pin(self.embed_call(call))
    }
}

// ---------------------------------------------------------------------------------------------
// The cost bound
// ---------------------------------------------------------------------------------------------

const fn fail(unit: &'static str, reason: &'static str) -> Unboundable {
    Unboundable { unit, reason }
}

/// The reasoning the request turns on, which `thinking.token_budget` bounds: an explicit effort
/// other than `none`, or a reasoning model asked nothing.
fn reasoning_active(body: &chat::Request, model_reasons: bool) -> bool {
    match body.reasoning_effort.as_deref() {
        Some("none") => false,
        Some(_) => true,
        None => model_reasons,
    }
}

impl CohereAdapter {
    /// The output the request may produce: chat `max_tokens` (the model's maximum when none is
    /// sent) plus the thinking budget the call sends; embeddings produce none. RAG documents are
    /// billed in search units that no parameter bounds.
    fn output_bound(
        req: &FrozenRequest,
        d: &DeploymentView<'_>,
        max_output: Option<u64>,
        model_reasons: bool,
    ) -> Result<u64, Unboundable> {
        let body = match &req.body {
            FrozenBody::Embeddings(_) => return Ok(0),
            FrozenBody::Chat(body) => body,
            FrozenBody::Messages(_)
            | FrozenBody::Completions(_)
            | FrozenBody::Responses(_)
            | FrozenBody::GenerateContent(_)
            | FrozenBody::Interactions(_)
            | FrozenBody::Media(_)
            | FrozenBody::AssistantsRun(_) => {
                return Err(fail("output_text", "protocol_not_served"));
            }
        };
        if body.extra.contains_key("documents") {
            return Err(fail("server_tool_calls", "search_units_unbounded"));
        }
        let cap = output_cap(
            smaller(body.max_completion_tokens, body.max_tokens),
            None,
            max_output,
        )?;
        if !reasoning_active(body, model_reasons) {
            return Ok(cap);
        }
        let budget = thinking_budget(d)
            .ok()
            .flatten()
            .filter(|_| body.reasoning_effort.is_some())
            .ok_or(fail("output_reasoning", "reasoning_not_in_cap"))?;
        cap.checked_add(budget)
            .ok_or(fail("output_text", "overflow"))
    }

    /// The texts one call sends: an embeddings call sends every text of its batch.
    fn input_count(req: &FrozenRequest) -> u64 {
        let count = match &req.body {
            FrozenBody::Embeddings(body) => match &body.input {
                embeddings::Input::Text(_) | embeddings::Input::Tokens(_) => 1,
                embeddings::Input::Texts(texts) => texts.len(),
                embeddings::Input::TokenArrays(arrays) => arrays.len(),
            },
            _ => 1,
        };
        u64::try_from(count).unwrap_or(u64::MAX).max(1)
    }
}

impl CostBoundProvider for CohereAdapter {
    /// §7.3.8: input is the catalog context window, output `max_tokens` (plus the thinking
    /// budget when the call sends one) at the catalog price; images, RAG search units and
    /// reasoning without a budget cannot be bounded.
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        if let FrozenBody::Media(body) = &req.body {
            return self.rerank_bound(d, body, price, req.priced_at);
        }
        let model = upstream_model_of(d.row, d.captured_model);
        let entry = self
            .deps
            .prices
            .model_for(price, d.row, &self.id(), &model, req.priced_at)
            .ok_or(fail("cost", PRICE_MISSING))?;
        let ctx = PricingContext {
            at: self.deps.clock.now(),
            explicit_cache: false,
            price_version: *price,
        };
        let prices = &entry.lowered.prices;
        let adjustments = &entry.lowered.adjustments;
        // Ruling 118: the token prices before any image, cap or input check.
        let billed = match &req.body {
            FrozenBody::Embeddings(_) => BilledUnits::of(&Usage::estimated()).input_tokens(),
            _ => BilledUnits::of(&Usage::estimated())
                .input_tokens()
                .output_tokens(),
        };
        require_prices(prices, adjustments, &billed, &ctx)?;
        let caps = &entry.capabilities;
        if req.has_images {
            return Err(fail("image_in", "unbounded"));
        }
        let output = Self::output_bound(
            req,
            d,
            caps.max_output_tokens,
            caps.supports.contains(REASONING),
        )?;
        let window = caps
            .max_input_tokens
            .ok_or(fail("input_uncached", "missing_input"))?;
        let input = window
            .checked_mul(Self::input_count(req))
            .ok_or(fail("input_uncached", "overflow"))?;
        let inputs = BoundInputs {
            input_tokens: Some(input),
            output_cap: Some(output),
            n: req.n.max(1),
            streaming: req.streaming,
            ..BoundInputs::default()
        };
        let usage = token_bound_usage(prices, adjustments, &inputs, &Usage::estimated(), &ctx)?;
        price_upper_bound(prices, adjustments, &usage, &ctx)
    }
}
