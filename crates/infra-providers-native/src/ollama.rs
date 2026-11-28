//! `OllamaAdapter`: Ollama's native API (design §7.3.8, D13). Chat is `POST /api/chat`, text
//! completion `POST /api/generate`, embeddings `POST /api/embed` and the model list
//! `GET /api/tags`; streams are NDJSON. Usage is `prompt_eval_count` and `eval_count` of the final
//! frame and is taken from the first frame that says `done` and from nowhere else: a frame after
//! it is never read, a count in an earlier frame is ignored. A final frame without both counts
//! settles on the gateway's estimate. Ollama generates without limit unless `num_predict` is
//! sent (§7.3.8 note 6), so a generative call without an output cap is refused before anything is
//! sent. Every request goes through `Transport` (§8.14): the target is a local or private
//! address, reachable only where the configured URL policy allows it.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::{self, BoxStream};
use futures_util::{Stream, StreamExt};
use http::header::{ACCEPT, CONTENT_TYPE};
use http::{HeaderMap, HeaderName, HeaderValue, Method};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BoundInputs, Unboundable, UpperBound, output_cap, price_upper_bound, token_bound_usage,
};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::decisions::ir::IrResponse;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_http::{HttpClients, OutboundResponse, UrlPolicy};
use litellm_infra_providers_core::deadline::{attempt_deadline, complete_by, stream_by};
use litellm_infra_providers_core::decisions::{Wire, answer, request_body};
use litellm_infra_providers_core::error::{classify, transport_error};
use litellm_infra_providers_core::retry_after::retry_after;
use litellm_infra_providers_core::stream::{Frame as Line, ndjson_frames};
use litellm_infra_providers_core::transport::{PodRoute, Transport};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::decisions::{DecisionsCall, DecisionsCaps, DecisionsProvider};
use litellm_ports::media::MediaBody;
use litellm_ports::provider::{
    Call, CallResult, Capabilities, ChatProvider, CompletionProvider, CostBoundProvider,
    DeploymentView, EmbeddingsProvider, FrozenBody, FrozenRequest, ListedModel,
    ModelListingProvider, Outcome, ParamMatrix, PriceLookup, Protocol, ProtocolSet, Provider,
    ProviderId, ProviderPorts, ResolvedCredentials, StreamItem, UnaryResult, UpstreamError,
    upstream_model_of,
};
use litellm_protocol::{Extra, Nullable, chat, completions, embeddings};
use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use serde_json::{Map, Value};
use url::Url;

pub const PROVIDER_ID: &str = "ollama";
/// Largest non-streaming response body read.
pub const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
/// Largest `/api/tags` body read: a model list is small, so a tight bound.
pub const MAX_TAGS_BYTES: usize = 1024 * 1024;
/// Largest error body read for classification.
pub const MAX_ERROR_BYTES: usize = 64 * 1024;
/// The public tokenizer that estimates this provider's input (D33).
pub const TOKENIZER: &str = "cl100k_base";
/// Deployment parameter: the output cap used when a call carries none.
pub const PARAM_DEFAULT_MAX_TOKENS: &str = "default_max_tokens";
/// Deployment parameter: `options.num_ctx` sent with every generative call.
pub const PARAM_NUM_CTX: &str = "num_ctx";
const DECISIONS_PATH: &str = "/v1/systemone";
const JSON: &str = "application/json";
const NDJSON: &str = "application/x-ndjson";
const ASSISTANT: &str = "assistant";
const REASONING: &str = "reasoning";
const IMAGE_PREFIX: &str = "image/";
const DATA_URL_BASE64: &str = ";base64,";
const OBJECT_COMPLETION: &str = "chat.completion";
const OBJECT_CHUNK: &str = "chat.completion.chunk";
const OBJECT_TEXT: &str = "text_completion";
const OBJECT_LIST: &str = "list";
const OBJECT_EMBEDDING: &str = "embedding";
/// Request fields the gateway answers itself; none of them reaches the upstream.
const GATEWAY_LEVEL: [&str; 5] = [
    "stream_options",
    "user",
    "store",
    "metadata",
    "service_tier",
];
/// Parameters the adapter forwards, in the names of the OpenAI request.
const FORWARDED: [&str; 16] = [
    "dimensions",
    "encoding_format",
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "stream",
    "tools",
    "response_format",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "reasoning_effort",
    "suffix",
];

/// What every adapter of one gateway shares.
#[derive(Clone)]
pub struct OllamaDeps {
    pub http: HttpClients,
    /// The URL policy of gateway-wide deployments (E-T5-1 ⑦); an organization's deployment
    /// reaches public addresses only.
    pub global_policy: UrlPolicy,
    pub prices: Arc<dyn PriceLookup>,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
}

#[derive(Clone)]
pub struct OllamaAdapter {
    deps: OllamaDeps,
}

impl OllamaAdapter {
    pub fn new(deps: OllamaDeps) -> OllamaAdapter {
        OllamaAdapter { deps }
    }

    /// Every port the adapter serves natively: chat, text completion, embeddings, model listing.
    /// Messages and Responses calls reach it through the pipeline's bridges.
    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        ProviderPorts {
            chat: Some(Arc::clone(&adapter) as Arc<dyn ChatProvider>),
            messages: None,
            responses: None,
            completions: Some(Arc::clone(&adapter) as Arc<dyn CompletionProvider>),
            embeddings: Some(Arc::clone(&adapter) as Arc<dyn EmbeddingsProvider>),
            count_tokens: None,
            models: Some(Arc::clone(&adapter) as Arc<dyn ModelListingProvider>),
            families: litellm_ports::provider::FamilyPorts {
                decisions: Some(Arc::clone(&adapter) as Arc<dyn DecisionsProvider>),
                ..litellm_ports::provider::FamilyPorts::default()
            },
            bound: adapter,
        }
    }

    /// The credentials of `key`: Ollama itself has no authentication, a reverse proxy in front of
    /// it takes a bearer token.
    pub fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(ResolvedCredentials::Header {
            name: HeaderName::from_static("authorization"),
            value: SecretValue::new(format!("Bearer {}", key.expose())),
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

/// The upstream closed the connection cleanly before the frame that ends a stream.
fn truncated() -> UpstreamError {
    sent_failure(UpstreamErrorClass::Connection)
}

fn after_send(err: &litellm_infra_http::HttpError) -> UpstreamError {
    UpstreamError {
        sent: true,
        ..transport_error(err)
    }
}

/// A request the gateway cannot express to Ollama; the tenant's `BadRequest`.
fn unexpressible(what: &'static str) -> UpstreamError {
    tracing::debug!(what, "ollama_request_not_expressible");
    refused(UpstreamErrorClass::BadRequest)
}

// ---------------------------------------------------------------------------------------------
// The request direction
// ---------------------------------------------------------------------------------------------

#[derive(Serialize, Default)]
struct Options {
    #[serde(skip_serializing_if = "Option::is_none")]
    num_predict: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    num_ctx: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frequency_penalty: Option<f64>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Think {
    On(bool),
    Level(&'static str),
}

#[derive(Serialize)]
struct WireToolCall {
    function: WireFunctionCall,
}

#[derive(Serialize)]
struct WireFunctionCall {
    name: String,
    arguments: Map<String, Value>,
}

#[derive(Serialize)]
struct WireMessage {
    role: &'static str,
    content: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    images: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<WireToolCall>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<String>,
}

#[derive(Serialize)]
struct WireTool<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    function: WireToolFunction<'a>,
}

#[derive(Serialize)]
struct WireToolFunction<'a> {
    name: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parameters: Option<&'a RawValue>,
}

#[derive(Serialize)]
struct ChatBody<'a> {
    model: &'a str,
    messages: Vec<WireMessage>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    format: Option<Value>,
    options: Options,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    think: Option<Think>,
}

#[derive(Serialize)]
struct GenerateBody<'a> {
    model: &'a str,
    prompt: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    suffix: Option<&'a str>,
    options: Options,
    stream: bool,
}

#[derive(Serialize)]
struct EmbedBody<'a> {
    model: &'a str,
    input: EmbedInput<'a>,
    truncate: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<u32>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum EmbedInput<'a> {
    One(&'a str),
    Many(&'a [String]),
}

/// The names of the parameters of a request that reach the upstream or ask for something the
/// adapter cannot do; the gateway-level fields are left out. `n = 1` is the default and is not
/// a parameter.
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

fn matrix() -> ParamMatrix {
    ParamMatrix {
        supported: FORWARDED.iter().map(|name| (*name).to_owned()).collect(),
    }
}

/// Refuses an unsupported parameter under the `reject` policy; under `drop` the parameter is
/// simply not forwarded (the mapping below never reads it).
fn check_params(params: &[String], d: &DeploymentView<'_>) -> Result<(), UpstreamError> {
    let names: Vec<&str> = params.iter().map(String::as_str).collect();
    matrix()
        .check(&names, d.row.params.unsupported_params)
        .map(drop)
        .map_err(|unsupported| {
            tracing::debug!(param = %unsupported.name, "ollama_parameter_refused");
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

fn completions_params(req: &completions::Request) -> Vec<String> {
    present_params(
        &[
            ("suffix", req.suffix.is_some()),
            ("max_tokens", req.max_tokens.is_some()),
            ("temperature", req.temperature.is_some()),
            ("top_p", req.top_p.is_some()),
            ("logprobs", req.logprobs.is_some()),
            ("echo", req.echo.is_some()),
            ("stop", req.stop.is_some()),
            ("presence_penalty", req.presence_penalty.is_some()),
            ("frequency_penalty", req.frequency_penalty.is_some()),
            ("best_of", req.best_of.is_some()),
            ("logit_bias", req.logit_bias.is_some()),
            ("seed", req.seed.is_some()),
        ],
        &req.extra,
        req.n,
    )
}

fn stop_list(stop: Option<&chat::Stop>) -> Option<Vec<String>> {
    stop.map(|stop| match stop {
        chat::Stop::One(one) => vec![one.clone()],
        chat::Stop::Many(many) => many.clone(),
    })
}

/// `options.top_k`, the one Ollama-specific sampling parameter the adapter takes from the
/// request's unnamed fields.
fn top_k(extra: &Extra) -> Result<Option<u64>, UpstreamError> {
    extra
        .get("top_k")
        .map(|value| value.as_u64().ok_or_else(|| unexpressible("top_k")))
        .transpose()
}

/// The cap sent as `options.num_predict`: the request's, else the deployment's configured
/// default. Without one Ollama would generate without limit.
fn num_predict(requested: Option<u64>, d: &DeploymentView<'_>) -> Result<u64, UpstreamError> {
    requested.or_else(|| default_max_tokens(d)).ok_or_else(|| {
        tracing::debug!("ollama_call_without_output_cap");
        refused(UpstreamErrorClass::BadRequest)
    })
}

/// The output cap the deployment names for a call that carries none.
fn default_max_tokens(d: &DeploymentView<'_>) -> Option<u64> {
    d.provider_params
        .get(PARAM_DEFAULT_MAX_TOKENS)
        .and_then(|raw| raw.parse::<u64>().ok())
}

fn num_ctx(d: &DeploymentView<'_>) -> Result<Option<u32>, UpstreamError> {
    d.provider_params
        .get(PARAM_NUM_CTX)
        .map(|raw| {
            raw.parse::<u32>().map_err(|_| {
                tracing::error!(deployment = %d.row.id, "ollama_num_ctx_is_not_a_number");
                refused(UpstreamErrorClass::Server)
            })
        })
        .transpose()
}

fn smaller(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

fn chat_options(req: &chat::Request, d: &DeploymentView<'_>) -> Result<Options, UpstreamError> {
    Ok(Options {
        num_predict: Some(num_predict(
            smaller(req.max_completion_tokens, req.max_tokens),
            d,
        )?),
        num_ctx: num_ctx(d)?,
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: top_k(&req.extra)?,
        seed: req.seed,
        stop: stop_list(req.stop.as_ref()),
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
    })
}

/// `reasoning_effort` as Ollama's `think`; `None` leaves the model's own default.
fn think_of(effort: Option<&str>) -> Result<Option<Think>, UpstreamError> {
    match effort {
        None => Ok(None),
        Some("none") => Ok(Some(Think::On(false))),
        Some("minimal" | "low") => Ok(Some(Think::Level("low"))),
        Some("medium") => Ok(Some(Think::Level("medium"))),
        Some("high") => Ok(Some(Think::Level("high"))),
        Some(_) => Err(unexpressible("reasoning_effort")),
    }
}

fn format_of(format: Option<&chat::ResponseFormat>) -> Result<Option<Value>, UpstreamError> {
    let Some(format) = format else {
        return Ok(None);
    };
    match format.kind.as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some(Value::String("json".to_owned()))),
        "json_schema" => format
            .json_schema
            .as_ref()
            .and_then(|schema| schema.schema.as_deref())
            .and_then(|schema| serde_json::from_str(schema.get()).ok())
            .map(Some)
            .ok_or_else(|| unexpressible("response_format")),
        _ => Err(unexpressible("response_format")),
    }
}

fn wire_tools(tools: Option<&[chat::Tool]>) -> Result<Vec<WireTool<'_>>, UpstreamError> {
    tools
        .into_iter()
        .flatten()
        .map(|tool| {
            let function = tool
                .function
                .as_ref()
                .filter(|_| tool.kind == "function")
                .ok_or_else(|| unexpressible("tools"))?;
            Ok(WireTool {
                kind: "function",
                function: WireToolFunction {
                    name: &function.name,
                    description: function.description.as_deref(),
                    parameters: function.parameters.as_deref(),
                },
            })
        })
        .collect()
}

/// The text and the base64 images of a message's content. A part that is neither text nor an
/// inline image cannot be expressed.
fn text_and_images(
    content: &Nullable<Box<RawValue>>,
) -> Result<(String, Vec<String>), UpstreamError> {
    let Some(raw) = content.value() else {
        return Ok((String::new(), Vec::new()));
    };
    let parsed: chat::Content =
        serde_json::from_str(raw.get()).map_err(|_| unexpressible("content"))?;
    let parts = match parsed {
        chat::Content::Text(text) => return Ok((text, Vec::new())),
        chat::Content::Parts(parts) => parts,
    };
    let mut text = String::new();
    let mut images = Vec::new();
    for part in parts {
        match part {
            chat::ContentPart::Text { text: piece, .. } => text.push_str(&piece),
            chat::ContentPart::ImageUrl { image_url, .. } => images.push(inline_image(&image_url)?),
            _ => return Err(unexpressible("content_part")),
        }
    }
    Ok((text, images))
}

/// The base64 payload of an inline `data:image/...;base64,` URL; the gateway fetches no URL for
/// a model server on a private network.
fn inline_image(url: &chat::MediaUrl) -> Result<String, UpstreamError> {
    let url = match url {
        chat::MediaUrl::Url(url) => url,
        chat::MediaUrl::Params(params) => &params.url,
    };
    url.strip_prefix("data:")
        .and_then(|rest| rest.split_once(DATA_URL_BASE64))
        .filter(|(mime, data)| mime.starts_with(IMAGE_PREFIX) && !data.is_empty())
        .map(|(_, data)| data.to_owned())
        .ok_or_else(|| unexpressible("image_url"))
}

/// The object a tool call's JSON-string `arguments` stand for.
fn arguments_object(arguments: &str) -> Result<Map<String, Value>, UpstreamError> {
    if arguments.trim().is_empty() {
        return Ok(Map::new());
    }
    match serde_json::from_str::<Value>(arguments) {
        Ok(Value::Object(object)) => Ok(object),
        _ => Err(unexpressible("tool_call_arguments")),
    }
}

fn wire_role(role: &str) -> Result<&'static str, UpstreamError> {
    match role {
        "system" | "developer" => Ok("system"),
        "user" => Ok("user"),
        ASSISTANT => Ok(ASSISTANT),
        "tool" => Ok("tool"),
        _ => Err(unexpressible("role")),
    }
}

fn wire_messages(messages: &[chat::Message]) -> Result<Vec<WireMessage>, UpstreamError> {
    let mut names: BTreeMap<&str, &str> = BTreeMap::new();
    messages
        .iter()
        .map(|message| {
            let (content, images) = text_and_images(&message.content)?;
            let tool_calls = message
                .tool_calls
                .iter()
                .flatten()
                .map(|call| {
                    names.insert(&call.id, &call.function.name);
                    Ok(WireToolCall {
                        function: WireFunctionCall {
                            name: call.function.name.clone(),
                            arguments: arguments_object(&call.function.arguments)?,
                        },
                    })
                })
                .collect::<Result<Vec<_>, UpstreamError>>()?;
            Ok(WireMessage {
                role: wire_role(&message.role)?,
                content,
                images,
                tool_calls,
                tool_name: message
                    .tool_call_id
                    .as_deref()
                    .and_then(|id| names.get(id))
                    .map(|name| (*name).to_owned()),
                thinking: message.reasoning_content.clone(),
            })
        })
        .collect()
}

fn chat_body<'a>(
    req: &'a chat::Request,
    model: &'a str,
    d: &DeploymentView<'_>,
) -> Result<ChatBody<'a>, UpstreamError> {
    check_params(&chat_params(req), d)?;
    Ok(ChatBody {
        model,
        messages: wire_messages(&req.messages)?,
        tools: wire_tools(req.tools.as_deref())?,
        format: format_of(req.response_format.as_ref())?,
        options: chat_options(req, d)?,
        stream: req.stream == Some(true),
        think: think_of(req.reasoning_effort.as_deref())?,
    })
}

fn prompt_of(prompt: &completions::Prompt) -> Result<&str, UpstreamError> {
    match prompt {
        completions::Prompt::Text(text) => Ok(text),
        completions::Prompt::Texts(texts) if texts.len() == 1 => texts
            .first()
            .map(String::as_str)
            .ok_or_else(|| unexpressible("prompt")),
        _ => Err(unexpressible("prompt")),
    }
}

fn generate_body<'a>(
    req: &'a completions::Request,
    model: &'a str,
    d: &DeploymentView<'_>,
) -> Result<GenerateBody<'a>, UpstreamError> {
    check_params(&completions_params(req), d)?;
    Ok(GenerateBody {
        model,
        prompt: prompt_of(&req.prompt)?,
        suffix: req.suffix.as_deref(),
        options: Options {
            num_predict: Some(num_predict(req.max_tokens, d)?),
            num_ctx: num_ctx(d)?,
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: top_k(&req.extra)?,
            seed: req.seed,
            stop: stop_list(req.stop.as_ref()),
            presence_penalty: req.presence_penalty,
            frequency_penalty: req.frequency_penalty,
        },
        stream: req.stream == Some(true),
    })
}

fn embed_body<'a>(
    req: &'a embeddings::Request,
    model: &'a str,
    d: &DeploymentView<'_>,
) -> Result<(EmbedBody<'a>, usize), UpstreamError> {
    let params = present_params(
        &[
            ("dimensions", req.dimensions.is_some()),
            ("encoding_format", req.encoding_format.is_some()),
        ],
        &req.extra,
        None,
    );
    check_params(&params, d)?;
    let (input, count) = match &req.input {
        embeddings::Input::Text(text) => (EmbedInput::One(text), 1),
        embeddings::Input::Texts(texts) => (EmbedInput::Many(texts), texts.len()),
        embeddings::Input::Tokens(_) | embeddings::Input::TokenArrays(_) => {
            return Err(unexpressible("embeddings_token_input"));
        }
    };
    Ok((
        EmbedBody {
            model,
            input,
            truncate: false,
            dimensions: req.dimensions,
        },
        count,
    ))
}

// ---------------------------------------------------------------------------------------------
// The response direction
// ---------------------------------------------------------------------------------------------

#[derive(Deserialize)]
struct WireReply {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    thinking: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ReplyToolCall>>,
}

#[derive(Deserialize)]
struct ReplyToolCall {
    function: ReplyFunction,
}

#[derive(Deserialize)]
struct ReplyFunction {
    name: String,
    #[serde(default)]
    arguments: Option<Value>,
}

/// One response body or stream line of `/api/chat` and `/api/generate`.
#[derive(Deserialize)]
struct Reply {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    created_at: Option<String>,
    #[serde(default)]
    message: Option<WireReply>,
    #[serde(default)]
    response: Option<String>,
    #[serde(default)]
    done: Option<bool>,
    #[serde(default)]
    done_reason: Option<String>,
    #[serde(default)]
    prompt_eval_count: Option<u64>,
    #[serde(default)]
    eval_count: Option<u64>,
    #[serde(default)]
    error: Option<Value>,
}

impl Reply {
    fn parse(text: &str) -> Result<Reply, UpstreamError> {
        let reply: Reply = serde_json::from_str(text).map_err(|_| malformed())?;
        match reply.error {
            Some(Value::Null) | None => Ok(reply),
            Some(_) => {
                tracing::debug!("ollama_error_in_a_response_body");
                Err(sent_failure(UpstreamErrorClass::Server))
            }
        }
    }

    fn is_done(&self) -> bool {
        self.done == Some(true)
    }

    /// Both counts, from the final frame; either one missing is an estimate.
    fn usage(&self) -> Usage {
        match (self.prompt_eval_count, self.eval_count) {
            (Some(input), Some(output)) => Usage {
                input_uncached: input,
                output_text: output,
                requests: 1,
                usage_source: UsageSource::Upstream,
                ..Usage::default()
            },
            _ => Usage::estimated(),
        }
    }

    fn wire_usage(&self) -> Option<chat::Usage> {
        let (input, output) = (self.prompt_eval_count?, self.eval_count?);
        Some(chat::Usage {
            prompt_tokens: Some(input),
            completion_tokens: Some(output),
            total_tokens: input.checked_add(output),
            ..chat::Usage::default()
        })
    }
}

/// Facts of one response that every chunk of it repeats.
struct Meta {
    id: String,
    created: u64,
    model: String,
}

impl Meta {
    fn new(deps: &OllamaDeps, model: &str) -> Meta {
        Meta {
            id: deps.ids.ulid().to_string().to_lowercase(),
            created: u64::try_from(deps.clock.now().as_second()).unwrap_or_default(),
            model: model.to_owned(),
        }
    }

    fn model_of(&self, reply: &Reply) -> String {
        reply.model.clone().unwrap_or_else(|| self.model.clone())
    }

    /// The time the upstream stamped the reply, else the call's.
    fn created_of(&self, reply: &Reply) -> u64 {
        reply
            .created_at
            .as_deref()
            .and_then(|stamp| stamp.parse::<jiff::Timestamp>().ok())
            .and_then(|at| u64::try_from(at.as_second()).ok())
            .unwrap_or(self.created)
    }
}

/// `length` is the only reason Ollama gives that is not a plain stop.
fn finish_reason(reason: Option<&str>, tool_calls: bool) -> &'static str {
    match (reason, tool_calls) {
        (Some("length"), _) => "length",
        (_, true) => "tool_calls",
        _ => "stop",
    }
}

/// A tool call as an OpenAI one: Ollama gives no id, so the call's position names it.
fn tool_calls_of(calls: Vec<ReplyToolCall>, first_index: u32) -> Vec<chat::ToolCall> {
    calls
        .into_iter()
        .zip(first_index..)
        .map(|(call, index)| chat::ToolCall {
            id: format!("call_{index}"),
            kind: "function".to_owned(),
            function: chat::FunctionCall {
                name: call.function.name,
                arguments: arguments_text(call.function.arguments),
                extra: Extra::new(),
            },
            extra: Extra::new(),
        })
        .collect()
}

fn arguments_text(arguments: Option<Value>) -> String {
    arguments
        .filter(|value| !value.is_null())
        .map_or_else(|| "{}".to_owned(), |value| value.to_string())
}

fn non_empty(text: Option<String>) -> Option<String> {
    text.filter(|text| !text.is_empty())
}

fn chat_response(reply: Reply, meta: &Meta) -> Result<(chat::Response, Usage), UpstreamError> {
    if !reply.is_done() {
        return Err(malformed());
    }
    let (usage, wire_usage) = (reply.usage(), reply.wire_usage());
    let model = meta.model_of(&reply);
    let created = meta.created_of(&reply);
    let finish = finish_reason(reply.done_reason.as_deref(), false);
    let message = reply.message.ok_or_else(malformed)?;
    let calls = tool_calls_of(message.tool_calls.unwrap_or_default(), 0);
    let finish = if calls.is_empty() {
        finish
    } else {
        finish_reason(reply.done_reason.as_deref(), true)
    };
    let content = match (non_empty(message.content), calls.is_empty()) {
        (Some(text), _) => Nullable::Value(text),
        (None, true) => Nullable::Value(String::new()),
        (None, false) => Nullable::Null,
    };
    let response = chat::Response {
        id: format!("chatcmpl-{}", meta.id),
        object: OBJECT_COMPLETION.to_owned(),
        created,
        model,
        choices: vec![chat::Choice {
            index: 0,
            message: chat::AssistantMessage {
                role: ASSISTANT.to_owned(),
                content,
                refusal: Nullable::Absent,
                tool_calls: (!calls.is_empty()).then_some(calls),
                reasoning_content: non_empty(message.thinking),
                thinking_blocks: None,
                extra: Extra::new(),
            },
            finish_reason: Nullable::Value(finish.to_owned()),
            logprobs: Nullable::Absent,
            extra: Extra::new(),
        }],
        usage: wire_usage.map_or(Nullable::Absent, Nullable::Value),
        system_fingerprint: Nullable::Absent,
        service_tier: Nullable::Absent,
        extra: Extra::new(),
    };
    Ok((response, usage))
}

fn completion_response(
    reply: Reply,
    meta: &Meta,
) -> Result<(completions::Response, Usage), UpstreamError> {
    if !reply.is_done() {
        return Err(malformed());
    }
    let usage = reply.usage();
    let response = completions::Response {
        id: format!("cmpl-{}", meta.id),
        object: OBJECT_TEXT.to_owned(),
        created: meta.created_of(&reply),
        model: meta.model_of(&reply),
        usage: reply.wire_usage(),
        choices: vec![completions::Choice {
            text: reply.response.clone().ok_or_else(malformed)?,
            index: 0,
            logprobs: Nullable::Absent,
            finish_reason: Nullable::Value(
                finish_reason(reply.done_reason.as_deref(), false).to_owned(),
            ),
            extra: Extra::new(),
        }],
        system_fingerprint: Nullable::Absent,
        extra: Extra::new(),
    };
    Ok((response, usage))
}

#[derive(Deserialize)]
struct EmbedReply {
    #[serde(default)]
    model: Option<String>,
    embeddings: Vec<Vec<f64>>,
    #[serde(default)]
    prompt_eval_count: Option<u64>,
}

fn embed_response(
    bytes: &[u8],
    model: &str,
    count: usize,
    base64: bool,
) -> Result<(embeddings::Response, Usage), UpstreamError> {
    let reply: EmbedReply = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    if reply.embeddings.len() != count {
        return Err(malformed());
    }
    let data = reply
        .embeddings
        .into_iter()
        .zip(0u32..)
        .map(|(vector, index)| embeddings::Embedding {
            object: OBJECT_EMBEDDING.to_owned(),
            index,
            embedding: if base64 {
                embeddings::Vector::Base64(base64_vector(&vector))
            } else {
                embeddings::Vector::Floats(vector)
            },
            extra: Extra::new(),
        })
        .collect();
    let prompt = reply.prompt_eval_count;
    let usage = prompt.map_or_else(Usage::estimated, |input| Usage {
        input_uncached: input,
        requests: 1,
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    });
    let response = embeddings::Response {
        object: OBJECT_LIST.to_owned(),
        data,
        model: reply.model.unwrap_or_else(|| model.to_owned()),
        usage: embeddings::Usage {
            prompt_tokens: prompt,
            total_tokens: prompt,
            extra: Extra::new(),
        },
        extra: Extra::new(),
    };
    Ok((response, usage))
}

/// The little-endian `f32`s of `vector`, base64 encoded (`encoding_format = base64`).
fn base64_vector(vector: &[f64]) -> String {
    let bytes: Vec<u8> = vector
        .iter()
        .flat_map(|value| (*value as f32).to_le_bytes())
        .collect();
    STANDARD.encode(bytes)
}

// ---------------------------------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------------------------------

/// How a stream turns replies into the chunks of its protocol.
trait Dialect: Send + 'static {
    type Resp: Send + 'static;
    type Chunk: Send + 'static;
    const PATH: &'static str;

    fn complete(reply: Reply, meta: &Meta) -> Result<(Self::Resp, Usage), UpstreamError>;
    fn chunk(state: &mut ChunkState, reply: Reply, meta: &Meta) -> Self::Chunk;
    fn carries_content(chunk: &Self::Chunk) -> bool;
}

/// What a stream remembers between its chunks.
#[derive(Default)]
struct ChunkState {
    first: bool,
    tool_calls: u32,
}

struct ChatDialect;

impl Dialect for ChatDialect {
    type Resp = chat::Response;
    type Chunk = chat::Chunk;
    const PATH: &'static str = "/api/chat";

    fn complete(reply: Reply, meta: &Meta) -> Result<(chat::Response, Usage), UpstreamError> {
        chat_response(reply, meta)
    }

    fn chunk(state: &mut ChunkState, reply: Reply, meta: &Meta) -> chat::Chunk {
        let done = reply.is_done();
        let (model, created) = (meta.model_of(&reply), meta.created_of(&reply));
        let finish = finish_reason(reply.done_reason.as_deref(), state.tool_calls > 0);
        let message = reply.message.unwrap_or(WireReply {
            content: None,
            thinking: None,
            tool_calls: None,
        });
        let first_index = state.tool_calls;
        let calls = tool_calls_of(message.tool_calls.unwrap_or_default(), first_index);
        state.tool_calls = state
            .tool_calls
            .saturating_add(u32::try_from(calls.len()).unwrap_or(u32::MAX));
        let role = if state.first {
            Nullable::Absent
        } else {
            Nullable::Value(ASSISTANT.to_owned())
        };
        state.first = true;
        let deltas: Vec<chat::ToolCallDelta> = calls
            .into_iter()
            .zip(first_index..)
            .map(|(call, index)| chat::ToolCallDelta {
                index,
                id: Some(call.id),
                kind: Some(call.kind),
                function: Some(chat::FunctionCallDelta {
                    name: Some(call.function.name),
                    arguments: Some(call.function.arguments),
                    extra: Extra::new(),
                }),
                extra: Extra::new(),
            })
            .collect();
        chat::Chunk {
            id: Some(format!("chatcmpl-{}", meta.id)),
            object: Some(OBJECT_CHUNK.to_owned()),
            created: Some(created),
            model: Some(model),
            choices: vec![chat::ChunkChoice {
                index: 0,
                delta: chat::Delta {
                    role,
                    content: non_empty(message.content).map_or(Nullable::Absent, Nullable::Value),
                    reasoning_content: non_empty(message.thinking),
                    tool_calls: (!deltas.is_empty()).then_some(deltas),
                    ..chat::Delta::default()
                },
                finish_reason: if done {
                    Nullable::Value(finish.to_owned())
                } else {
                    Nullable::Null
                },
                logprobs: Nullable::Absent,
                extra: Extra::new(),
            }],
            usage: Nullable::Absent,
            system_fingerprint: Nullable::Absent,
            service_tier: Nullable::Absent,
            extra: Extra::new(),
        }
    }

    fn carries_content(chunk: &chat::Chunk) -> bool {
        chunk.carries_content()
    }
}

struct GenerateDialect;

impl Dialect for GenerateDialect {
    type Resp = completions::Response;
    type Chunk = completions::Chunk;
    const PATH: &'static str = "/api/generate";

    fn complete(
        reply: Reply,
        meta: &Meta,
    ) -> Result<(completions::Response, Usage), UpstreamError> {
        completion_response(reply, meta)
    }

    fn chunk(_: &mut ChunkState, reply: Reply, meta: &Meta) -> completions::Chunk {
        let done = reply.is_done();
        completions::Chunk {
            id: format!("cmpl-{}", meta.id),
            object: OBJECT_TEXT.to_owned(),
            created: meta.created_of(&reply),
            model: meta.model_of(&reply),
            choices: vec![completions::Choice {
                text: reply.response.unwrap_or_default(),
                index: 0,
                logprobs: Nullable::Absent,
                finish_reason: if done {
                    Nullable::Value(finish_reason(reply.done_reason.as_deref(), false).to_owned())
                } else {
                    Nullable::Null
                },
                extra: Extra::new(),
            }],
            usage: None,
            system_fingerprint: Nullable::Absent,
            extra: Extra::new(),
        }
    }

    fn carries_content(chunk: &completions::Chunk) -> bool {
        chunk.chunk_carries_content()
    }
}

enum Stage {
    Reading,
    /// The final frame was forwarded; the stream's usage is next.
    Usage(Usage),
    Over,
}

struct StreamState {
    lines: BoxStream<'static, Result<Line, UpstreamError>>,
    meta: Meta,
    chunk: ChunkState,
    stage: Stage,
}

/// The chunks of `lines` and, once the frame that says `done` was forwarded, the usage it
/// reports. Nothing after that frame is read.
fn events<D: Dialect>(
    lines: BoxStream<'static, Result<Line, UpstreamError>>,
    meta: Meta,
) -> impl Stream<Item = Result<StreamItem<D::Chunk>, UpstreamError>> + Send + 'static {
    let state = StreamState {
        lines,
        meta,
        chunk: ChunkState::default(),
        stage: Stage::Reading,
    };
    stream::unfold(Some(state), |state| async move {
        let mut state = state?;
        match std::mem::replace(&mut state.stage, Stage::Over) {
            Stage::Over => None,
            Stage::Usage(usage) => Some((Ok(StreamItem::Usage(usage)), None)),
            Stage::Reading => {
                let item = next_chunk::<D>(&mut state).await;
                match item {
                    Ok(item) => Some((Ok(item), Some(state))),
                    Err(error) => Some((Err(error), None)),
                }
            }
        }
    })
}

async fn next_chunk<D: Dialect>(
    state: &mut StreamState,
) -> Result<StreamItem<D::Chunk>, UpstreamError> {
    let line = match state.lines.next().await {
        None => return Err(truncated()),
        Some(Err(error)) => return Err(error),
        Some(Ok(Line::Line(line))) => line,
        Some(Ok(_)) => return Err(malformed()),
    };
    let reply = Reply::parse(&line)?;
    if reply.is_done() {
        state.stage = Stage::Usage(reply.usage());
    } else {
        state.stage = Stage::Reading;
    }
    Ok(StreamItem::Event(D::chunk(
        &mut state.chunk,
        reply,
        &state.meta,
    )))
}

// ---------------------------------------------------------------------------------------------
// Sending
// ---------------------------------------------------------------------------------------------

/// What one attempt needs besides the request body.
struct Attempt<'a> {
    deployment: &'a DeploymentView<'a>,
    credentials: &'a ResolvedCredentials,
    timeouts: Timeouts,
    request_budget: Instant,
    route: PodRoute<'a>,
}

impl<'a> Attempt<'a> {
    fn of<R>(call: &Call<'a, R>) -> Attempt<'a> {
        Attempt {
            deployment: call.deployment,
            credentials: call.credentials,
            timeouts: call.timeouts,
            request_budget: call.request_budget,
            route: PodRoute::of(call),
        }
    }
}

struct Outbound {
    transport: Transport,
    request: http::Request<Bytes>,
}

fn endpoint(base: &Url, path: &str) -> Url {
    let mut url = base.clone();
    url.set_path(&format!("{}{path}", base.path().trim_end_matches('/')));
    url
}

fn authorize(
    headers: &mut HeaderMap,
    credentials: &ResolvedCredentials,
) -> Result<(), UpstreamError> {
    match credentials {
        ResolvedCredentials::None => Ok(()),
        ResolvedCredentials::Header { name, value } => {
            let mut value = HeaderValue::from_str(value.expose())
                .map_err(|_| refused(UpstreamErrorClass::Auth))?;
            value.set_sensitive(true);
            headers.insert(name.clone(), value);
            Ok(())
        }
        _ => Err(refused(UpstreamErrorClass::Auth)),
    }
}

impl OllamaAdapter {
    fn outbound(
        &self,
        attempt: &Attempt<'_>,
        method: Method,
        path: &str,
        body: Bytes,
        accept: &'static str,
    ) -> Result<Outbound, UpstreamError> {
        let url = endpoint(attempt.deployment.base_url, path);
        let mut headers = HeaderMap::new();
        headers.insert(ACCEPT, HeaderValue::from_static(accept));
        if method == Method::POST {
            headers.insert(CONTENT_TYPE, HeaderValue::from_static(JSON));
        }
        authorize(&mut headers, attempt.credentials)?;
        let mut request = http::Request::builder()
            .method(method)
            .uri(url.as_str())
            .body(body)
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        *request.headers_mut() = headers;
        let transport = Transport::new(
            self.deps.http.clone(),
            self.deps.global_policy.clone(),
            attempt.deployment,
            attempt.route,
        )?;
        Ok(Outbound { transport, request })
    }

    fn post<B: Serialize>(
        &self,
        attempt: &Attempt<'_>,
        path: &str,
        body: &B,
        accept: &'static str,
    ) -> Result<Outbound, UpstreamError> {
        let bytes = serde_json::to_vec(body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        self.outbound(attempt, Method::POST, path, Bytes::from(bytes), accept)
    }

    /// The response when its status is 2xx, else its classified failure.
    async fn success(&self, response: OutboundResponse) -> Result<OutboundResponse, UpstreamError> {
        if response.status.is_success() {
            return Ok(response);
        }
        let status = response.status.as_u16();
        let headers = response.headers.clone();
        let body = response
            .bytes_limited(MAX_ERROR_BYTES)
            .await
            .unwrap_or_default();
        let class = classify(status, &body, &[]);
        tracing::debug!(status, class = class.name(), "ollama_upstream_error");
        Err(UpstreamError {
            class,
            status: Some(status),
            provider_code: (status == 404).then(|| "model_not_found".to_owned()),
            retry_after: retry_after(&headers, &["retry-after"], self.deps.clock.now()),
            sent: true,
        })
    }

    /// One non-streaming exchange within `total_non_stream`: the body of a 2xx response.
    async fn exchange(
        &self,
        out: Outbound,
        timeouts: &Timeouts,
        budget: Instant,
        max_bytes: usize,
    ) -> Result<Bytes, UpstreamError> {
        let deadline = attempt_deadline(Instant::now(), timeouts.total_non_stream, budget);
        let attempt = async {
            let sent = out.transport.send(out.request, timeouts).await?;
            let response = self.success(sent.response).await?;
            response
                .bytes_limited(max_bytes)
                .await
                .map_err(|err| after_send(&err))
        };
        complete_by(attempt, deadline).await
    }

    /// A generative call: one reply, or the chunks of an NDJSON stream.
    async fn generate<D: Dialect>(
        &self,
        attempt: Attempt<'_>,
        out: Outbound,
        streaming: bool,
        model: &str,
    ) -> Result<Outcome<D::Resp, D::Chunk>, UpstreamError> {
        let meta = Meta::new(&self.deps, model);
        if !streaming {
            let bytes = self
                .exchange(
                    out,
                    &attempt.timeouts,
                    attempt.request_budget,
                    MAX_RESPONSE_BYTES,
                )
                .await?;
            let text = std::str::from_utf8(&bytes).map_err(|_| malformed())?;
            let reply = Reply::parse(text)?;
            let (response, usage) = D::complete(reply, &meta)?;
            return Ok(Outcome::Complete(response, usage));
        }
        let first_by = attempt_deadline(
            Instant::now(),
            attempt.timeouts.ttft,
            attempt.request_budget,
        );
        let timeouts = attempt.timeouts;
        let opened = async {
            let sent = out.transport.send(out.request, &timeouts).await?;
            self.success(sent.response).await
        };
        let response = complete_by(opened, first_by).await?;
        let lines = ndjson_frames(response.into_stream()).boxed();
        Ok(Outcome::Stream(
            stream_by(
                events::<D>(lines, meta),
                first_by,
                timeouts.idle,
                |item| matches!(item, StreamItem::Event(chunk) if D::carries_content(chunk)),
            )
            .boxed(),
        ))
    }

    async fn chat_call(
        &self,
        call: Call<'_, chat::Request>,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        let attempt = Attempt::of(&call);
        let model = upstream_model_of(call.deployment.row, call.deployment.captured_model);
        let body = chat_body(&call.request, &model, call.deployment)?;
        let streaming = body.stream;
        let out = self.post(
            &attempt,
            ChatDialect::PATH,
            &body,
            if streaming { NDJSON } else { JSON },
        )?;
        self.generate::<ChatDialect>(attempt, out, streaming, &model)
            .await
    }

    async fn complete_call(
        &self,
        call: Call<'_, completions::Request>,
    ) -> Result<Outcome<completions::Response, completions::Chunk>, UpstreamError> {
        let attempt = Attempt::of(&call);
        let model = upstream_model_of(call.deployment.row, call.deployment.captured_model);
        let body = generate_body(&call.request, &model, call.deployment)?;
        let streaming = body.stream;
        let out = self.post(
            &attempt,
            GenerateDialect::PATH,
            &body,
            if streaming { NDJSON } else { JSON },
        )?;
        self.generate::<GenerateDialect>(attempt, out, streaming, &model)
            .await
    }

    async fn embed_call(
        &self,
        call: Call<'_, embeddings::Request>,
    ) -> Result<(embeddings::Response, Usage), UpstreamError> {
        let attempt = Attempt::of(&call);
        let model = upstream_model_of(call.deployment.row, call.deployment.captured_model);
        let (body, count) = embed_body(&call.request, &model, call.deployment)?;
        let base64 = call.request.encoding_format == Some(embeddings::EncodingFormat::Base64);
        let out = self.post(&attempt, "/api/embed", &body, JSON)?;
        let bytes = self
            .exchange(
                out,
                &attempt.timeouts,
                attempt.request_budget,
                MAX_RESPONSE_BYTES,
            )
            .await?;
        embed_response(&bytes, &model, count, base64)
    }

    async fn decide_call(
        &self,
        call: Call<'_, DecisionsCall>,
    ) -> Result<(IrResponse, Usage), UpstreamError> {
        let attempt = Attempt::of(&call);
        let model = upstream_model_of(call.deployment.row, call.deployment.captured_model);
        let request = call.request.request;
        let body = request_body(Wire::SystemOne, &model, &request)?;
        let out = self.post(&attempt, DECISIONS_PATH, &body, JSON)?;
        let bytes = self
            .exchange(
                out,
                &attempt.timeouts,
                attempt.request_budget,
                MAX_RESPONSE_BYTES,
            )
            .await?;
        answer(Wire::SystemOne, &bytes, &request)
    }

    async fn list(
        &self,
        d: &DeploymentView<'_>,
        credentials: &ResolvedCredentials,
    ) -> Result<Vec<ListedModel>, UpstreamError> {
        let timeouts = Timeouts::default();
        let started = Instant::now();
        let attempt = Attempt {
            deployment: d,
            credentials,
            timeouts,
            request_budget: started
                .checked_add(timeouts.total_non_stream)
                .unwrap_or(started),
            route: PodRoute {
                session: None,
                attempt_index: 0,
            },
        };
        let out = self.outbound(&attempt, Method::GET, "/api/tags", Bytes::new(), JSON)?;
        let bytes = self
            .exchange(out, &timeouts, attempt.request_budget, MAX_TAGS_BYTES)
            .await?;
        let tags: Tags = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
        Ok(tags
            .models
            .into_iter()
            .map(|tag| ListedModel {
                created: tag
                    .modified_at
                    .and_then(|stamp| stamp.parse::<jiff::Timestamp>().ok())
                    .map(|at| at.as_second()),
                id: tag.name,
                owned_by: None,
            })
            .collect())
    }
}

#[derive(Deserialize)]
struct Tags {
    models: Vec<Tag>,
}

#[derive(Deserialize)]
struct Tag {
    name: String,
    #[serde(default)]
    modified_at: Option<String>,
}

// ---------------------------------------------------------------------------------------------
// The ports
// ---------------------------------------------------------------------------------------------

impl Provider for OllamaAdapter {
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
            .with(Protocol::TextCompletion)
            .with(Protocol::Embeddings)
            .with(Protocol::Decisions);
        Capabilities {
            native,
            params: matrix(),
            usage_source: native
                .iter()
                .map(|protocol| (protocol, UsageSource::Upstream))
                .collect(),
            max_batch: None,
            tokenizer: Some(TOKENIZER),
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

impl ChatProvider for OllamaAdapter {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat::Request>,
    ) -> CallResult<'a, chat::Response, chat::Chunk> {
        Box::pin(self.chat_call(call))
    }
}

impl CompletionProvider for OllamaAdapter {
    fn complete<'a>(
        &'a self,
        call: Call<'a, completions::Request>,
    ) -> CallResult<'a, completions::Response, completions::Chunk> {
        Box::pin(self.complete_call(call))
    }
}

impl EmbeddingsProvider for OllamaAdapter {
    fn embed<'a>(
        &'a self,
        call: Call<'a, embeddings::Request>,
    ) -> BoxFuture<'a, Result<(embeddings::Response, Usage), UpstreamError>> {
        Box::pin(self.embed_call(call))
    }
}

impl DecisionsProvider for OllamaAdapter {
    fn caps(&self, _: &DeploymentView<'_>) -> DecisionsCaps {
        DecisionsCaps::default()
    }

    fn decide<'a>(&'a self, call: Call<'a, DecisionsCall>) -> UnaryResult<'a, IrResponse> {
        Box::pin(self.decide_call(call))
    }
}

impl ModelListingProvider for OllamaAdapter {
    fn list_models<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
    ) -> BoxFuture<'a, Result<Vec<ListedModel>, UpstreamError>> {
        Box::pin(self.list(d, c))
    }
}

// ---------------------------------------------------------------------------------------------
// The cost bound
// ---------------------------------------------------------------------------------------------

const fn fail(unit: &'static str, reason: &'static str) -> Unboundable {
    Unboundable { unit, reason }
}

impl OllamaAdapter {
    /// The output cap the request sends; embeddings produce none.
    /// The cap the call sends (the request's, else the deployment's default) must not exceed the
    /// model's own output limit the bound is computed under: a call that would send more than it
    /// is bounded at is refused as unboundable.
    fn output_bound(
        req: &FrozenRequest,
        max_output: Option<u64>,
        default_cap: Option<u64>,
        reasoning: bool,
    ) -> Result<u64, Unboundable> {
        let requested = match &req.body {
            FrozenBody::Embeddings(_) => return Ok(0),
            FrozenBody::Chat(body) => smaller(body.max_completion_tokens, body.max_tokens),
            FrozenBody::Completions(body) => body.max_tokens,
            FrozenBody::Media(MediaBody::Decisions(call)) => {
                Some(call.request.output_token_bound())
            }
            FrozenBody::Messages(_)
            | FrozenBody::Responses(_)
            | FrozenBody::GenerateContent(_)
            | FrozenBody::Interactions(_)
            | FrozenBody::Media(_) => {
                return Err(fail("output_text", "protocol_not_served"));
            }
        };
        if reasoning {
            return Err(fail("output_reasoning", "reasoning_not_in_cap"));
        }
        let sent = requested.or(default_cap);
        if sent.zip(max_output).is_some_and(|(sent, max)| sent > max) {
            return Err(fail("output_text", "cap_above_model_limit"));
        }
        output_cap(sent, None, max_output)
    }

    /// The inputs one call sends: an embeddings call sends every input of its batch.
    fn input_count(req: &FrozenRequest) -> u64 {
        let count = match &req.body {
            FrozenBody::Embeddings(body) => match &body.input {
                embeddings::Input::Text(_) => 1,
                embeddings::Input::Texts(texts) => texts.len(),
                embeddings::Input::Tokens(_) => 1,
                embeddings::Input::TokenArrays(arrays) => arrays.len(),
            },
            _ => 1,
        };
        u64::try_from(count).unwrap_or(u64::MAX).max(1)
    }
}

/// The request turns reasoning on: anything but an explicit `none`.
fn reasoning_requested(body: &FrozenBody) -> bool {
    match body {
        FrozenBody::Chat(body) => body
            .reasoning_effort
            .as_deref()
            .is_some_and(|effort| effort != "none"),
        _ => false,
    }
}

impl CostBoundProvider for OllamaAdapter {
    /// §7.3.8: input is the catalog context window, output `num_predict × n`, priced at the
    /// deployment's override price (a self-hosted model is free at the catalog's); images and
    /// reasoning cannot be bounded.
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        let model = upstream_model_of(d.row, d.captured_model);
        let entry = self
            .deps
            .prices
            .model(price, &self.id(), &model)
            .ok_or(fail("cost", "price_missing"))?;
        let caps = &entry.capabilities;
        if req.has_images {
            return Err(fail("image_in", "unbounded"));
        }
        let reasoning = caps.supports.contains(REASONING) || reasoning_requested(&req.body);
        let output = Self::output_bound(
            req,
            caps.max_output_tokens,
            default_max_tokens(d),
            reasoning,
        )?;
        let window = caps
            .max_input_tokens
            .ok_or(fail("input_uncached", "missing_input"))?;
        let sent_ctx = num_ctx(d).map_err(|_| fail("input_uncached", "invalid_num_ctx"))?;
        if sent_ctx.is_some_and(|ctx| u64::from(ctx) > window) {
            return Err(fail("input_uncached", "context_above_catalog"));
        }
        let input = window
            .checked_mul(Self::input_count(req))
            .ok_or(fail("input_uncached", "overflow"))?;
        let inputs = BoundInputs {
            input_tokens: Some(input),
            output_cap: Some(output),
            n: req.n,
            streaming: req.streaming,
            ..BoundInputs::default()
        };
        let ctx = PricingContext {
            at: self.deps.clock.now(),
            explicit_cache: false,
            price_version: *price,
        };
        let prices = &entry.lowered.prices;
        let adjustments = &entry.lowered.adjustments;
        let usage = token_bound_usage(prices, adjustments, &inputs, &Usage::estimated(), &ctx)?;
        price_upper_bound(prices, adjustments, &usage, &ctx)
    }
}
