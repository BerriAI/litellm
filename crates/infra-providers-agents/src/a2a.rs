//! A2A agents as a chat provider (design §7.3.8, §8.23.7; bridge rule R2). The reference is the
//! gateway's `litellm/llms/a2a`: a chat becomes one JSON-RPC 2.0 request to the agent's endpoint,
//! `message/send` (with `configuration.blocking`) for a call and `message/stream` for a stream,
//! and the agent's reply is read back as text (`extract_text_from_a2a_response`, depth cap 10).
//! `SendMessage` is the A2A 1.0 spelling of the same method and is only accepted inbound by the
//! gateway's own A2A routes, the wire to an agent always uses the names above.
//!
//! The conversation travels as one user message: every message becomes `role: text` on its own
//! line, as the reference does. Content the message cannot carry is refused before anything is
//! sent where the reference drops it: a part that is not text or an inline (`data:`) image, a tool
//! call and a tool result. A remote image URL is never forwarded either, the agent would fetch a
//! client-chosen address. The sampling parameters and every other OpenAI parameter have no place
//! in the request, so the matrix declares none and the deployment's `unsupported_params` policy
//! drops or refuses them. The agent reports no token counts, usage is the gateway's estimate and
//! the call cannot be bounded for a hard budget (the agent states no output cap).
//!
//! The endpoint is the deployment's own URL, checked by the transport's URL policy; the card's
//! `url` never reaches this adapter, the registry writes it into the deployment. A deployment
//! parameter `streaming` set to `false` stands for a card that declares no streaming: a stream
//! call is then answered by `message/send` and relayed as one chunk.

use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures_util::stream::{self, BoxStream};
use futures_util::{Stream, StreamExt};
use http::{HeaderMap, HeaderValue};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_http::{HttpClients, UrlPolicy};
use litellm_infra_providers_core::deadline::stream_by;
use litellm_infra_providers_core::error::ErrorRule;
use litellm_infra_providers_core::exchange::{malformed, refused, sent_failure, truncated};
use litellm_infra_providers_core::send::Sender;
use litellm_infra_providers_core::stream::{Frame, sse_frames};
use litellm_infra_providers_core::transport::PodRoute;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::provider::{
    Call, CallResult, Capabilities, ChatProvider, CostBoundProvider, DeploymentView, FamilyPorts,
    FrozenRequest, Outcome, ParamMatrix, Protocol, ProtocolSet, Provider, ProviderId,
    ProviderPorts, ResolvedCredentials, StreamItem, UpstreamError,
};
use litellm_protocol::chat::{self, Content, ContentPart, MediaUrl};
use litellm_protocol::{Extra, Nullable};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};
use url::Url;

pub const PROVIDER_ID: &str = "a2a";
/// Deployment parameter: `false` when the agent's card declares no streaming.
pub const PARAM_STREAMING: &str = "streaming";
/// The public tokenizer that estimates the agent's input (D33).
pub const TOKENIZER: &str = "cl100k_base";
/// Largest agent reply read.
pub const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
/// Deepest nesting of message parts the text extraction follows.
pub const MAX_PART_DEPTH: usize = 10;
const METHOD_SEND: &str = "message/send";
const METHOD_STREAM: &str = "message/stream";
const OBJECT_COMPLETION: &str = "chat.completion";
const OBJECT_CHUNK: &str = "chat.completion.chunk";
const ASSISTANT: &str = "assistant";
const DATA_URL_PREFIX: &str = "data:";
const BASE64_MARK: &str = ";base64";
const DEFAULT_ROLE: &str = "user";
const TERMINAL_STATES: [&str; 4] = ["completed", "failed", "canceled", "rejected"];
const FAILED_STATES: [&str; 3] = ["failed", "rejected", "canceled"];
/// JSON-RPC codes that say the request, not the agent, was wrong: invalid request, method not
/// found and invalid params.
const REQUEST_ERROR_CODES: [i64; 3] = [-32600, -32601, -32602];

/// What every adapter of one gateway shares.
#[derive(Clone)]
pub struct A2aDeps {
    pub http: HttpClients,
    pub global_policy: UrlPolicy,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
}

pub struct A2aAdapter {
    sender: Sender,
    clock: Arc<dyn Clock>,
    ids: Arc<dyn IdGen>,
}

fn code_of(_status: u16, _body: &[u8]) -> Option<String> {
    None
}

impl A2aAdapter {
    pub fn new(deps: A2aDeps) -> A2aAdapter {
        A2aAdapter {
            sender: Sender::new(
                deps.http,
                deps.global_policy,
                Arc::clone(&deps.clock),
                Vec::<ErrorRule>::new(),
                code_of,
            ),
            clock: deps.clock,
            ids: deps.ids,
        }
    }

    /// The chat port and the cost bound over this adapter.
    pub fn ports(self) -> ProviderPorts {
        let adapter = Arc::new(self);
        ProviderPorts {
            chat: Some(Arc::clone(&adapter) as Arc<dyn ChatProvider>),
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts::default(),
            bound: adapter,
        }
    }

    fn id_text(&self) -> String {
        self.ids.ulid().to_string().to_lowercase()
    }

    fn meta(&self, model: &str) -> Meta {
        Meta {
            id: format!("chatcmpl-{}", self.id_text()),
            created: u64::try_from(self.clock.now().as_second()).unwrap_or_default(),
            model: model.to_owned(),
        }
    }

    async fn chat_call(
        &self,
        call: Call<'_, chat::Request>,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        let d = call.deployment;
        check_params(&call.request, d)?;
        let conversation = conversation_of(&call.request.messages)?;
        let wants_stream = call.request.stream == Some(true);
        let streams = wants_stream && card_streams(d);
        let method = if streams { METHOD_STREAM } else { METHOD_SEND };
        let body = request_body(&conversation, method, &self.id_text(), &self.id_text());
        let body = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let model = litellm_ports::provider::upstream_model_of(d.row, d.captured_model);
        let meta = self.meta(&model);
        let mut headers = HeaderMap::new();
        authorize(&mut headers, call.credentials)?;
        let out = self.sender.post(
            d,
            PodRoute::of(&call),
            &endpoint_of(d.base_url),
            headers,
            body.into(),
            streams,
        )?;
        if streams {
            let (response, first_by) = self
                .sender
                .open(out, &call.timeouts, call.request_budget)
                .await?;
            let items = events(sse_frames(response.into_stream()).boxed(), meta);
            return Ok(Outcome::Stream(
                stream_by(
                    items,
                    first_by,
                    call.timeouts.idle,
                    |item| matches!(item, StreamItem::Event(chunk) if carries_text(chunk)),
                )
                .boxed(),
            ));
        }
        let bytes = self
            .sender
            .exchange(out, &call.timeouts, call.request_budget, MAX_RESPONSE_BYTES)
            .await?;
        let text = reply_text(&bytes)?;
        if wants_stream {
            return Ok(Outcome::Stream(one_chunk(&text, &meta)));
        }
        Ok(Outcome::Complete(
            chat_response(text, &meta),
            Usage::estimated(),
        ))
    }
}

/// Facts of one response.
struct Meta {
    id: String,
    created: u64,
    model: String,
}

/// The agent's endpoint: the deployment's URL without a trailing slash, as the reference does.
fn endpoint_of(base: &Url) -> Url {
    let mut url = base.clone();
    let path = base.path().trim_end_matches('/').to_owned();
    url.set_path(&path);
    url
}

fn card_streams(d: &DeploymentView<'_>) -> bool {
    d.provider_params
        .get(PARAM_STREAMING)
        .is_none_or(|declared| declared != "false")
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

/// The parameters the request carries that this adapter does not send, refused or dropped by the
/// deployment's policy (`n` is refused under every policy).
fn check_params(req: &chat::Request, d: &DeploymentView<'_>) -> Result<(), UpstreamError> {
    let named = [
        ("temperature", req.temperature.is_some()),
        ("top_p", req.top_p.is_some()),
        ("max_tokens", req.max_tokens.is_some()),
        ("max_completion_tokens", req.max_completion_tokens.is_some()),
        ("stop", req.stop.is_some()),
        ("tools", req.tools.is_some()),
        ("tool_choice", req.tool_choice.is_some()),
        ("response_format", req.response_format.is_some()),
        ("seed", req.seed.is_some()),
        ("reasoning_effort", req.reasoning_effort.is_some()),
    ];
    let present: Vec<&str> = named
        .iter()
        .filter(|(_, set)| *set)
        .map(|(name, _)| *name)
        .chain(req.extra.keys().map(String::as_str))
        .chain((req.n.is_some_and(|n| n != 1)).then_some("n"))
        .filter(|name| !GATEWAY_LEVEL.contains(name))
        .collect();
    matrix()
        .check(&present, d.row.params.unsupported_params)
        .map(drop)
        .map_err(|unsupported| {
            tracing::debug!(param = %unsupported.name, "a2a_parameter_refused");
            refused(UpstreamErrorClass::BadRequest)
        })
}

/// Parameters the gateway itself consumes; they are never an upstream loss.
const GATEWAY_LEVEL: [&str; 6] = [
    "stream",
    "stream_options",
    "user",
    "store",
    "metadata",
    "service_tier",
];

fn matrix() -> ParamMatrix {
    ParamMatrix {
        supported: Default::default(),
    }
}

/// The conversation as the agent receives it: the lines of text and the inline images.
struct Conversation {
    text: String,
    images: Vec<Image>,
}

struct Image {
    mime: String,
    bytes: String,
}

fn unexpressible() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn conversation_of(messages: &[chat::Message]) -> Result<Conversation, UpstreamError> {
    if messages.is_empty() {
        return Err(unexpressible());
    }
    let mut lines = Vec::new();
    let mut images = Vec::new();
    for message in messages {
        if message.tool_calls.is_some() || message.tool_call_id.is_some() {
            return Err(unexpressible());
        }
        let text = message_text(message, &mut images)?;
        if !text.is_empty() {
            lines.push(format!("{}: {text}", message.role));
        }
    }
    if lines.is_empty() && images.is_empty() {
        return Err(unexpressible());
    }
    Ok(Conversation {
        text: lines.join("\n"),
        images,
    })
}

fn message_text(message: &chat::Message, images: &mut Vec<Image>) -> Result<String, UpstreamError> {
    let content = message.parsed_content().map_err(|_| unexpressible())?;
    match content {
        None => Ok(String::new()),
        Some(Content::Text(text)) => Ok(text),
        Some(Content::Parts(parts)) => {
            let mut text = String::new();
            for part in parts {
                match part {
                    ContentPart::Text { text: piece, .. } => text.push_str(&piece),
                    ContentPart::ImageUrl { image_url, .. } => {
                        images.push(inline_image(&image_url)?)
                    }
                    _ => return Err(unexpressible()),
                }
            }
            Ok(text)
        }
    }
}

/// An image carried inline as a `data:<mime>;base64,<payload>` URL. Any other address is refused.
fn inline_image(url: &MediaUrl) -> Result<Image, UpstreamError> {
    let text = match url {
        MediaUrl::Url(url) => url.as_str(),
        MediaUrl::Params(params) => params.url.as_str(),
    };
    let rest = text
        .strip_prefix(DATA_URL_PREFIX)
        .ok_or_else(unexpressible)?;
    let (head, payload) = rest.split_once(',').ok_or_else(unexpressible)?;
    let mime = head.strip_suffix(BASE64_MARK).ok_or_else(unexpressible)?;
    if mime.is_empty() || STANDARD.decode(payload).is_err() {
        return Err(unexpressible());
    }
    Ok(Image {
        mime: mime.to_owned(),
        bytes: payload.to_owned(),
    })
}

/// The JSON-RPC request: one user message holding the conversation text and the inline images.
fn request_body(
    conversation: &Conversation,
    method: &str,
    request_id: &str,
    message_id: &str,
) -> Value {
    let mut parts = Vec::new();
    if !conversation.text.is_empty() {
        parts.push(json!({"kind": "text", "text": conversation.text}));
    }
    parts.extend(conversation.images.iter().map(
        |image| json!({"kind": "file", "file": {"bytes": image.bytes, "mimeType": image.mime}}),
    ));
    let message = json!({
        "kind": "message",
        "role": DEFAULT_ROLE,
        "parts": parts,
        "messageId": message_id,
    });
    let params = if method == METHOD_STREAM {
        json!({"message": message})
    } else {
        json!({"message": message, "configuration": {"blocking": true}})
    };
    json!({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
}

/// The text of a message-like object: its text parts, and nested parts up to [`MAX_PART_DEPTH`],
/// joined with a space.
fn message_parts_text(message: &Value, depth: usize) -> String {
    if depth >= MAX_PART_DEPTH {
        return String::new();
    }
    let Some(parts) = message.get("parts").and_then(Value::as_array) else {
        return String::new();
    };
    let mut pieces: Vec<String> = Vec::new();
    for part in parts {
        if part.get("kind").and_then(Value::as_str) == Some("text") {
            pieces.push(
                part.get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
            );
        } else if part.get("parts").is_some() {
            let nested = message_parts_text(part, depth + 1);
            if !nested.is_empty() {
                pieces.push(nested);
            }
        }
    }
    pieces.join(" ")
}

/// The text of a JSON-RPC result, by the shapes the reference reads in this order: a message, a
/// nested message, a streamed artifact, a task's status message, a task's first artifact.
fn result_text(result: &Map<String, Value>) -> String {
    let result_value = Value::Object(result.clone());
    if result.contains_key("parts") {
        return message_parts_text(&result_value, 0);
    }
    let present = |key: &str| result.get(key).filter(|value| !is_empty(value));
    if let Some(message) = present("message") {
        return message_parts_text(message, 0);
    }
    if let Some(artifact) = present("artifact").filter(|value| value.is_object()) {
        return message_parts_text(artifact, 0);
    }
    if let Some(status_message) = result
        .get("status")
        .filter(|status| status.is_object())
        .and_then(|status| status.get("message"))
        .filter(|message| !is_empty(message))
    {
        return message_parts_text(status_message, 0);
    }
    result
        .get("artifacts")
        .and_then(Value::as_array)
        .and_then(|artifacts| artifacts.first())
        .map(|first| message_parts_text(first, 0))
        .unwrap_or_default()
}

fn is_empty(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Bool(flag) => !flag,
        Value::String(text) => text.is_empty(),
        Value::Array(items) => items.is_empty(),
        Value::Object(map) => map.is_empty(),
        Value::Number(_) => false,
    }
}

/// An agent's JSON-RPC error: a refusal of the request is the tenant's, anything else the agent's.
fn rpc_error(error: &Value) -> UpstreamError {
    let code = error.get("code").and_then(Value::as_i64);
    let class = if code.is_some_and(|code| REQUEST_ERROR_CODES.contains(&code)) {
        UpstreamErrorClass::BadRequest
    } else {
        UpstreamErrorClass::Server
    };
    tracing::debug!(code, "a2a_agent_returned_a_json_rpc_error");
    UpstreamError {
        provider_code: code.map(|code| code.to_string()),
        ..sent_failure(class)
    }
}

/// The task state of a result, when it is a task.
fn state_of(result: &Map<String, Value>) -> Option<&str> {
    result.get("status")?.get("state")?.as_str()
}

/// The text of a complete reply. A reply that is not a JSON-RPC answer, or has neither a result
/// object nor an error, is malformed; a task the agent failed, rejected or cancelled that says
/// nothing is an error of the agent.
fn reply_text(bytes: &[u8]) -> Result<String, UpstreamError> {
    let reply: Value = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    if let Some(error) = reply.get("error").filter(|error| !error.is_null()) {
        return Err(rpc_error(error));
    }
    let result = reply
        .get("result")
        .and_then(Value::as_object)
        .ok_or_else(malformed)?;
    let text = result_text(result);
    if text.is_empty() && state_of(result).is_some_and(|state| FAILED_STATES.contains(&state)) {
        return Err(sent_failure(UpstreamErrorClass::Server));
    }
    Ok(text)
}

fn chat_response(text: String, meta: &Meta) -> chat::Response {
    chat::Response {
        id: meta.id.clone(),
        object: OBJECT_COMPLETION.to_owned(),
        created: meta.created,
        model: meta.model.clone(),
        choices: vec![chat::Choice {
            index: 0,
            message: chat::AssistantMessage {
                role: ASSISTANT.to_owned(),
                content: Nullable::Value(text),
                refusal: Nullable::Absent,
                tool_calls: None,
                reasoning_content: None,
                thinking_blocks: None,
                extra: Extra::new(),
            },
            finish_reason: Nullable::Value("stop".to_owned()),
            logprobs: Nullable::Absent,
            extra: Extra::new(),
        }],
        usage: Nullable::Absent,
        system_fingerprint: Nullable::Absent,
        service_tier: Nullable::Absent,
        extra: Extra::new(),
    }
}

fn delta_chunk(meta: &Meta, role: bool, text: &str, finish: bool) -> chat::Chunk {
    chat::Chunk {
        id: Some(meta.id.clone()),
        object: Some(OBJECT_CHUNK.to_owned()),
        created: Some(meta.created),
        model: Some(meta.model.clone()),
        choices: vec![chat::ChunkChoice {
            index: 0,
            delta: chat::Delta {
                role: if role {
                    Nullable::Value(ASSISTANT.to_owned())
                } else {
                    Nullable::Absent
                },
                content: if text.is_empty() {
                    Nullable::Absent
                } else {
                    Nullable::Value(text.to_owned())
                },
                ..chat::Delta::default()
            },
            finish_reason: if finish {
                Nullable::Value("stop".to_owned())
            } else {
                Nullable::Absent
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

fn carries_text(chunk: &chat::Chunk) -> bool {
    chunk.choices.iter().any(|choice| {
        choice
            .delta
            .content
            .value()
            .is_some_and(|text| !text.is_empty())
    })
}

/// A complete reply relayed as a stream: its text in one chunk, then the finish and the usage.
fn one_chunk(
    text: &str,
    meta: &Meta,
) -> BoxStream<'static, Result<StreamItem<chat::Chunk>, UpstreamError>> {
    stream::iter([
        Ok(StreamItem::Event(delta_chunk(meta, true, text, false))),
        Ok(StreamItem::Event(delta_chunk(meta, false, "", true))),
        Ok(StreamItem::Usage(Usage::estimated())),
    ])
    .boxed()
}

/// Whether an event of the stream is the last of the task: a final status update, or a task in a
/// terminal state.
fn ends_task(result: &Map<String, Value>) -> bool {
    result.get("final").and_then(Value::as_bool) == Some(true)
        || state_of(result).is_some_and(|state| TERMINAL_STATES.contains(&state))
}

struct Events<S> {
    frames: S,
    meta: Meta,
    first: bool,
    terminal: bool,
    finished: bool,
}

/// The chunks of an agent's SSE stream, then its estimated usage. Each event is a JSON-RPC
/// answer: an error ends the stream with the agent's failure, a text becomes one chunk, and the
/// event that ends the task also carries the finish reason. A stream that ends before the task
/// does was cut.
fn events<S>(
    frames: S,
    meta: Meta,
) -> impl Stream<Item = Result<StreamItem<chat::Chunk>, UpstreamError>> + Send
where
    S: Stream<Item = Result<Frame, UpstreamError>> + Send + Unpin,
{
    let state = Events {
        frames,
        meta,
        first: true,
        terminal: false,
        finished: false,
    };
    stream::unfold(state, |mut state| async move {
        if state.finished {
            return None;
        }
        loop {
            match state.frames.next().await {
                None => {
                    state.finished = true;
                    let end = if state.terminal {
                        Ok(StreamItem::Usage(Usage::estimated()))
                    } else {
                        Err(truncated())
                    };
                    return Some((end, state));
                }
                Some(Err(error)) => {
                    state.finished = true;
                    return Some((Err(error), state));
                }
                Some(Ok(Frame::Sse(event))) => {
                    if event.data.trim().is_empty() {
                        continue;
                    }
                    match step(&event.data, &mut state) {
                        Ok(Some(item)) => return Some((Ok(StreamItem::Event(item)), state)),
                        Ok(None) => continue,
                        Err(error) => {
                            state.finished = true;
                            return Some((Err(error), state));
                        }
                    }
                }
                Some(Ok(_)) => {
                    state.finished = true;
                    return Some((Err(malformed()), state));
                }
            }
        }
    })
}

/// The chunk one event of the stream becomes; nothing for an event that has no text and does not
/// end the task.
fn step<S>(data: &str, state: &mut Events<S>) -> Result<Option<chat::Chunk>, UpstreamError> {
    let reply: Value = serde_json::from_str(data).map_err(|_| malformed())?;
    if let Some(error) = reply.get("error").filter(|error| !error.is_null()) {
        return Err(rpc_error(error));
    }
    let result = reply
        .get("result")
        .and_then(Value::as_object)
        .ok_or_else(malformed)?;
    let text = result_text(result);
    let ends = ends_task(result);
    if ends && text.is_empty() && state_of(result).is_some_and(|s| FAILED_STATES.contains(&s)) {
        return Err(sent_failure(UpstreamErrorClass::Server));
    }
    if text.is_empty() && !ends {
        return Ok(None);
    }
    let role = std::mem::replace(&mut state.first, false);
    state.terminal |= ends;
    Ok(Some(delta_chunk(&state.meta, role, &text, ends)))
}

impl Provider for A2aAdapter {
    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(ResolvedCredentials::Header {
            name: http::header::AUTHORIZATION,
            value: SecretValue::new(format!("Bearer {}", key.expose())),
        })
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        let native = ProtocolSet::EMPTY.with(Protocol::Chat);
        Capabilities {
            native,
            params: matrix(),
            usage_source: native
                .iter()
                .map(|protocol| (protocol, UsageSource::Estimated))
                .collect(),
            max_batch: None,
            tokenizer: Some(TOKENIZER),
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

impl ChatProvider for A2aAdapter {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat::Request>,
    ) -> CallResult<'a, chat::Response, chat::Chunk> {
        Box::pin(self.chat_call(call))
    }
}

impl CostBoundProvider for A2aAdapter {
    /// An agent states no output cap, so no call can be bounded: a hard-budget scope refuses the
    /// call before it is sent.
    fn bound(
        &self,
        _d: &DeploymentView<'_>,
        _req: &FrozenRequest,
        _price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        Err(Unboundable {
            unit: "output_text",
            reason: "output_cap_not_enforced",
        })
    }
}
