//! Microsoft 365 Copilot as a chat provider (design §7.3.8, plan P5 Task 40,
//! [用户裁定 2026-12-04：ruling 28]). The reference is the gateway's
//! `litellm/llms/microsoft_365_copilot` (git a713ed6bab): a chat becomes two Microsoft Graph calls,
//! `POST {graph}/copilot/conversations` with `{}` for a conversation id, then
//! `POST {graph}/copilot/conversations/{id}/chat` with the last user message as `message.text`,
//! every other message as one `additionalContext` entry (`"<role> message"`) and the time zone as
//! `locationHint.timeZone`. The reply is the text of the last message of the answer.
//!
//! Every call carries the calling user's own delegated Microsoft token, read from the MCP per-user
//! credential store ([`CallerCredential::DelegatedOauth`]); there is no platform key and no client
//! key. A deployment whose URL is not the Graph base this adapter is built with is refused before
//! anything is sent, so no deployment can send a user's token to another host.
//!
//! Content is text only: a part that is not text, a message without content and a request without
//! a user message are refused before anything is sent, as the reference does. The reference
//! accepts and drops `max_tokens`; this adapter declares no parameter, so the deployment's
//! `unsupported_params` policy drops or refuses it. Graph streams nothing, so a stream call is
//! answered whole and relayed as one chunk. Graph reports no token counts: usage is the gateway's
//! estimate, and the call cannot be bounded for a hard budget (no output cap).

use std::sync::Arc;

use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use http::{HeaderMap, HeaderValue};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_infra_http::{HttpClients, UrlPolicy};
use litellm_infra_providers_core::error::ErrorRule;
use litellm_infra_providers_core::exchange::{malformed, refused};
use litellm_infra_providers_core::send::Sender;
use litellm_infra_providers_core::transport::PodRoute;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::provider::{
    Call, CallResult, CallerCredential, Capabilities, ChatProvider, CostBoundProvider,
    DeploymentView, FamilyPorts, FrozenRequest, Outcome, ParamMatrix, Protocol, ProtocolSet,
    Provider, ProviderId, ProviderPorts, ResolvedCredentials, StreamItem, UpstreamError,
};
use litellm_protocol::a2a::unsent_params;
use litellm_protocol::chat;
use litellm_protocol::{Extra, Nullable};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};
use url::Url;

pub const PROVIDER_ID: &str = "microsoft_365_copilot";
/// The Microsoft Graph beta base the reference calls (`MICROSOFT_GRAPH_BETA_BASE`).
pub const GRAPH_BETA_BASE: &str = "https://graph.microsoft.com/beta";
/// Deployment parameter: the IANA time zone sent as `locationHint.timeZone`.
pub const PARAM_TIME_ZONE: &str = "time_zone";
/// The reference's default time zone (`MICROSOFT_365_COPILOT_DEFAULT_TIME_ZONE`).
pub const DEFAULT_TIME_ZONE: &str = "UTC";
/// The public tokenizer that estimates the call (D33).
pub const TOKENIZER: &str = "cl100k_base";
/// Largest Graph answer read.
pub const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
const OBJECT_COMPLETION: &str = "chat.completion";
const OBJECT_CHUNK: &str = "chat.completion.chunk";
const ASSISTANT: &str = "assistant";
const USER: &str = "user";

/// What the adapter of one gateway is built with.
#[derive(Clone)]
pub struct Microsoft365CopilotDeps {
    pub http: HttpClients,
    pub global_policy: UrlPolicy,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
    /// The Graph base every call goes to: [`GRAPH_BETA_BASE`] in production.
    pub graph_base: String,
}

pub struct Microsoft365CopilotAdapter {
    sender: Sender,
    clock: Arc<dyn Clock>,
    ids: Arc<dyn IdGen>,
    graph_base: String,
}

fn code_of(_status: u16, _headers: &HeaderMap, _body: &[u8]) -> Option<String> {
    None
}

impl Microsoft365CopilotAdapter {
    pub fn new(deps: Microsoft365CopilotDeps) -> Microsoft365CopilotAdapter {
        Microsoft365CopilotAdapter {
            sender: Sender::new(
                deps.http,
                deps.global_policy,
                Arc::clone(&deps.clock),
                Vec::<ErrorRule>::new(),
                code_of,
            ),
            clock: deps.clock,
            ids: deps.ids,
            graph_base: deps.graph_base,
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

    fn meta(&self, model: &str) -> Meta {
        Meta {
            id: format!("chatcmpl-{}", self.ids.ulid().to_string().to_lowercase()),
            created: u64::try_from(self.clock.now().as_second()).unwrap_or_default(),
            model: model.to_owned(),
        }
    }

    /// `{graph}/copilot/conversations`, then `/{id}/chat` under it when `conversation` is given.
    /// A deployment whose URL is not the Graph base is refused before anything is sent: the
    /// caller's token never leaves for another host.
    fn graph_url(
        &self,
        d: &DeploymentView<'_>,
        conversation: Option<&str>,
    ) -> Result<Url, UpstreamError> {
        if endpoint_of(d.base_url) != self.graph_base.trim_end_matches('/') {
            tracing::error!(
                provider = PROVIDER_ID,
                "a deployment URL that is not the Graph base is refused"
            );
            return Err(refused(UpstreamErrorClass::BadRequest));
        }
        let mut url =
            Url::parse(&self.graph_base).map_err(|_| refused(UpstreamErrorClass::Server))?;
        {
            let mut segments = url
                .path_segments_mut()
                .map_err(|()| refused(UpstreamErrorClass::Server))?;
            segments.pop_if_empty().extend(["copilot", "conversations"]);
            if let Some(id) = conversation {
                segments.extend([id, "chat"]);
            }
        }
        Ok(url)
    }

    async fn post_json(
        &self,
        call: &Call<'_, chat::Request>,
        url: &Url,
        body: &Value,
    ) -> Result<Value, UpstreamError> {
        let mut headers = HeaderMap::new();
        authorize(&mut headers, call.credentials)?;
        let body = serde_json::to_vec(body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let out = self.sender.post(
            call.deployment,
            PodRoute::of(call),
            url,
            headers,
            body.into(),
            false,
        )?;
        let bytes = self
            .sender
            .exchange(out, &call.timeouts, call.request_budget, MAX_RESPONSE_BYTES)
            .await?;
        serde_json::from_slice(&bytes).map_err(|_| malformed())
    }

    async fn chat_call(
        &self,
        call: Call<'_, chat::Request>,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        let d = call.deployment;
        check_params(&call.request, d)?;
        let request = graph_chat_request(&call.request.messages, time_zone(d))?;
        let model = litellm_ports::provider::upstream_model_of(d.row, d.captured_model);
        let meta = self.meta(&model);
        let conversation = self
            .post_json(&call, &self.graph_url(d, None)?, &json!({}))
            .await?;
        let id = conversation_id(&conversation)?;
        let answer = self
            .post_json(&call, &self.graph_url(d, Some(&id))?, &request)
            .await?;
        let text = reply_text(&answer)?;
        if call.request.stream == Some(true) {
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

/// A base URL without its trailing slash.
fn endpoint_of(base: &Url) -> String {
    base.as_str().trim_end_matches('/').to_owned()
}

fn time_zone<'a>(d: &DeploymentView<'a>) -> &'a str {
    d.provider_params
        .get(PARAM_TIME_ZONE)
        .map(String::as_str)
        .filter(|zone| !zone.is_empty())
        .unwrap_or(DEFAULT_TIME_ZONE)
}

fn authorize(
    headers: &mut HeaderMap,
    credentials: &ResolvedCredentials,
) -> Result<(), UpstreamError> {
    match credentials {
        ResolvedCredentials::Header { name, value } => {
            let mut value = HeaderValue::from_str(value.expose())
                .map_err(|_| refused(UpstreamErrorClass::Auth))?;
            value.set_sensitive(true);
            headers.insert(name.clone(), value);
            Ok(())
        }
        // A call without the caller's own token is never sent.
        _ => Err(refused(UpstreamErrorClass::Auth)),
    }
}

/// The parameters the request carries that Graph does not take, refused or dropped by the
/// deployment's policy (`n` is refused under every policy).
fn check_params(req: &chat::Request, d: &DeploymentView<'_>) -> Result<(), UpstreamError> {
    let present = unsent_params(req);
    let present: Vec<&str> = present.iter().map(String::as_str).collect();
    matrix()
        .check(&present, d.row.params.unsupported_params)
        .map(drop)
        .map_err(|unsupported| {
            tracing::debug!(param = %unsupported.name, "microsoft_365_copilot_parameter_refused");
            refused(UpstreamErrorClass::BadRequest)
        })
}

fn matrix() -> ParamMatrix {
    ParamMatrix {
        supported: Default::default(),
    }
}

fn text_only() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

/// A message's text: its string, or its text parts joined by new lines. Anything else is refused.
fn message_text(message: &chat::Message) -> Result<String, UpstreamError> {
    match message.parsed_content().map_err(|_| text_only())? {
        Some(chat::Content::Text(text)) => Ok(text),
        Some(chat::Content::Parts(parts)) => parts
            .iter()
            .map(|part| match part {
                chat::ContentPart::Text { text, .. } => Ok(text.as_str()),
                _ => Err(text_only()),
            })
            .collect::<Result<Vec<&str>, UpstreamError>>()
            .map(|texts| texts.join("\n")),
        None => Err(text_only()),
    }
}

/// The Graph chat body of a conversation (reference `build_chat_request`).
fn graph_chat_request(messages: &[chat::Message], time_zone: &str) -> Result<Value, UpstreamError> {
    let (last_user, last) = messages
        .iter()
        .enumerate()
        .rfind(|(_, message)| message.role == USER)
        .ok_or_else(text_only)?;
    let history = messages
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != last_user)
        .map(|(_, message)| {
            message_text(message).map(
                |text| json!({"text": text, "description": format!("{} message", message.role)}),
            )
        })
        .collect::<Result<Vec<Value>, UpstreamError>>()?;
    let mut body = Map::new();
    body.insert("message".to_owned(), json!({"text": message_text(last)?}));
    body.insert("locationHint".to_owned(), json!({"timeZone": time_zone}));
    if !history.is_empty() {
        body.insert("additionalContext".to_owned(), Value::Array(history));
    }
    Ok(Value::Object(body))
}

fn conversation_id(answer: &Value) -> Result<String, UpstreamError> {
    answer
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
        .ok_or_else(malformed)
}

/// The text of the last message of a Graph answer; an answer without one is malformed.
fn reply_text(answer: &Value) -> Result<String, UpstreamError> {
    let text = answer
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|messages| messages.last())
        .and_then(|message| message.get("text"))
        .and_then(Value::as_str)
        .ok_or_else(malformed)?;
    Ok(collapse_doubled(text).to_owned())
}

/// Graph sometimes answers the reply twice over; the reference keeps one copy
/// (`_collapse_doubled_reply`).
fn collapse_doubled(text: &str) -> &str {
    if text.is_empty() || !text.len().is_multiple_of(2) {
        return text;
    }
    let half = text.len() / 2;
    match (text.get(..half), text.get(half..)) {
        (Some(first), Some(second)) if first == second => first,
        _ => text,
    }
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

/// The whole reply relayed as a stream: its text in one chunk, then the finish and the usage.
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

impl Provider for Microsoft365CopilotAdapter {
    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        Some(ResolvedCredentials::Header {
            name: http::header::AUTHORIZATION,
            value: SecretValue::new(format!("Bearer {}", key.expose())),
        })
    }

    fn caller_credential(&self) -> CallerCredential {
        CallerCredential::DelegatedOauth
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

impl ChatProvider for Microsoft365CopilotAdapter {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat::Request>,
    ) -> CallResult<'a, chat::Response, chat::Chunk> {
        Box::pin(self.chat_call(call))
    }
}

impl CostBoundProvider for Microsoft365CopilotAdapter {
    /// Graph states no output cap, so no call can be bounded: a hard-budget scope refuses the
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
