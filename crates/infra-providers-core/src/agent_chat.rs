//! What the agent platforms served as chat providers share (design §7.3.8, user ruling 28 of
//! 2026-12-04): langgraph, langflow, databricks_agent, agentcore, azure_ai/agents and
//! vertex_ai/agent_engine, and the A2A adapter's response shapes.
//!
//! An agent takes text and answers text. The conversation is read as text messages: a tool call,
//! a tool result and any content part that is not text is refused before anything is sent (the
//! references flatten or drop them). Every platform is asked for its whole answer; a stream
//! request is relayed from it as one chunk, so the settlement already covers what the client
//! reads.
//!
//! Billing: the tokens the platform reports when it reports them, otherwise one request at the
//! catalog's per-request price; never a usage of zero. A per-request price is therefore required
//! of every deployment, and a platform whose answers may report tokens needs its input and output
//! token prices too. A deployment without them is refused at admission under every scope
//! ([`PRICE_REQUIRED`]). An agent states no output cap, so a deployment that may be billed by
//! tokens cannot be bounded and a hard-budget scope refuses it.

use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{PRICE_REQUIRED, Unboundable, UpperBound, price_upper_bound};
use litellm_domain::cost::meter::{InputUnit, Meter};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_ports::provider::{
    DeploymentView, FrozenRequest, ParamMatrix, PriceLookup, ProviderId, StreamItem, UpstreamError,
    upstream_model_of,
};
use litellm_protocol::a2a::unsent_params;
use litellm_protocol::chat::{self, Content, ContentPart};
use litellm_protocol::{Extra, Nullable};
use url::Url;

use crate::exchange::refused;

const OBJECT_COMPLETION: &str = "chat.completion";
const OBJECT_CHUNK: &str = "chat.completion.chunk";
const ASSISTANT: &str = "assistant";
const STOP: &str = "stop";

/// Whether the answers of a platform may carry token counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenReports {
    /// The platform never reports tokens: every call is one request.
    Never,
    /// An answer may report input and output tokens; one that does not is one request.
    Sometimes,
}

/// The input and output tokens a platform reported for one answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReportedTokens {
    pub input: u64,
    pub output: u64,
}

/// What a call settles: the reported tokens, else one request.
pub fn usage_of(tokens: Option<ReportedTokens>) -> Usage {
    match tokens {
        Some(tokens) => Usage {
            input_uncached: tokens.input,
            output_text: tokens.output,
            ..Usage::default()
        },
        None => Usage {
            requests: 1,
            ..Usage::default()
        },
    }
}

fn price_required(unit: &'static str) -> Unboundable {
    Unboundable {
        unit,
        reason: PRICE_REQUIRED,
    }
}

/// The cost bound of one call to `d`: one request at the catalog's per-request price. A
/// deployment the catalog does not price per request, or, when `reports` says tokens may come
/// back, does not price by input and output tokens, is refused under every scope; a deployment
/// that may be billed by tokens is unbounded (an agent caps no output).
pub fn bound(
    prices: &dyn PriceLookup,
    provider: &ProviderId,
    d: &DeploymentView<'_>,
    req: &FrozenRequest,
    price: &PriceVersion,
    reports: TokenReports,
) -> Result<UpperBound, Unboundable> {
    let model = upstream_model_of(d.row, d.captured_model);
    let entry = prices
        .model_for(price, d.row, provider, &model, req.priced_at)
        .ok_or(price_required("input_requests"))?;
    let ctx = PricingContext {
        at: req.priced_at,
        explicit_cache: false,
        price_version: *price,
    };
    let (prices, adjustments) = (&entry.lowered.prices, &entry.lowered.adjustments);
    let per_request = price_upper_bound(prices, adjustments, &usage_of(None), &ctx)?;
    if !per_request
        .units
        .contains_key(&Meter::Input(InputUnit::Request))
    {
        return Err(price_required("input_requests"));
    }
    match reports {
        TokenReports::Never => Ok(per_request),
        TokenReports::Sometimes => {
            let one_each = usage_of(Some(ReportedTokens {
                input: 1,
                output: 1,
            }));
            price_upper_bound(prices, adjustments, &one_each, &ctx)
                .map_err(|_| price_required("output_text_tokens"))?;
            Err(Unboundable {
                unit: "output_text",
                reason: "output_cap_not_enforced",
            })
        }
    }
}

/// `base` with `segments` appended, each one percent-encoded as one path segment; the query and
/// fragment of `base` are dropped.
pub fn with_segments(base: &Url, segments: &[&str]) -> Result<Url, UpstreamError> {
    let mut url = base.clone();
    url.set_query(None);
    url.set_fragment(None);
    url.path_segments_mut()
        .map_err(|()| refused(UpstreamErrorClass::BadRequest))?
        .pop_if_empty()
        .extend(segments);
    Ok(url)
}

/// A request the agent cannot carry; the tenant's `BadRequest`, nothing sent.
pub fn unexpressible(what: &'static str) -> UpstreamError {
    tracing::debug!(what, "agent_request_not_expressible");
    refused(UpstreamErrorClass::BadRequest)
}

/// Refuses, or under the `drop` policy leaves out, the parameters of `req` outside `supported`
/// (`n` above one is refused under every policy); returns the names left out.
pub fn check_params(
    req: &chat::Request,
    d: &DeploymentView<'_>,
    supported: &[&str],
) -> Result<Vec<String>, UpstreamError> {
    let present = unsent_params(req);
    let present: Vec<&str> = present.iter().map(String::as_str).collect();
    ParamMatrix {
        supported: supported.iter().map(|name| (*name).to_owned()).collect(),
    }
    .check(&present, d.row.params.unsupported_params)
    .map_err(|unsupported| {
        tracing::debug!(param = %unsupported.name, "agent_parameter_refused");
        refused(UpstreamErrorClass::BadRequest)
    })
}

/// One message of the conversation, as text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextMessage {
    pub role: String,
    pub text: String,
}

fn text_of(message: &chat::Message) -> Result<String, UpstreamError> {
    if message.tool_calls.is_some() || message.tool_call_id.is_some() {
        return Err(unexpressible("tool_message"));
    }
    let content = message
        .parsed_content()
        .map_err(|_| unexpressible("content"))?;
    match content {
        None => Ok(String::new()),
        Some(Content::Text(text)) => Ok(text),
        Some(Content::Parts(parts)) => parts
            .into_iter()
            .map(|part| match part {
                ContentPart::Text { text, .. } => Ok(text),
                _ => Err(unexpressible("non_text_part")),
            })
            .collect(),
    }
}

/// The messages of the conversation that carry text. A tool call, a tool result and a part that is
/// not text are refused, and so is a conversation with no text at all.
pub fn text_messages(messages: &[chat::Message]) -> Result<Vec<TextMessage>, UpstreamError> {
    let mut texts = Vec::new();
    for message in messages {
        let text = text_of(message)?;
        if !text.is_empty() {
            texts.push(TextMessage {
                role: message.role.clone(),
                text,
            });
        }
    }
    if texts.is_empty() {
        return Err(unexpressible("no_text"));
    }
    Ok(texts)
}

/// The text of the last message (the prompt agentcore and the agent engine take). Every message
/// is checked as [`text_messages`] does; a last message without text is refused.
pub fn last_text(messages: &[chat::Message]) -> Result<String, UpstreamError> {
    text_messages(messages)?;
    let last = messages.last().ok_or_else(|| unexpressible("no_text"))?;
    let text = text_of(last)?;
    if text.is_empty() {
        return Err(unexpressible("no_text"));
    }
    Ok(text)
}

/// Facts of one response that each of its chunks repeats.
#[derive(Debug, Clone)]
pub struct Meta {
    pub id: String,
    pub created: u64,
    pub model: String,
}

/// The chat response of an agent's answer `text`.
pub fn chat_response(text: String, meta: &Meta) -> chat::Response {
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
            finish_reason: Nullable::Value(STOP.to_owned()),
            logprobs: Nullable::Absent,
            extra: Extra::new(),
        }],
        usage: Nullable::Absent,
        system_fingerprint: Nullable::Absent,
        service_tier: Nullable::Absent,
        extra: Extra::new(),
    }
}

/// One chunk: the assistant role on the first, `text` when it has any, the finish reason on the
/// last.
pub fn delta_chunk(meta: &Meta, role: bool, text: &str, finish: bool) -> chat::Chunk {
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
                Nullable::Value(STOP.to_owned())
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

/// A whole answer relayed as a stream: its text in one chunk, then the finish and `usage`.
pub fn one_chunk(
    text: &str,
    meta: &Meta,
    usage: Usage,
) -> BoxStream<'static, Result<StreamItem<chat::Chunk>, UpstreamError>> {
    stream::iter([
        Ok(StreamItem::Event(delta_chunk(meta, true, text, false))),
        Ok(StreamItem::Event(delta_chunk(meta, false, "", true))),
        Ok(StreamItem::Usage(usage)),
    ])
    .boxed()
}
