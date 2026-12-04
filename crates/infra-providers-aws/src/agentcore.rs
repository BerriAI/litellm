//! Amazon Bedrock AgentCore runtimes as a chat provider (design §7.3.8, user ruling 28 of
//! 2026-12-04). The reference is the gateway's `litellm/llms/bedrock/chat/agentcore`: a chat
//! becomes `POST {endpoint}/runtimes/{runtime ARN}/invocations` with `{"prompt": <the last
//! message's text>}`, signed with SigV4 service `bedrock-agentcore` under the deployment's AWS
//! identity or carrying the deployment's key as a bearer.
//!
//! The runtime ARN is the deployment's upstream model (`agentcore/<arn>`), checked as the
//! `strands_decider` runtime is: a fixed ARN shape whose region agrees with the deployment's
//! `region` and with an official endpoint host. The session header is the gateway's (a fresh id
//! per request unless the operator pins `agentcore_runtime_session_id`); the client's
//! `runtimeUserId`, `qualifier`, session and multimodal options have no place in the request.
//!
//! The runtime answers JSON or an SSE body. JSON is read as the reference reads it: an A2A
//! JSON-RPC answer, `result.content[].text`, `response[].text`, or a `result`/`response` string;
//! anything else is malformed (the reference hands the raw JSON over, the gateway does not). An
//! SSE body is the text of its `contentBlockDelta` events, else of its final `message`, and the
//! tokens its `metadata.usage` reports. Billing follows
//! [`litellm_infra_providers_core::agent_chat`]: the reported tokens, else one request.

use std::sync::Arc;

use bytes::Bytes;
use http::header::CONTENT_TYPE;
use http::{HeaderName, HeaderValue, Method};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::UsageSource;
use litellm_infra_providers_core::adapter::BuildError;
use litellm_infra_providers_core::agent_chat::{
    Meta, ReportedTokens, TokenReports, bound, chat_response, check_params, last_text, one_chunk,
    usage_of,
};
use litellm_infra_providers_core::exchange::malformed;
use litellm_ports::provider::{
    Call, CallResult, Capabilities, ChatProvider, CostBoundProvider, DeploymentView, FamilyPorts,
    FrozenRequest, Outcome, ParamMatrix, Protocol, ProtocolSet, Provider, ProviderId,
    ProviderPorts, ResolvedCredentials, UpstreamError, upstream_model_of,
};
use litellm_protocol::a2a::result_text;
use litellm_protocol::chat;
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};

use crate::decider::{SERVICE, SESSION_HEADER, runtime_checked, session_id};
use crate::transport::{Attempt, Host, Wire, encode_segment};
use crate::{BedrockAdapter, BedrockDeps, MAX_RESPONSE_BYTES, PROVEN_ZERO, refused};

pub const PROVIDER_ID: &str = "agentcore";
const SESSION_PREFIX: &str = "litellm-session-";
const JSON: &str = "application/json";
const ACCEPT: &str = "application/json, text/event-stream";
const EVENT_STREAM: &str = "text/event-stream";

/// A runtime's answer: its text and the tokens it reports.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Answer {
    text: String,
    tokens: Option<ReportedTokens>,
}

/// The text of the content blocks of a message (`content[].text`).
fn blocks_text(blocks: Option<&Value>) -> String {
    blocks
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|block| block.get("text").and_then(Value::as_str))
        .collect()
}

/// A JSON answer, read in the reference's order; `None` for one none of its shapes matches.
fn json_answer(answer: &Map<String, Value>) -> Option<String> {
    if answer.contains_key("jsonrpc")
        && let Some(result) = answer.get("result").and_then(Value::as_object)
    {
        let text = result_text(result);
        if !text.is_empty() {
            return Some(text);
        }
    }
    if let Some(result) = answer.get("result").and_then(Value::as_object) {
        return Some(blocks_text(result.get("content")));
    }
    if let Some(blocks) = answer.get("response").filter(|value| value.is_array()) {
        return Some(blocks_text(Some(blocks)));
    }
    ["result", "response"]
        .into_iter()
        .find_map(|key| answer.get(key).and_then(Value::as_str).map(str::to_owned))
}

/// An SSE body: the text of its deltas, else of its final message, and the tokens its metadata
/// reports. A `data:` line that is not a JSON object is skipped, as the reference skips it.
fn sse_answer(body: &str) -> Answer {
    let mut deltas = String::new();
    let mut last_message = None;
    let mut tokens = None;
    let events = body
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .filter_map(|data| serde_json::from_str::<Map<String, Value>>(data.trim()).ok());
    for event in events {
        if let Some(payload) = event.get("event") {
            if let Some(text) = payload
                .pointer("/contentBlockDelta/delta/text")
                .and_then(Value::as_str)
            {
                deltas.push_str(text);
            }
            if let Some(usage) = payload.pointer("/metadata/usage") {
                let count = |key| usage.get(key).and_then(Value::as_u64);
                tokens = count("inputTokens")
                    .zip(count("outputTokens"))
                    .map(|(input, output)| ReportedTokens { input, output })
                    .or(tokens);
            }
        }
        if let Some(message) = event.get("message").filter(|value| value.is_object()) {
            last_message = Some(blocks_text(message.get("content")));
        }
    }
    let text = if deltas.is_empty() {
        last_message.unwrap_or_default()
    } else {
        deltas
    };
    Answer { text, tokens }
}

fn answer_of(content_type: Option<&HeaderValue>, body: &[u8]) -> Result<Answer, UpstreamError> {
    let is_stream = content_type
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.starts_with(EVENT_STREAM));
    if is_stream {
        let body = std::str::from_utf8(body).map_err(|_| malformed())?;
        return Ok(sse_answer(body));
    }
    let answer: Map<String, Value> = serde_json::from_slice(body).map_err(|_| malformed())?;
    let text = json_answer(&answer).ok_or_else(|| {
        tracing::debug!("agentcore_answer_not_read");
        malformed()
    })?;
    Ok(Answer { text, tokens: None })
}

/// The chat adapter of a Bedrock AgentCore runtime.
#[derive(Clone)]
pub struct AgentCoreAdapter {
    aws: BedrockAdapter,
}

impl AgentCoreAdapter {
    pub fn new(deps: BedrockDeps) -> Result<AgentCoreAdapter, BuildError> {
        Ok(AgentCoreAdapter {
            aws: BedrockAdapter::new(deps)?,
        })
    }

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
            id: format!(
                "chatcmpl-{}",
                self.aws.deps.ids.ulid().to_string().to_lowercase()
            ),
            created: u64::try_from(self.aws.deps.clock.now().as_second()).unwrap_or_default(),
            model: model.to_owned(),
        }
    }

    async fn chat_call(
        &self,
        call: Call<'_, chat::Request>,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        let attempt = Attempt::of(&call).on(Host::AgentCore);
        let d: &DeploymentView<'_> = call.deployment;
        check_params(&call.request, d, &[])?;
        let prompt = last_text(&call.request.messages)?;
        let model = upstream_model_of(d.row, d.captured_model);
        let arn = runtime_checked(d, &model)?;
        let session = session_id(d, SESSION_PREFIX, self.aws.deps.ids.ulid())?;
        let session = HeaderValue::from_str(&session)
            .map_err(|_| crate::decider::misconfigured(d, "session_id_invalid"))?;
        let body = serde_json::to_vec(&json!({"prompt": prompt}))
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let url = format!(
            "{}/runtimes/{}/invocations",
            d.base_url.as_str().trim_end_matches('/'),
            encode_segment(arn.arn)
        );
        let wire = Wire {
            method: Method::POST,
            content_type: Some(JSON),
            accept: ACCEPT,
            target: None,
            extra_headers: vec![(HeaderName::from_static(SESSION_HEADER), session)],
        };
        let out = self
            .aws
            .outbound_wire(&attempt, &url, SERVICE, arn.arn, Bytes::from(body), wire)
            .await?;
        let (headers, reply) = self
            .aws
            .exchange_with_headers(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        let answer = answer_of(headers.get(CONTENT_TYPE), &reply)?;
        let meta = self.meta(&model);
        let usage = usage_of(answer.tokens);
        if call.request.stream == Some(true) {
            return Ok(Outcome::Stream(one_chunk(&answer.text, &meta, usage)));
        }
        Ok(Outcome::Complete(chat_response(answer.text, &meta), usage))
    }
}

impl Provider for AgentCoreAdapter {
    fn credentials_for(&self, key: &SecretValue) -> Option<ResolvedCredentials> {
        self.aws.credentials_for(key)
    }

    fn id(&self) -> ProviderId {
        ProviderId(PROVIDER_ID.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        let native = ProtocolSet::EMPTY.with(Protocol::Chat);
        Capabilities {
            native,
            params: ParamMatrix::default(),
            usage_source: native
                .iter()
                .map(|protocol| (protocol, UsageSource::Upstream))
                .collect(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }

    fn proven_zero_statuses(&self, _: &DeploymentView<'_>) -> std::collections::BTreeSet<u16> {
        PROVEN_ZERO.into_iter().collect()
    }
}

impl ChatProvider for AgentCoreAdapter {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat::Request>,
    ) -> CallResult<'a, chat::Response, chat::Chunk> {
        Box::pin(self.chat_call(call))
    }
}

impl CostBoundProvider for AgentCoreAdapter {
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        bound(
            self.aws.deps.prices.as_ref(),
            &self.id(),
            d,
            req,
            price,
            TokenReports::Sometimes,
        )
    }
}
