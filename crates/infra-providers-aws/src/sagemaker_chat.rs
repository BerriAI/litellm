//! Chat on a SageMaker real-time endpoint whose container speaks the OpenAI Messages shape:
//! `sagemaker_chat` (the Hugging Face TGI Messages API) and `sagemaker_nova` (Amazon Nova). Evidence
//! is the reference gateway (`litellm/llms/sagemaker/chat/transformation.py`, `nova/transformation.py`
//! and `common_utils.py`, read 2026-12-02, not recorded) and the pages it cites
//! (`huggingface.co/docs/text-generation-inference/en/messages_api`,
//! `docs.aws.amazon.com/nova/latest/nova2-userguide/nova-sagemaker-inference-api-reference.html`):
//! `POST {base}/endpoints/{endpoint}/invocations` answers a chat completion, and
//! `.../invocations-response-stream` answers AWS event-stream `PayloadPart` events whose bytes are
//! SSE or JSON records of OpenAI chat chunks, cut at arbitrary points (one part can hold several
//! records, part of one, or half of a UTF-8 character). The framing is the same shared AWS
//! event-stream framer and `event_stream::events` loop Bedrock streams use; only the dialect
//! differs.
//!
//! The request is the OpenAI body without `model` (the Nova endpoint takes none, the chat variant
//! sends the deployment's `hf_model_name` when it names one), without `stream` (the chat variant
//! picks streaming by the URL, Nova also sends `stream: true`) and with `stream_options`
//! `include_usage` on a stream. Only the parameters the container documents are sent. It is signed
//! with SigV4 (service `sagemaker`) under the credential's own AWS identity, a client key or a
//! missing credential is refused, an organization's endpoint must be an official
//! `runtime[-fips].sagemaker.<region>` host, and the deployment's `inference_component` is sent as
//! `X-Amzn-SageMaker-Inference-Component` before signing. Usage is the container's `usage`; a
//! stream that ends with `[DONE]` and no usage settles as estimated, a stream cut before it fails.
//! A streamed `error` record or a failed generation is an error. The output cap is the
//! container's to enforce and is not documented, so the cost bound is unbounded under a hard
//! budget, after the price check (no price is refused first).

use std::collections::BTreeSet;
use std::sync::Arc;

use bytes::Bytes;
use http::{HeaderName, HeaderValue};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BilledUnits, PRICE_MISSING, Unboundable, UpperBound, require_prices,
};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::normalize::OpenAiChatUsage;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::provider::{
    Call, CallResult, Capabilities, ChatProvider, CostBoundProvider, DeploymentView, FamilyPorts,
    FrozenBody, FrozenRequest, Outcome, ParamMatrix, Protocol, ProtocolSet, Provider, ProviderId,
    ProviderPorts, ResolvedCredentials, UpstreamError, upstream_model_of,
};
use litellm_protocol::chat;
use serde_json::{Map, Value, json};

use crate::bound::fail;
use crate::event_stream::{Accepted, Dialect, Event};
use crate::transport::{ACCEPT_EVENT_STREAM, ACCEPT_JSON, Attempt, Host, Wire, encode_segment};
use crate::{
    BedrockAdapter, BedrockDeps, MAX_RESPONSE_BYTES, Meta, TOKENIZER, check_params, malformed,
    refused, sent_failure,
};

pub const CHAT_ID: &str = "sagemaker_chat";
pub const NOVA_ID: &str = "sagemaker_nova";
/// Deployment parameter: the inference component of the endpoint a call is routed to.
pub const PARAM_INFERENCE_COMPONENT: &str = "inference_component";
/// Deployment parameter: the model name the chat variant sends in the body.
pub const PARAM_HF_MODEL_NAME: &str = "hf_model_name";
const SERVICE: &str = "sagemaker";
const INFERENCE_COMPONENT_HEADER: &str = "x-amzn-sagemaker-inference-component";
const MAX_COMPONENT_BYTES: usize = 63;
const PAYLOAD_PART: &str = "PayloadPart";
const DONE: &str = "[DONE]";
const OBJECT_COMPLETION: &str = "chat.completion";
/// Longest partial record a stream may leave unfinished before it is refused.
const MAX_PENDING_BYTES: usize = 4 * 1024 * 1024;
/// Request fields the gateway answers itself or sets itself; none is forwarded as the client sent it.
const GATEWAY_LEVEL: [&str; 6] = [
    "model",
    "stream",
    "stream_options",
    "user",
    "store",
    "metadata",
];
const CHAT_SUPPORTED: [&str; 16] = [
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "stop",
    "seed",
    "frequency_penalty",
    "presence_penalty",
    "logprobs",
    "top_logprobs",
    "logit_bias",
    "n",
    "response_format",
    "tools",
    "tool_choice",
    "stream",
];
const NOVA_SUPPORTED: [&str; 11] = [
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "top_k",
    "stream",
    "logprobs",
    "top_logprobs",
    "reasoning_effort",
    "allowed_token_ids",
    "truncate_prompt_tokens",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Variant {
    Chat,
    Nova,
}

impl Variant {
    fn id(self) -> &'static str {
        match self {
            Variant::Chat => CHAT_ID,
            Variant::Nova => NOVA_ID,
        }
    }

    fn supported(self) -> &'static [&'static str] {
        match self {
            Variant::Chat => &CHAT_SUPPORTED,
            Variant::Nova => &NOVA_SUPPORTED,
        }
    }
}

/// The chat adapter of one SageMaker container family.
#[derive(Clone)]
pub struct SagemakerChatAdapter {
    aws: BedrockAdapter,
    variant: Variant,
}

impl SagemakerChatAdapter {
    pub fn chat(deps: BedrockDeps) -> Result<SagemakerChatAdapter, crate::BuildError> {
        Self::new(deps, Variant::Chat)
    }

    pub fn nova(deps: BedrockDeps) -> Result<SagemakerChatAdapter, crate::BuildError> {
        Self::new(deps, Variant::Nova)
    }

    fn new(deps: BedrockDeps, variant: Variant) -> Result<SagemakerChatAdapter, crate::BuildError> {
        Ok(SagemakerChatAdapter {
            aws: BedrockAdapter::new(deps)?,
            variant,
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
}

fn server_error() -> UpstreamError {
    refused(UpstreamErrorClass::Server)
}

/// The inference component header the deployment names, or none.
fn component_header(
    d: &DeploymentView<'_>,
) -> Result<Vec<(HeaderName, HeaderValue)>, UpstreamError> {
    let Some(name) = d.provider_params.get(PARAM_INFERENCE_COMPONENT) else {
        return Ok(Vec::new());
    };
    let valid = !name.is_empty()
        && name.len() <= MAX_COMPONENT_BYTES
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-');
    if !valid {
        tracing::error!(deployment = %d.row.id, "sagemaker_inference_component_invalid");
        return Err(server_error());
    }
    let value = HeaderValue::from_str(name).map_err(|_| server_error())?;
    Ok(vec![(
        HeaderName::from_static(INFERENCE_COMPONENT_HEADER),
        value,
    )])
}

impl SagemakerChatAdapter {
    /// The request body: the OpenAI request less what the container does not take.
    fn body(
        &self,
        request: &chat::Request,
        d: &DeploymentView<'_>,
        streaming: bool,
    ) -> Result<Bytes, UpstreamError> {
        let Value::Object(mut fields) =
            serde_json::to_value(request).map_err(|_| server_error())?
        else {
            return Err(server_error());
        };
        let present: Vec<String> = fields
            .keys()
            .filter(|name| name.as_str() != "messages" && !GATEWAY_LEVEL.contains(&name.as_str()))
            .cloned()
            .collect();
        let dropped = check_params(self.variant.supported(), &present, d)?;
        for name in dropped.iter().map(String::as_str).chain(GATEWAY_LEVEL) {
            fields.remove(name);
        }
        if streaming {
            fields.insert("stream_options".to_owned(), json!({"include_usage": true}));
        }
        match self.variant {
            Variant::Chat => {
                if let Some(name) = d.provider_params.get(PARAM_HF_MODEL_NAME) {
                    fields.insert("model".to_owned(), Value::String(name.clone()));
                }
            }
            Variant::Nova if streaming => {
                fields.insert("stream".to_owned(), Value::Bool(true));
            }
            Variant::Nova => {}
        }
        serde_json::to_vec(&fields)
            .map(Bytes::from)
            .map_err(|_| server_error())
    }

    async fn chat_call(
        &self,
        call: Call<'_, chat::Request>,
    ) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError> {
        let d = call.deployment;
        if !matches!(call.credentials, ResolvedCredentials::AwsSigV4(_)) {
            tracing::error!(deployment = %d.row.id, "sagemaker_chat_call_without_an_aws_identity");
            return Err(refused(UpstreamErrorClass::Auth));
        }
        let streaming = call.request.stream == Some(true);
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let body = self.body(&call.request, d, streaming)?;
        let attempt = Attempt::of(&call).on(Host::SageMaker);
        let action = if streaming {
            "invocations-response-stream"
        } else {
            "invocations"
        };
        let url = format!(
            "{}/endpoints/{}/{action}",
            d.base_url.as_str().trim_end_matches('/'),
            encode_segment(&model)
        );
        let accept = if streaming {
            ACCEPT_EVENT_STREAM
        } else {
            ACCEPT_JSON
        };
        let wire = Wire {
            method: http::Method::POST,
            content_type: Some("application/json"),
            accept,
            target: None,
            extra_headers: component_header(d)?,
        };
        let out = self
            .aws
            .outbound_wire(&attempt, &url, SERVICE, &model, body, wire)
            .await?;
        let meta = Meta::new(&self.aws.deps, &model);
        if streaming {
            let stream = self
                .aws
                .open_stream(out, &attempt, PayloadStream::default())
                .await?;
            return Ok(Outcome::Stream(stream));
        }
        let bytes = self.aws.exchange(out, &attempt, MAX_RESPONSE_BYTES).await?;
        let (response, usage) = response(&bytes, &meta)?;
        Ok(Outcome::Complete(response, usage))
    }
}

fn usage_of(record: &Map<String, Value>) -> Result<Option<Usage>, UpstreamError> {
    match record.get("usage") {
        None | Some(Value::Null) => Ok(None),
        Some(raw) => {
            let tier = record.get("service_tier").and_then(Value::as_str);
            let usage = serde_json::from_value::<OpenAiChatUsage>(raw.clone())
                .ok()
                .and_then(|usage| usage.normalize(tier).ok())
                .unwrap_or_else(|| {
                    tracing::warn!("sagemaker_chat_usage_is_not_normalizable");
                    Usage::estimated()
                });
            Ok(Some(usage))
        }
    }
}

/// The completion of a non-streaming answer and the usage it reports. A container that leaves out
/// the envelope fields gets the gateway's.
fn response(bytes: &[u8], meta: &Meta) -> Result<(chat::Response, Usage), UpstreamError> {
    let Value::Object(mut record): Value =
        serde_json::from_slice(bytes).map_err(|_| malformed())?
    else {
        return Err(malformed());
    };
    if record.get("error").is_some_and(|error| !error.is_null()) {
        return Err(streamed_error(&record));
    }
    let usage = usage_of(&record)?.unwrap_or_else(Usage::estimated);
    record
        .entry("id")
        .or_insert_with(|| Value::String(format!("chatcmpl-{}", meta.id)));
    record
        .entry("object")
        .or_insert_with(|| Value::String(OBJECT_COMPLETION.to_owned()));
    record
        .entry("created")
        .or_insert_with(|| Value::from(meta.created));
    record
        .entry("model")
        .or_insert_with(|| Value::String(meta.model.clone()));
    let response: chat::Response =
        serde_json::from_value(Value::Object(record)).map_err(|_| malformed())?;
    if response.choices.is_empty() {
        return Err(malformed());
    }
    Ok((response, usage))
}

const CLIENT_ERROR_STATUSES: [u64; 2] = [429, 422];

/// The failure a streamed `error` record stands for.
fn streamed_error(record: &Map<String, Value>) -> UpstreamError {
    let detail = record.get("error").and_then(Value::as_object);
    let code = [
        detail.and_then(|d| d.get("code")),
        detail.and_then(|d| d.get("http_status_code")),
        record.get("code"),
    ]
    .into_iter()
    .flatten()
    .filter_map(Value::as_u64)
    .find(|code| CLIENT_ERROR_STATUSES.contains(code));
    let class = match (code, record.get("error_type").and_then(Value::as_str)) {
        (Some(429), _) | (_, Some("overloaded")) => UpstreamErrorClass::RateLimited,
        (Some(422), _)
        | (_, Some("validation" | "template_error" | "missing_template_variable" | "tool_error")) => {
            UpstreamErrorClass::BadRequest
        }
        _ => UpstreamErrorClass::Server,
    };
    sent_failure(class)
}

/// The text of the stream so far, cut into the JSON records it holds.
#[derive(Default)]
struct Records {
    bytes: Vec<u8>,
    text: String,
    done: bool,
}

/// The length of the SSE framing at the start of `text`: whitespace, `data:` prefixes, the
/// `[DONE]` marker and comment, `event:`, `id:` and `retry:` lines. A framing line that has not
/// ended yet is left where it begins.
fn framing_end(text: &str, done: &mut bool) -> usize {
    let mut at = 0;
    loop {
        let rest = &text[at..];
        let trimmed = rest.trim_start();
        at += rest.len() - trimmed.len();
        let rest = &text[at..];
        if let Some(after) = rest.strip_prefix("data:") {
            at += rest.len() - after.len();
        } else if rest.starts_with(DONE) {
            *done = true;
            at += DONE.len();
        } else if [":", "event:", "id:", "retry:"]
            .iter()
            .any(|prefix| rest.starts_with(prefix))
        {
            match rest.find('\n') {
                Some(end) => at += end + 1,
                None => return at,
            }
        } else {
            return at;
        }
    }
}

impl Records {
    /// Takes `part` and returns every record it completes.
    fn feed(&mut self, part: &[u8]) -> Result<Vec<Value>, UpstreamError> {
        self.bytes.extend_from_slice(part);
        let valid = match std::str::from_utf8(&self.bytes) {
            Ok(text) => text.len(),
            Err(error) if error.error_len().is_none() => error.valid_up_to(),
            Err(_) => return Err(malformed()),
        };
        let tail = self.bytes.split_off(valid);
        let decoded = std::mem::replace(&mut self.bytes, tail);
        self.text
            .push_str(std::str::from_utf8(&decoded).map_err(|_| malformed())?);
        if self.text.len() > MAX_PENDING_BYTES {
            return Err(malformed());
        }
        let mut records = Vec::new();
        while let Some(record) = self.pop()? {
            records.push(record);
        }
        Ok(records)
    }

    fn pop(&mut self) -> Result<Option<Value>, UpstreamError> {
        let start = framing_end(&self.text, &mut self.done);
        let (next, consumed, rest) = {
            let rest = &self.text[start..];
            let mut records = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
            let next = records.next();
            (next, records.byte_offset(), rest.to_owned())
        };
        match next {
            Some(Ok(record)) => {
                self.text.drain(..start + consumed);
                Ok(Some(record))
            }
            Some(Err(error)) if error.is_eof() || partial_framing(&rest) => {
                self.text.drain(..start);
                Ok(None)
            }
            Some(Err(_)) => Err(malformed()),
            None => {
                self.text.drain(..start);
                Ok(None)
            }
        }
    }

    /// Whether the stream ended inside a record when it ended.
    fn mid_record(&self) -> bool {
        self.text.trim_start().starts_with(['{', '['])
    }
}

/// The chunks of a SageMaker response stream.
#[derive(Default)]
struct PayloadStream {
    records: Records,
}

impl Dialect for PayloadStream {
    type Chunk = chat::Chunk;

    fn accept(&mut self, event: &Event) -> Result<Accepted<chat::Chunk>, UpstreamError> {
        if event.name != PAYLOAD_PART {
            return Err(malformed());
        }
        let mut accepted = Accepted::nothing();
        for record in self.records.feed(&event.payload)? {
            let Value::Object(fields) = record else {
                return Err(malformed());
            };
            if fields.get("error").is_some_and(|error| !error.is_null()) {
                return Err(streamed_error(&fields));
            }
            if fields
                .get("details")
                .and_then(|details| details.get("finish_reason"))
                .and_then(Value::as_str)
                == Some("error")
            {
                return Err(sent_failure(UpstreamErrorClass::Server));
            }
            let usage = usage_of(&fields)?;
            let chunk: chat::Chunk =
                serde_json::from_value(Value::Object(fields)).map_err(|_| malformed())?;
            if !chunk.choices.is_empty() || usage.is_none() {
                accepted.items.push(chunk);
            }
            if usage.is_some() {
                accepted.done = usage;
                return Ok(accepted);
            }
        }
        if self.records.done {
            if self.records.mid_record() {
                return Err(malformed());
            }
            accepted.done = Some(Usage::estimated());
        }
        Ok(accepted)
    }

    fn carries_content(chunk: &chat::Chunk) -> bool {
        chunk.carries_content()
    }
}

impl Provider for SagemakerChatAdapter {
    fn id(&self) -> ProviderId {
        ProviderId(self.variant.id().to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        let native = ProtocolSet::EMPTY.with(Protocol::Chat);
        Capabilities {
            native,
            params: ParamMatrix {
                supported: self
                    .variant
                    .supported()
                    .iter()
                    .map(|name| (*name).to_owned())
                    .collect(),
            },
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

    fn proven_zero_statuses(&self, _: &DeploymentView<'_>) -> BTreeSet<u16> {
        BTreeSet::new()
    }
}

impl ChatProvider for SagemakerChatAdapter {
    fn chat<'a>(
        &'a self,
        call: Call<'a, chat::Request>,
    ) -> CallResult<'a, chat::Response, chat::Chunk> {
        Box::pin(self.chat_call(call))
    }
}

impl CostBoundProvider for SagemakerChatAdapter {
    /// A model with no price is refused for its price; a priced one cannot be bounded, as the
    /// container's own enforcement of the output cap is undocumented.
    fn bound(
        &self,
        d: &DeploymentView<'_>,
        req: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        let model = upstream_model_of(d.row, d.captured_model);
        let entry = self
            .aws
            .deps
            .prices
            .model_for(price, d.row, &self.id(), &model, req.priced_at)
            .ok_or(fail("cost", PRICE_MISSING))?;
        // Ruling 118: the token prices come before the protocol and the cap.
        let ctx = PricingContext {
            at: self.aws.deps.clock.now(),
            explicit_cache: false,
            price_version: *price,
        };
        let billed = BilledUnits::of(&Usage::estimated())
            .input_tokens()
            .output_tokens();
        require_prices(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &billed,
            &ctx,
        )?;
        if !matches!(req.body, FrozenBody::Chat(_)) {
            return Err(fail("output_text", "protocol_not_served"));
        }
        Err(fail("output_text", "output_cap_not_enforced"))
    }
}

/// Whether `rest` is the beginning of a framing token whose remaining bytes have not arrived, or
/// a comment, `event:`, `id:` or `retry:` line whose end has not arrived.
fn partial_framing(rest: &str) -> bool {
    let unfinished_line = !rest.contains('\n')
        && [":", "event:", "id:", "retry:"]
            .iter()
            .any(|prefix| rest.starts_with(prefix));
    unfinished_line
        || [DONE, "data:", "event:", "id:", "retry:"]
            .iter()
            .any(|token| token.len() > rest.len() && token.starts_with(rest))
}
