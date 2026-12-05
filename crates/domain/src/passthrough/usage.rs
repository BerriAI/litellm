//! Usage parsing of passthrough responses (design §8.18.9). A parser reads what a provider's own
//! response says about the call and nothing else: it is an allow-list of known routes and known
//! shapes, and every other body is an explicit [`Unparsed`] outcome that the caller bills at the
//! declared upper bound, never at zero.

mod jsonpath;
mod token;
mod unit;

pub use jsonpath::{JsonPathError, JsonUsageSpec};

use rust_decimal::Decimal;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::passthrough::route::HttpMethod;
use crate::usage::Usage;
use crate::usage::normalize::UsageError;

/// The largest response body that is buffered for parsing; a larger one is not parsed.
pub const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
/// The largest single stream frame that is buffered; a larger one makes the stream unparsed.
pub const MAX_FRAME_BYTES: usize = 1024 * 1024;

/// The provider handlers of the legacy gateway (`llm_provider_handlers/`) a parser exists for,
/// and the cloud providers of `llm_passthrough_endpoints.py` whose routes take the deployment's
/// own credential (user ruling 45 of 2026-12-05: azure, azure_ai, bedrock, mistral, nvidia_nim,
/// openrouter, vllm, watsonx).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Handler {
    Anthropic,
    Assembly,
    AzureSpeech,
    Bespoke,
    Cohere,
    ComprehendMedical,
    Cursor,
    DeepgramListen,
    EuJev,
    FalAi,
    Gemini,
    Laya,
    Openai,
    Tinyfish,
    Transcribe,
    VertexAiLive,
    Vertex,
    Azure,
    AzureAi,
    Bedrock,
    Mistral,
    NvidiaNim,
    Openrouter,
    Vllm,
    Watsonx,
}

persisted_names!(Handler, name, {
    Anthropic => "anthropic",
    Assembly => "assembly",
    AzureSpeech => "azure_speech",
    Bespoke => "bespoke",
    Cohere => "cohere",
    ComprehendMedical => "comprehend_medical",
    Cursor => "cursor",
    DeepgramListen => "deepgram_listen",
    EuJev => "eu_jev",
    FalAi => "fal_ai",
    Gemini => "gemini",
    Laya => "laya",
    Openai => "openai",
    Tinyfish => "tinyfish",
    Transcribe => "transcribe",
    VertexAiLive => "vertex_ai_live",
    Vertex => "vertex",
    Azure => "azure",
    AzureAi => "azure_ai",
    Bedrock => "bedrock",
    Mistral => "mistral",
    NvidiaNim => "nvidia_nim",
    Openrouter => "openrouter",
    Vllm => "vllm",
    Watsonx => "watsonx",
});

impl Handler {
    pub const ALL: [Handler; 25] = [
        Handler::Anthropic,
        Handler::Assembly,
        Handler::AzureSpeech,
        Handler::Bespoke,
        Handler::Cohere,
        Handler::ComprehendMedical,
        Handler::Cursor,
        Handler::DeepgramListen,
        Handler::EuJev,
        Handler::FalAi,
        Handler::Gemini,
        Handler::Laya,
        Handler::Openai,
        Handler::Tinyfish,
        Handler::Transcribe,
        Handler::VertexAiLive,
        Handler::Vertex,
        Handler::Azure,
        Handler::AzureAi,
        Handler::Bedrock,
        Handler::Mistral,
        Handler::NvidiaNim,
        Handler::Openrouter,
        Handler::Vllm,
        Handler::Watsonx,
    ];

    /// The provider name the price catalog files the handler's models under. It is also the
    /// provider id of the deployments a provider route of the handler is served by.
    pub fn catalog_provider(&self) -> &'static str {
        match self {
            Handler::Anthropic => "anthropic",
            Handler::Assembly => "assemblyai",
            Handler::AzureSpeech => "azure_speech",
            Handler::Bespoke => "bespoke",
            Handler::Cohere => "cohere",
            Handler::ComprehendMedical => "comprehendmedical",
            Handler::Cursor => "cursor",
            Handler::DeepgramListen => "deepgram",
            Handler::EuJev => "eu_jev",
            Handler::FalAi => "fal_ai",
            Handler::Gemini => "gemini",
            Handler::Laya => "laya",
            Handler::Openai => "openai",
            Handler::Tinyfish => "tinyfish",
            Handler::Transcribe => "transcribe",
            Handler::VertexAiLive | Handler::Vertex => "vertex_ai",
            Handler::Azure => "azure",
            Handler::AzureAi => "azure_ai",
            Handler::Bedrock => "bedrock",
            Handler::Mistral => "mistral",
            Handler::NvidiaNim => "nvidia_nim",
            Handler::Openrouter => "openrouter",
            Handler::Vllm => "hosted_vllm",
            Handler::Watsonx => "watsonx",
        }
    }
}

/// The exchange a response belongs to: the request as it went upstream and the response status.
#[derive(Debug, Clone, Copy)]
pub struct Exchange<'a> {
    pub method: HttpMethod,
    /// The path of the upstream URL.
    pub path: &'a str,
    pub query: Option<&'a str>,
    pub request_headers: &'a [(String, String)],
    pub request_body: &'a [u8],
    /// The request body was larger than the gateway keeps for parsing, so `request_body` is not
    /// what was sent and no field may be read from it.
    pub request_truncated: bool,
    pub status: u16,
}

impl Exchange<'_> {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.request_headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    /// The one value of the query parameter `key`, percent-decoded. A name that occurs twice
    /// (in any letter case), a value that is empty and a name that cannot be read are
    /// ambiguous: the upstream may take another value than the one the gateway prices.
    pub fn query_param(&self, key: &str) -> Result<Option<String>, Unparsed> {
        let Some(query) = self.query else {
            return Ok(None);
        };
        let mut found = url::form_urlencoded::parse(query.as_bytes())
            .filter(|(name, _)| name.eq_ignore_ascii_case(key));
        let Some((_, value)) = found.next() else {
            return Ok(None);
        };
        if found.next().is_some() || value.is_empty() {
            return Err(Unparsed::AmbiguousQuery);
        }
        Ok(Some(value.into_owned()))
    }

    pub fn request_json(&self) -> Option<Value> {
        (!self.request_truncated && self.request_body.len() <= MAX_BODY_BYTES)
            .then(|| serde_json::from_slice(self.request_body).ok())
            .flatten()
    }

    pub fn succeeded(&self) -> bool {
        (200..300).contains(&self.status)
    }
}

/// How parsed facts become money.
#[derive(Debug, Clone, PartialEq)]
pub enum Pricing {
    /// The usage is priced under the model's catalog entry.
    Catalog,
    /// The upstream bills nothing for the call (a control plane call, a failed run).
    Free,
    /// Metered in a unit no catalog entry prices; the gateway has no rate for it.
    Unrated { unit: String, quantity: Decimal },
}

/// What a response says about the call.
#[derive(Debug, Clone, PartialEq)]
pub struct Facts {
    /// The model the usage is priced under.
    pub model: Option<String>,
    pub usage: Usage,
    /// The cost the upstream reported itself.
    pub reported_cost: Option<Decimal>,
    pub pricing: Pricing,
}

impl Facts {
    pub fn priced(model: Option<String>, usage: Usage) -> Facts {
        Facts {
            model,
            usage,
            reported_cost: None,
            pricing: Pricing::Catalog,
        }
    }

    pub fn free(model: Option<String>) -> Facts {
        Facts {
            model,
            usage: Usage::default(),
            reported_cost: None,
            pricing: Pricing::Free,
        }
    }

    pub fn unrated(model: Option<String>, unit: &str, quantity: Decimal) -> Facts {
        Facts {
            model,
            usage: Usage::default(),
            reported_cost: None,
            pricing: Pricing::Unrated {
                unit: unit.to_owned(),
                quantity,
            },
        }
    }
}

/// Why a response was not parsed. Each is recorded with the settlement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unparsed {
    NotJson,
    UnknownShape,
    UsageAbsent,
    UsageInvalid,
    /// The result of the call is not in this response (an asynchronous job).
    Pending,
    /// The stream ended without its usage event.
    Incomplete,
    TooLarge,
    UpstreamFailed,
    /// The usage depends on the request and the request was not kept or not readable.
    RequestUnreadable,
    /// A query parameter that prices the call is repeated or empty.
    AmbiguousQuery,
}

persisted_names!(Unparsed, name, {
    NotJson => "not_json",
    UnknownShape => "unknown_shape",
    UsageAbsent => "usage_absent",
    UsageInvalid => "usage_invalid",
    Pending => "pending_async",
    Incomplete => "incomplete_stream",
    TooLarge => "too_large",
    UpstreamFailed => "upstream_failed",
    RequestUnreadable => "request_unreadable",
    AmbiguousQuery => "ambiguous_query",
});

#[derive(Debug, Clone, PartialEq)]
pub enum ParseResult {
    /// The upstream reported the usage itself.
    Authoritative(Facts),
    /// The gateway derived the usage from the request and the response.
    Derived(Facts),
    Unparseable(Unparsed),
}

/// A provider batch the response announced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchCreated {
    pub provider_ref: String,
    pub model: Option<String>,
}

/// The usage of a stream, one frame at a time. A frame is the data of one server-sent event or
/// one WebSocket text message.
pub trait StreamUsage: Send {
    fn frame(&mut self, data: &[u8]);
    fn finish(self: Box<Self>) -> ParseResult;
    /// What the frames seen so far say, for a stream that was cut.
    fn partial(&self) -> Option<Usage>;
}
/// What a request says by itself it can cost at most: the model it names and the most output
/// tokens it allows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestLimits {
    pub model: String,
    pub max_output_tokens: u64,
}

pub trait UsageParser: Send + Sync {
    fn handler(&self) -> Handler;

    /// Whether the response to `ex` is billed by what it says.
    fn applies(&self, ex: &Exchange<'_>) -> bool;

    fn parse(&self, ex: &Exchange<'_>, body: &[u8]) -> ParseResult;

    fn stream(&self, ex: &Exchange<'_>) -> Box<dyn StreamUsage>;

    fn aggregate_stream(&self, ex: &Exchange<'_>, frames: &[&[u8]]) -> ParseResult {
        let mut stream = self.stream(ex);
        for frame in frames {
            stream.frame(frame);
        }
        stream.finish()
    }
    /// The limits the request alone sets, `None` when the route is not one that has them, the
    /// request does not name them, or it asks for something the limits do not bound (a tool the
    /// provider runs and charges for, prompt caching).
    fn request_limits(&self, _ex: &Exchange<'_>) -> Option<RequestLimits> {
        None
    }

    /// The model the request names, `None` when the route has none or the request is not readable.
    fn request_model(&self, _ex: &Exchange<'_>) -> Option<String> {
        None
    }

    /// Whether a request is the creation of a provider batch: a POST to the batch collection
    /// itself. Known before the response, so the batch can be admitted before it is sent.
    fn batch_request(&self, _method: HttpMethod, _path: &str) -> bool {
        false
    }

    /// Whether the response to `ex` is the answer to the creation of a provider batch: a
    /// successful POST to the batch collection itself. Every other route, even one that answers
    /// with a batch object, may name a batch of another caller.
    fn batch_route(&self, _ex: &Exchange<'_>) -> bool {
        false
    }

    /// The provider batch the creation response announces.
    fn batch(&self, _ex: &Exchange<'_>, _body: &[u8]) -> Option<BatchCreated> {
        None
    }
}

pub fn parser(handler: Handler) -> &'static dyn UsageParser {
    match handler {
        Handler::Anthropic => &token::Anthropic,
        Handler::Assembly => &unit::Assembly,
        Handler::AzureSpeech => &unit::AzureSpeech,
        Handler::Bespoke => &token::SystemOne(Handler::Bespoke),
        Handler::Cohere => &token::Cohere,
        Handler::ComprehendMedical => &unit::ComprehendMedical,
        Handler::Cursor => &unit::Cursor,
        Handler::DeepgramListen => &unit::DeepgramListen,
        Handler::EuJev => &token::SystemOne(Handler::EuJev),
        Handler::FalAi => &unit::FalAi,
        Handler::Gemini => &token::Gemini,
        Handler::Laya => &token::SystemOne(Handler::Laya),
        Handler::Openai => &token::Openai(Handler::Openai),
        Handler::Tinyfish => &unit::Tinyfish,
        Handler::Transcribe => &unit::Transcribe,
        Handler::VertexAiLive => &token::VertexAiLive,
        Handler::Vertex => &token::Vertex,
        Handler::Azure => &token::Openai(Handler::Azure),
        Handler::AzureAi => &token::Openai(Handler::AzureAi),
        Handler::Bedrock => &token::Bedrock,
        Handler::Mistral => &token::Openai(Handler::Mistral),
        Handler::NvidiaNim => &token::Openai(Handler::NvidiaNim),
        Handler::Openrouter => &token::Openai(Handler::Openrouter),
        Handler::Vllm => &token::Openai(Handler::Vllm),
        Handler::Watsonx => &token::Watsonx,
    }
}

/// The aggregator of a route that has no stream form.
pub(crate) struct NoStream;

impl StreamUsage for NoStream {
    fn frame(&mut self, _data: &[u8]) {}

    fn finish(self: Box<Self>) -> ParseResult {
        ParseResult::Unparseable(Unparsed::UnknownShape)
    }

    fn partial(&self) -> Option<Usage> {
        None
    }
}

pub(crate) fn ends(path: &str, suffix: &str) -> bool {
    path.trim_end_matches('/').ends_with(suffix)
}

pub(crate) fn parse_json(body: &[u8]) -> Result<Value, Unparsed> {
    if body.len() > MAX_BODY_BYTES {
        return Err(Unparsed::TooLarge);
    }
    serde_json::from_slice(body).map_err(|_| Unparsed::NotJson)
}

pub(crate) fn text<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value.get(key).and_then(Value::as_str)
}

pub(crate) fn owned_text(value: &Value, key: &str) -> Option<String> {
    text(value, key).map(str::to_owned)
}

/// A wire usage object read as `T`; a missing one is `UsageAbsent`.
pub(crate) fn wire<T: DeserializeOwned>(value: Option<&Value>) -> Result<T, Unparsed> {
    let value = value
        .filter(|v| v.is_object())
        .ok_or(Unparsed::UsageAbsent)?;
    serde_json::from_value(value.clone()).map_err(|_| Unparsed::UnknownShape)
}

pub(crate) fn normalized(result: Result<Usage, UsageError>) -> Result<Usage, Unparsed> {
    result.map_err(|_| Unparsed::UsageInvalid)
}

pub(crate) fn authoritative(result: Result<Facts, Unparsed>) -> ParseResult {
    match result {
        Ok(facts) => ParseResult::Authoritative(facts),
        Err(reason) => ParseResult::Unparseable(reason),
    }
}

/// The model a Google style path names: `.../models/{model}:generateContent`.
pub(crate) fn model_in_path(path: &str) -> Option<String> {
    let (_, rest) = path.rsplit_once("/models/")?;
    let model = rest.split([':', '/']).next().unwrap_or_default();
    (!model.is_empty()).then(|| model.to_owned())
}

/// A provider job id that is safe to keep: a bounded run of identifier characters.
pub(crate) fn plausible_ref(reference: &str) -> bool {
    !reference.is_empty()
        && reference.len() <= 128
        && reference
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Splits a server-sent event stream into the data of its events.
#[derive(Debug, Default)]
pub struct SseFrames {
    buf: Vec<u8>,
    scanned: usize,
    lossy: bool,
    discarding: bool,
}

impl SseFrames {
    pub fn new() -> SseFrames {
        SseFrames::default()
    }

    /// Whether an event was too large to keep, so the stream's usage cannot be trusted.
    pub fn lossy(&self) -> bool {
        self.lossy
    }

    pub fn push(&mut self, chunk: &[u8], mut on_data: impl FnMut(&[u8])) {
        self.buf.extend_from_slice(chunk);
        while let Some((end, delimiter)) = self.next_event() {
            let event: Vec<u8> = self.buf.drain(..end + delimiter).take(end).collect();
            self.scanned = 0;
            if std::mem::take(&mut self.discarding) {
                continue;
            }
            let data = data_of(&event);
            if !data.is_empty() {
                on_data(&data);
            }
        }
        if self.buf.len() > MAX_FRAME_BYTES {
            self.buf.clear();
            self.scanned = 0;
            self.lossy = true;
            self.discarding = true;
        }
    }

    /// The data of a last event that was not closed by an empty line.
    pub fn finish(&mut self, mut on_data: impl FnMut(&[u8])) {
        let rest = std::mem::take(&mut self.buf);
        self.scanned = 0;
        if std::mem::take(&mut self.discarding) {
            return;
        }
        let data = data_of(&rest);
        if !data.is_empty() {
            on_data(&data);
        }
    }

    fn next_event(&mut self) -> Option<(usize, usize)> {
        let mut at = self.scanned.saturating_sub(3);
        while let Some(rest) = self.buf.get(at..) {
            if rest.starts_with(b"\n\n") {
                return Some((at, 2));
            }
            if rest.starts_with(b"\r\n\r\n") {
                return Some((at, 4));
            }
            if rest.is_empty() {
                break;
            }
            at += 1;
        }
        self.scanned = self.buf.len();
        None
    }
}

fn data_of(event: &[u8]) -> Vec<u8> {
    let mut data: Vec<u8> = Vec::new();
    for line in event.split(|b| *b == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        let Some(value) = line.strip_prefix(b"data:") else {
            continue;
        };
        if !data.is_empty() {
            data.push(b'\n');
        }
        data.extend_from_slice(value.strip_prefix(b" ").unwrap_or(value));
    }
    data
}

/// Feeds a stream body to a [`StreamUsage`] as server-sent events.
pub struct SseUsage {
    frames: SseFrames,
    inner: Box<dyn StreamUsage>,
}

impl SseUsage {
    pub fn new(inner: Box<dyn StreamUsage>) -> SseUsage {
        SseUsage {
            frames: SseFrames::new(),
            inner,
        }
    }

    pub fn push(&mut self, chunk: &[u8]) {
        let inner = &mut self.inner;
        self.frames.push(chunk, |data| inner.frame(data));
    }

    pub fn finish(mut self) -> ParseResult {
        let inner = &mut self.inner;
        self.frames.finish(|data| inner.frame(data));
        if self.frames.lossy() {
            return ParseResult::Unparseable(Unparsed::TooLarge);
        }
        self.inner.finish()
    }

    pub fn partial(&self) -> Option<Usage> {
        self.inner.partial()
    }
}

/// Adds `other` into `total`, field by field, failing on overflow.
pub(crate) fn add_usage(total: &mut Usage, other: &Usage) -> Option<()> {
    total.input_uncached = total.input_uncached.checked_add(other.input_uncached)?;
    total.cache_read = total.cache_read.checked_add(other.cache_read)?;
    total.output_text = total.output_text.checked_add(other.output_text)?;
    total.output_reasoning = total.output_reasoning.checked_add(other.output_reasoning)?;
    total.audio_in = total.audio_in.checked_add(other.audio_in)?;
    total.audio_out = total.audio_out.checked_add(other.audio_out)?;
    total.image_in = total.image_in.checked_add(other.image_in)?;
    total.image_out = total.image_out.checked_add(other.image_out)?;
    total.video_in = total.video_in.checked_add(other.video_in)?;
    total.requests = total.requests.max(other.requests);
    Some(())
}
