//! The parsers of the providers that report token counts: Anthropic, OpenAI (and the providers
//! that answer in its shapes), Cohere, the Google family (Gemini, Vertex AI, Vertex AI Live),
//! Bedrock and watsonx. The wire shapes are those the legacy handlers of `llm_provider_handlers/`
//! and the provider transformations read.

use serde_json::{Map, Value};

use super::{
    BatchCreated, Exchange, Facts, Handler, NoStream, ParseResult, RequestLimits, StreamUsage,
    Unparsed, UsageParser, add_usage, authoritative, ends, model_in_path, normalized, owned_text,
    parse_json, plausible_ref, text, wire,
};
use crate::decisions::ir::{IrUsage, usage_of};
use crate::decisions::systemone;
use crate::money::Quantity;
use crate::passthrough::provider::{azure_deployment, bedrock_model, nvidia_nim_group};
use crate::passthrough::route::HttpMethod;
use crate::usage::normalize::{
    AnthropicUsage, BedrockConverseUsage, CacheWriteTtl, CohereBilledUnits, GeminiUsageMetadata,
    OpenAiChatUsage, OpenAiResponsesUsage,
};
use crate::usage::{ImageQuality, ImageSize, ServiceUnit, Usage, UsageSource};

fn upstream_usage(f: impl FnOnce(&mut Usage)) -> Usage {
    let mut usage = Usage {
        requests: 1,
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    };
    f(&mut usage);
    usage
}

fn is_post(ex: &Exchange<'_>) -> bool {
    ex.method == HttpMethod::Post
}

fn request_model(ex: &Exchange<'_>) -> Option<String> {
    ex.request_json().and_then(|r| owned_text(&r, "model"))
}

fn json_stream(data: &[u8]) -> Option<Value> {
    serde_json::from_slice(data).ok()
}

pub(super) struct Anthropic;

fn anthropic_usage(raw: &Value) -> Result<Usage, Unparsed> {
    let usage: AnthropicUsage = wire(Some(raw))?;
    normalized(usage.normalize())
}

fn message_facts(body: &[u8]) -> Result<Facts, Unparsed> {
    let doc = parse_json(body)?;
    match text(&doc, "type") {
        Some("message") => {}
        Some("error") => return Err(Unparsed::UpstreamFailed),
        _ => return Err(Unparsed::UnknownShape),
    }
    let usage = anthropic_usage(doc.get("usage").ok_or(Unparsed::UsageAbsent)?)?;
    Ok(Facts::priced(owned_text(&doc, "model"), usage))
}

#[derive(Default)]
struct AnthropicStream {
    model: Option<String>,
    usage: Map<String, Value>,
    started: bool,
    ended: bool,
    failed: bool,
}

impl StreamUsage for AnthropicStream {
    fn frame(&mut self, data: &[u8]) {
        let Some(event) = json_stream(data) else {
            return;
        };
        match text(&event, "type") {
            Some("message_start") => {
                let Some(message) = event.get("message") else {
                    return;
                };
                self.model = owned_text(message, "model");
                if let Some(Value::Object(usage)) = message.get("usage") {
                    self.usage = usage.clone();
                    self.started = true;
                }
            }
            Some("message_delta") => {
                if let Some(Value::Object(usage)) = event.get("usage") {
                    for (key, value) in usage {
                        self.usage.insert(key.clone(), value.clone());
                    }
                    self.ended = true;
                }
            }
            Some("error") => self.failed = true,
            _ => {}
        }
    }

    fn finish(self: Box<Self>) -> ParseResult {
        let AnthropicStream {
            model,
            usage,
            started,
            ended,
            failed,
        } = *self;
        if failed {
            return ParseResult::Unparseable(Unparsed::UpstreamFailed);
        }
        if !started {
            return ParseResult::Unparseable(Unparsed::UsageAbsent);
        }
        if !ended {
            return ParseResult::Unparseable(Unparsed::Incomplete);
        }
        authoritative(
            anthropic_usage(&Value::Object(usage)).map(|usage| Facts::priced(model, usage)),
        )
    }

    fn partial(&self) -> Option<Usage> {
        self.started
            .then(|| anthropic_usage(&Value::Object(self.usage.clone())).ok())
            .flatten()
    }
}

impl UsageParser for Anthropic {
    fn handler(&self) -> Handler {
        Handler::Anthropic
    }

    fn applies(&self, ex: &Exchange<'_>) -> bool {
        is_post(ex) && ends(ex.path, "/v1/messages")
    }

    fn parse(&self, _ex: &Exchange<'_>, body: &[u8]) -> ParseResult {
        authoritative(message_facts(body))
    }

    fn stream(&self, _ex: &Exchange<'_>) -> Box<dyn StreamUsage> {
        Box::new(AnthropicStream::default())
    }

    fn request_model(&self, ex: &Exchange<'_>) -> Option<String> {
        request_model(ex).filter(|model| !model.is_empty())
    }

    fn request_limits(&self, ex: &Exchange<'_>) -> Option<RequestLimits> {
        let priced_differently = [
            &b"cache_control"[..],
            b"service_tier",
            b"inference_geo",
            b"\"speed\"",
        ]
        .iter()
        .any(|needle| contains(ex.request_body, needle));
        if !self.applies(ex) || priced_differently {
            return None;
        }
        let doc = ex.request_json()?;
        let provider_run_tool = doc
            .get("tools")
            .and_then(Value::as_array)
            .is_some_and(|tools| {
                tools.iter().any(|tool| {
                    tool.get("type")
                        .is_some_and(|kind| kind.as_str() != Some("custom"))
                })
            });
        let model = text(&doc, "model").filter(|model| !model.is_empty())?;
        let max_output_tokens = doc.get("max_tokens").and_then(Value::as_u64)?;
        (!provider_run_tool && max_output_tokens > 0).then(|| RequestLimits {
            model: model.to_owned(),
            max_output_tokens,
        })
    }

    fn batch_request(&self, method: HttpMethod, path: &str) -> bool {
        method == HttpMethod::Post && ends(path, "/v1/messages/batches")
    }

    fn batch_route(&self, ex: &Exchange<'_>) -> bool {
        self.batch_request(ex.method, ex.path) && ex.succeeded()
    }

    fn batch(&self, ex: &Exchange<'_>, body: &[u8]) -> Option<BatchCreated> {
        if !self.batch_route(ex) {
            return None;
        }
        let doc = parse_json(body).ok()?;
        let id = text(&doc, "id").filter(|id| id.starts_with("msgbatch_") && plausible_ref(id))?;
        let model = ex.request_json().and_then(|request| {
            request
                .pointer("/requests/0/params/model")
                .and_then(Value::as_str)
                .map(str::to_owned)
        });
        Some(BatchCreated {
            provider_ref: id.to_owned(),
            model,
        })
    }
}

/// OpenAI and the providers whose responses carry the OpenAI shapes (azure, azure_ai, mistral,
/// nvidia_nim, openrouter, vllm): the routes and the usage fields are the same, the handler names
/// the catalog provider.
pub(super) struct Openai(pub(super) Handler);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenaiRoute {
    Chat,
    Embeddings,
    Responses,
    Images,
}

fn openai_route(path: &str) -> Option<OpenaiRoute> {
    if ends(path, "/chat/completions") {
        Some(OpenaiRoute::Chat)
    } else if ends(path, "/embeddings") {
        Some(OpenaiRoute::Embeddings)
    } else if ends(path, "/responses") {
        Some(OpenaiRoute::Responses)
    } else if ends(path, "/images/generations") || ends(path, "/images/edits") {
        Some(OpenaiRoute::Images)
    } else {
        None
    }
}

fn image_token_usage(usage: &Value) -> Result<Usage, Unparsed> {
    let input = usage
        .get("input_tokens")
        .and_then(Value::as_u64)
        .ok_or(Unparsed::UsageInvalid)?;
    let output = usage
        .get("output_tokens")
        .and_then(Value::as_u64)
        .ok_or(Unparsed::UsageInvalid)?;
    let image_in = usage
        .pointer("/input_tokens_details/image_tokens")
        .and_then(Value::as_u64)
        .unwrap_or_default()
        .min(input);
    Ok(upstream_usage(|u| {
        u.input_uncached = input - image_in;
        u.image_in = image_in;
        u.image_out = output;
    }))
}

fn openai_usage(route: OpenaiRoute, usage: Option<&Value>) -> Result<Usage, Unparsed> {
    match route {
        OpenaiRoute::Chat => {
            let usage: OpenAiChatUsage = wire(usage)?;
            normalized(usage.normalize(None))
        }
        OpenaiRoute::Responses => {
            let usage: OpenAiResponsesUsage = wire(usage)?;
            normalized(usage.normalize(None))
        }
        OpenaiRoute::Embeddings => {
            let tokens = usage
                .and_then(|u| u.get("prompt_tokens"))
                .and_then(Value::as_u64)
                .ok_or(Unparsed::UsageAbsent)?;
            Ok(upstream_usage(|u| u.input_uncached = tokens))
        }
        OpenaiRoute::Images => image_token_usage(usage.ok_or(Unparsed::UsageAbsent)?),
    }
}

fn counted_images(ex: &Exchange<'_>, doc: &Value) -> Result<Usage, Unparsed> {
    if ex.request_truncated {
        return Err(Unparsed::RequestUnreadable);
    }
    let count = doc
        .get("data")
        .and_then(Value::as_array)
        .map(Vec::len)
        .filter(|n| *n > 0)
        .ok_or(Unparsed::UsageAbsent)?;
    let request = ex.request_json();
    let label = |key: &str, default: &str| {
        text(doc, key)
            .or_else(|| request.as_ref().and_then(|r| text(r, key)))
            .unwrap_or(default)
            .to_owned()
    };
    let unit = ServiceUnit::ImageCount {
        size: ImageSize::new(&label("size", "1024x1024")),
        quality: ImageQuality::new(&label("quality", "standard")),
    };
    let quantity = Quantity::from_u64(u64::try_from(count).map_err(|_| Unparsed::UsageInvalid)?);
    Ok(upstream_usage(|u| {
        u.service.insert(unit, quantity);
    }))
}

fn openai_facts(route: OpenaiRoute, ex: &Exchange<'_>, body: &[u8]) -> Result<Facts, Unparsed> {
    let doc = parse_json(body)?;
    if doc.get("error").is_some_and(|e| !e.is_null()) {
        return Err(Unparsed::UpstreamFailed);
    }
    if route == OpenaiRoute::Responses
        && matches!(text(&doc, "status"), Some("queued" | "in_progress"))
    {
        return Err(Unparsed::Pending);
    }
    let model = owned_text(&doc, "model").or_else(|| request_model(ex));
    let usage = match (route, doc.get("usage").filter(|u| u.is_object())) {
        (OpenaiRoute::Images, None) => counted_images(ex, &doc)?,
        (route, usage) => openai_usage(route, usage)?,
    };
    Ok(Facts::priced(model, usage))
}

struct OpenaiStream {
    route: OpenaiRoute,
    model: Option<String>,
    usage: Option<Value>,
    failed: bool,
}

impl OpenaiStream {
    fn take_terminal(&mut self, event: &Value) {
        let response = event.get("response");
        let holder = response.unwrap_or(event);
        if let Some(model) = text(holder, "model") {
            self.model = Some(model.to_owned());
        }
        if let Some(usage) = holder.get("usage").filter(|u| u.is_object()) {
            self.usage = Some(usage.clone());
        }
    }
}

impl StreamUsage for OpenaiStream {
    fn frame(&mut self, data: &[u8]) {
        if data == b"[DONE]" {
            return;
        }
        let Some(event) = json_stream(data) else {
            return;
        };
        let kind = text(&event, "type").unwrap_or_default();
        match self.route {
            OpenaiRoute::Chat => {
                if event.get("error").is_some_and(|e| !e.is_null()) {
                    self.failed = true;
                }
                self.take_terminal(&event);
            }
            OpenaiRoute::Responses => match kind {
                "response.completed" | "response.incomplete" => self.take_terminal(&event),
                "response.failed" | "error" => self.failed = true,
                _ => {}
            },
            OpenaiRoute::Images => {
                if kind.ends_with(".completed") {
                    self.take_terminal(&event);
                } else if kind == "error" {
                    self.failed = true;
                }
            }
            OpenaiRoute::Embeddings => {}
        }
    }

    fn finish(self: Box<Self>) -> ParseResult {
        let OpenaiStream {
            route,
            model,
            usage,
            failed,
        } = *self;
        if failed {
            return ParseResult::Unparseable(Unparsed::UpstreamFailed);
        }
        let Some(usage) = usage else {
            return ParseResult::Unparseable(Unparsed::UsageAbsent);
        };
        authoritative(openai_usage(route, Some(&usage)).map(|usage| Facts::priced(model, usage)))
    }

    fn partial(&self) -> Option<Usage> {
        openai_usage(self.route, self.usage.as_ref()).ok()
    }
}

impl UsageParser for Openai {
    fn handler(&self) -> Handler {
        self.0
    }

    /// The body's `model`; on an Azure route the `openai/deployments/{name}` segment first, as
    /// the legacy relay reads it (`AZURE_DEPLOYMENT_SEGMENT`); on an NVIDIA NIM route only the
    /// group the path names (`/nvidia_nim/{model_group}/...`), whatever the body says.
    fn request_model(&self, ex: &Exchange<'_>) -> Option<String> {
        let in_path = match self.0 {
            Handler::Azure | Handler::AzureAi => azure_deployment(ex.path),
            Handler::NvidiaNim => return nvidia_nim_group(ex.path),
            _ => None,
        };
        in_path
            .or_else(|| request_model(ex))
            .filter(|model| !model.is_empty())
    }

    fn applies(&self, ex: &Exchange<'_>) -> bool {
        is_post(ex) && openai_route(ex.path).is_some()
    }

    fn parse(&self, ex: &Exchange<'_>, body: &[u8]) -> ParseResult {
        match openai_route(ex.path) {
            Some(route) => authoritative(openai_facts(route, ex, body)),
            None => ParseResult::Unparseable(Unparsed::UnknownShape),
        }
    }

    fn stream(&self, ex: &Exchange<'_>) -> Box<dyn StreamUsage> {
        match openai_route(ex.path) {
            Some(route) if route != OpenaiRoute::Embeddings => Box::new(OpenaiStream {
                route,
                model: request_model(ex),
                usage: None,
                failed: false,
            }),
            _ => Box::new(NoStream),
        }
    }
}

pub(super) struct Cohere;

fn cohere_billed(doc: &Value) -> Option<&Value> {
    doc.pointer("/usage/billed_units")
        .or_else(|| doc.pointer("/meta/billed_units"))
        .or_else(|| doc.pointer("/delta/usage/billed_units"))
        .or_else(|| doc.pointer("/response/meta/billed_units"))
}

fn cohere_usage(billed: Option<&Value>) -> Result<Usage, Unparsed> {
    let units: CohereBilledUnits = wire(billed)?;
    normalized(units.normalize())
}

#[derive(Default)]
struct CohereStream {
    billed: Option<Value>,
    failed: bool,
}

impl StreamUsage for CohereStream {
    fn frame(&mut self, data: &[u8]) {
        let Some(event) = json_stream(data) else {
            return;
        };
        let terminal = text(&event, "type") == Some("message-end")
            || text(&event, "event_type") == Some("stream-end");
        if terminal {
            self.billed = cohere_billed(&event).cloned();
        } else if text(&event, "event_type") == Some("stream-error") {
            self.failed = true;
        }
    }

    fn finish(self: Box<Self>) -> ParseResult {
        if self.failed {
            return ParseResult::Unparseable(Unparsed::UpstreamFailed);
        }
        authoritative(cohere_usage(self.billed.as_ref()).map(|usage| Facts::priced(None, usage)))
    }

    fn partial(&self) -> Option<Usage> {
        None
    }
}

impl UsageParser for Cohere {
    fn handler(&self) -> Handler {
        Handler::Cohere
    }

    fn request_model(&self, ex: &Exchange<'_>) -> Option<String> {
        request_model(ex).filter(|model| !model.is_empty())
    }

    fn applies(&self, ex: &Exchange<'_>) -> bool {
        is_post(ex) && (ends(ex.path, "/chat") || ends(ex.path, "/embed"))
    }

    fn parse(&self, ex: &Exchange<'_>, body: &[u8]) -> ParseResult {
        let result = parse_json(body).and_then(|doc| {
            let usage = cohere_usage(cohere_billed(&doc))?;
            let model = request_model(ex).or_else(|| owned_text(&doc, "model"));
            Ok(Facts::priced(model, usage))
        });
        authoritative(result)
    }

    fn stream(&self, ex: &Exchange<'_>) -> Box<dyn StreamUsage> {
        if ends(ex.path, "/chat") {
            Box::new(CohereStream::default())
        } else {
            Box::new(NoStream)
        }
    }
}

pub(super) struct SystemOne(pub(super) Handler);

fn systemone_facts(ex: &Exchange<'_>, body: &[u8]) -> Result<Facts, Unparsed> {
    let doc = parse_json(body)?;
    let response = systemone::parse_response(&doc).map_err(|_| Unparsed::UnknownShape)?;
    let usage = response.usage.as_ref().ok_or(Unparsed::UsageAbsent)?;
    let model = request_model(ex).or(response.model.clone());
    Ok(Facts::priced(model, usage_of(Some(&IrUsage::from(usage)))))
}

impl UsageParser for SystemOne {
    fn handler(&self) -> Handler {
        self.0
    }

    fn request_model(&self, ex: &Exchange<'_>) -> Option<String> {
        request_model(ex).filter(|model| !model.is_empty())
    }

    fn applies(&self, ex: &Exchange<'_>) -> bool {
        is_post(ex) && ends(ex.path, "/v1/systemone")
    }

    fn parse(&self, ex: &Exchange<'_>, body: &[u8]) -> ParseResult {
        if !ex.succeeded() {
            return ParseResult::Unparseable(Unparsed::UpstreamFailed);
        }
        authoritative(systemone_facts(ex, body))
    }

    fn stream(&self, _: &Exchange<'_>) -> Box<dyn StreamUsage> {
        Box::new(NoStream)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GoogleKind {
    Generate,
    Embed,
    Predict,
    Raw,
    LongRunning,
    Search,
}

fn google_kind(path: &str) -> Option<GoogleKind> {
    [
        (":generateContent", GoogleKind::Generate),
        (":streamGenerateContent", GoogleKind::Generate),
        (":embedContent", GoogleKind::Embed),
        (":batchEmbedContents", GoogleKind::Embed),
        (":predict", GoogleKind::Predict),
        (":rawPredict", GoogleKind::Raw),
        (":streamRawPredict", GoogleKind::Raw),
        (":predictLongRunning", GoogleKind::LongRunning),
        (":search", GoogleKind::Search),
    ]
    .into_iter()
    .find(|(suffix, _)| ends(path, suffix))
    .map(|(_, kind)| kind)
}

#[derive(Default)]
struct Modalities {
    audio: u64,
    image: u64,
    video: u64,
}

fn modality_tokens(details: Option<&Value>) -> Modalities {
    let mut sums = Modalities::default();
    for entry in details.and_then(Value::as_array).into_iter().flatten() {
        let count = entry
            .get("tokenCount")
            .and_then(Value::as_u64)
            .unwrap_or_default();
        match text(entry, "modality") {
            Some("AUDIO") => sums.audio = sums.audio.saturating_add(count),
            Some("IMAGE") => sums.image = sums.image.saturating_add(count),
            Some("VIDEO") => sums.video = sums.video.saturating_add(count),
            _ => {}
        }
    }
    sums
}

fn move_tokens(from: &mut u64, to: &mut u64, amount: u64) {
    let moved = amount.min(*from);
    *from -= moved;
    *to = to.saturating_add(moved);
}

/// Gemini Live names the output side `response*` where Vertex AI names it `candidates*`.
fn output_key<'a>(meta: &Value, candidates: &'a str, response: &'a str) -> &'a str {
    if meta.get(candidates).is_some() {
        candidates
    } else {
        response
    }
}

fn google_usage(meta: &Value) -> Result<Usage, Unparsed> {
    let mut aligned = meta.clone();
    if let Value::Object(fields) = &mut aligned
        && !fields.contains_key("candidatesTokenCount")
        && let Some(count) = fields.get("responseTokenCount").cloned()
    {
        fields.insert("candidatesTokenCount".to_owned(), count);
    }
    let raw: GeminiUsageMetadata = wire(Some(&aligned))?;
    let mut usage = normalized(raw.normalize())?;
    let prompt = modality_tokens(meta.get("promptTokensDetails"));
    move_tokens(&mut usage.input_uncached, &mut usage.audio_in, prompt.audio);
    move_tokens(&mut usage.input_uncached, &mut usage.image_in, prompt.image);
    move_tokens(&mut usage.input_uncached, &mut usage.video_in, prompt.video);
    let output = modality_tokens(meta.get(output_key(
        meta,
        "candidatesTokensDetails",
        "responseTokensDetails",
    )));
    move_tokens(&mut usage.output_text, &mut usage.audio_out, output.audio);
    move_tokens(&mut usage.output_text, &mut usage.image_out, output.image);
    Ok(usage)
}

fn generate_facts(ex: &Exchange<'_>, body: &[u8]) -> Result<Facts, Unparsed> {
    let doc = parse_json(body)?;
    let meta = match &doc {
        Value::Array(items) => items.iter().rev().find_map(|i| i.get("usageMetadata")),
        other => other.get("usageMetadata"),
    }
    .ok_or(Unparsed::UsageAbsent)?;
    Ok(Facts::priced(model_in_path(ex.path), google_usage(meta)?))
}

fn embed_facts(ex: &Exchange<'_>, body: &[u8]) -> Result<Facts, Unparsed> {
    let doc = parse_json(body)?;
    let meta = doc.get("usageMetadata").ok_or(Unparsed::UsageAbsent)?;
    Ok(Facts::priced(model_in_path(ex.path), google_usage(meta)?))
}

fn predict_facts(ex: &Exchange<'_>, body: &[u8]) -> Result<Facts, Unparsed> {
    let doc = parse_json(body)?;
    let predictions = doc
        .get("predictions")
        .and_then(Value::as_array)
        .filter(|p| !p.is_empty())
        .ok_or(Unparsed::UnknownShape)?;
    let model = model_in_path(ex.path);
    let tokens: Option<u64> = predictions
        .iter()
        .map(|p| {
            p.pointer("/embeddings/statistics/token_count")
                .and_then(Value::as_u64)
        })
        .sum();
    if let Some(tokens) = tokens {
        return Ok(Facts::priced(
            model,
            upstream_usage(|u| u.input_uncached = tokens),
        ));
    }
    let count = u64::try_from(predictions.len()).map_err(|_| Unparsed::UsageInvalid)?;
    if predictions
        .iter()
        .all(|p| p.get("bytesBase64Encoded").is_some())
    {
        let unit = ServiceUnit::ImageCount {
            size: ImageSize::new("1024x1024"),
            quality: ImageQuality::new("standard"),
        };
        return Ok(Facts::priced(
            model,
            upstream_usage(|u| {
                u.service.insert(unit, Quantity::from_u64(count));
            }),
        ));
    }
    if predictions.iter().all(|p| p.get("audioContent").is_some()) {
        return Ok(Facts::unrated(model, "audio_prediction", count.into()));
    }
    Err(Unparsed::UnknownShape)
}

fn raw_facts(ex: &Exchange<'_>, body: &[u8]) -> Result<Facts, Unparsed> {
    let doc = parse_json(body)?;
    let model = model_in_path(ex.path);
    if text(&doc, "type") == Some("message") {
        let usage = anthropic_usage(doc.get("usage").ok_or(Unparsed::UsageAbsent)?)?;
        return Ok(Facts::priced(model, usage));
    }
    let usage: OpenAiChatUsage = wire(doc.get("usage"))?;
    Ok(Facts::priced(model, normalized(usage.normalize(None))?))
}

fn search_facts() -> Facts {
    let usage = upstream_usage(|u| {
        u.service.insert(
            ServiceUnit::SearchQueries { tier: None },
            Quantity::from_u64(1),
        );
    });
    Facts::priced(Some("search_api".to_owned()), usage)
}

struct GoogleStream {
    model: Option<String>,
    meta: Option<Value>,
}

impl StreamUsage for GoogleStream {
    fn frame(&mut self, data: &[u8]) {
        if let Some(meta) = json_stream(data).and_then(|e| e.get("usageMetadata").cloned()) {
            self.meta = Some(meta);
        }
    }

    fn finish(self: Box<Self>) -> ParseResult {
        let GoogleStream { model, meta } = *self;
        let result = meta
            .ok_or(Unparsed::UsageAbsent)
            .and_then(|meta| google_usage(&meta))
            .map(|usage| Facts::priced(model, usage));
        authoritative(result)
    }

    fn partial(&self) -> Option<Usage> {
        self.meta.as_ref().and_then(|meta| google_usage(meta).ok())
    }
}

enum RawChoice {
    Undecided,
    Anthropic(Box<dyn StreamUsage>),
    Openai(Box<dyn StreamUsage>),
}

struct RawStream {
    model: Option<String>,
    choice: RawChoice,
}

impl RawStream {
    fn inner(&mut self) -> Option<&mut (dyn StreamUsage + 'static)> {
        match &mut self.choice {
            RawChoice::Undecided => None,
            RawChoice::Anthropic(inner) | RawChoice::Openai(inner) => Some(inner.as_mut()),
        }
    }
}

impl StreamUsage for RawStream {
    fn frame(&mut self, data: &[u8]) {
        if matches!(self.choice, RawChoice::Undecided) {
            let Some(event) = json_stream(data) else {
                return;
            };
            let anthropic = text(&event, "type").is_some_and(|t| t.starts_with("message"));
            self.choice = if anthropic {
                RawChoice::Anthropic(Box::new(AnthropicStream::default()))
            } else {
                RawChoice::Openai(Box::new(OpenaiStream {
                    route: OpenaiRoute::Chat,
                    model: None,
                    usage: None,
                    failed: false,
                }))
            };
        }
        if let Some(inner) = self.inner() {
            inner.frame(data);
        }
    }

    fn finish(self: Box<Self>) -> ParseResult {
        let RawStream { model, choice } = *self;
        let inner = match choice {
            RawChoice::Undecided => return ParseResult::Unparseable(Unparsed::UsageAbsent),
            RawChoice::Anthropic(inner) | RawChoice::Openai(inner) => inner,
        };
        match inner.finish() {
            ParseResult::Authoritative(mut facts) => {
                facts.model = model;
                ParseResult::Authoritative(facts)
            }
            other => other,
        }
    }

    fn partial(&self) -> Option<Usage> {
        match &self.choice {
            RawChoice::Undecided => None,
            RawChoice::Anthropic(inner) | RawChoice::Openai(inner) => inner.partial(),
        }
    }
}

fn google_parse(ex: &Exchange<'_>, body: &[u8], vertex: bool) -> ParseResult {
    let result = match google_kind(ex.path) {
        Some(GoogleKind::Generate) => generate_facts(ex, body),
        Some(GoogleKind::Embed) => embed_facts(ex, body),
        Some(GoogleKind::Predict) => predict_facts(ex, body),
        Some(GoogleKind::Raw) if vertex => raw_facts(ex, body),
        Some(GoogleKind::Search) if vertex => Ok(search_facts()),
        Some(GoogleKind::LongRunning) => Err(Unparsed::Pending),
        _ => Err(Unparsed::UnknownShape),
    };
    authoritative(result)
}

fn google_applies(ex: &Exchange<'_>, vertex: bool) -> bool {
    is_post(ex)
        && google_kind(ex.path)
            .is_some_and(|kind| vertex || !matches!(kind, GoogleKind::Raw | GoogleKind::Search))
}

fn google_stream(ex: &Exchange<'_>, vertex: bool) -> Box<dyn StreamUsage> {
    match google_kind(ex.path) {
        Some(GoogleKind::Generate) => Box::new(GoogleStream {
            model: model_in_path(ex.path),
            meta: None,
        }),
        Some(GoogleKind::Raw) if vertex => Box::new(RawStream {
            model: model_in_path(ex.path),
            choice: RawChoice::Undecided,
        }),
        _ => Box::new(NoStream),
    }
}

pub(super) struct Gemini;

impl UsageParser for Gemini {
    fn handler(&self) -> Handler {
        Handler::Gemini
    }

    fn request_model(&self, ex: &Exchange<'_>) -> Option<String> {
        model_in_path(ex.path)
    }

    fn applies(&self, ex: &Exchange<'_>) -> bool {
        google_applies(ex, false)
    }

    fn parse(&self, ex: &Exchange<'_>, body: &[u8]) -> ParseResult {
        google_parse(ex, body, false)
    }

    fn stream(&self, ex: &Exchange<'_>) -> Box<dyn StreamUsage> {
        google_stream(ex, false)
    }
}

pub(super) struct Vertex;

impl UsageParser for Vertex {
    fn handler(&self) -> Handler {
        Handler::Vertex
    }

    fn request_model(&self, ex: &Exchange<'_>) -> Option<String> {
        model_in_path(ex.path)
    }

    fn applies(&self, ex: &Exchange<'_>) -> bool {
        google_applies(ex, true)
    }

    fn parse(&self, ex: &Exchange<'_>, body: &[u8]) -> ParseResult {
        google_parse(ex, body, true)
    }

    fn stream(&self, ex: &Exchange<'_>) -> Box<dyn StreamUsage> {
        google_stream(ex, true)
    }

    fn batch_request(&self, method: HttpMethod, path: &str) -> bool {
        method == HttpMethod::Post && ends(path, "/batchPredictionJobs")
    }

    fn batch_route(&self, ex: &Exchange<'_>) -> bool {
        self.batch_request(ex.method, ex.path) && ex.succeeded()
    }

    fn batch(&self, ex: &Exchange<'_>, body: &[u8]) -> Option<BatchCreated> {
        if !self.batch_route(ex) {
            return None;
        }
        let doc = parse_json(body).ok()?;
        let name = text(&doc, "name")?;
        let (_, id) = name.rsplit_once("/batchPredictionJobs/")?;
        plausible_ref(id).then(|| BatchCreated {
            provider_ref: id.to_owned(),
            model: owned_text(&doc, "model"),
        })
    }
}

pub(super) struct VertexAiLive;

struct LiveStream {
    model: Option<String>,
    total: Usage,
    turns: u32,
    invalid: bool,
}

impl StreamUsage for LiveStream {
    fn frame(&mut self, data: &[u8]) {
        let Some(meta) = json_stream(data).and_then(|e| e.get("usageMetadata").cloned()) else {
            return;
        };
        match google_usage(&meta) {
            Ok(turn) => {
                if add_usage(&mut self.total, &turn).is_some() {
                    self.turns += 1;
                } else {
                    self.invalid = true;
                }
            }
            Err(_) => self.invalid = true,
        }
    }

    fn finish(self: Box<Self>) -> ParseResult {
        if self.invalid {
            return ParseResult::Unparseable(Unparsed::UsageInvalid);
        }
        if self.turns == 0 {
            return ParseResult::Unparseable(Unparsed::UsageAbsent);
        }
        let mut usage = self.total;
        usage.usage_source = UsageSource::Upstream;
        ParseResult::Authoritative(Facts::priced(self.model, usage))
    }

    fn partial(&self) -> Option<Usage> {
        (self.turns > 0 && !self.invalid).then(|| self.total.clone())
    }
}

impl UsageParser for VertexAiLive {
    fn handler(&self) -> Handler {
        Handler::VertexAiLive
    }

    fn applies(&self, ex: &Exchange<'_>) -> bool {
        ex.method == HttpMethod::Get && ex.path.contains("BidiGenerateContent")
    }

    fn parse(&self, _ex: &Exchange<'_>, _body: &[u8]) -> ParseResult {
        ParseResult::Unparseable(Unparsed::UnknownShape)
    }

    fn stream(&self, ex: &Exchange<'_>) -> Box<dyn StreamUsage> {
        let model = ex
            .request_json()
            .and_then(|setup| {
                setup
                    .pointer("/setup/model")
                    .and_then(Value::as_str)
                    .map(|m| format!("/{}", m.trim_start_matches('/')))
            })
            .and_then(|m| model_in_path(&m));
        Box::new(LiveStream {
            model,
            total: Usage {
                requests: 1,
                ..Usage::default()
            },
            turns: 0,
            invalid: false,
        })
    }
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

/// Bedrock runtime (`/model/{modelId}/{action}`, the legacy `bedrock_proxy_route`): Converse
/// reports `usage` in Bedrock's own shape, InvokeModel answers in the model family's shape (the
/// Anthropic messages shape is read, any other is unknown), count-tokens is free. The event-stream
/// actions answer in AWS's binary event stream, which no parser reads: they settle at the
/// declared bound. The model is the one the upstream path names.
pub(super) struct Bedrock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BedrockRoute {
    Converse,
    Invoke,
    CountTokens,
    EventStream,
}

fn bedrock_route(path: &str) -> Option<BedrockRoute> {
    let action = path.trim_end_matches('/').rsplit('/').next()?;
    match action {
        "converse" => Some(BedrockRoute::Converse),
        "invoke" => Some(BedrockRoute::Invoke),
        "count-tokens" | "count_tokens" => Some(BedrockRoute::CountTokens),
        "converse-stream" | "invoke-with-response-stream" => Some(BedrockRoute::EventStream),
        _ => None,
    }
}

/// The Converse usage. `cacheWriteInputTokens` carries no TTL: a request that asks for a one hour
/// cache point is billed at the one hour write price, and a request that was not kept cannot say.
fn converse_usage(ex: &Exchange<'_>, raw: Option<&Value>) -> Result<Usage, Unparsed> {
    let usage: BedrockConverseUsage = wire(raw)?;
    let five_minutes = normalized(usage.normalize(CacheWriteTtl::FiveMinutes))?;
    if five_minutes.cache_write_5m == 0 {
        return Ok(five_minutes);
    }
    if ex.request_truncated {
        return Err(Unparsed::RequestUnreadable);
    }
    if contains(ex.request_body, b"\"1h\"") {
        normalized(usage.normalize(CacheWriteTtl::OneHour))
    } else {
        Ok(five_minutes)
    }
}

fn bedrock_facts(route: BedrockRoute, ex: &Exchange<'_>, body: &[u8]) -> Result<Facts, Unparsed> {
    let model = bedrock_model(ex.path);
    match route {
        BedrockRoute::Converse => {
            let doc = parse_json(body)?;
            if doc.get("output").is_none() {
                return Err(Unparsed::UnknownShape);
            }
            Ok(Facts::priced(model, converse_usage(ex, doc.get("usage"))?))
        }
        BedrockRoute::Invoke => {
            let doc = parse_json(body)?;
            match text(&doc, "type") {
                Some("message") => {}
                Some("error") => return Err(Unparsed::UpstreamFailed),
                _ => return Err(Unparsed::UnknownShape),
            }
            let usage = anthropic_usage(doc.get("usage").ok_or(Unparsed::UsageAbsent)?)?;
            Ok(Facts::priced(model, usage))
        }
        BedrockRoute::CountTokens => {
            parse_json(body)?
                .get("inputTokens")
                .and_then(Value::as_u64)
                .ok_or(Unparsed::UnknownShape)?;
            Ok(Facts::free(model))
        }
        // An event stream is binary framing, not JSON: it settles at the declared bound.
        BedrockRoute::EventStream => Err(Unparsed::UnknownShape),
    }
}

impl UsageParser for Bedrock {
    fn handler(&self) -> Handler {
        Handler::Bedrock
    }

    fn applies(&self, ex: &Exchange<'_>) -> bool {
        is_post(ex) && bedrock_route(ex.path).is_some() && bedrock_model(ex.path).is_some()
    }

    fn parse(&self, ex: &Exchange<'_>, body: &[u8]) -> ParseResult {
        match bedrock_route(ex.path) {
            Some(route) => authoritative(bedrock_facts(route, ex, body)),
            None => ParseResult::Unparseable(Unparsed::UnknownShape),
        }
    }

    fn stream(&self, _ex: &Exchange<'_>) -> Box<dyn StreamUsage> {
        Box::new(NoStream)
    }

    fn request_model(&self, ex: &Exchange<'_>) -> Option<String> {
        bedrock_model(ex.path).filter(|model| !model.is_empty())
    }

    /// A Converse request bounds its output with `inferenceConfig.maxTokens`, unless it asks for
    /// what that does not bound or prices differently (a cache point, a guardrail, a latency or
    /// service tier).
    fn request_limits(&self, ex: &Exchange<'_>) -> Option<RequestLimits> {
        if !is_post(ex) || bedrock_route(ex.path) != Some(BedrockRoute::Converse) {
            return None;
        }
        let priced_differently = [
            &b"cachePoint"[..],
            b"guardrailConfig",
            b"performanceConfig",
            b"serviceTier",
        ]
        .iter()
        .any(|needle| contains(ex.request_body, needle));
        if priced_differently {
            return None;
        }
        let doc = ex.request_json()?;
        let max_output_tokens = doc
            .pointer("/inferenceConfig/maxTokens")
            .and_then(Value::as_u64)?;
        let model = bedrock_model(ex.path).filter(|model| !model.is_empty())?;
        (max_output_tokens > 0).then_some(RequestLimits {
            model,
            max_output_tokens,
        })
    }
}

/// watsonx.ai (`/ml/v1/text/*`, the legacy `watsonx_proxy_route`): generation reports
/// `input_token_count` and `generated_token_count` per result (a stream event carries the counts
/// so far, as the legacy stream iterator reads them), chat the OpenAI `usage`, embeddings
/// `input_token_count`; tokenization is free. The model is the body's `model_id`.
pub(super) struct Watsonx;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WatsonxRoute {
    Generation,
    GenerationStream,
    Chat,
    ChatStream,
    Embeddings,
    Tokenization,
}

fn watsonx_route(path: &str) -> Option<WatsonxRoute> {
    let path = path.trim_end_matches('/');
    [
        ("/text/generation", WatsonxRoute::Generation),
        ("/text/generation_stream", WatsonxRoute::GenerationStream),
        ("/text/chat", WatsonxRoute::Chat),
        ("/text/chat_stream", WatsonxRoute::ChatStream),
        ("/text/embeddings", WatsonxRoute::Embeddings),
        ("/text/tokenization", WatsonxRoute::Tokenization),
    ]
    .into_iter()
    .find(|(suffix, _)| path.ends_with(suffix))
    .map(|(_, route)| route)
}

fn watsonx_model(ex: &Exchange<'_>) -> Option<String> {
    ex.request_json()
        .and_then(|request| owned_text(&request, "model_id"))
}

fn watsonx_failed(doc: &Value) -> bool {
    doc.get("errors").is_some_and(|errors| !errors.is_null())
}

fn generation_usage(results: Option<&Value>) -> Result<Usage, Unparsed> {
    let results = results
        .and_then(Value::as_array)
        .filter(|results| !results.is_empty())
        .ok_or(Unparsed::UsageAbsent)?;
    let (mut input, mut output) = (0u64, 0u64);
    for result in results {
        let count = |key: &str| {
            result
                .get(key)
                .and_then(Value::as_u64)
                .ok_or(Unparsed::UsageInvalid)
        };
        input = input
            .checked_add(count("input_token_count")?)
            .ok_or(Unparsed::UsageInvalid)?;
        output = output
            .checked_add(count("generated_token_count")?)
            .ok_or(Unparsed::UsageInvalid)?;
    }
    Ok(upstream_usage(|u| {
        u.input_uncached = input;
        u.output_text = output;
    }))
}

fn watsonx_chat_usage(raw: Option<&Value>) -> Result<Usage, Unparsed> {
    let usage: OpenAiChatUsage = wire(raw)?;
    normalized(usage.normalize(None))
}

fn watsonx_facts(route: WatsonxRoute, ex: &Exchange<'_>, body: &[u8]) -> Result<Facts, Unparsed> {
    let doc = parse_json(body)?;
    if watsonx_failed(&doc) {
        return Err(Unparsed::UpstreamFailed);
    }
    let model = owned_text(&doc, "model_id").or_else(|| watsonx_model(ex));
    let usage = match route {
        WatsonxRoute::Generation => generation_usage(doc.get("results"))?,
        WatsonxRoute::Chat => watsonx_chat_usage(doc.get("usage"))?,
        WatsonxRoute::Embeddings => {
            let tokens = doc
                .get("input_token_count")
                .and_then(Value::as_u64)
                .ok_or(Unparsed::UsageAbsent)?;
            upstream_usage(|u| u.input_uncached = tokens)
        }
        WatsonxRoute::Tokenization => {
            doc.pointer("/result/token_count")
                .and_then(Value::as_u64)
                .ok_or(Unparsed::UnknownShape)?;
            return Ok(Facts::free(model));
        }
        WatsonxRoute::GenerationStream | WatsonxRoute::ChatStream => {
            return Err(Unparsed::UnknownShape);
        }
    };
    Ok(Facts::priced(model, usage))
}

struct WatsonxStream {
    route: WatsonxRoute,
    model: Option<String>,
    input: Option<u64>,
    output: Option<u64>,
    usage: Option<Value>,
    failed: bool,
}

impl WatsonxStream {
    fn counted(&self) -> Result<Usage, Unparsed> {
        match self.route {
            WatsonxRoute::GenerationStream => {
                let (Some(input), Some(output)) = (self.input, self.output) else {
                    return Err(Unparsed::UsageAbsent);
                };
                Ok(upstream_usage(|u| {
                    u.input_uncached = input;
                    u.output_text = output;
                }))
            }
            WatsonxRoute::ChatStream => watsonx_chat_usage(self.usage.as_ref()),
            WatsonxRoute::Generation
            | WatsonxRoute::Chat
            | WatsonxRoute::Embeddings
            | WatsonxRoute::Tokenization => Err(Unparsed::UnknownShape),
        }
    }
}

fn largest(held: Option<u64>, seen: Option<u64>) -> Option<u64> {
    match (held, seen) {
        (Some(held), Some(seen)) => Some(held.max(seen)),
        (held, seen) => held.or(seen),
    }
}

impl StreamUsage for WatsonxStream {
    fn frame(&mut self, data: &[u8]) {
        let Some(event) = json_stream(data) else {
            return;
        };
        if watsonx_failed(&event) {
            self.failed = true;
            return;
        }
        if let Some(model) = text(&event, "model_id") {
            self.model = Some(model.to_owned());
        }
        match self.route {
            WatsonxRoute::GenerationStream => {
                let results = event.get("results").and_then(Value::as_array);
                for result in results.into_iter().flatten() {
                    let count = |key: &str| result.get(key).and_then(Value::as_u64);
                    self.input = largest(self.input, count("input_token_count"));
                    self.output = largest(self.output, count("generated_token_count"));
                }
            }
            WatsonxRoute::ChatStream => {
                if let Some(usage) = event.get("usage").filter(|u| u.is_object()) {
                    self.usage = Some(usage.clone());
                }
            }
            WatsonxRoute::Generation
            | WatsonxRoute::Chat
            | WatsonxRoute::Embeddings
            | WatsonxRoute::Tokenization => {}
        }
    }

    fn finish(self: Box<Self>) -> ParseResult {
        if self.failed {
            return ParseResult::Unparseable(Unparsed::UpstreamFailed);
        }
        let usage = self.counted();
        authoritative(usage.map(|usage| Facts::priced(self.model, usage)))
    }

    fn partial(&self) -> Option<Usage> {
        self.counted().ok()
    }
}

impl UsageParser for Watsonx {
    fn handler(&self) -> Handler {
        Handler::Watsonx
    }

    fn applies(&self, ex: &Exchange<'_>) -> bool {
        is_post(ex) && watsonx_route(ex.path).is_some()
    }

    fn parse(&self, ex: &Exchange<'_>, body: &[u8]) -> ParseResult {
        match watsonx_route(ex.path) {
            Some(route) => authoritative(watsonx_facts(route, ex, body)),
            None => ParseResult::Unparseable(Unparsed::UnknownShape),
        }
    }

    fn stream(&self, ex: &Exchange<'_>) -> Box<dyn StreamUsage> {
        match watsonx_route(ex.path) {
            Some(route @ (WatsonxRoute::GenerationStream | WatsonxRoute::ChatStream)) => {
                Box::new(WatsonxStream {
                    route,
                    model: watsonx_model(ex),
                    input: None,
                    output: None,
                    usage: None,
                    failed: false,
                })
            }
            _ => Box::new(NoStream),
        }
    }

    fn request_model(&self, ex: &Exchange<'_>) -> Option<String> {
        watsonx_model(ex).filter(|model| !model.is_empty())
    }
}
