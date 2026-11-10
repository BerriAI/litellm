//! The parsers of the providers that meter in audio seconds, images, characters or steps:
//! AssemblyAI, Azure Speech, Comprehend Medical, Cursor, Deepgram, fal.ai, TinyFish and AWS
//! Transcribe. The shapes are those the legacy handlers of `llm_provider_handlers/` read.

use rust_decimal::Decimal;
use serde_json::Value;

use super::{
    Exchange, Facts, Handler, NoStream, ParseResult, StreamUsage, Unparsed, UsageParser,
    authoritative, ends, parse_json, text,
};
use crate::money::Quantity;
use crate::passthrough::route::HttpMethod;
use crate::usage::{ImageQuality, ImageSize, ServiceUnit, Usage, UsageSource};

const TICKS_PER_SECOND: u64 = 10_000_000;
const MILLIS_PER_SECOND: u64 = 1_000;
const MAX_REQUESTED_IMAGES: u64 = 1_000;
const COMPREHEND_CHARS_PER_UNIT: usize = 100;
const COMPREHEND_OPERATIONS: [&str; 5] = [
    "DetectEntitiesV2",
    "DetectPHI",
    "InferICD10CM",
    "InferRxNorm",
    "InferSNOMEDCT",
];

fn is_post(ex: &Exchange<'_>) -> bool {
    ex.method == HttpMethod::Post
}

fn audio_seconds(seconds: Decimal) -> Result<Usage, Unparsed> {
    if seconds <= Decimal::ZERO {
        return Err(Unparsed::UsageAbsent);
    }
    let quantity = Quantity::new(seconds).map_err(|_| Unparsed::UsageInvalid)?;
    let mut usage = Usage {
        requests: 1,
        usage_source: UsageSource::Upstream,
        ..Usage::default()
    };
    usage.service.insert(ServiceUnit::AudioInSeconds, quantity);
    Ok(usage)
}

fn seconds_of(value: &Value) -> Option<Decimal> {
    Decimal::try_from(value.as_f64()?).ok()
}

fn amz_operation<'a>(ex: &'a Exchange<'_>, family: &str) -> Option<&'a str> {
    let target = ex.header("x-amz-target")?;
    let (service, operation) = target.rsplit_once('.')?;
    service.starts_with(family).then_some(operation)
}

pub(super) struct Assembly;

impl UsageParser for Assembly {
    fn handler(&self) -> Handler {
        Handler::Assembly
    }

    fn applies(&self, ex: &Exchange<'_>) -> bool {
        is_post(ex) && ends(ex.path, "/v2/transcript")
    }

    fn parse(&self, _ex: &Exchange<'_>, body: &[u8]) -> ParseResult {
        let result = parse_json(body).and_then(|doc| match text(&doc, "status") {
            Some("completed") => {
                let seconds = doc
                    .get("audio_duration")
                    .and_then(seconds_of)
                    .ok_or(Unparsed::UsageAbsent)?;
                Ok(Facts::priced(
                    text(&doc, "speech_model").map(str::to_owned),
                    audio_seconds(seconds)?,
                ))
            }
            Some("queued" | "processing") => Err(Unparsed::Pending),
            Some("error") => Err(Unparsed::UpstreamFailed),
            _ => Err(Unparsed::UnknownShape),
        });
        authoritative(result)
    }

    fn stream(&self, _ex: &Exchange<'_>) -> Box<dyn StreamUsage> {
        Box::new(NoStream)
    }
}

pub(super) struct AzureSpeech;

const AZURE_STT_MODEL: &str = "azure/speech/azure-stt";

fn azure_short_route(path: &str) -> bool {
    path.rfind("/speech/") > path.rfind("/speechtotext/")
}

fn azure_fast_route(path: &str) -> bool {
    ends(path, "/speechtotext/transcriptions:transcribe")
}

impl UsageParser for AzureSpeech {
    fn handler(&self) -> Handler {
        Handler::AzureSpeech
    }

    fn applies(&self, ex: &Exchange<'_>) -> bool {
        is_post(ex) && (azure_fast_route(ex.path) || azure_short_route(ex.path))
    }

    fn parse(&self, ex: &Exchange<'_>, body: &[u8]) -> ParseResult {
        let result = parse_json(body).and_then(|doc| {
            let seconds = if azure_fast_route(ex.path) {
                let millis = doc
                    .get("durationMilliseconds")
                    .and_then(Value::as_u64)
                    .ok_or(Unparsed::UsageAbsent)?;
                Decimal::from(millis) / Decimal::from(MILLIS_PER_SECOND)
            } else {
                let offset = doc.get("Offset").and_then(Value::as_u64);
                let duration = doc.get("Duration").and_then(Value::as_u64);
                let ticks = offset
                    .zip(duration)
                    .and_then(|(o, d)| o.checked_add(d))
                    .ok_or(Unparsed::UsageAbsent)?;
                Decimal::from(ticks) / Decimal::from(TICKS_PER_SECOND)
            };
            Ok(Facts::priced(
                Some(AZURE_STT_MODEL.to_owned()),
                audio_seconds(seconds)?,
            ))
        });
        authoritative(result)
    }

    fn stream(&self, _ex: &Exchange<'_>) -> Box<dyn StreamUsage> {
        Box::new(NoStream)
    }
}

pub(super) struct ComprehendMedical;

fn comprehend_facts(ex: &Exchange<'_>) -> Result<Facts, Unparsed> {
    let operation = amz_operation(ex, "ComprehendMedical").ok_or(Unparsed::UnknownShape)?;
    let request = ex.request_json().ok_or(Unparsed::RequestUnreadable)?;
    let chars = text(&request, "Text")
        .ok_or(Unparsed::UsageAbsent)?
        .chars()
        .count();
    let units = chars.div_ceil(COMPREHEND_CHARS_PER_UNIT).max(1);
    let units = u64::try_from(units).map_err(|_| Unparsed::UsageInvalid)?;
    Ok(Facts::unrated(
        Some(format!("comprehendmedical/{operation}")),
        "comprehend_medical_unit",
        Decimal::from(units),
    ))
}

impl UsageParser for ComprehendMedical {
    fn handler(&self) -> Handler {
        Handler::ComprehendMedical
    }

    fn applies(&self, ex: &Exchange<'_>) -> bool {
        is_post(ex)
            && amz_operation(ex, "ComprehendMedical")
                .is_some_and(|op| COMPREHEND_OPERATIONS.contains(&op))
    }

    fn parse(&self, ex: &Exchange<'_>, _body: &[u8]) -> ParseResult {
        match comprehend_facts(ex) {
            Ok(facts) => ParseResult::Derived(facts),
            Err(reason) => ParseResult::Unparseable(reason),
        }
    }

    fn stream(&self, _ex: &Exchange<'_>) -> Box<dyn StreamUsage> {
        Box::new(NoStream)
    }
}

pub(super) struct Cursor;

const CURSOR_OPERATIONS: [(&str, &str, &str); 10] = [
    ("POST", "/v0/agents", "cursor:agent:create"),
    ("GET", "/v0/agents", "cursor:agent:list"),
    ("POST", "/v0/agents/{id}/followup", "cursor:agent:followup"),
    ("POST", "/v0/agents/{id}/stop", "cursor:agent:stop"),
    ("DELETE", "/v0/agents/{id}", "cursor:agent:delete"),
    (
        "GET",
        "/v0/agents/{id}/conversation",
        "cursor:agent:conversation",
    ),
    ("GET", "/v0/agents/{id}", "cursor:agent:status"),
    ("GET", "/v0/me", "cursor:account:info"),
    ("GET", "/v0/models", "cursor:models:list"),
    ("GET", "/v0/repositories", "cursor:repositories:list"),
];

fn cursor_operation(method: HttpMethod, path: &str) -> String {
    let wanted: Vec<&str> = path.trim_matches('/').split('/').collect();
    CURSOR_OPERATIONS
        .iter()
        .find(|(verb, pattern, _)| {
            let parts: Vec<&str> = pattern.trim_matches('/').split('/').collect();
            *verb == method.name()
                && parts.len() == wanted.len()
                && parts
                    .iter()
                    .zip(&wanted)
                    .all(|(p, w)| (p.starts_with('{') && p.ends_with('}')) || p == w)
        })
        .map_or_else(
            || {
                format!(
                    "cursor:{}:{}",
                    method.name().to_ascii_lowercase(),
                    path.trim_end_matches('/')
                )
            },
            |(_, _, operation)| (*operation).to_owned(),
        )
}

impl UsageParser for Cursor {
    fn handler(&self) -> Handler {
        Handler::Cursor
    }

    fn applies(&self, ex: &Exchange<'_>) -> bool {
        ex.path.contains("/v0/")
    }

    fn parse(&self, ex: &Exchange<'_>, _body: &[u8]) -> ParseResult {
        ParseResult::Authoritative(Facts::free(Some(cursor_operation(ex.method, ex.path))))
    }

    fn stream(&self, _ex: &Exchange<'_>) -> Box<dyn StreamUsage> {
        Box::new(NoStream)
    }
}

pub(super) struct DeepgramListen;

fn deepgram_channels(ex: &Exchange<'_>) -> Result<u64, Unparsed> {
    match ex.query_param("channels")? {
        None => Ok(1),
        Some(count) => count.parse().map_err(|_| Unparsed::AmbiguousQuery),
    }
}

fn deepgram_billed(seconds: Decimal, channels: u64) -> Result<Usage, Unparsed> {
    let billed = seconds
        .checked_mul(Decimal::from(channels.max(1)))
        .ok_or(Unparsed::UsageInvalid)?;
    audio_seconds(billed)
}

struct DeepgramStream {
    model: Result<Option<String>, Unparsed>,
    metadata_seconds: Option<Decimal>,
    results_end: Decimal,
    channels: u64,
}

impl StreamUsage for DeepgramStream {
    fn frame(&mut self, data: &[u8]) {
        let Some(frame) = serde_json::from_slice::<Value>(data).ok() else {
            return;
        };
        match text(&frame, "type") {
            Some("Metadata") => {
                if let Some(seconds) = frame
                    .get("duration")
                    .and_then(seconds_of)
                    .filter(|s| *s > Decimal::ZERO)
                {
                    self.metadata_seconds = Some(seconds);
                }
                if let Some(channels) = frame.get("channels").and_then(Value::as_u64) {
                    self.channels = self.channels.max(channels);
                }
            }
            Some("Results") => {
                let start = frame.get("start").and_then(seconds_of).unwrap_or_default();
                let duration = frame
                    .get("duration")
                    .and_then(seconds_of)
                    .unwrap_or_default();
                if let Some(end) = start.checked_add(duration) {
                    self.results_end = self.results_end.max(end);
                }
                let count = frame
                    .pointer("/channel_index/1")
                    .and_then(Value::as_u64)
                    .unwrap_or_default();
                self.channels = self.channels.max(count);
            }
            _ => {}
        }
    }

    fn finish(self: Box<Self>) -> ParseResult {
        let DeepgramStream {
            model,
            metadata_seconds,
            results_end,
            channels,
        } = *self;
        let seconds = metadata_seconds.unwrap_or(results_end);
        authoritative(model.and_then(|model| {
            deepgram_billed(seconds, channels).map(|usage| Facts::priced(model, usage))
        }))
    }

    fn partial(&self) -> Option<Usage> {
        let seconds = self.metadata_seconds.unwrap_or(self.results_end);
        deepgram_billed(seconds, self.channels).ok()
    }
}

impl UsageParser for DeepgramListen {
    fn handler(&self) -> Handler {
        Handler::DeepgramListen
    }

    fn applies(&self, ex: &Exchange<'_>) -> bool {
        matches!(ex.method, HttpMethod::Post | HttpMethod::Get) && ends(ex.path, "/listen")
    }

    fn parse(&self, ex: &Exchange<'_>, body: &[u8]) -> ParseResult {
        let result = parse_json(body).and_then(|doc| {
            let seconds = doc
                .pointer("/metadata/duration")
                .and_then(seconds_of)
                .ok_or(Unparsed::UsageAbsent)?;
            let channels = doc
                .pointer("/metadata/channels")
                .and_then(Value::as_u64)
                .unwrap_or(1);
            deepgram_channels(ex)?;
            Ok(Facts::priced(
                ex.query_param("model")?,
                deepgram_billed(seconds, channels)?,
            ))
        });
        authoritative(result)
    }

    fn stream(&self, ex: &Exchange<'_>) -> Box<dyn StreamUsage> {
        Box::new(DeepgramStream {
            model: ex
                .query_param("model")
                .and_then(|model| deepgram_channels(ex).map(|_| model)),
            metadata_seconds: None,
            results_end: Decimal::ZERO,
            channels: deepgram_channels(ex).unwrap_or(1),
        })
    }
}

pub(super) struct FalAi;

impl UsageParser for FalAi {
    fn handler(&self) -> Handler {
        Handler::FalAi
    }

    fn applies(&self, ex: &Exchange<'_>) -> bool {
        is_post(ex) && !ex.path.contains("/requests/")
    }

    fn parse(&self, ex: &Exchange<'_>, _body: &[u8]) -> ParseResult {
        let Some(request) = ex.request_json() else {
            return ParseResult::Unparseable(Unparsed::RequestUnreadable);
        };
        let images = match request.get("num_images") {
            None => 1,
            Some(count) => match count.as_u64() {
                Some(count) => count,
                None => return ParseResult::Unparseable(Unparsed::UsageInvalid),
            },
        };
        if images == 0 || images > MAX_REQUESTED_IMAGES {
            return ParseResult::Unparseable(Unparsed::UsageInvalid);
        }
        let mut usage = Usage {
            requests: 1,
            usage_source: UsageSource::Estimated,
            ..Usage::default()
        };
        usage.service.insert(
            ServiceUnit::ImageCount {
                size: ImageSize::new("auto"),
                quality: ImageQuality::new("auto"),
            },
            Quantity::from_u64(images),
        );
        let model = ex.path.trim_matches('/');
        ParseResult::Derived(Facts::priced(
            (!model.is_empty()).then(|| model.to_owned()),
            usage,
        ))
    }

    fn stream(&self, _ex: &Exchange<'_>) -> Box<dyn StreamUsage> {
        Box::new(NoStream)
    }
}

pub(super) struct Tinyfish;

impl UsageParser for Tinyfish {
    fn handler(&self) -> Handler {
        Handler::Tinyfish
    }

    fn applies(&self, ex: &Exchange<'_>) -> bool {
        is_post(ex) && ex.path.contains("/v1/automation/")
    }

    fn parse(&self, ex: &Exchange<'_>, body: &[u8]) -> ParseResult {
        if ends(ex.path, "/v1/automation/run-async") {
            return ParseResult::Unparseable(Unparsed::Pending);
        }
        if !ends(ex.path, "/v1/automation/run") {
            return ParseResult::Unparseable(Unparsed::UnknownShape);
        }
        let result = parse_json(body).and_then(|run| match text(&run, "status") {
            Some("COMPLETED") => {
                let steps = run
                    .get("num_of_steps")
                    .and_then(Value::as_u64)
                    .ok_or(Unparsed::UsageAbsent)?;
                Ok(Facts::unrated(None, "tinyfish_step", Decimal::from(steps)))
            }
            Some("FAILED" | "CANCELLED") => Ok(Facts::free(None)),
            _ => Err(Unparsed::UnknownShape),
        });
        authoritative(result)
    }

    fn stream(&self, _ex: &Exchange<'_>) -> Box<dyn StreamUsage> {
        Box::new(NoStream)
    }
}

pub(super) struct Transcribe;

impl UsageParser for Transcribe {
    fn handler(&self) -> Handler {
        Handler::Transcribe
    }

    fn applies(&self, ex: &Exchange<'_>) -> bool {
        is_post(ex) && amz_operation(ex, "Transcribe") == Some("StartTranscriptionJob")
    }

    fn parse(&self, _ex: &Exchange<'_>, _body: &[u8]) -> ParseResult {
        ParseResult::Unparseable(Unparsed::Pending)
    }

    fn stream(&self, _ex: &Exchange<'_>) -> Box<dyn StreamUsage> {
        Box::new(NoStream)
    }
}
