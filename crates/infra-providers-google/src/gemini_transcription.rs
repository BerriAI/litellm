//! Gemini transcription through the Interactions API (ruling 44), per the reference
//! `litellm/llms/gemini/audio_transcription/transformation.py`: `POST {base}/v1beta/interactions`
//! with the API key and `Api-Revision: 2026-05-20`, the audio inline as one `audio` input, the
//! language and word timestamps in `generation_config.transcription_config`. The transcript is
//! the text content of every step; word annotations become `words`. A call is billed on the
//! tokens the interaction reports (audio input at the audio rate) and bounded by the model's
//! input window and output limit. An answer without usage is unreadable and fails closed: the
//! adapter has no price to settle it at its bound and never settles it at zero.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use http::Method;
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BilledUnits, PRICE_MISSING, Unboundable, UpperBound, price_upper_bound, require_prices,
};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_providers_core::form::{FilePart, bcp47_language, read_parts};
use litellm_ports::clock::Clock;
use litellm_ports::provider::{
    AudioProvider, Call, CallResult, DeploymentView, Outcome, PriceLookup, ProviderId, UnaryResult,
    Upload, UpstreamError, upstream_model_of,
};
use litellm_protocol::{Extra, audio, interactions};
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Map, Value, json};

use crate::gemini::GeminiAdapter;
use crate::interactions::{API_REVISION, API_REVISION_HEADER, Host, usage_of};
use crate::{Attempt, JSON, MAX_RESPONSE_BYTES, malformed, refused, set_names, unexpressible};

const MODEL_MARK: &str = "transcribe";
const SUPPORTED: [&str; 4] = [
    "model",
    "language",
    "response_format",
    "timestamp_granularities",
];
const FORMATS: [&str; 2] = ["json", "verbose_json"];
const FILE_FIELD: &str = "file";
const WORD: &str = "word";
const WORD_INFO: &str = "word_info";
const COMPLETED: &str = "completed";
/// Inline audio a request carries: 15 MiB, so its base64 stays within the 20 MB of an inline
/// request (Gemini API audio page, doc, not recorded); a larger file is refused unsent.
const MAX_INLINE_AUDIO_BYTES: usize = 15 * 1024 * 1024;
/// The audio media types sent, by content type or file extension; another file is refused.
const MEDIA_TYPES: [(&str, &str); 9] = [
    ("mp3", "audio/mpeg"),
    ("mpga", "audio/mpeg"),
    ("mpeg", "audio/mpeg"),
    ("wav", "audio/wav"),
    ("flac", "audio/flac"),
    ("ogg", "audio/ogg"),
    ("m4a", "audio/mp4"),
    ("mp4", "audio/mp4"),
    ("webm", "audio/webm"),
];

pub(crate) fn serves(model: &str) -> bool {
    model.contains(MODEL_MARK)
}

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

/// The media type of the uploaded audio: its content type when it is one of the audio types
/// sent, else the type of its file extension.
fn media_type(part: &FilePart) -> Result<&'static str, UpstreamError> {
    let by_type = part.content_type.as_deref().and_then(|content| {
        MEDIA_TYPES
            .iter()
            .find(|(_, media)| *media == content)
            .map(|(_, media)| *media)
    });
    let by_extension = || {
        let extension = part
            .filename
            .as_deref()?
            .rsplit_once('.')?
            .1
            .to_ascii_lowercase();
        MEDIA_TYPES
            .iter()
            .find(|(known, _)| *known == extension)
            .map(|(_, media)| *media)
    };
    by_type.or_else(by_extension).ok_or_else(bad_request)
}

/// The interaction body: the deployment's model, the audio and, when the request asks for a
/// language or word timestamps, the transcription config.
pub fn transcription_body(
    model: &str,
    fields: &audio::TranscriptionRequest,
    media_type: &str,
    audio: &[u8],
) -> Value {
    let mut config = Map::new();
    if let Some(language) = fields
        .language
        .as_deref()
        .filter(|language| !language.is_empty())
    {
        config.insert(
            "language_codes".to_owned(),
            json!([bcp47_language(language)]),
        );
    }
    let words = fields
        .timestamp_granularities
        .iter()
        .flatten()
        .any(|granularity| granularity == WORD);
    if words {
        config.insert(
            "mode".to_owned(),
            json!({"type": "verbatim", "timestamp_granularities": [WORD], "diarization_mode": "speaker"}),
        );
    }
    let mut body = json!({
        "model": model,
        "input": [{"type": "audio", "data": STANDARD.encode(audio), "mime_type": media_type}]
    });
    if !config.is_empty()
        && let Some(object) = body.as_object_mut()
    {
        object.insert(
            "generation_config".to_owned(),
            json!({"transcription_config": config}),
        );
    }
    body
}

#[derive(Deserialize)]
struct Answer {
    status: String,
    #[serde(default)]
    steps: Vec<Step>,
    usage: Option<interactions::Usage>,
}

#[derive(Deserialize)]
struct Step {
    #[serde(default)]
    content: Vec<Content>,
}

#[derive(Deserialize)]
struct Content {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
    #[serde(default)]
    annotations: Vec<Annotation>,
}

#[derive(Deserialize)]
struct Annotation {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
    start_offset: Option<String>,
    end_offset: Option<String>,
    speaker: Option<String>,
}

/// `1.5s` as seconds; another shape is left out, as the reference does.
fn offset_seconds(offset: Option<&str>) -> Option<f64> {
    offset?.strip_suffix('s')?.parse().ok()
}

fn word_of(annotation: &Annotation) -> Option<Value> {
    if annotation.kind != WORD_INFO {
        return None;
    }
    let mut word = Map::new();
    word.insert("word".to_owned(), json!(annotation.text.as_deref()?));
    if let Some(start) = offset_seconds(annotation.start_offset.as_deref()) {
        word.insert("start".to_owned(), json!(start));
    }
    if let Some(end) = offset_seconds(annotation.end_offset.as_deref()) {
        word.insert("end".to_owned(), json!(end));
    }
    if let Some(speaker) = &annotation.speaker {
        word.insert("speaker".to_owned(), json!(speaker));
    }
    Some(Value::Object(word))
}

/// The transcript of a completed interaction and its usage. An interaction that did not
/// complete fails the call; one without usage settles on the bound (the endpoint's estimate).
pub fn transcription(bytes: &[u8]) -> Result<(audio::TranscriptionResponse, Usage), UpstreamError> {
    let answer: Answer = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    if answer.status != COMPLETED {
        return Err(malformed());
    }
    let texts: Vec<&Content> = answer
        .steps
        .iter()
        .flat_map(|step| &step.content)
        .filter(|content| content.kind == "text" && content.text.is_some())
        .collect();
    let text = texts
        .iter()
        .filter_map(|content| content.text.as_deref())
        .collect::<Vec<_>>()
        .join(" ");
    let words: Vec<Value> = texts
        .iter()
        .flat_map(|content| &content.annotations)
        .filter_map(word_of)
        .collect();
    let duration = words
        .last()
        .and_then(|word| word.get("end"))
        .and_then(Value::as_f64);
    let words = if words.is_empty() {
        None
    } else {
        Some(RawValue::from_string(Value::Array(words).to_string()).map_err(|_| malformed())?)
    };
    let Some(reported) = answer.usage.as_ref() else {
        tracing::error!("gemini_transcription_answer_without_usage");
        return Err(malformed());
    };
    let usage = usage_of(reported)?;
    let audio = usage.audio_in;
    let reported = audio::TranscriptionUsage {
        kind: Some("tokens".to_owned()),
        seconds: None,
        input_tokens: reported.total_input_tokens,
        output_tokens: reported.total_output_tokens,
        total_tokens: reported.total_tokens,
        input_token_details: Some(audio::InputTokenDetails {
            text_tokens: reported
                .total_input_tokens
                .map(|input| input.saturating_sub(audio)),
            audio_tokens: Some(audio),
            extra: Extra::new(),
        }),
        extra: Extra::new(),
    };
    let mut extra = Extra::new();
    extra.insert("task".to_owned(), json!("transcribe"));
    let response = audio::TranscriptionResponse {
        text,
        usage: Some(reported),
        duration,
        words,
        segments: None,
        extra,
    };
    Ok((response, usage))
}

fn fail(unit: &'static str, reason: &'static str) -> Unboundable {
    Unboundable { unit, reason }
}

/// The bound of a transcription: the whole input window at the dearer of the audio and text
/// input rates and the model's output limit. A model without either limit, or without a price for
/// a unit the bound names, is unboundable.
pub(crate) fn bound(
    prices: &dyn PriceLookup,
    clock: &dyn Clock,
    provider: &ProviderId,
    d: &DeploymentView<'_>,
    priced_at: jiff::Timestamp,
    price: &PriceVersion,
) -> Result<UpperBound, Unboundable> {
    let model = upstream_model_of(d.row, d.captured_model);
    let entry = prices
        .model_for(price, d.row, provider, &model, priced_at)
        .ok_or(fail("cost", PRICE_MISSING))?;
    if !serves(&model) {
        return Err(fail("media", "protocol_not_served"));
    }
    let ctx = PricingContext {
        at: clock.now(),
        explicit_cache: false,
        price_version: *price,
    };
    // Ruling 118: both input rates and the output rate before the model's limits are read.
    let billed = BilledUnits::of(&Usage::estimated())
        .input_tokens()
        .audio_in_tokens()
        .output_tokens();
    require_prices(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        &billed,
        &ctx,
    )?;
    let caps = &entry.capabilities;
    let input = caps
        .max_input_tokens
        .ok_or(fail("input_uncached", "missing_input"))?;
    let output = caps
        .max_output_tokens
        .ok_or(fail("output_text", "missing_output_cap"))?;
    let candidate = |audio: bool| Usage {
        requests: 1,
        input_uncached: if audio { 0 } else { input },
        audio_in: if audio { input } else { 0 },
        output_text: output,
        ..Usage::estimated()
    };
    let (lowered, adjustments) = (&entry.lowered.prices, &entry.lowered.adjustments);
    let as_audio = price_upper_bound(lowered, adjustments, &candidate(true), &ctx)?;
    let as_text = price_upper_bound(lowered, adjustments, &candidate(false), &ctx)?;
    Ok(if as_audio.amount >= as_text.amount {
        as_audio
    } else {
        as_text
    })
}

impl GeminiAdapter {
    async fn transcription_call(
        &self,
        call: Call<'_, Upload<audio::TranscriptionRequest>>,
    ) -> Result<(audio::TranscriptionResponse, Usage), UpstreamError> {
        let d = call.deployment;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        if !serves(&model) {
            return Err(unexpressible("gemini_transcription_model"));
        }
        let attempt = Attempt::of(&call);
        let Upload { fields, files } = call.request;
        if fields.stream == Some(true) {
            return Err(unexpressible("gemini_transcription_stream"));
        }
        if fields
            .response_format
            .as_deref()
            .is_some_and(|format| !FORMATS.contains(&format))
        {
            return Err(bad_request());
        }
        let present = set_names(
            &[
                ("prompt", fields.prompt.is_some()),
                ("temperature", fields.temperature.is_some()),
                ("include", fields.include.is_some()),
                (
                    "timestamp_granularities",
                    fields.timestamp_granularities.is_some(),
                ),
                ("chunking_strategy", fields.chunking_strategy.is_some()),
                ("known_speaker_names", fields.known_speaker_names.is_some()),
                (
                    "known_speaker_references",
                    fields.known_speaker_references.is_some(),
                ),
            ],
            fields.extra.keys(),
        );
        crate::check_params(&SUPPORTED, &present, d)?;
        let mut parts = read_parts(files, &[FILE_FIELD], MAX_INLINE_AUDIO_BYTES).await?;
        let part = match (parts.pop(), parts.is_empty()) {
            (Some(part), true) if !part.data.is_empty() => part,
            _ => return Err(bad_request()),
        };
        let body = transcription_body(&model, &fields, media_type(&part)?, &part.data);
        let body = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let url = Host::Gemini.collection(d.base_url, false);
        let revision = [(
            API_REVISION_HEADER,
            http::HeaderValue::from_static(API_REVISION),
        )];
        let out = self.sender.request_with(
            &attempt,
            Method::POST,
            &url,
            Bytes::from(body),
            Some(JSON),
            JSON,
            &revision,
        )?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        transcription(&bytes)
    }
}

impl AudioProvider for GeminiAdapter {
    fn transcribe<'a>(
        &'a self,
        call: Call<'a, Upload<audio::TranscriptionRequest>>,
    ) -> CallResult<'a, audio::TranscriptionResponse, audio::TranscriptEvent> {
        Box::pin(async move {
            let (response, usage) = self.transcription_call(call).await?;
            Ok(Outcome::Complete(response, usage))
        })
    }

    fn translate<'a>(
        &'a self,
        _: Call<'a, Upload<audio::TranslationRequest>>,
    ) -> UnaryResult<'a, audio::TranscriptionResponse> {
        Box::pin(std::future::ready(Err(unexpressible("gemini_translation"))))
    }

    fn speech<'a>(&'a self, _: Call<'a, audio::SpeechRequest>) -> CallResult<'a, Bytes, Bytes> {
        Box::pin(std::future::ready(Err(unexpressible("gemini_speech"))))
    }
}
