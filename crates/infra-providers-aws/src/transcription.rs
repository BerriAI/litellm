//! Bedrock audio transcription over Converse (`POST /model/{modelId}/converse`), the reference's
//! `bedrock/audio_transcription` (`a713ed6bab:litellm-rust/crates/llms/src/bedrock/
//! audio_transcription/mod.rs`): the audio goes in as a Converse `audio` content block next to a
//! fixed instruction, and the transcript is the reply's text. A reply with any non-text block is
//! an error, never dropped silently. The call is billed by the seconds of the audio sent
//! ([用户裁定 2026-12-04：bedrock stt 按秒计费，无价拒绝]): the adapter reports no token usage, so
//! the transcription endpoint settles the staged file's seconds, and the cost bound prices the
//! same unit, refusing a model without a per-second price.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::usage::Usage;
use litellm_infra_providers_core::form::{FilePart, read_parts};
use litellm_ports::provider::{Call, Upload, UpstreamError, upstream_model_of};
use litellm_protocol::audio;
use serde_json::{Map, Value, json};

use crate::converse::transcript_text;
use crate::transport::{ACCEPT_JSON, Attempt};
use crate::{BedrockAdapter, MAX_RESPONSE_BYTES, check_params, refused, set_names};

const ACTION: &str = "converse";
/// The Mistral Voxtral models of the runtime endpoint, the audio-input models the reference
/// transcribes with.
const MODEL_PREFIX: &str = "mistral.voxtral-";
const FILE_FIELD: &str = "file";
const SUPPORTED: [&str; 5] = [
    "model",
    "language",
    "prompt",
    "temperature",
    "response_format",
];
/// The reference returns the transcript text only.
const JSON_FORMAT: &str = "json";
const INSTRUCTION: &str = "Transcribe the audio. Respond with only the transcript.";
/// The reference's `inferenceConfig.maxTokens`.
const MAX_TOKENS: u64 = 4096;
/// A gateway-side memory guard for the audio a call reads whole, not an upstream limit.
const MAX_AUDIO_BYTES: usize = 25 * 1024 * 1024;
/// The content types the reference maps to a Converse audio format.
const CONTENT_TYPES: [(&str, &str); 6] = [
    ("audio/flac", "flac"),
    ("audio/mpeg", "mp3"),
    ("audio/mp3", "mp3"),
    ("audio/ogg", "ogg"),
    ("audio/wav", "wav"),
    ("audio/x-wav", "wav"),
];
const FORMATS: [&str; 4] = ["wav", "mp3", "flac", "ogg"];

/// A model the runtime endpoint transcribes with: a Voxtral model id, or one behind a geographic
/// or global inference profile (`us.mistral.voxtral-...`).
pub(crate) fn serves(model: &str) -> bool {
    model.starts_with(MODEL_PREFIX)
        || model
            .split_once('.')
            .is_some_and(|(_, rest)| rest.starts_with(MODEL_PREFIX))
}

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

/// The Converse audio format of a file: its content type, else its file name's extension.
fn audio_format(part: &FilePart) -> Result<&'static str, UpstreamError> {
    let by_type = part.content_type.as_deref().and_then(|content_type| {
        CONTENT_TYPES
            .iter()
            .find(|(name, _)| *name == content_type)
            .map(|(_, format)| *format)
    });
    let by_name = || {
        let extension = part
            .filename
            .as_deref()
            .and_then(|name| name.rsplit_once('.'))
            .map(|(_, extension)| extension.to_ascii_lowercase())?;
        FORMATS.iter().find(|format| **format == extension).copied()
    };
    by_type.or_else(by_name).ok_or_else(bad_request)
}

fn present(fields: &audio::TranscriptionRequest) -> Vec<String> {
    set_names(
        &[
            ("language", fields.language.is_some()),
            ("prompt", fields.prompt.is_some()),
            ("response_format", fields.response_format.is_some()),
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
    )
}

/// The instruction the reference sends: the fixed request, then the language and the client's
/// prompt when given.
fn instruction(fields: &audio::TranscriptionRequest, dropped: &[String]) -> String {
    let kept = |name: &str| !dropped.iter().any(|drop| drop == name);
    let mut text = INSTRUCTION.to_owned();
    if let Some(language) = fields
        .language
        .as_deref()
        .filter(|value| !value.is_empty() && kept("language"))
    {
        text.push_str(&format!(" The audio language is {language}."));
    }
    if let Some(prompt) = fields
        .prompt
        .as_deref()
        .filter(|value| !value.is_empty() && kept("prompt"))
    {
        text.push_str(&format!(" Additional context: {prompt}"));
    }
    text
}

/// The Converse body of one transcription.
pub(crate) fn wire_body(
    fields: &audio::TranscriptionRequest,
    part: &FilePart,
    dropped: &[String],
) -> Result<Value, UpstreamError> {
    let format = audio_format(part)?;
    let temperature = fields
        .temperature
        .filter(|value| value.is_finite())
        .map_or(json!(0), |value| json!(value));
    Ok(json!({
        "messages": [{
            "role": "user",
            "content": [
                {"audio": {"format": format, "source": {"bytes": STANDARD.encode(&part.data)}}},
                {"text": instruction(fields, dropped)}
            ]
        }],
        "inferenceConfig": {"maxTokens": MAX_TOKENS, "temperature": temperature}
    }))
}

fn transcription(text: String) -> Result<audio::TranscriptionResponse, UpstreamError> {
    let mut body = Map::new();
    body.insert("text".to_owned(), Value::String(text));
    serde_json::from_value(Value::Object(body)).map_err(|_| refused(UpstreamErrorClass::Server))
}

/// A transcription bills no token: the endpoint settles the audio seconds of the staged file.
fn seconds_billed() -> Usage {
    Usage {
        requests: 1,
        ..Usage::estimated()
    }
}

impl BedrockAdapter {
    pub(crate) async fn transcribe_call(
        &self,
        call: Call<'_, Upload<audio::TranscriptionRequest>>,
    ) -> Result<(audio::TranscriptionResponse, Usage), UpstreamError> {
        let attempt = Attempt::of(&call);
        let d = call.deployment;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let Upload { fields, files } = call.request;
        if !serves(&model) || fields.stream == Some(true) {
            return Err(bad_request());
        }
        if fields
            .response_format
            .as_deref()
            .is_some_and(|format| format != JSON_FORMAT)
        {
            return Err(bad_request());
        }
        let dropped = check_params(&SUPPORTED, &present(&fields), d)?;
        let parts = read_parts(files, &[FILE_FIELD], MAX_AUDIO_BYTES).await?;
        let [part] = parts.as_slice() else {
            return Err(bad_request());
        };
        if part.data.is_empty() {
            return Err(bad_request());
        }
        let body = wire_body(&fields, part, &dropped)?;
        let bytes = serde_json::to_vec(&body).map_err(|_| refused(UpstreamErrorClass::Server))?;
        let out = self
            .outbound(&attempt, &model, ACTION, Bytes::from(bytes), ACCEPT_JSON)
            .await?;
        let reply = self.exchange(out, &attempt, MAX_RESPONSE_BYTES).await?;
        Ok((transcription(transcript_text(&reply)?)?, seconds_billed()))
    }
}
