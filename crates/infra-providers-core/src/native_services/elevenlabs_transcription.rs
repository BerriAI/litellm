use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::audio;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::exchange::{malformed, refused};
use crate::services::ServiceImpl;
use crate::spec::SpecService;

const MAX_MODEL_LEN: usize = 64;
const MAX_LANGUAGE_LEN: usize = 16;
const MAX_TEMPERATURE: f64 = 2.0;
const WORD: &str = "word";

pub(super) struct ElevenLabsTranscription;

#[derive(Deserialize)]
struct Wire {
    text: String,
    language_code: Option<String>,
    words: Option<Vec<Item>>,
}

#[derive(Deserialize)]
struct Item {
    #[serde(rename = "type")]
    kind: Option<String>,
    text: Option<String>,
    start: Option<f64>,
    end: Option<f64>,
}

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn is_plain(text: &str, max: usize, extra: &[u8]) -> bool {
    !text.is_empty()
        && text.len() <= max
        && text
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || extra.contains(&byte))
}

fn word(item: Item) -> Result<Option<Value>, UpstreamError> {
    if item.kind.as_deref() != Some(WORD) {
        return Ok(None);
    }
    match item {
        Item {
            text: Some(text),
            start: Some(start),
            end: Some(end),
            ..
        } => Ok(Some(json!({"word": text, "start": start, "end": end}))),
        _ => Err(malformed()),
    }
}

impl ServiceImpl for ElevenLabsTranscription {
    fn service(&self) -> SpecService {
        SpecService::AudioTranscription
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        Ok(request)
    }

    fn form_fields(&self, fields: Value) -> Result<Value, UpstreamError> {
        let request: audio::TranscriptionRequest =
            serde_json::from_value(fields).map_err(|_| unsupported())?;
        let unsupported_field = request.prompt.is_some()
            || request.stream == Some(true)
            || request.include.is_some()
            || request.timestamp_granularities.is_some()
            || request.chunking_strategy.is_some()
            || request.known_speaker_names.is_some()
            || request.known_speaker_references.is_some()
            || !request.extra.is_empty()
            || request
                .response_format
                .as_deref()
                .is_some_and(|format| !matches!(format, "json" | "verbose_json"))
            || request
                .temperature
                .is_some_and(|t| !(0.0..=MAX_TEMPERATURE).contains(&t))
            || !is_plain(&request.model, MAX_MODEL_LEN, b"._-:");
        if unsupported_field {
            return Err(unsupported());
        }
        let mut wire = Map::from_iter([("model_id".to_owned(), Value::String(request.model))]);
        if let Some(language) = request.language {
            if !is_plain(&language, MAX_LANGUAGE_LEN, b"-") {
                return Err(unsupported());
            }
            wire.insert("language_code".to_owned(), Value::String(language));
        }
        if let Some(temperature) = request.temperature {
            wire.insert("temperature".to_owned(), json!(temperature));
        }
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let mut out = Map::from_iter([
            ("text".to_owned(), Value::String(wire.text)),
            ("task".to_owned(), Value::String("transcribe".to_owned())),
        ]);
        if let Some(language) = wire.language_code {
            out.insert("language".to_owned(), Value::String(language));
        }
        if let Some(items) = wire.words {
            let mut words = Vec::new();
            for item in items {
                words.extend(word(item)?);
            }
            out.insert("words".to_owned(), Value::Array(words));
        }
        serde_json::to_vec(&out)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }
}
