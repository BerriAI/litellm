use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::audio;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::exchange::{malformed, refused};
use crate::services::{ServiceImpl, ServiceTarget};
use crate::spec::SpecService;

const MAX_MODEL_LEN: usize = 64;
const MAX_LANGUAGE_LEN: usize = 16;

pub(super) struct DeepgramTranscription;

#[derive(Deserialize)]
struct Wire {
    results: Results,
    metadata: Metadata,
}

#[derive(Deserialize)]
struct Results {
    channels: Vec<Channel>,
}

#[derive(Deserialize)]
struct Channel {
    alternatives: Vec<Alternative>,
    detected_language: Option<String>,
}

#[derive(Deserialize)]
struct Alternative {
    transcript: String,
    words: Option<Vec<Word>>,
}

#[derive(Deserialize)]
struct Word {
    word: String,
    start: f64,
    end: f64,
}

#[derive(Deserialize)]
struct Metadata {
    duration: f64,
}

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn is_model(model: &str) -> bool {
    !model.is_empty()
        && model.len() <= MAX_MODEL_LEN
        && model
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-' | b':'))
}

fn is_language(language: &str) -> bool {
    !language.is_empty()
        && language.len() <= MAX_LANGUAGE_LEN
        && language
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
}

impl ServiceImpl for DeepgramTranscription {
    fn service(&self) -> SpecService {
        SpecService::AudioTranscription
    }

    fn raw_audio(&self) -> bool {
        true
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        Ok(request)
    }

    fn target(&self, request: &Value) -> Result<ServiceTarget, UpstreamError> {
        let request: audio::TranscriptionRequest =
            serde_json::from_value(request.clone()).map_err(|_| unsupported())?;
        let unsupported_field = request.prompt.is_some()
            || request.temperature.is_some()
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
                .is_some_and(|format| !matches!(format, "json" | "verbose_json"));
        if unsupported_field || !is_model(&request.model) {
            return Err(unsupported());
        }
        let mut query = vec![("model".to_owned(), request.model)];
        if let Some(language) = request.language {
            if !is_language(&language) {
                return Err(unsupported());
            }
            query.push(("language".to_owned(), language));
        }
        Ok(ServiceTarget {
            segments: Vec::new(),
            query,
        })
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let duration = wire.metadata.duration;
        if !duration.is_finite() || duration < 0.0 {
            return Err(malformed());
        }
        let channel = wire
            .results
            .channels
            .into_iter()
            .next()
            .ok_or_else(malformed)?;
        let alternative = channel
            .alternatives
            .into_iter()
            .next()
            .ok_or_else(malformed)?;
        let mut out = Map::from_iter([
            ("text".to_owned(), Value::String(alternative.transcript)),
            ("task".to_owned(), Value::String("transcribe".to_owned())),
            ("duration".to_owned(), json!(duration)),
        ]);
        if let Some(language) = channel.detected_language {
            out.insert("language".to_owned(), Value::String(language));
        }
        if let Some(words) = alternative.words {
            let words: Vec<Value> = words
                .into_iter()
                .map(|w| json!({"word": w.word, "start": w.start, "end": w.end}))
                .collect();
            out.insert("words".to_owned(), Value::Array(words));
        }
        serde_json::to_vec(&out)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }
}
