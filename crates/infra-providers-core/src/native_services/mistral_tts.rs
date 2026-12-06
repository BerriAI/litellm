use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::audio;
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::exchange::{malformed, refused};
use crate::services::ServiceImpl;
use crate::spec::SpecService;

const FORWARDED: [&str; 3] = ["metadata", "phoneme_hints", "prompt_cache_key"];

pub(super) struct MistralTts;

#[derive(Deserialize)]
struct Wire {
    audio_data: String,
}

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn voice_id(voice: &Value) -> Result<Value, UpstreamError> {
    match voice {
        Value::String(_) => Ok(voice.clone()),
        Value::Object(fields) => match fields.get("id") {
            Some(id @ Value::String(_)) => Ok(id.clone()),
            _ => Err(unsupported()),
        },
        _ => Err(unsupported()),
    }
}

impl ServiceImpl for MistralTts {
    fn service(&self) -> SpecService {
        SpecService::AudioSpeech
    }

    fn accepted_extra(&self) -> &'static [&'static str] {
        &FORWARDED
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: audio::SpeechRequest =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        let unsupported_field = request.instructions.is_some()
            || request.speed.is_some()
            || request.stream_format.is_some()
            || request
                .extra
                .keys()
                .any(|name| !FORWARDED.contains(&name.as_str()));
        if unsupported_field {
            return Err(unsupported());
        }
        let mut wire = Map::from_iter([
            ("model".to_owned(), Value::String(request.model)),
            ("input".to_owned(), Value::String(request.input)),
            ("voice_id".to_owned(), voice_id(&request.voice)?),
        ]);
        if let Some(format) = request.response_format {
            wire.insert("response_format".to_owned(), Value::String(format));
        }
        wire.extend(request.extra);
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        STANDARD
            .decode(wire.audio_data)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }
}
