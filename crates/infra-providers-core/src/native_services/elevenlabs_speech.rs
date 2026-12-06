use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::audio;
use serde_json::{Map, Value, json};

use crate::exchange::{malformed, refused};
use crate::services::{ServiceImpl, ServiceTarget};
use crate::spec::SpecService;

const FORWARDED: [&str; 6] = [
    "voice_settings",
    "language_code",
    "seed",
    "previous_text",
    "next_text",
    "apply_text_normalization",
];
const NORMALIZATION: [&str; 3] = ["auto", "on", "off"];
const VOICES: [(&str, &str); 10] = [
    ("alloy", "21m00Tcm4TlvDq8ikWAM"),
    ("amber", "5Q0t7uMcjvnagumLfvZi"),
    ("ash", "AZnzlk1XvdvUeBnXmlld"),
    ("august", "D38z5RcWu1voky8WS1ja"),
    ("blue", "2EiwWnXFnvU5JabPnv8n"),
    ("coral", "9BWtsMINqrJLrRacOk9x"),
    ("lily", "EXAVITQu4vr4xnSDxMaL"),
    ("onyx", "29vD33N1CtxCmqQRPOHJ"),
    ("sage", "CwhRBWXzGAHq8TQ4Fs17"),
    ("verse", "CYw3kZ02Hs0563khs1Fj"),
];
const FORMATS: [(&str, &str); 4] = [
    ("mp3", "mp3_44100_128"),
    ("pcm", "pcm_24000"),
    ("opus", "opus_48000_128"),
    ("wav", "wav_24000"),
];
const CODECS: [&str; 6] = ["mp3", "pcm", "opus", "ulaw", "alaw", "wav"];
const VOICE_KEYS: [&str; 3] = ["voice_id", "id", "name"];
const MIN_SPEED: f64 = 0.7;
const MAX_SPEED: f64 = 1.2;
const MAX_ID_LEN: usize = 64;
const MAX_LANGUAGE_LEN: usize = 16;

pub(super) struct ElevenLabsSpeech;

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn is_plain(text: &str, max: usize) -> bool {
    !text.is_empty()
        && text.len() <= max
        && text
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

fn voice_id(voice: &Value) -> Result<String, UpstreamError> {
    let name = match voice {
        Value::String(name) => name.as_str(),
        Value::Object(fields) => VOICE_KEYS
            .iter()
            .find_map(|key| {
                fields
                    .get(*key)?
                    .as_str()
                    .filter(|name| !name.trim().is_empty())
            })
            .ok_or_else(unsupported)?,
        _ => return Err(unsupported()),
    };
    let name = name.trim();
    let id = VOICES
        .iter()
        .find(|(openai, _)| openai.eq_ignore_ascii_case(name))
        .map_or(name, |(_, id)| *id);
    if !is_plain(id, MAX_ID_LEN) {
        return Err(unsupported());
    }
    Ok(id.to_owned())
}

fn output_format(format: &str) -> Result<String, UpstreamError> {
    if let Some((_, vendor)) = FORMATS.iter().find(|(openai, _)| *openai == format) {
        return Ok((*vendor).to_owned());
    }
    let mut parts = format.split('_');
    let codec = parts.next().unwrap_or_default();
    let numbers: Vec<&str> = parts.collect();
    let vendor = CODECS.contains(&codec)
        && (1..=2).contains(&numbers.len())
        && numbers
            .iter()
            .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()));
    if !vendor {
        return Err(unsupported());
    }
    Ok(format.to_owned())
}

fn forwarded_is_valid(name: &str, value: &Value) -> bool {
    match name {
        "voice_settings" => value.is_object(),
        "seed" => value.is_u64(),
        "language_code" => value
            .as_str()
            .is_some_and(|code| is_plain(code, MAX_LANGUAGE_LEN)),
        "apply_text_normalization" => value
            .as_str()
            .is_some_and(|mode| NORMALIZATION.contains(&mode)),
        _ => value.is_string(),
    }
}

fn checked(request: &Value) -> Result<audio::SpeechRequest, UpstreamError> {
    let request: audio::SpeechRequest =
        serde_json::from_value(request.clone()).map_err(|_| unsupported())?;
    let unsupported_field = request.instructions.is_some()
        || request
            .stream_format
            .as_deref()
            .is_some_and(|format| format != "audio")
        || request.extra.iter().any(|(name, value)| {
            !FORWARDED.contains(&name.as_str()) || !forwarded_is_valid(name, value)
        });
    if unsupported_field {
        return Err(unsupported());
    }
    Ok(request)
}

impl ServiceImpl for ElevenLabsSpeech {
    fn service(&self) -> SpecService {
        SpecService::AudioSpeech
    }

    fn accepted_extra(&self) -> &'static [&'static str] {
        &FORWARDED
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn target(&self, request: &Value) -> Result<ServiceTarget, UpstreamError> {
        let request = checked(request)?;
        let query = match request.response_format.as_deref() {
            Some(format) => vec![("output_format".to_owned(), output_format(format)?)],
            None => Vec::new(),
        };
        Ok(ServiceTarget {
            segments: vec![voice_id(&request.voice)?],
            query,
        })
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request = checked(&request)?;
        let mut extra = request.extra;
        if let Some(speed) = request.speed {
            if !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
                return Err(unsupported());
            }
            let mut settings = match extra.remove("voice_settings") {
                None => Map::new(),
                Some(Value::Object(settings)) => settings,
                Some(_) => return Err(unsupported()),
            };
            if settings.contains_key("speed") {
                return Err(unsupported());
            }
            settings.insert("speed".to_owned(), json!(speed));
            extra.insert("voice_settings".to_owned(), Value::Object(settings));
        }
        let mut wire = Map::from_iter([
            ("text".to_owned(), Value::String(request.input)),
            ("model_id".to_owned(), Value::String(request.model)),
        ]);
        wire.extend(extra);
        Ok(Value::Object(wire))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        if wire.is_empty() {
            return Err(malformed());
        }
        Ok(wire)
    }
}
