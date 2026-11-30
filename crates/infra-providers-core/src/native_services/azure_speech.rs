use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::audio;
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use serde_json::Value;

use crate::exchange::{malformed, refused};
use crate::services::{RawBody, ServiceImpl};
use crate::spec::SpecService;

const VOICES: [(&str, &str); 6] = [
    ("alloy", "en-US-JennyNeural"),
    ("echo", "en-US-GuyNeural"),
    ("fable", "en-GB-RyanNeural"),
    ("onyx", "en-US-DavisNeural"),
    ("nova", "en-US-AmberNeural"),
    ("shimmer", "en-US-AriaNeural"),
];
const FORMATS: [(&str, &str); 4] = [
    ("mp3", "audio-24khz-48kbitrate-mono-mp3"),
    ("opus", "ogg-48khz-16bit-mono-opus"),
    ("wav", "riff-24khz-16bit-mono-pcm"),
    ("pcm", "raw-24khz-16bit-mono-pcm"),
];
const DEFAULT_FORMAT: &str = "audio-24khz-48kbitrate-mono-mp3";
const FORMAT_PREFIXES: [&str; 6] = ["audio-", "riff-", "raw-", "ogg-", "webm-", "amr-"];
const OUTPUT_FORMAT: &str = "x-microsoft-outputformat";
const SSML: &str = "application/ssml+xml";
const MAX_NAME_LEN: usize = 64;
const MIN_RATE: i32 = -50;
const MAX_RATE: i32 = 200;

pub(super) struct AzureSpeech;

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn voice_name(voice: &Value) -> Result<&str, UpstreamError> {
    let Value::String(name) = voice else {
        return Err(unsupported());
    };
    let name = name.trim();
    let name = VOICES
        .iter()
        .find(|(openai, _)| *openai == name)
        .map_or(name, |(_, azure)| *azure);
    let plain = !name.is_empty()
        && name.len() <= MAX_NAME_LEN
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'));
    plain.then_some(name).ok_or_else(unsupported)
}

fn output_format(format: Option<&str>) -> Result<String, UpstreamError> {
    let Some(format) = format else {
        return Ok(DEFAULT_FORMAT.to_owned());
    };
    if let Some((_, azure)) = FORMATS.iter().find(|(openai, _)| *openai == format) {
        return Ok((*azure).to_owned());
    }
    let vendor = FORMAT_PREFIXES
        .iter()
        .any(|prefix| format.starts_with(prefix))
        && format.len() <= MAX_NAME_LEN
        && format
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-');
    vendor.then(|| format.to_owned()).ok_or_else(unsupported)
}

fn rate(speed: Option<f64>) -> Result<i32, UpstreamError> {
    let Some(speed) = speed else {
        return Ok(0);
    };
    let percent = Decimal::try_from(speed)
        .ok()
        .and_then(|speed| {
            ((speed - Decimal::ONE) * Decimal::ONE_HUNDRED)
                .round()
                .to_i32()
        })
        .ok_or_else(unsupported)?;
    (MIN_RATE..=MAX_RATE)
        .contains(&percent)
        .then_some(percent)
        .ok_or_else(unsupported)
}

fn escaped(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

impl ServiceImpl for AzureSpeech {
    fn service(&self) -> SpecService {
        SpecService::AudioSpeech
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        Ok(request)
    }

    fn raw_request(&self, request: &Value) -> Result<Option<RawBody>, UpstreamError> {
        let request: audio::SpeechRequest =
            serde_json::from_value(request.clone()).map_err(|_| unsupported())?;
        let unsupported_field = request.instructions.is_some()
            || request
                .stream_format
                .as_deref()
                .is_some_and(|format| format != "audio")
            || !request.extra.is_empty()
            || request.input.contains("<speak");
        if unsupported_field {
            return Err(unsupported());
        }
        let voice = voice_name(&request.voice)?;
        let format = output_format(request.response_format.as_deref())?;
        let percent = rate(request.speed)?;
        let body = format!(
            "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>\
             <voice name='{voice}'><prosody rate='{percent:+}%'>{}</prosody></voice></speak>",
            escaped(&request.input)
        );
        Ok(Some(RawBody {
            content_type: SSML,
            body: Bytes::from(body),
            headers: vec![(OUTPUT_FORMAT, format)],
        }))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        if wire.is_empty() {
            return Err(malformed());
        }
        Ok(wire)
    }
}
