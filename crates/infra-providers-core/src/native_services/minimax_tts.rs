//! MiniMax speech (reference `litellm/llms/minimax/text_to_speech/transformation.py`, read
//! 2026-12-04): `POST {base}/t2a_v2` with `voice_setting` and `audio_setting` objects, answered as
//! JSON whose `data.audio` is the hex of the audio. The reference's `url` output (the audio would
//! have to be fetched from the vendor's link) is not taken: the body always asks for `hex`. The
//! OpenAI voice names map to MiniMax voice ids as the reference maps them; a speed outside 0.5 to
//! 2.0 is clamped to it, as the reference does.

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::audio;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::exchange::{malformed, refused, sent_failure};
use crate::services::ServiceImpl;
use crate::spec::SpecService;

const DEFAULT_VOICE: &str = "male-qn-qingse";
const VOICES: [(&str, &str); 6] = [
    ("alloy", "male-qn-qingse"),
    ("echo", "male-qn-jingying"),
    ("fable", "female-shaonv"),
    ("onyx", "male-qn-badao"),
    ("nova", "female-yujie"),
    ("shimmer", "female-tianmei"),
];
const FORMATS: [&str; 4] = ["mp3", "pcm", "wav", "flac"];
const MIN_SPEED: f64 = 0.5;
const MAX_SPEED: f64 = 2.0;
const VOICE_SETTING: [&str; 2] = ["vol", "pitch"];
const AUDIO_SETTING: [&str; 3] = ["sample_rate", "bitrate", "channel"];
const SUCCESS: i64 = 0;

pub(super) struct MinimaxTts;

#[derive(Deserialize)]
struct Wire {
    data: Option<Data>,
    base_resp: Option<BaseResp>,
    status: Option<i64>,
}

#[derive(Deserialize)]
struct Data {
    audio: Option<String>,
}

#[derive(Deserialize)]
struct BaseResp {
    status_code: i64,
}

fn unsupported() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn voice_id(voice: &Value) -> Result<String, UpstreamError> {
    let name = match voice {
        Value::String(name) => name.as_str(),
        Value::Object(fields) => ["voice_id", "id", "name"]
            .iter()
            .find_map(|key| fields.get(*key).and_then(Value::as_str))
            .ok_or_else(unsupported)?,
        _ => return Err(unsupported()),
    };
    let name = name.trim();
    if name.is_empty() {
        return Ok(DEFAULT_VOICE.to_owned());
    }
    let lower = name.to_lowercase();
    Ok(VOICES
        .iter()
        .find(|(openai, _)| *openai == lower)
        .map_or(name, |(_, minimax)| *minimax)
        .to_owned())
}

fn hex_decode(text: &str) -> Option<Vec<u8>> {
    let (pairs, remainder) = text.as_bytes().as_chunks::<2>();
    if !remainder.is_empty() {
        return None;
    }
    let digit = |byte: u8| char::from(byte).to_digit(16);
    pairs
        .iter()
        .map(|[high, low]| u8::try_from(digit(*high)? * 16 + digit(*low)?).ok())
        .collect()
}

impl ServiceImpl for MinimaxTts {
    fn service(&self) -> SpecService {
        SpecService::AudioSpeech
    }

    fn accepted_extra(&self) -> &'static [&'static str] {
        &["vol", "pitch", "sample_rate", "bitrate", "channel"]
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: audio::SpeechRequest =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        let format = request.response_format.as_deref().unwrap_or("mp3");
        let unsupported_field = request.instructions.is_some()
            || request.stream_format.is_some()
            || !FORMATS.contains(&format)
            || request.extra.iter().any(|(name, value)| {
                !(VOICE_SETTING.contains(&name.as_str()) || AUDIO_SETTING.contains(&name.as_str()))
                    || !value.is_number()
            });
        if unsupported_field {
            return Err(unsupported());
        }
        let speed = request.speed.unwrap_or(1.0);
        if !speed.is_finite() {
            return Err(unsupported());
        }
        let mut voice = Map::from_iter([
            (
                "voice_id".to_owned(),
                Value::String(voice_id(&request.voice)?),
            ),
            ("speed".to_owned(), json!(speed.clamp(MIN_SPEED, MAX_SPEED))),
            ("vol".to_owned(), json!(1.0)),
            ("pitch".to_owned(), json!(0)),
        ]);
        let mut audio_setting = Map::from_iter([
            ("sample_rate".to_owned(), json!(32000)),
            ("bitrate".to_owned(), json!(128_000)),
            ("format".to_owned(), Value::String(format.to_owned())),
            ("channel".to_owned(), json!(1)),
        ]);
        for (name, value) in request.extra {
            if VOICE_SETTING.contains(&name.as_str()) {
                voice.insert(name, value);
            } else {
                audio_setting.insert(name, value);
            }
        }
        Ok(json!({
            "model": request.model,
            "text": request.input,
            "stream": false,
            "output_format": "hex",
            "voice_setting": voice,
            "audio_setting": audio_setting,
        }))
    }

    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let failed = wire.status.is_some_and(|status| status != SUCCESS)
            || wire
                .base_resp
                .is_some_and(|resp| resp.status_code != SUCCESS);
        if failed {
            return Err(sent_failure(UpstreamErrorClass::BadRequest));
        }
        let audio = wire
            .data
            .and_then(|data| data.audio)
            .filter(|audio| !audio.is_empty())
            .ok_or_else(malformed)?;
        hex_decode(&audio).map(Bytes::from).ok_or_else(malformed)
    }
}
