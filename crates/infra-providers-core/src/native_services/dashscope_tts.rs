//! DashScope speech (reference `litellm/llms/dashscope/text_to_speech`, read 2026-12-04). A
//! `qwen-audio-*` model is the SpeechSynthesizer service (`/api/v1/services/audio/tts/
//! SpeechSynthesizer`, formats mp3, wav, opus and pcm, an `instruction` field), every other model
//! the multimodal-generation service (wav only). Both take `{model, input: {text, voice, ...}}`
//! and answer the address of the audio in `output.audio.url`. The engine fetches that address
//! with no credential through the outbound URL policy, and only when it is an https address on
//! `aliyuncs.com` (an `http` one there is read as https, as the reference does); any other address
//! is refused. The synthesis is billed per input character by the catalog, as for other speech.

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::audio;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use super::video_wire::unsupported;
use crate::exchange::{malformed, sent_failure};
use crate::services::ServiceImpl;
use crate::spec::SpecService;

const SYNTHESIZER_MODEL_PREFIX: &str = "qwen-audio-";
const SYNTHESIZER_PATH: &str = "/api/v1/services/audio/tts/SpeechSynthesizer";
const GENERATION_PATH: &str = "/api/v1/services/aigc/multimodal-generation/generation";
const SYNTHESIZER_FORMATS: [&str; 4] = ["mp3", "wav", "opus", "pcm"];
const GENERATION_FORMATS: [&str; 1] = ["wav"];
const ALIYUN_DOMAIN: &str = "aliyuncs.com";

pub(super) struct DashscopeTts;

#[derive(Deserialize)]
struct Wire {
    output: Option<Output>,
}

#[derive(Deserialize)]
struct Output {
    audio: Audio,
}

#[derive(Deserialize)]
struct Audio {
    url: String,
}

fn is_synthesizer(model: &str) -> bool {
    model.starts_with(SYNTHESIZER_MODEL_PREFIX)
}

fn is_aliyun_host(host: &str) -> bool {
    host == ALIYUN_DOMAIN || host.ends_with(&format!(".{ALIYUN_DOMAIN}"))
}

impl ServiceImpl for DashscopeTts {
    fn service(&self) -> SpecService {
        SpecService::AudioSpeech
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn request(&self, request: Value) -> Result<Value, UpstreamError> {
        let request: audio::SpeechRequest =
            serde_json::from_value(request).map_err(|_| unsupported())?;
        let synthesizer = is_synthesizer(&request.model);
        let unsupported_field = request.speed.is_some()
            || request.stream_format.is_some()
            || !request.extra.is_empty()
            || (request.instructions.is_some() && !synthesizer);
        let voice = request.voice.as_str().ok_or_else(unsupported)?;
        if unsupported_field {
            return Err(unsupported());
        }
        let mut input = Map::from_iter([
            ("text".to_owned(), Value::String(request.input.clone())),
            ("voice".to_owned(), Value::String(voice.to_owned())),
        ]);
        if let Some(format) = request.response_format.as_deref() {
            let formats: &[&str] = if synthesizer {
                &SYNTHESIZER_FORMATS
            } else {
                &GENERATION_FORMATS
            };
            if !formats.contains(&format) {
                return Err(unsupported());
            }
            if synthesizer {
                input.insert("format".to_owned(), Value::String(format.to_owned()));
            }
        }
        if let Some(instructions) = request.instructions {
            input.insert("instruction".to_owned(), Value::String(instructions));
        }
        Ok(json!({"model": request.model, "input": input}))
    }

    /// The address of the audio, as text, for the engine to fetch.
    fn response(&self, wire: Bytes) -> Result<Bytes, UpstreamError> {
        let wire: Wire = serde_json::from_slice(&wire).map_err(|_| malformed())?;
        let Some(output) = wire.output else {
            return Err(sent_failure(UpstreamErrorClass::BadRequest));
        };
        let mut url = Url::parse(&output.audio.url).map_err(|_| malformed())?;
        if url.scheme() == "http" && url.host_str().is_some_and(is_aliyun_host) {
            url.set_scheme("https").map_err(|()| malformed())?;
        }
        Ok(Bytes::from(url.to_string()))
    }

    fn absolute_path(&self, _base_path: &str, model: &str) -> Option<String> {
        Some(
            if is_synthesizer(model) {
                SYNTHESIZER_PATH
            } else {
                GENERATION_PATH
            }
            .to_owned(),
        )
    }

    fn fetches_result(&self) -> bool {
        true
    }

    fn result_url_allowed(&self, url: &Url) -> bool {
        url.scheme() == "https"
            && url.username().is_empty()
            && url.password().is_none()
            && url.port().is_none()
            && url.host_str().is_some_and(is_aliyun_host)
    }
}
