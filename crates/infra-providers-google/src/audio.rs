//! Vertex AI speech (user ruling 2026-12-04), per the reference
//! `litellm/llms/vertex_ai/{text_to_speech,audio_transcription}/transformation.py`:
//! - text to speech through Cloud Text-to-Speech, `POST
//!   https://texttospeech.googleapis.com/v1/text:synthesize`, billed by the input characters;
//! - transcription through Cloud Speech-to-Text v2, `POST
//!   https://{location}-speech.googleapis.com/v2/projects/{project}/locations/{location}/recognizers/_:recognize`
//!   (`speech.googleapis.com` for `global`), billed by the seconds Speech-to-Text reports as
//!   billed.
//!
//! - Gemini TTS (a model naming both `gemini` and `tts`, the reference's `is_gemini_tts_model`)
//!   through Cloud Text-to-Speech of the deployment's location (`texttospeech.googleapis.com` for
//!   `global`, else `{us|eu|northamerica-northeast1}-texttospeech.googleapis.com`, the reference's
//!   `_GEMINI_CLOUD_TTS_LOCATIONS`), with `voice.modelName`, a Gemini voice (`Kore` by default)
//!   and the instructions as `input.prompt`, in mp3, opus, alaw or mulaw. It is billed by the
//!   token: the input text and prompt at the gateway's estimate, and `ceil(seconds * 25)` audio
//!   tokens of the audio returned (the reference's `transform_text_to_speech_response`).
//!
//! Both carry the deployment's Google access token (service account or host identity, scope
//! cloud-platform) and its project as `x-goog-user-project`. A model without a catalog price for
//! the unit is refused at admission (`price_missing`).

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use http::{HeaderValue, Method};
use litellm_domain::money::Quantity;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_infra_providers_core::form::{bcp47_language, read_parts};
use litellm_ports::provider::{
    AudioProvider, Call, CallResult, DeploymentView, Outcome, UnaryResult, Upload, UpstreamError,
    upstream_model_of,
};
use litellm_protocol::{Extra, audio};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::vertex::{
    VertexAdapter, is_google_endpoint, is_region_token, project_location, project_of,
};
use crate::{
    Attempt, JSON, MAX_RESPONSE_BYTES, endpoint, malformed, refused, set_names, unexpressible,
};

const TTS_HOST: &str = "texttospeech.googleapis.com";
const SYNTHESIZE_PATH: &str = "/v1/text:synthesize";
const SPEECH_GLOBAL_HOST: &str = "speech.googleapis.com";
const SPEECH_REGIONAL_SUFFIX: &str = "-speech.googleapis.com";
const GLOBAL: &str = "global";
const USER_PROJECT: &str = "x-goog-user-project";
/// The catalog's Cloud Text-to-Speech model (`vertex_ai/chirp`, priced per character).
const SPEECH_MODEL: &str = "chirp";
/// The catalog's Speech-to-Text v2 models (`vertex_ai/chirp_2`, `vertex_ai/chirp_3`).
const TRANSCRIPTION_PREFIX: &str = "chirp_";
const DEFAULT_LANGUAGE: &str = "en-US";
const DEFAULT_VOICE: &str = "en-US-Studio-O";
const DEFAULT_ENCODING: &str = "LINEAR16";
const DEFAULT_SPEAKING_RATE: f64 = 1.0;
const MIN_SPEAKING_RATE: f64 = 0.25;
const MAX_SPEAKING_RATE: f64 = 4.0;
const SSML_OPEN: &str = "<speak>";
/// The reference's mapping of the OpenAI voices to Cloud Text-to-Speech voices.
const VOICES: [(&str, &str); 6] = [
    ("alloy", "en-US-Studio-O"),
    ("echo", "en-US-Studio-M"),
    ("fable", "en-GB-Studio-B"),
    ("onyx", "en-US-Wavenet-D"),
    ("nova", "en-US-Studio-O"),
    ("shimmer", "en-US-Wavenet-F"),
];
/// The reference's mapping of the OpenAI response formats to Cloud Text-to-Speech encodings
/// (`aac` is served as MP3, Google has no AAC encoding).
const ENCODINGS: [(&str, &str); 6] = [
    ("mp3", "MP3"),
    ("opus", "OGG_OPUS"),
    ("aac", "MP3"),
    ("flac", "FLAC"),
    ("wav", "LINEAR16"),
    ("pcm", "LINEAR16"),
];
const MAX_VOICE_TOKEN_BYTES: usize = 64;
const SPEECH_SUPPORTED: [&str; 5] = ["model", "input", "voice", "response_format", "speed"];
const TRANSCRIPTION_SUPPORTED: [&str; 3] = ["model", "language", "response_format"];
const FILE_FIELD: &str = "file";
const AUTO_LANGUAGE: &str = "auto";
const JSON_FORMAT: &str = "json";
/// Speech-to-Text takes inline audio up to 10 MB in one recognize request (quotas page, checked
/// 2026-12-04, doc, not recorded); a larger file is refused before anything is sent.
const MAX_INLINE_AUDIO_BYTES: usize = 10 * 1024 * 1024;
const TTS_REGIONAL_SUFFIX: &str = "-texttospeech.googleapis.com";
/// The Cloud Text-to-Speech location serving Gemini TTS for each Vertex AI location (reference
/// `_GEMINI_CLOUD_TTS_LOCATIONS`); `global` uses the global host.
const GEMINI_TTS_LOCATIONS: [(&str, &str); 15] = [
    ("us", "us"),
    ("us-central1", "us"),
    ("us-east1", "us"),
    ("us-east4", "us"),
    ("us-east5", "us"),
    ("us-south1", "us"),
    ("us-west1", "us"),
    ("us-west4", "us"),
    ("eu", "eu"),
    ("europe-central2", "eu"),
    ("europe-north1", "eu"),
    ("europe-southwest1", "eu"),
    ("europe-west1", "eu"),
    ("europe-west4", "eu"),
    ("northamerica-northeast1", "northamerica-northeast1"),
];
const GEMINI_TTS_HOST_LOCATIONS: [&str; 3] = ["us", "eu", "northamerica-northeast1"];
const GEMINI_MARK: &str = "gemini";
const TTS_MARK: &str = "tts";
const DEFAULT_GEMINI_VOICE: &str = "Kore";
/// The reference's `OPENAI_TO_GEMINI_TTS_VOICES`.
const GEMINI_VOICES: [(&str, &str); 12] = [
    ("alloy", "Kore"),
    ("ash", "Iapetus"),
    ("ballad", "Algieba"),
    ("cedar", "Achird"),
    ("coral", "Sulafat"),
    ("echo", "Charon"),
    ("fable", "Umbriel"),
    ("marin", "Despina"),
    ("onyx", "Orus"),
    ("sage", "Vindemiatrix"),
    ("shimmer", "Achernar"),
    ("verse", "Puck"),
];
/// The reference's `GEMINI_FORMAT_MAPPINGS`: the encodings Cloud Text-to-Speech serves Gemini
/// TTS in.
const GEMINI_ENCODINGS: [(&str, &str); 4] = [
    ("mp3", "MP3"),
    ("opus", "OGG_OPUS"),
    ("alaw", "ALAW"),
    ("mulaw", "MULAW"),
];
const GEMINI_SPEECH_SUPPORTED: [&str; 6] = [
    "model",
    "input",
    "voice",
    "response_format",
    "speed",
    "instructions",
];
const GEMINI_VOICE_FIELDS: [&str; 3] = ["languageCode", "name", "voiceName"];
/// Audio tokens per second of Gemini TTS audio (reference `math.ceil(duration * 25)`).
const AUDIO_TOKENS_PER_SECOND: u64 = 25;
/// Cloud Text-to-Speech takes at most 4,000 bytes of Gemini TTS text and as many of prompt (Gemini
/// TTS page, doc, not recorded); more is refused before anything is sent.
const MAX_GEMINI_TTS_FIELD_BYTES: usize = 4000;
/// The longest audio Gemini TTS returns for one request (Gemini TTS page, about 655 seconds, doc,
/// not recorded): the admission bound of its audio tokens.
const MAX_GEMINI_TTS_AUDIO_SECONDS: u64 = 655;
/// The audio tokens of the longest Gemini TTS audio.
const MAX_GEMINI_TTS_AUDIO_TOKENS: u64 = MAX_GEMINI_TTS_AUDIO_SECONDS * AUDIO_TOKENS_PER_SECOND;
/// The sample rate of headerless A-law and mu-law audio (reference default 24 kHz).
const DEFAULT_SAMPLE_RATE: u64 = 24_000;
/// MP3 bytes per second at Cloud Text-to-Speech's 32 kbps (reference `len(audio) / 4000`).
const MP3_BYTES_PER_SECOND: u64 = 4000;
/// The granule rate of an Ogg Opus stream.
const OPUS_GRANULE_RATE: u64 = 48_000;

pub(crate) fn serves_speech(model: &str) -> bool {
    model == SPEECH_MODEL || serves_gemini_speech(model)
}

/// A Gemini TTS model (reference `is_gemini_tts_model`).
pub(crate) fn serves_gemini_speech(model: &str) -> bool {
    let model = model.to_ascii_lowercase();
    model.contains(GEMINI_MARK) && model.contains(TTS_MARK)
}

pub(crate) fn serves_transcription(model: &str) -> bool {
    model.starts_with(TRANSCRIPTION_PREFIX)
}

/// Whether `base` is a Cloud Text-to-Speech or Speech-to-Text endpoint of Google: `https` on
/// `texttospeech.googleapis.com`, a Gemini TTS regional
/// `{us|eu|northamerica-northeast1}-texttospeech.googleapis.com`, `speech.googleapis.com` or a
/// regional `{location}-speech.googleapis.com`. These hosts may receive the Vertex AI access token.
pub fn is_speech_endpoint(base: &Url) -> bool {
    if base.scheme() != "https" || base.port().is_some() || !base.username().is_empty() {
        return false;
    }
    let Some(host) = base.host_str() else {
        return false;
    };
    host == TTS_HOST
        || host
            .strip_suffix(TTS_REGIONAL_SUFFIX)
            .is_some_and(|location| GEMINI_TTS_HOST_LOCATIONS.contains(&location))
        || host == SPEECH_GLOBAL_HOST
        || host
            .strip_suffix(SPEECH_REGIONAL_SUFFIX)
            .is_some_and(is_region_token)
}

fn bad_request() -> UpstreamError {
    refused(UpstreamErrorClass::BadRequest)
}

fn google_base(host: &str) -> Result<Url, UpstreamError> {
    Url::parse(&format!("https://{host}")).map_err(|_| crate::misconfigured("vertex_speech_host"))
}

/// The synthesize endpoint: Cloud Text-to-Speech's own host for a Vertex AI endpoint, else the
/// deployment's base URL (a speech host itself, or an endpoint the platform overrode).
pub fn synthesize_url(base: &Url) -> Result<Url, UpstreamError> {
    let root = if is_google_endpoint(base) {
        google_base(TTS_HOST)?
    } else {
        base.clone()
    };
    Ok(endpoint(&root, SYNTHESIZE_PATH, None))
}

/// The recognize endpoint of the deployment's project and location: Speech-to-Text's host of
/// that location for a Vertex AI endpoint, else the deployment's base URL.
pub fn recognize_url(d: &DeploymentView<'_>) -> Result<Url, UpstreamError> {
    let (project, location) = project_location(d)?;
    let root = if is_google_endpoint(d.base_url) {
        if location == GLOBAL {
            google_base(SPEECH_GLOBAL_HOST)?
        } else {
            google_base(&format!("{location}{SPEECH_REGIONAL_SUFFIX}"))?
        }
    } else {
        d.base_url.clone()
    };
    Ok(endpoint(
        &root,
        &format!("/v2/projects/{project}/locations/{location}/recognizers/_:recognize"),
        None,
    ))
}

fn user_project(project: &str) -> Result<[(&'static str, HeaderValue); 1], UpstreamError> {
    let value =
        HeaderValue::from_str(project).map_err(|_| crate::misconfigured("vertex_project"))?;
    Ok([(USER_PROJECT, value)])
}

fn voice_token(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_VOICE_TOKEN_BYTES
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// `en-US` of `en-US-Studio-O`: the first two parts of a voice name, else the default language.
fn language_of(voice: &str) -> String {
    let mut parts = voice.split('-');
    match (parts.next(), parts.next()) {
        (Some(language), Some(region)) => format!("{language}-{region}"),
        _ => DEFAULT_LANGUAGE.to_owned(),
    }
}

/// The `voice` of a synthesize request: an OpenAI voice is mapped, any other name is a Cloud
/// Text-to-Speech voice, and an object carries `languageCode` and an optional `name` (no other
/// field, so a client cannot select a custom or cloned voice under the deployment's account).
fn voice_of(voice: &Value) -> Result<Value, UpstreamError> {
    match voice {
        Value::Null => Ok(json!({"languageCode": DEFAULT_LANGUAGE, "name": DEFAULT_VOICE})),
        Value::String(name) => {
            let mapped = VOICES
                .iter()
                .find(|(openai, _)| openai == name)
                .map_or(name.as_str(), |(_, google)| google);
            if !voice_token(mapped) {
                return Err(bad_request());
            }
            Ok(json!({"languageCode": language_of(mapped), "name": mapped}))
        }
        Value::Object(fields) => {
            if fields
                .keys()
                .any(|key| !matches!(key.as_str(), "languageCode" | "name"))
            {
                return Err(bad_request());
            }
            let text = |key: &str| match fields.get(key) {
                None => Ok(None),
                Some(Value::String(value)) if voice_token(value) => Ok(Some(value.as_str())),
                Some(_) => Err(bad_request()),
            };
            let language = text("languageCode")?.ok_or_else(bad_request)?;
            let mut out = Map::new();
            out.insert("languageCode".to_owned(), json!(language));
            if let Some(name) = text("name")? {
                out.insert("name".to_owned(), json!(name));
            }
            Ok(Value::Object(out))
        }
        _ => Err(bad_request()),
    }
}

fn encoding_of(format: Option<&str>) -> Result<&'static str, UpstreamError> {
    match format {
        None => Ok(DEFAULT_ENCODING),
        Some(format) => ENCODINGS
            .iter()
            .find(|(openai, _)| *openai == format)
            .map(|(_, google)| *google)
            .ok_or_else(bad_request),
    }
}

fn speaking_rate(speed: Option<f64>) -> Result<f64, UpstreamError> {
    match speed {
        None => Ok(DEFAULT_SPEAKING_RATE),
        Some(speed) if (MIN_SPEAKING_RATE..=MAX_SPEAKING_RATE).contains(&speed) => Ok(speed),
        Some(_) => Err(bad_request()),
    }
}

fn speech_params(request: &audio::SpeechRequest) -> Vec<String> {
    set_names(
        &[
            ("instructions", request.instructions.is_some()),
            ("speed", request.speed.is_some()),
        ],
        request.extra.keys(),
    )
}

/// The synthesize body: text, or SSML when the input holds `<speak>` (the reference's test).
pub fn synthesize_body(request: &audio::SpeechRequest) -> Result<Value, UpstreamError> {
    if !matches!(request.stream_format.as_deref(), None | Some("audio")) {
        return Err(bad_request());
    }
    if request.input.is_empty() {
        return Err(bad_request());
    }
    let input = if request.input.contains(SSML_OPEN) {
        json!({"ssml": request.input})
    } else {
        json!({"text": request.input})
    };
    Ok(json!({
        "input": input,
        "voice": voice_of(&request.voice)?,
        "audioConfig": {
            "audioEncoding": encoding_of(request.response_format.as_deref())?,
            "speakingRate": speaking_rate(request.speed)?
        }
    }))
}

#[derive(Deserialize)]
struct Synthesized {
    #[serde(rename = "audioContent")]
    audio_content: Option<String>,
}

/// The audio of a synthesize answer: its base64 `audioContent`, which must be there and decode.
pub fn synthesized_audio(bytes: &[u8]) -> Result<Bytes, UpstreamError> {
    let answer: Synthesized = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let encoded = answer
        .audio_content
        .filter(|content| !content.is_empty())
        .ok_or_else(malformed)?;
    let audio = STANDARD.decode(encoded).map_err(|_| malformed())?;
    if audio.is_empty() {
        return Err(malformed());
    }
    Ok(Bytes::from(audio))
}

/// The characters a speech request is billed for: the input as sent, also the admission bound.
fn speech_usage(input: &str) -> Usage {
    let mut usage = Usage {
        requests: 1,
        ..Usage::estimated()
    };
    usage.service.insert(
        ServiceUnit::TtsCharacters,
        Quantity::from_u64(u64::try_from(input.chars().count()).unwrap_or(u64::MAX)),
    );
    usage
}

/// The synthesize endpoint of Gemini TTS: Cloud Text-to-Speech of the deployment's location for
/// a Vertex AI endpoint (a location without a Gemini TTS host is a misconfigured deployment),
/// else the deployment's base URL.
pub fn gemini_synthesize_url(d: &DeploymentView<'_>) -> Result<Url, UpstreamError> {
    let root = if is_google_endpoint(d.base_url) {
        let (_, location) = project_location(d)?;
        if location == GLOBAL {
            google_base(TTS_HOST)?
        } else {
            let host = GEMINI_TTS_LOCATIONS
                .iter()
                .find(|(vertex, _)| *vertex == location)
                .map(|(_, tts)| *tts)
                .ok_or_else(|| crate::misconfigured("gemini_tts_location"))?;
            google_base(&format!("{host}{TTS_REGIONAL_SUFFIX}"))?
        }
    } else {
        d.base_url.clone()
    };
    Ok(endpoint(&root, SYNTHESIZE_PATH, None))
}

/// A Gemini voice: an OpenAI voice is mapped, any other token is a Gemini voice name. A Cloud
/// Text-to-Speech voice (a name with `-`) is refused under `reject` and replaced by the default
/// under `drop`, as the reference does.
fn gemini_voice_name(name: &str, policy: UnsupportedPolicy) -> Result<String, UpstreamError> {
    let lower = name.to_ascii_lowercase();
    let mapped = GEMINI_VOICES
        .iter()
        .find(|(openai, _)| *openai == lower)
        .map_or(name, |(_, gemini)| gemini);
    if !voice_token(mapped) {
        return Err(bad_request());
    }
    match (mapped.contains('-'), policy) {
        (false, _) => Ok(mapped.to_owned()),
        (true, UnsupportedPolicy::Drop) => Ok(DEFAULT_GEMINI_VOICE.to_owned()),
        (true, UnsupportedPolicy::Reject) => Err(bad_request()),
    }
}

/// The `voice` of a Gemini TTS synthesize request: always the deployment's model as `modelName`
/// and one Gemini voice. An object names `languageCode` and `name` (or `voiceName`); another
/// field (a multi-speaker config among them) is refused under `reject` and left out under `drop`.
fn gemini_voice_of(
    model: &str,
    voice: &Value,
    policy: UnsupportedPolicy,
) -> Result<Value, UpstreamError> {
    let (language, name) = match voice {
        Value::Null => (DEFAULT_LANGUAGE.to_owned(), DEFAULT_GEMINI_VOICE.to_owned()),
        Value::String(name) => (
            DEFAULT_LANGUAGE.to_owned(),
            gemini_voice_name(name, policy)?,
        ),
        Value::Object(fields) => {
            let unknown = fields
                .keys()
                .any(|key| !GEMINI_VOICE_FIELDS.contains(&key.as_str()));
            if unknown && policy == UnsupportedPolicy::Reject {
                return Err(bad_request());
            }
            let text = |key: &str| match fields.get(key) {
                None => Ok(None),
                Some(Value::String(value)) if voice_token(value) => Ok(Some(value.as_str())),
                Some(_) => Err(bad_request()),
            };
            let language = text("languageCode")?.unwrap_or(DEFAULT_LANGUAGE).to_owned();
            let name = match text("name")?.or(text("voiceName")?) {
                Some(name) => gemini_voice_name(name, policy)?,
                None => DEFAULT_GEMINI_VOICE.to_owned(),
            };
            (language, name)
        }
        _ => return Err(bad_request()),
    };
    Ok(json!({"languageCode": language, "modelName": model, "name": name}))
}

/// The Cloud Text-to-Speech encoding of a Gemini TTS `response_format`; `LINEAR16` when none is
/// named (the reference's default).
pub fn gemini_encoding_of(format: Option<&str>) -> Result<&'static str, UpstreamError> {
    match format {
        None => Ok(DEFAULT_ENCODING),
        Some(format) => GEMINI_ENCODINGS
            .iter()
            .find(|(openai, _)| *openai == format)
            .map(|(_, google)| *google)
            .ok_or_else(bad_request),
    }
}

/// The Gemini TTS synthesize body: the input as text (never read as SSML), the instructions as
/// `prompt`, the voice and the audio config.
pub fn gemini_synthesize_body(
    model: &str,
    request: &audio::SpeechRequest,
    policy: UnsupportedPolicy,
) -> Result<Value, UpstreamError> {
    if !matches!(request.stream_format.as_deref(), None | Some("audio")) {
        return Err(bad_request());
    }
    let prompt = request.instructions.as_deref().unwrap_or_default();
    if request.input.is_empty()
        || request.input.len() > MAX_GEMINI_TTS_FIELD_BYTES
        || prompt.len() > MAX_GEMINI_TTS_FIELD_BYTES
    {
        return Err(bad_request());
    }
    let mut input = Map::new();
    input.insert("text".to_owned(), json!(request.input));
    if !prompt.is_empty() {
        input.insert("prompt".to_owned(), json!(prompt));
    }
    Ok(json!({
        "input": input,
        "voice": gemini_voice_of(model, &request.voice, policy)?,
        "audioConfig": {
            "audioEncoding": gemini_encoding_of(request.response_format.as_deref())?,
            "speakingRate": speaking_rate(request.speed)?
        }
    }))
}

fn find(data: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    data.get(from..)?
        .windows(needle.len())
        .position(|window| window == needle)
        .and_then(|at| at.checked_add(from))
}

fn le_bytes<const N: usize>(data: &[u8], at: usize) -> Option<[u8; N]> {
    data.get(at..at.checked_add(N)?)?.try_into().ok()
}

/// `(samples, rate)` of a WAVE file: the `data` chunk size and the `fmt ` byte rate.
fn wave_length(audio: &[u8]) -> Option<(u64, u64)> {
    let format = find(audio, b"fmt ", 12)?;
    let data = find(audio, b"data", 12)?;
    let rate = u64::from(u32::from_le_bytes(le_bytes(
        audio,
        format.checked_add(16)?,
    )?));
    let size = u64::from(u32::from_le_bytes(le_bytes(audio, data.checked_add(4)?)?));
    let room = u64::try_from(audio.len().checked_sub(data.checked_add(8)?)?).ok()?;
    (rate > 0 && size <= room).then_some((size, rate))
}

/// `(granules, rate)` of an Ogg Opus stream: the last page's granule position less the pre-skip.
fn opus_length(audio: &[u8]) -> Option<(u64, u64)> {
    let head = find(audio, b"OpusHead", 0)?;
    let last = audio.windows(4).rposition(|window| window == b"OggS")?;
    let pre_skip = u64::from(u16::from_le_bytes(le_bytes(audio, head.checked_add(10)?)?));
    let granule = u64::from_le_bytes(le_bytes(audio, last.checked_add(6)?)?);
    (granule != u64::MAX && pre_skip <= granule).then(|| (granule - pre_skip, OPUS_GRANULE_RATE))
}

fn is_mp3(audio: &[u8]) -> bool {
    audio.starts_with(b"ID3")
        || matches!(audio, [first, second, ..] if *first == 0xFF && second & 0xE0 == 0xE0)
}

/// The audio tokens of Gemini TTS audio in `encoding`, `ceil(seconds * 25)`, by the reference's
/// measure (`_fallback_gemini_tts_audio_duration`): the WAVE header, headerless A-law and mu-law
/// at 24 kHz, MP3 at 4,000 bytes a second, and the Ogg Opus granule position. `None` when the
/// audio cannot be measured.
pub fn gemini_audio_tokens(audio: &[u8], encoding: &str) -> Option<u64> {
    let wave = audio.starts_with(b"RIFF") && audio.get(8..12) == Some(b"WAVE".as_slice());
    let bytes = u64::try_from(audio.len()).ok()?;
    let (amount, rate) = match encoding {
        "LINEAR16" | "ALAW" | "MULAW" if wave => wave_length(audio)?,
        "ALAW" | "MULAW" => (bytes, DEFAULT_SAMPLE_RATE),
        "MP3" if is_mp3(audio) => (bytes, MP3_BYTES_PER_SECOND),
        "OGG_OPUS" if audio.starts_with(b"OggS") => opus_length(audio)?,
        _ => return None,
    };
    amount
        .checked_mul(AUDIO_TOKENS_PER_SECOND)
        .map(|scaled| scaled.div_ceil(rate))
}

/// The input tokens of a Gemini TTS request at their upper bound: the UTF-8 bytes of the text and
/// of the prompt with the byte that joins them (no token is shorter than one byte). Cloud
/// Text-to-Speech reports no token count, so this is both the admission bound and the input the
/// call settles on.
fn gemini_input_tokens(request: &audio::SpeechRequest) -> u64 {
    let prompt = request.instructions.as_deref().unwrap_or_default();
    let joined = if prompt.is_empty() {
        0
    } else {
        prompt.len() + 1
    };
    u64::try_from(request.input.len().saturating_add(joined)).unwrap_or(u64::MAX)
}

/// The usage a Gemini TTS answer settles on. Cloud Text-to-Speech reports no usage: the input
/// settles at its bound, the audio at the tokens measured from the audio returned, and audio that
/// cannot be measured, or measures longer than the bound, at the bound. It never settles above
/// the reservation and never at zero audio tokens.
fn gemini_speech_usage(request: &audio::SpeechRequest, audio_tokens: Option<u64>) -> Usage {
    let audio_out = match audio_tokens {
        Some(measured) if measured <= MAX_GEMINI_TTS_AUDIO_TOKENS => measured,
        Some(measured) => {
            tracing::warn!(measured, "gemini_tts_audio_over_the_bound_settles_at_bound");
            MAX_GEMINI_TTS_AUDIO_TOKENS
        }
        None => {
            tracing::warn!("gemini_tts_audio_unmeasured_settles_at_bound");
            MAX_GEMINI_TTS_AUDIO_TOKENS
        }
    };
    Usage {
        requests: 1,
        input_uncached: gemini_input_tokens(request),
        audio_out,
        ..Usage::estimated()
    }
}

/// The admission bound units of a Gemini TTS call: the input tokens at their byte bound and the
/// audio tokens of the longest audio Gemini TTS returns.
pub(crate) fn gemini_speech_bound(request: &audio::SpeechRequest) -> Usage {
    Usage {
        requests: 1,
        input_uncached: gemini_input_tokens(request),
        audio_out: MAX_GEMINI_TTS_AUDIO_TOKENS,
        ..Usage::estimated()
    }
}

fn transcription_params(fields: &audio::TranscriptionRequest) -> Vec<String> {
    set_names(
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
    )
}

/// The answer is always JSON. Another `response_format` is refused under `reject` and ignored
/// under `drop`, as the reference drops it.
fn check_format(format: Option<&str>, policy: UnsupportedPolicy) -> Result<(), UpstreamError> {
    match (format, policy) {
        (None | Some(JSON_FORMAT), _) | (Some(_), UnsupportedPolicy::Drop) => Ok(()),
        (Some(_), UnsupportedPolicy::Reject) => Err(bad_request()),
    }
}

/// The recognize body: the model, the language (`auto` when the client names none), automatic
/// punctuation and decoding, and the audio inline.
pub fn recognize_body(model: &str, language: Option<&str>, audio: &[u8]) -> Value {
    let language = language
        .filter(|language| !language.is_empty())
        .map_or_else(|| AUTO_LANGUAGE.to_owned(), bcp47_language);
    json!({
        "config": {
            "model": model,
            "languageCodes": [language],
            "features": {"enableAutomaticPunctuation": true},
            "autoDecodingConfig": {}
        },
        "content": STANDARD.encode(audio)
    })
}

#[derive(Deserialize)]
struct Recognized {
    #[serde(default)]
    results: Vec<Recognition>,
    metadata: Option<RecognitionMetadata>,
}

#[derive(Deserialize)]
struct Recognition {
    #[serde(default)]
    alternatives: Vec<Alternative>,
    #[serde(rename = "languageCode")]
    language_code: Option<String>,
}

#[derive(Deserialize)]
struct Alternative {
    transcript: Option<String>,
}

#[derive(Deserialize)]
struct RecognitionMetadata {
    #[serde(rename = "totalBilledDuration")]
    total_billed_duration: Option<String>,
}

/// A protobuf JSON duration (`12s`, `3.500s`) as seconds; any other shape is unreadable.
fn billed_seconds(duration: &str) -> Result<(Quantity, f64), UpstreamError> {
    let digits = duration.strip_suffix('s').ok_or_else(malformed)?;
    let (whole, fraction) = digits.split_once('.').unwrap_or((digits, "0"));
    let plain = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
    if !plain(whole) || !plain(fraction) {
        return Err(malformed());
    }
    let quantity: Quantity =
        serde_json::from_value(Value::String(digits.to_owned())).map_err(|_| malformed())?;
    let seconds: f64 = digits.parse().map_err(|_| malformed())?;
    Ok((quantity, seconds))
}

/// The transcript of a recognize answer and its usage: the first alternative of every result
/// joined by spaces, the first language the results name, and the billed seconds. An answer
/// without a billed duration settles on the seconds the audio bounds (the endpoint's estimate);
/// a billed duration that cannot be read fails the answer.
pub fn transcription(bytes: &[u8]) -> Result<(audio::TranscriptionResponse, Usage), UpstreamError> {
    let answer: Recognized = serde_json::from_slice(bytes).map_err(|_| malformed())?;
    let text = answer
        .results
        .iter()
        .filter_map(|result| result.alternatives.first())
        .filter_map(|alternative| alternative.transcript.as_deref())
        .filter(|transcript| !transcript.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let language = answer
        .results
        .iter()
        .find_map(|result| result.language_code.clone().filter(|code| !code.is_empty()));
    let billed = answer
        .metadata
        .and_then(|metadata| metadata.total_billed_duration)
        .map(|duration| billed_seconds(&duration))
        .transpose()?;
    let mut extra = Extra::new();
    extra.insert("task".to_owned(), json!("transcribe"));
    if let Some(language) = language {
        extra.insert("language".to_owned(), json!(language));
    }
    let usage = match billed {
        Some((quantity, _)) => {
            let mut usage = Usage {
                requests: 1,
                usage_source: UsageSource::Upstream,
                ..Usage::default()
            };
            usage.service.insert(ServiceUnit::AudioInSeconds, quantity);
            usage
        }
        None => Usage::estimated(),
    };
    let response = audio::TranscriptionResponse {
        text,
        usage: None,
        duration: billed.map(|(_, seconds)| seconds),
        words: None,
        segments: None,
        extra,
    };
    Ok((response, usage))
}

impl VertexAdapter {
    async fn speech_call(
        &self,
        call: Call<'_, audio::SpeechRequest>,
    ) -> Result<(Bytes, Usage), UpstreamError> {
        let d = call.deployment;
        self.pinned(d.base_url)?;
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        if serves_gemini_speech(&model) {
            return self.gemini_speech_call(call, &model).await;
        }
        let attempt = Attempt::of(&call);
        let request = call.request;
        crate::check_params(&SPEECH_SUPPORTED, &speech_params(&request), d)?;
        let project = project_of(d)?;
        let body = serde_json::to_vec(&synthesize_body(&request)?)
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let url = synthesize_url(d.base_url)?;
        let out = self.sender.request_with(
            &attempt,
            Method::POST,
            &url,
            Bytes::from(body),
            Some(JSON),
            JSON,
            &user_project(project)?,
        )?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        Ok((synthesized_audio(&bytes)?, speech_usage(&request.input)))
    }

    /// Gemini TTS through Cloud Text-to-Speech. A 404 there is the request's fault (an unknown
    /// voice or model for the location), as the reference maps it to 400.
    async fn gemini_speech_call(
        &self,
        call: Call<'_, audio::SpeechRequest>,
        model: &str,
    ) -> Result<(Bytes, Usage), UpstreamError> {
        let d = call.deployment;
        let attempt = Attempt::of(&call);
        let request = call.request;
        let policy = d.row.params.unsupported_params;
        crate::check_params(&GEMINI_SPEECH_SUPPORTED, &speech_params(&request), d)?;
        let project = project_of(d)?;
        let encoding = gemini_encoding_of(request.response_format.as_deref())?;
        let body = serde_json::to_vec(&gemini_synthesize_body(model, &request, policy)?)
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let url = gemini_synthesize_url(d)?;
        let out = self.sender.request_with(
            &attempt,
            Method::POST,
            &url,
            Bytes::from(body),
            Some(JSON),
            JSON,
            &user_project(project)?,
        )?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await
            .map_err(|error| match error.status {
                Some(404) => UpstreamError {
                    class: UpstreamErrorClass::BadRequest,
                    ..error
                },
                _ => error,
            })?;
        let audio = synthesized_audio(&bytes)?;
        let usage = gemini_speech_usage(&request, gemini_audio_tokens(&audio, encoding));
        Ok((audio, usage))
    }

    async fn transcription_call(
        &self,
        call: Call<'_, Upload<audio::TranscriptionRequest>>,
    ) -> Result<(audio::TranscriptionResponse, Usage), UpstreamError> {
        let d = call.deployment;
        self.pinned(d.base_url)?;
        let attempt = Attempt::of(&call);
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let Upload { fields, files } = call.request;
        if fields.stream == Some(true) {
            return Err(unexpressible("vertex_transcription_stream"));
        }
        crate::check_params(&TRANSCRIPTION_SUPPORTED, &transcription_params(&fields), d)?;
        check_format(
            fields.response_format.as_deref(),
            d.row.params.unsupported_params,
        )?;
        let (project, _) = project_location(d)?;
        let url = recognize_url(d)?;
        let mut parts = read_parts(files, &[FILE_FIELD], MAX_INLINE_AUDIO_BYTES).await?;
        let audio = match (parts.pop(), parts.is_empty()) {
            (Some(part), true) if !part.data.is_empty() => part.data,
            _ => return Err(bad_request()),
        };
        let body = serde_json::to_vec(&recognize_body(&model, fields.language.as_deref(), &audio))
            .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let out = self.sender.request_with(
            &attempt,
            Method::POST,
            &url,
            Bytes::from(body),
            Some(JSON),
            JSON,
            &user_project(project)?,
        )?;
        let bytes = self
            .sender
            .exchange(out, &attempt, MAX_RESPONSE_BYTES)
            .await?;
        transcription(&bytes)
    }
}

impl AudioProvider for VertexAdapter {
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
        Box::pin(std::future::ready(Err(unexpressible("vertex_translation"))))
    }

    fn speech<'a>(&'a self, call: Call<'a, audio::SpeechRequest>) -> CallResult<'a, Bytes, Bytes> {
        Box::pin(async move {
            let (audio, usage) = self.speech_call(call).await?;
            Ok(Outcome::Complete(audio, usage))
        })
    }
}
