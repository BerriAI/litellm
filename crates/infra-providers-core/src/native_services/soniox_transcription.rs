//! Soniox asynchronous transcription (reference `litellm/llms/soniox/audio_transcription`, read
//! 2026-12-04). One request is five dependent calls: the audio is streamed to `POST /v1/files`, a
//! job is created at `POST /v1/transcriptions` from the stored file's id, `GET /v1/transcriptions/
//! {id}` is polled until it is `completed`, `GET /v1/transcriptions/{id}/transcript` is read, and
//! the job and the file are deleted. The answer is shaped as the reference does: `text` is the
//! tokens rendered (speaker and language tags, or SRT and WebVTT cues from the token times),
//! `duration` the job's audio duration, `language` the one language every token agrees on, and
//! `words` the tokens with their times for `verbose_json`.
//!
//! Only what the request itself carries is sent. The audio is always the uploaded file, so the
//! reference's `audio_url` and `file_id` options are refused (a file id would name a file of the
//! deployment's account, which other callers share), webhook options are refused (the upstream
//! would call a caller-chosen address under the deployment's account), and so are the polling and
//! cleanup options (the engine's poll window and the cleanup of both objects are fixed). A
//! realtime model (`stt-rt-*`, a websocket on another host) is refused. The audio seconds are
//! priced on the catalog's input and output seconds, both bounded and settled.

use bytes::Bytes;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;
use litellm_protocol::{Extra, audio};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::subtitles::{self, Speaker, Token};
use super::video_wire::unsupported;
use crate::exchange::{malformed, refused, sent_failure};
use crate::services::{JobLocation, PollStep, PollTarget, ServiceImpl};
use crate::spec::SpecService;

const REALTIME_PREFIX: &str = "stt-rt-";
const MAX_MODEL_LEN: usize = 64;
const MAX_LANGUAGE_LEN: usize = 16;
const MAX_ID_LEN: usize = 128;
const FILES: [&str; 2] = ["v1", "files"];
const TRANSCRIPTIONS: [&str; 2] = ["v1", "transcriptions"];
const TRANSCRIPT: &str = "transcript";
const CONTEXT: &str = "context";
const TRANSLATION: &str = "translation";
const LANGUAGE_HINTS: &str = "language_hints";
const CLIENT_REFERENCE_ID: &str = "client_reference_id";
const BOOL_PARAMS: [&str; 3] = [
    "enable_speaker_diarization",
    "enable_language_identification",
    "language_hints_strict",
];
const RESPONSE_FORMATS: [&str; 5] = ["json", "text", "srt", "vtt", "verbose_json"];

pub(super) struct SonioxTranscription;

#[derive(Deserialize)]
struct Resource {
    id: Option<String>,
    status: Option<String>,
    audio_duration_ms: Option<Value>,
}

#[derive(Deserialize)]
struct Document {
    duration_ms: Option<f64>,
    transcript: Value,
}

fn is_plain(text: &str, max: usize, extra: &[u8]) -> bool {
    !text.is_empty()
        && text.len() <= max
        && text
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || extra.contains(&byte))
}

fn is_word(text: &str) -> bool {
    !text.is_empty()
        && text
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

fn valid_id(id: &str) -> bool {
    is_plain(id, MAX_ID_LEN, b"-_")
}

fn id_of(wire: &[u8]) -> Option<String> {
    let resource: Resource = serde_json::from_slice(wire).ok()?;
    resource.id.filter(|id| valid_id(id))
}

fn location(parent: [&str; 2], id: &str) -> JobLocation {
    JobLocation {
        segments: parent
            .iter()
            .map(|segment| (*segment).to_owned())
            .chain([id.to_owned()])
            .collect(),
        query: Vec::new(),
    }
}

fn parse_bool(text: &str) -> Option<bool> {
    match text.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "t" | "true" | "y" | "yes" => Some(true),
        "0" | "off" | "f" | "false" | "n" | "no" => Some(false),
        _ => None,
    }
}

fn all_strings(value: &Value) -> bool {
    value
        .as_array()
        .is_some_and(|items| items.iter().all(Value::is_string))
}

fn string_fields(entry: &Value, names: [&str; 2]) -> bool {
    entry.as_object().is_some_and(|fields| {
        names
            .iter()
            .all(|name| fields.get(*name).is_some_and(Value::is_string))
    })
}

fn all_entries(value: &Value, names: [&str; 2]) -> bool {
    value
        .as_array()
        .is_some_and(|items| items.iter().all(|entry| string_fields(entry, names)))
}

/// The structured form of `context`: `general` entries, `text`, `terms` and `translation_terms`,
/// and nothing else.
fn is_context(value: &Value) -> bool {
    let Some(fields) = value.as_object() else {
        return false;
    };
    fields.iter().all(|(name, field)| match name.as_str() {
        "general" => all_entries(field, ["key", "value"]),
        "text" => field.is_string(),
        "terms" => all_strings(field),
        "translation_terms" => all_entries(field, ["source", "target"]),
        _ => false,
    })
}

fn json_text(text: &str) -> Option<Value> {
    serde_json::from_str(text).ok()
}

/// `language_hints` as a list of codes: a JSON list, or a comma separated list.
fn language_hints(value: &Value) -> Option<Value> {
    match value {
        Value::String(text) if text.trim_start().starts_with('[') => {
            json_text(text).filter(all_strings)
        }
        Value::String(text) => Some(Value::Array(
            text.split(',')
                .map(str::trim)
                .filter(|hint| !hint.is_empty())
                .map(|hint| Value::String(hint.to_owned()))
                .collect(),
        )),
        Value::Array(_) if all_strings(value) => Some(value.clone()),
        _ => None,
    }
}

/// `context` as the structured object, or as plain text when it is not one (as the reference
/// reads a form value that does not parse as the structure).
fn context(value: &Value) -> Option<Value> {
    match value {
        Value::String(text) if text.trim_start().starts_with('{') => Some(
            json_text(text)
                .filter(is_context)
                .unwrap_or_else(|| value.clone()),
        ),
        Value::String(_) => Some(value.clone()),
        Value::Object(_) if is_context(value) => Some(value.clone()),
        _ => None,
    }
}

fn translation(value: &Value) -> Option<Value> {
    match value {
        Value::String(text) => json_text(text).filter(Value::is_object),
        Value::Object(_) => Some(value.clone()),
        _ => None,
    }
}

fn flag(value: &Value) -> Option<Value> {
    match value {
        Value::String(text) => parse_bool(text).map(Value::Bool),
        Value::Bool(_) => Some(value.clone()),
        _ => None,
    }
}

/// `context[field]` or `context[field][][entry]` (and the same for `translation`), the form keys
/// the OpenAI SDK writes for an object in `extra_body`.
fn bracketed(key: &str) -> Option<(&'static str, &str, Option<&str>)> {
    let (param, rest) = [CONTEXT, TRANSLATION]
        .into_iter()
        .find_map(|param| key.strip_prefix(param).map(|rest| (param, rest)))?;
    let (field, rest) = rest.strip_prefix('[')?.split_once(']')?;
    if !is_word(field) {
        return None;
    }
    if rest.is_empty() {
        return Some((param, field, None));
    }
    let entry = rest.strip_prefix("[][")?.strip_suffix(']')?;
    is_word(entry).then_some((param, field, Some(entry)))
}

/// The object a parameter's bracketed form keys write: flat fields stay values, a field written
/// with an entry key becomes a one-element list holding that entry's object.
fn nested(extra: &Extra, param: &str) -> Map<String, Value> {
    let owned: Vec<(&str, Option<&str>, &Value)> = extra
        .iter()
        .filter_map(|(key, value)| {
            let (owner, field, entry) = bracketed(key)?;
            (owner == param).then_some((field, entry, value))
        })
        .collect();
    let mut object = Map::new();
    for (field, entry, value) in &owned {
        match entry {
            None => {
                object.insert((*field).to_owned(), (*value).clone());
            }
            Some(_) => {
                let entries: Map<String, Value> = owned
                    .iter()
                    .filter_map(|(owner, entry, value)| {
                        let entry = (*owner == *field).then_some(*entry).flatten()?;
                        Some((entry.to_owned(), (*value).clone()))
                    })
                    .collect();
                object.insert(
                    (*field).to_owned(),
                    Value::Array(vec![Value::Object(entries)]),
                );
            }
        }
    }
    object
}

/// The form parameters with the bracketed keys of `context` and `translation` nested into
/// objects. A `context` that is not the structured form leaves its keys as they are, which the
/// caller then refuses as unknown.
fn nest(extra: &Extra) -> Map<String, Value> {
    let mut params = Map::new();
    let mut consumed: Vec<&str> = Vec::new();
    for param in [CONTEXT, TRANSLATION] {
        let object = Value::Object(nested(extra, param));
        let keys = extra
            .keys()
            .filter(|key| bracketed(key).is_some_and(|(owner, _, _)| owner == param));
        let kept = object.as_object().is_some_and(|fields| !fields.is_empty())
            && (param != CONTEXT || is_context(&object));
        if kept {
            consumed.extend(keys.map(String::as_str));
            params.insert(param.to_owned(), object);
        }
    }
    for (key, value) in extra {
        if !consumed.contains(&key.as_str()) {
            params.insert(key.clone(), value.clone());
        }
    }
    params
}

fn json_number_ms(value: &Value) -> Result<Option<f64>, UpstreamError> {
    match value {
        Value::Null => Ok(None),
        Value::Number(number) => number
            .as_f64()
            .filter(|ms| ms.is_finite() && *ms >= 0.0)
            .map(Some)
            .ok_or_else(malformed),
        _ => Err(malformed()),
    }
}

fn speaker_of(token: &Value) -> Option<Speaker> {
    match token.get("speaker")? {
        Value::String(label) => Some(Speaker::Label(label.clone())),
        Value::Number(number) => number.as_i64().map(Speaker::Number),
        _ => None,
    }
}

struct Piece {
    token: Token,
    language: Option<String>,
    translated: bool,
}

fn piece(value: &Value) -> Piece {
    let ms = |name: &str| value.get(name).and_then(Value::as_i64);
    Piece {
        token: Token {
            text: value
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            start_ms: ms("start_ms"),
            end_ms: ms("end_ms"),
            speaker: speaker_of(value),
        },
        language: value
            .get("language")
            .and_then(Value::as_str)
            .map(str::to_owned),
        translated: value.get("translation_status").and_then(Value::as_str) == Some("translation"),
    }
}

fn speaker_label(speaker: &Speaker) -> String {
    match speaker {
        Speaker::Label(label) => label.clone(),
        Speaker::Number(number) => number.to_string(),
    }
}

/// The tokens as readable text: a `Speaker N:` tag when the speaker changes, a `[lang]` (or
/// `[Translation] [lang]`) tag when the language changes.
fn render(pieces: &[Piece]) -> String {
    let mut out = String::new();
    let mut speaker: Option<&Speaker> = None;
    let mut language: Option<&str> = None;
    for piece in pieces {
        let mut text = piece.token.text.as_str();
        if let Some(next) = piece.token.speaker.as_ref()
            && Some(next) != speaker
        {
            if speaker.is_some() {
                out.push_str("\n\n");
            }
            speaker = Some(next);
            language = None;
            out.push_str(&format!("Speaker {}:", speaker_label(next)));
        }
        if let Some(next) = piece.language.as_deref()
            && Some(next) != language
        {
            language = Some(next);
            let prefix = if piece.translated {
                "[Translation] "
            } else {
                ""
            };
            out.push_str(&format!("\n{prefix}[{next}] "));
            text = text.trim_start();
        }
        out.push_str(text);
    }
    out
}

/// Translation tokens carry no time of their own, so a subtitle cannot place them.
fn timed(pieces: &[Piece]) -> Vec<Token> {
    pieces
        .iter()
        .filter(|piece| !piece.translated)
        .map(|piece| piece.token.clone())
        .collect()
}

fn text_of(transcript: &Value, pieces: &[Piece], format: Option<&str>) -> String {
    match format {
        Some("srt") if !pieces.is_empty() => return subtitles::srt(&timed(pieces)),
        Some("vtt") if !pieces.is_empty() => return subtitles::vtt(&timed(pieces)),
        _ => {}
    }
    let tagged = pieces
        .iter()
        .any(|piece| piece.token.speaker.is_some() || piece.language.is_some());
    if tagged && !pieces.is_empty() {
        return render(pieces);
    }
    match transcript.get("text").and_then(Value::as_str) {
        Some(text) if !text.is_empty() => text.to_owned(),
        _ => pieces
            .iter()
            .map(|piece| piece.token.text.as_str())
            .collect(),
    }
}

fn words_of(pieces: &[Piece]) -> Vec<Value> {
    pieces
        .iter()
        .map(|piece| {
            let mut word = Map::from_iter([("word".to_owned(), json!(piece.token.text))]);
            if let Some(start) = piece.token.start_ms {
                word.insert("start".to_owned(), json!(start as f64 / 1000.0));
            }
            if let Some(end) = piece.token.end_ms {
                word.insert("end".to_owned(), json!(end as f64 / 1000.0));
            }
            Value::Object(word)
        })
        .collect()
}

impl ServiceImpl for SonioxTranscription {
    fn service(&self) -> SpecService {
        SpecService::AudioTranscription
    }

    fn accepted_extra(&self) -> &'static [&'static str] {
        &[
            LANGUAGE_HINTS,
            CONTEXT,
            TRANSLATION,
            CLIENT_REFERENCE_ID,
            "enable_speaker_diarization",
            "enable_language_identification",
            "language_hints_strict",
            "context[*",
            "translation[*",
        ]
    }

    fn bounded_by_request(&self) -> bool {
        true
    }

    fn polls(&self) -> bool {
        true
    }

    fn bills_output_seconds(&self) -> bool {
        true
    }

    fn request(&self, _request: Value) -> Result<Value, UpstreamError> {
        Err(refused(UpstreamErrorClass::Server))
    }

    fn response(&self, _wire: Bytes) -> Result<Bytes, UpstreamError> {
        Err(refused(UpstreamErrorClass::Server))
    }

    fn form_fields(&self, fields: Value) -> Result<Value, UpstreamError> {
        let request: audio::TranscriptionRequest =
            serde_json::from_value(fields).map_err(|_| unsupported())?;
        let unsupported_field = request.prompt.is_some()
            || request.temperature.is_some()
            || request.stream == Some(true)
            || request.include.is_some()
            || request.timestamp_granularities.is_some()
            || request.chunking_strategy.is_some()
            || request.known_speaker_names.is_some()
            || request.known_speaker_references.is_some()
            || request
                .response_format
                .as_deref()
                .is_some_and(|format| !RESPONSE_FORMATS.contains(&format))
            || request.model.starts_with(REALTIME_PREFIX)
            || !is_plain(&request.model, MAX_MODEL_LEN, b"._-:");
        if unsupported_field {
            return Err(unsupported());
        }
        let mut wire = Map::from_iter([("model".to_owned(), Value::String(request.model))]);
        for (key, value) in nest(&request.extra) {
            let decoded = match key.as_str() {
                LANGUAGE_HINTS => language_hints(&value),
                CONTEXT => context(&value),
                TRANSLATION => translation(&value),
                CLIENT_REFERENCE_ID => value.is_string().then(|| value.clone()),
                name if BOOL_PARAMS.contains(&name) => flag(&value),
                _ => None,
            };
            wire.insert(key, decoded.ok_or_else(unsupported)?);
        }
        if let Some(language) = request.language.filter(|language| !language.is_empty())
            && !wire.contains_key(LANGUAGE_HINTS)
        {
            if !is_plain(&language, MAX_LANGUAGE_LEN, b"-") {
                return Err(unsupported());
            }
            wire.insert(LANGUAGE_HINTS.to_owned(), json!([language]));
        }
        Ok(Value::Object(wire))
    }

    fn upload_location(&self) -> Option<JobLocation> {
        Some(JobLocation {
            segments: FILES.iter().map(|segment| (*segment).to_owned()).collect(),
            query: Vec::new(),
        })
    }

    fn uploaded(&self, wire: Bytes) -> Result<String, UpstreamError> {
        id_of(&wire).ok_or_else(malformed)
    }

    fn staged_request(&self, fields: Value, file: &str) -> Result<Value, UpstreamError> {
        let Value::Object(mut wire) = fields else {
            return Err(refused(UpstreamErrorClass::Server));
        };
        wire.insert("file_id".to_owned(), Value::String(file.to_owned()));
        Ok(Value::Object(wire))
    }

    fn polling_url(&self, submitted: Bytes) -> Result<PollTarget, UpstreamError> {
        id_of(&submitted)
            .map(|id| PollTarget::Under(vec![id]))
            .ok_or_else(malformed)
    }

    fn poll_result(&self, polled: Bytes) -> Result<PollStep, UpstreamError> {
        let resource: Resource = serde_json::from_slice(&polled).map_err(|_| malformed())?;
        match resource.status.as_deref() {
            Some("queued" | "processing") => Ok(PollStep::Running),
            Some("completed") => {
                let id = resource
                    .id
                    .filter(|id| valid_id(id))
                    .ok_or_else(malformed)?;
                Ok(PollStep::Fetch {
                    target: PollTarget::Under(vec![id, TRANSCRIPT.to_owned()]),
                    held: polled,
                })
            }
            Some("error") => Err(sent_failure(UpstreamErrorClass::Server)),
            _ => Err(malformed()),
        }
    }

    fn poll_finished(&self, held: Bytes, polled: Bytes) -> Result<Bytes, UpstreamError> {
        let job: Resource = serde_json::from_slice(&held).map_err(|_| malformed())?;
        let transcript: Value = serde_json::from_slice(&polled).map_err(|_| malformed())?;
        if !transcript.is_object() {
            return Err(malformed());
        }
        let duration_ms = match job.audio_duration_ms {
            Some(value) => json_number_ms(&value)?,
            None => None,
        };
        serde_json::to_vec(&json!({"duration_ms": duration_ms, "transcript": transcript}))
            .map(Bytes::from)
            .map_err(|_| malformed())
    }

    fn staged_response(&self, answer: Bytes, request: &Value) -> Result<Bytes, UpstreamError> {
        let document: Document = serde_json::from_slice(&answer).map_err(|_| malformed())?;
        let format = request.get("response_format").and_then(Value::as_str);
        let pieces: Vec<Piece> = match document.transcript.get("tokens") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(tokens)) => tokens.iter().map(piece).collect(),
            Some(_) => return Err(malformed()),
        };
        let mut out = Map::from_iter([
            (
                "text".to_owned(),
                Value::String(text_of(&document.transcript, &pieces, format)),
            ),
            ("task".to_owned(), Value::String("transcribe".to_owned())),
        ]);
        if let Some(ms) = document.duration_ms {
            out.insert("duration".to_owned(), json!(ms / 1000.0));
        }
        let mut languages: Vec<&str> = pieces
            .iter()
            .filter_map(|piece| piece.language.as_deref())
            .collect();
        languages.sort_unstable();
        languages.dedup();
        if let [language] = languages.as_slice() {
            out.insert("language".to_owned(), Value::String((*language).to_owned()));
        }
        if format == Some("verbose_json") && !pieces.is_empty() {
            out.insert("words".to_owned(), Value::Array(words_of(&pieces)));
        }
        serde_json::to_vec(&out)
            .map(Bytes::from)
            .map_err(|_| malformed())
    }

    fn staged_cleanup(&self, file: &str, submitted: Option<&Bytes>) -> Vec<JobLocation> {
        submitted
            .and_then(|wire| id_of(wire))
            .map(|id| location(TRANSCRIPTIONS, &id))
            .into_iter()
            .chain([location(FILES, file)])
            .collect()
    }
}
