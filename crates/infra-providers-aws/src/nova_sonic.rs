//! Amazon Nova Sonic speech-to-speech sessions on the OpenAI realtime wire, the reference's
//! `litellm/llms/bedrock/realtime/{handler,transformation,trigger_audio}.py` at a713ed6bab
//! ([用户裁定 2026-12-04：bedrock rt 实现 Nova Sonic，官方 SDK 双向流]). The client speaks OpenAI
//! realtime events; each becomes the Nova events of the bidirectional stream, and each Nova event
//! becomes the OpenAI server events the session engine classifies. `response.done` carries the
//! usage Nova reports since the previous one (Nova's `usageEvent` totals are cumulative), so the
//! engine settles every turn from upstream figures. `session.created`, `session.updated` and
//! request errors are generated here.
//!
//! One deviation from the reference: a `session.update` before the prompt opens only records the
//! settings, and the prompt opens with the first event that needs it (append, commit, item
//! create, response create). The engine's own setup frame (the deployment's output cap) is a
//! `session.update`, so opening at the first one would lock the settings before the client's.

use std::sync::{Arc, Mutex, PoisonError};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::{self, StreamExt};
use futures_util::{Sink, sink};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_ports::clock::IdGen;
use litellm_ports::provider::{
    DeploymentView, ResolvedCredentials, UpstreamError, upstream_model_of,
};
use litellm_ports::session::{
    ClientFrameBytes, RealtimeProvider, SessionOpen, UPSTREAM_QUEUE_FRAMES, UpstreamEvent,
    UpstreamSession,
};
use litellm_protocol::realtime::ServerEvent;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc::{self, Sender};

use crate::bidi::BidiTarget;
use crate::transport::{Host, endpoint_allowed, region_of};
use crate::{BedrockAdapter, malformed, refused};

/// The Nova Sonic models of the runtime endpoint, also behind an inference profile.
const MODEL_PREFIXES: [&str; 2] = ["amazon.nova-sonic-", "amazon.nova-2-sonic-"];
const DEFAULT_MAX_TOKENS: u64 = 1024;
const TOP_P: f64 = 0.9;
const DEFAULT_TEMPERATURE: f64 = 0.7;
const DEFAULT_VOICE: &str = "matthew";
const OUTPUT_RATE: u64 = 24_000;
const INPUT_RATE: u64 = 16_000;
const G711_RATE: u64 = 8_000;
const TEXT_MEDIA: &str = "text/plain";
const AUDIO_MEDIA: &str = "audio/lpcm";
/// OpenAI voice names Nova cannot play.
const OPENAI_VOICES: [&str; 10] = [
    "alloy", "ash", "ballad", "coral", "echo", "sage", "shimmer", "verse", "marin", "cedar",
];
/// The spoken "ready" Nova needs to hear before it answers text input (16 kHz, 16-bit mono PCM,
/// rendered with Amazon Polly; the reference's `trigger_audio.py`).
const TRIGGER_PCM: &[u8] = include_bytes!("nova_sonic_trigger.pcm");
const TRIGGER_RATE: u64 = 16_000;
const TRIGGER_CHUNK: usize = 1024;
const TRIGGER_BYTES_PER_SECOND: usize = 32_000;
/// OpenAI's code for a `response.create` sent while a response is in progress.
const ACTIVE_RESPONSE: &str = "conversation_already_has_active_response";

pub(crate) fn serves(model: &str) -> bool {
    let bare = |name: &str| MODEL_PREFIXES.iter().any(|prefix| name.starts_with(prefix));
    bare(model) || model.split_once('.').is_some_and(|(_, rest)| bare(rest))
}

fn nova(name: &str, body: Value) -> Value {
    let mut event = Map::new();
    event.insert(name.to_owned(), body);
    json!({"event": event})
}

/// The settings Nova fixes when the prompt starts.
#[derive(Clone, PartialEq)]
struct Locked {
    tools: Vec<Value>,
    instructions: String,
    voice: String,
    output_rate: u64,
    temperature: f64,
    max_tokens: u64,
}

#[derive(Clone)]
struct Settings {
    locked: Locked,
    input_rate: u64,
}

/// What one client event becomes: Nova events to send and server events to answer with.
#[derive(Default)]
pub(crate) struct Step {
    pub(crate) upstream: Vec<Value>,
    pub(crate) local: Vec<Value>,
}

#[derive(Default, Clone, Copy, PartialEq)]
struct Totals {
    input: u64,
    output: u64,
    total: u64,
    input_speech: u64,
    input_text: u64,
    output_speech: u64,
    output_text: u64,
}

impl Totals {
    fn of(usage: &Value) -> Totals {
        let n = |path: &[&str]| {
            path.iter()
                .try_fold(usage, |value, key| value.get(*key))
                .and_then(Value::as_u64)
                .unwrap_or(0)
        };
        Totals {
            input: n(&["totalInputTokens"]),
            output: n(&["totalOutputTokens"]),
            total: n(&["totalTokens"]),
            input_speech: n(&["details", "total", "input", "speechTokens"]),
            input_text: n(&["details", "total", "input", "textTokens"]),
            output_speech: n(&["details", "total", "output", "speechTokens"]),
            output_text: n(&["details", "total", "output", "textTokens"]),
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Delta {
    Text,
    Audio,
}

/// The translation state of one session.
pub(crate) struct NovaSession {
    ids: Arc<dyn IdGen>,
    model: String,
    drop_params: bool,
    settings: Settings,
    prompt: String,
    prompt_started: bool,
    audio_content: Option<(String, u64)>,
    client_audio_streamed: bool,
    /// A `response.create` was accepted and its response has not ended: the trigger audio goes
    /// upstream at most once per response.
    response_requested: bool,
    // Server direction.
    response_id: Option<String>,
    conversation_id: Option<String>,
    item_id: Option<String>,
    delta: Option<Delta>,
    text: String,
    output_index: u64,
    item_count: u64,
    items: Vec<Value>,
    block_open: bool,
    final_text_active: bool,
    block_role: Option<String>,
    transcript_stage: Option<String>,
    transcript: String,
    user_item_id: Option<String>,
    tool_pending: bool,
    cumulative: Totals,
    reported: Totals,
}

fn stage_of(content_start: &Value) -> Option<String> {
    let fields = content_start.get("additionalModelFields")?.as_str()?;
    let parsed: Value = serde_json::from_str(fields).ok()?;
    parsed
        .get("generationStage")
        .and_then(Value::as_str)
        .map(str::to_owned)
}

fn finite(value: &Value) -> Option<f64> {
    value.as_f64().filter(|number| number.is_finite())
}

fn rate_of(format: &str, output: bool) -> u64 {
    match format {
        "g711_ulaw" | "g711_alaw" => G711_RATE,
        _ if output => OUTPUT_RATE,
        _ => INPUT_RATE,
    }
}

impl NovaSession {
    pub(crate) fn new(
        ids: Arc<dyn IdGen>,
        model: &str,
        cap: Option<u64>,
        drop_params: bool,
    ) -> NovaSession {
        let prompt = ids.ulid().to_string().to_lowercase();
        NovaSession {
            ids,
            model: model.to_owned(),
            drop_params,
            settings: Settings {
                locked: Locked {
                    tools: Vec::new(),
                    instructions: String::new(),
                    voice: DEFAULT_VOICE.to_owned(),
                    output_rate: OUTPUT_RATE,
                    temperature: DEFAULT_TEMPERATURE,
                    max_tokens: cap.map_or(DEFAULT_MAX_TOKENS, |cap| cap.min(DEFAULT_MAX_TOKENS)),
                },
                input_rate: INPUT_RATE,
            },
            prompt,
            prompt_started: false,
            audio_content: None,
            client_audio_streamed: false,
            response_requested: false,
            response_id: None,
            conversation_id: None,
            item_id: None,
            delta: None,
            text: String::new(),
            output_index: 0,
            item_count: 0,
            items: Vec::new(),
            block_open: false,
            final_text_active: false,
            block_role: None,
            transcript_stage: None,
            transcript: String::new(),
            user_item_id: None,
            tool_pending: false,
            cumulative: Totals::default(),
            reported: Totals::default(),
        }
    }

    fn id(&self, prefix: &str) -> String {
        format!("{prefix}_{}", self.ids.ulid().to_string().to_lowercase())
    }

    fn session_object(&self) -> Value {
        let locked = &self.settings.locked;
        json!({
            "object": "realtime.session",
            "id": format!("sess_{}", self.prompt),
            "model": self.model,
            "modalities": ["audio", "text"],
            "instructions": locked.instructions,
            "voice": locked.voice,
            "temperature": locked.temperature,
            "max_response_output_tokens": locked.max_tokens,
            "tools": locked.tools,
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
        })
    }

    pub(crate) fn opened(&self) -> Value {
        json!({"type": "session.created", "event_id": self.id("event"), "session": self.session_object()})
    }

    fn error(&self, event_id: Option<&str>, code: &str, message: String, param: &str) -> Value {
        json!({
            "type": "error",
            "event_id": self.id("event"),
            "error": {
                "type": "invalid_request_error", "code": code, "message": message,
                "param": param, "event_id": event_id,
            }
        })
    }

    /// The settings of a `session.update`, or the error that refuses it.
    fn updated(&self, session: &Map<String, Value>) -> Result<Settings, (String, String, String)> {
        let invalid = |key: &str, expected: &str| {
            (
                "invalid_type".to_owned(),
                format!("session.{key} must be {expected}"),
                format!("session.{key}"),
            )
        };
        let mut next = self.settings.clone();
        let locked = &mut next.locked;
        for (key, value) in session {
            match key.as_str() {
                "instructions" => {
                    locked.instructions = value.as_str().ok_or_else(|| invalid(key, "a string"))?.to_owned();
                }
                "voice" => {
                    let voice = value.as_str().ok_or_else(|| invalid(key, "a string"))?;
                    let unplayable =
                        voice.trim().is_empty() || OPENAI_VOICES.contains(&voice.to_lowercase().as_str());
                    if !unplayable {
                        locked.voice = voice.to_owned();
                    } else if !self.drop_params {
                        return Err((
                            "invalid_value".to_owned(),
                            format!("voice {voice:?} is not a Nova Sonic voice"),
                            "session.voice".to_owned(),
                        ));
                    }
                }
                "tools" => {
                    let tools = value.as_array().ok_or_else(|| invalid(key, "a list"))?;
                    locked.tools = tools
                        .iter()
                        .filter(|tool| tool.get("type").and_then(Value::as_str) == Some("function"))
                        .cloned()
                        .collect();
                }
                "temperature" => {
                    locked.temperature = finite(value).ok_or_else(|| invalid(key, "a number"))?;
                }
                "max_response_output_tokens" => {
                    if value.as_str() != Some("inf") {
                        let tokens = finite(value).ok_or_else(|| invalid(key, "a number or 'inf'"))?;
                        locked.max_tokens = tokens as u64;
                    }
                }
                "output_audio_format" => {
                    let format = value.as_str().ok_or_else(|| invalid(key, "a string"))?;
                    locked.output_rate = rate_of(format, true);
                }
                "input_audio_format" => {
                    let format = value.as_str().ok_or_else(|| invalid(key, "a string"))?;
                    next.input_rate = rate_of(format, false);
                }
                "output_sample_rate_hertz" => {
                    locked.output_rate = finite(value).ok_or_else(|| invalid(key, "a number"))? as u64;
                }
                "input_sample_rate_hertz" => {
                    next.input_rate = finite(value).ok_or_else(|| invalid(key, "a number"))? as u64;
                }
                "modalities" => {
                    let names = value.as_array().filter(|names| names.iter().all(Value::is_string));
                    names.ok_or_else(|| invalid(key, "a list of strings"))?;
                }
                _ => {}
            }
        }
        if self.prompt_started && next.locked != self.settings.locked {
            return Err((
                "session_update_not_applied".to_owned(),
                "Nova Sonic fixes tools, instructions, voice, output rate, temperature and \
                 max tokens when the prompt starts"
                    .to_owned(),
                "session".to_owned(),
            ));
        }
        Ok(next)
    }

    fn tool_specs(&self) -> Vec<Value> {
        self.settings
            .locked
            .tools
            .iter()
            .map(|tool| {
                let parameters = tool.get("parameters").cloned().unwrap_or_else(|| json!({}));
                json!({"toolSpec": {
                    "name": tool.get("name").and_then(Value::as_str).unwrap_or_default(),
                    "description": tool.get("description").and_then(Value::as_str).unwrap_or_default(),
                    "inputSchema": {"json": parameters.to_string()},
                }})
            })
            .collect()
    }

    fn text_triple(&self, role: &str, interactive: bool, text: &str) -> [Value; 3] {
        let content = self.id("content");
        [
            nova("contentStart", json!({
                "promptName": self.prompt, "contentName": content, "type": "TEXT",
                "interactive": interactive, "role": role,
                "textInputConfiguration": {"mediaType": TEXT_MEDIA},
            })),
            nova("textInput", json!({"promptName": self.prompt, "contentName": content, "content": text})),
            nova("contentEnd", json!({"promptName": self.prompt, "contentName": content})),
        ]
    }

    fn start_prompt(&mut self, out: &mut Vec<Value>) {
        if self.prompt_started {
            return;
        }
        self.prompt_started = true;
        let locked = self.settings.locked.clone();
        out.push(nova("sessionStart", json!({"inferenceConfiguration": {
            "maxTokens": locked.max_tokens, "topP": TOP_P, "temperature": locked.temperature,
        }})));
        let mut prompt = json!({
            "promptName": self.prompt,
            "textOutputConfiguration": {"mediaType": TEXT_MEDIA},
            "audioOutputConfiguration": {
                "mediaType": AUDIO_MEDIA, "sampleRateHertz": locked.output_rate,
                "sampleSizeBits": 16, "channelCount": 1, "voiceId": locked.voice,
                "encoding": "base64", "audioType": "SPEECH",
            },
        });
        if !locked.tools.is_empty()
            && let Some(prompt) = prompt.as_object_mut()
        {
            prompt.insert("toolUseOutputConfiguration".to_owned(), json!({"mediaType": "application/json"}));
            prompt.insert("toolConfiguration".to_owned(), json!({"tools": self.tool_specs()}));
        }
        out.push(nova("promptStart", prompt));
        if !locked.instructions.is_empty() {
            out.extend(self.text_triple("SYSTEM", false, &locked.instructions));
        }
    }

    fn open_audio(&mut self, rate: u64, out: &mut Vec<Value>) -> String {
        if let Some((content, open_rate)) = &self.audio_content {
            if *open_rate == rate {
                return content.clone();
            }
            out.push(nova("contentEnd", json!({"promptName": self.prompt, "contentName": content})));
        }
        let content = self.id("audio");
        out.push(nova("contentStart", json!({
            "promptName": self.prompt, "contentName": content, "type": "AUDIO",
            "interactive": true, "role": "USER",
            "audioInputConfiguration": {
                "mediaType": AUDIO_MEDIA, "sampleRateHertz": rate, "sampleSizeBits": 16,
                "channelCount": 1, "audioType": "SPEECH", "encoding": "base64",
            },
        })));
        self.audio_content = Some((content.clone(), rate));
        content
    }

    fn trigger(&mut self, out: &mut Vec<Value>) {
        let content = match &self.audio_content {
            Some((content, _)) => content.clone(),
            None => self.open_audio(TRIGGER_RATE, out),
        };
        let mut pcm = vec![0_u8; TRIGGER_BYTES_PER_SECOND / 2];
        pcm.extend_from_slice(TRIGGER_PCM);
        pcm.extend(std::iter::repeat_n(0_u8, TRIGGER_BYTES_PER_SECOND * 3));
        for chunk in pcm.chunks(TRIGGER_CHUNK) {
            out.push(nova("audioInput", json!({
                "promptName": self.prompt, "contentName": content, "content": STANDARD.encode(chunk),
            })));
        }
    }

    /// One client event.
    pub(crate) fn client(&mut self, event: &Value) -> Step {
        let mut step = Step::default();
        let kind = event.get("type").and_then(Value::as_str).unwrap_or_default();
        let event_id = event.get("event_id").and_then(Value::as_str);
        match kind {
            "session.update" => {
                let empty = Map::new();
                let session = event.get("session").and_then(Value::as_object).unwrap_or(&empty);
                match self.updated(session) {
                    Ok(next) => {
                        self.settings = next;
                        step.local.push(json!({
                            "type": "session.updated", "event_id": self.id("event"),
                            "session": self.session_object(),
                        }));
                    }
                    Err((code, message, param)) => {
                        step.local.push(self.error(event_id, &code, message, &param));
                    }
                }
            }
            "input_audio_buffer.append" => {
                self.start_prompt(&mut step.upstream);
                let rate = self.settings.input_rate;
                let content = self.open_audio(rate, &mut step.upstream);
                let audio = event.get("audio").and_then(Value::as_str).unwrap_or_default();
                step.upstream.push(nova("audioInput", json!({
                    "promptName": self.prompt, "contentName": content, "content": audio,
                })));
                self.client_audio_streamed = true;
            }
            "input_audio_buffer.commit" => {
                self.start_prompt(&mut step.upstream);
                if let Some((content, _)) = self.audio_content.take() {
                    step.upstream.push(nova("contentEnd", json!({"promptName": self.prompt, "contentName": content})));
                }
            }
            "conversation.item.create" => {
                self.start_prompt(&mut step.upstream);
                let item = event.get("item").unwrap_or(&Value::Null);
                match item.get("type").and_then(Value::as_str) {
                    Some("message") => {
                        let parts = item.get("content").and_then(Value::as_array).into_iter().flatten();
                        for part in parts.filter(|part| part.get("type").and_then(Value::as_str) == Some("input_text")) {
                            let text = part.get("text").and_then(Value::as_str).unwrap_or_default();
                            step.upstream.extend(self.text_triple("USER", true, text));
                        }
                    }
                    Some("function_call_output") => {
                        let content = self.id("tool");
                        let call_id = item.get("call_id").and_then(Value::as_str).unwrap_or_default();
                        let output = item.get("output").and_then(Value::as_str).unwrap_or_default();
                        step.upstream.extend([
                            nova("contentStart", json!({
                                "promptName": self.prompt, "contentName": content, "type": "TOOL",
                                "interactive": false, "role": "TOOL",
                                "toolResultInputConfiguration": {
                                    "toolUseId": call_id, "type": "TEXT",
                                    "textInputConfiguration": {"mediaType": TEXT_MEDIA},
                                },
                            })),
                            nova("toolResult", json!({"promptName": self.prompt, "contentName": content, "content": output})),
                            nova("contentEnd", json!({"promptName": self.prompt, "contentName": content})),
                        ]);
                    }
                    _ => {}
                }
            }
            "response.create" => {
                if self.response_requested || self.response_id.is_some() {
                    let message = "a response is in progress; wait for response.done".to_owned();
                    step.local.push(self.error(event_id, ACTIVE_RESPONSE, message, "type"));
                    return step;
                }
                self.start_prompt(&mut step.upstream);
                if !self.client_audio_streamed {
                    self.trigger(&mut step.upstream);
                    self.response_requested = true;
                }
            }
            other => tracing::debug!(event = other, "nova_sonic_client_event_dropped"),
        }
        step
    }

    /// The Nova events that end the session.
    pub(crate) fn close(&mut self) -> Vec<Value> {
        if !self.prompt_started {
            return Vec::new();
        }
        let mut out = Vec::new();
        if let Some((content, _)) = self.audio_content.take() {
            out.push(nova("contentEnd", json!({"promptName": self.prompt, "contentName": content})));
        }
        out.push(nova("promptEnd", json!({"promptName": self.prompt})));
        out.push(nova("sessionEnd", json!({})));
        self.prompt_started = false;
        out
    }

    fn user_item(&mut self, new_utterance: bool) -> String {
        if new_utterance || self.user_item_id.is_none() {
            self.user_item_id = Some(self.id("item"));
        }
        self.user_item_id.clone().unwrap_or_default()
    }

    fn take_usage(&mut self) -> Value {
        let (now, before) = (self.cumulative, self.reported);
        self.reported = now;
        let d = |a: u64, b: u64| a.saturating_sub(b);
        json!({
            "input_tokens": d(now.input, before.input),
            "output_tokens": d(now.output, before.output),
            "total_tokens": d(now.total, before.total),
            "input_token_details": {
                "audio_tokens": d(now.input_speech, before.input_speech),
                "text_tokens": d(now.input_text, before.input_text),
                "cached_tokens": 0,
            },
            "output_token_details": {
                "audio_tokens": d(now.output_speech, before.output_speech),
                "text_tokens": d(now.output_text, before.output_text),
            },
        })
    }

    fn response_ids(&mut self, out: &mut Vec<Value>) -> String {
        if let Some(id) = &self.response_id {
            return id.clone();
        }
        let id = self.id("resp");
        let conversation = self.id("conv");
        out.push(json!({
            "type": "response.created", "event_id": self.id("event"),
            "response": {"object": "realtime.response", "id": id, "status": "in_progress",
                         "output": [], "conversation_id": conversation},
        }));
        self.response_id = Some(id.clone());
        self.conversation_id = Some(conversation);
        id
    }

    fn done(&mut self, out: &mut Vec<Value>) {
        self.response_requested = false;
        let Some(id) = self.response_id.take() else {
            return;
        };
        let usage = self.take_usage();
        let conversation = self.conversation_id.take().unwrap_or_else(|| self.id("conv"));
        out.push(json!({
            "type": "response.done", "event_id": self.id("event"),
            "response": {"object": "realtime.response", "id": id, "status": "completed",
                         "output": std::mem::take(&mut self.items),
                         "conversation_id": conversation, "usage": usage},
        }));
        self.item_id = None;
        self.delta = None;
        self.item_count = 0;
        self.tool_pending = false;
    }

    fn content_start(&mut self, start: &Value, out: &mut Vec<Value>) {
        let role = start.get("role").and_then(Value::as_str).unwrap_or_default().to_owned();
        let kind = start.get("type").and_then(Value::as_str).unwrap_or("TEXT");
        let stage = stage_of(start);
        self.block_role = Some(role.clone());
        if role == "USER" && kind == "TEXT" {
            self.transcript_stage = stage;
            return;
        }
        if role != "ASSISTANT" {
            return;
        }
        if kind == "TEXT" && stage.as_deref() == Some("FINAL") {
            self.final_text_active = true;
            return;
        }
        let response = self.response_ids(out);
        let item = match &self.item_id {
            Some(item) => item.clone(),
            None => {
                let item = self.id("item");
                self.output_index = self.item_count;
                self.item_count += 1;
                self.item_id = Some(item.clone());
                item
            }
        };
        let delta = if kind == "TEXT" { Delta::Text } else { Delta::Audio };
        self.delta = Some(delta);
        self.block_open = true;
        out.push(json!({
            "type": "response.output_item.added", "event_id": self.id("event"),
            "response_id": response, "output_index": self.output_index,
            "item": {"id": item, "object": "realtime.item", "type": "message",
                     "status": "in_progress", "role": "assistant", "content": []},
        }));
        let part = match delta {
            Delta::Text => json!({"type": "text", "text": ""}),
            Delta::Audio => json!({"type": "audio", "transcript": ""}),
        };
        out.push(json!({
            "type": "response.content_part.added", "event_id": self.id("event"),
            "response_id": response, "item_id": item, "output_index": self.output_index,
            "content_index": 0, "part": part,
        }));
    }

    fn text_output(&mut self, output: &Value, out: &mut Vec<Value>) {
        let text = output.get("content").and_then(Value::as_str).unwrap_or_default();
        if output.get("role").and_then(Value::as_str) == Some("USER") {
            let item = self.user_item(false);
            out.push(json!({
                "type": "conversation.item.input_audio_transcription.delta",
                "event_id": self.id("event"), "item_id": item, "content_index": 0, "delta": text,
            }));
            if self.transcript_stage.as_deref() != Some("SPECULATIVE") {
                self.transcript.push_str(text);
            }
            return;
        }
        if self.final_text_active {
            return;
        }
        let (Some(response), Some(item)) = (self.response_id.clone(), self.item_id.clone()) else {
            return;
        };
        self.text.push_str(text);
        out.push(json!({
            "type": "response.text.delta", "event_id": self.id("event"), "response_id": response,
            "item_id": item, "output_index": self.output_index, "content_index": 0, "delta": text,
        }));
    }

    fn audio_output(&mut self, output: &Value, out: &mut Vec<Value>) {
        let (Some(response), Some(item)) = (self.response_id.clone(), self.item_id.clone()) else {
            return;
        };
        let audio = output.get("content").and_then(Value::as_str).unwrap_or_default();
        out.push(json!({
            "type": "response.audio.delta", "event_id": self.id("event"), "response_id": response,
            "item_id": item, "output_index": self.output_index, "content_index": 0, "delta": audio,
        }));
    }

    fn block_done(&mut self, out: &mut Vec<Value>) {
        let (Some(response), Some(item)) = (self.response_id.clone(), self.item_id.clone()) else {
            return;
        };
        if !self.block_open {
            return;
        }
        self.block_open = false;
        let text = std::mem::take(&mut self.text);
        let part = match self.delta {
            Some(Delta::Text) => {
                out.push(json!({
                    "type": "response.text.done", "event_id": self.id("event"),
                    "response_id": response, "item_id": item, "output_index": self.output_index,
                    "content_index": 0, "text": text,
                }));
                json!({"type": "text", "text": text})
            }
            Some(Delta::Audio) | None => {
                out.push(json!({
                    "type": "response.audio.done", "event_id": self.id("event"),
                    "response_id": response, "item_id": item, "output_index": self.output_index,
                    "content_index": 0,
                }));
                json!({"type": "audio", "transcript": ""})
            }
        };
        out.push(json!({
            "type": "response.content_part.done", "event_id": self.id("event"),
            "response_id": response, "item_id": item, "output_index": self.output_index,
            "content_index": 0, "part": part,
        }));
        let index = usize::try_from(self.output_index).unwrap_or(usize::MAX);
        let mut content = self
            .items
            .get(index)
            .and_then(|existing| existing.get("content"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        content.push(part);
        let completed = json!({
            "id": item, "object": "realtime.item", "type": "message", "status": "completed",
            "role": "assistant", "content": content,
        });
        out.push(json!({
            "type": "response.output_item.done", "event_id": self.id("event"),
            "response_id": response, "output_index": self.output_index, "item": completed,
        }));
        match self.items.get_mut(index) {
            Some(existing) => *existing = completed,
            None => self.items.push(completed),
        }
    }

    fn content_end(&mut self, end: &Value, out: &mut Vec<Value>) {
        let role = self.block_role.take().unwrap_or_default();
        let kind = end.get("type").and_then(Value::as_str).unwrap_or_default();
        if role == "USER" && kind == "TEXT" {
            let transcript = std::mem::take(&mut self.transcript);
            self.transcript_stage = None;
            if !transcript.is_empty() {
                let item = self.user_item(false);
                out.push(json!({
                    "type": "conversation.item.input_audio_transcription.completed",
                    "event_id": self.id("event"), "item_id": item, "content_index": 0,
                    "transcript": transcript,
                }));
            }
            return;
        }
        if kind == "TOOL" {
            if !self.block_open {
                self.done(out);
            }
            return;
        }
        if self.final_text_active {
            self.final_text_active = false;
            return;
        }
        self.block_done(out);
        if end.get("stopReason").and_then(Value::as_str) == Some("END_TURN") || self.tool_pending {
            self.done(out);
        }
    }

    fn tool_use(&mut self, tool: &Value, out: &mut Vec<Value>) {
        let response = self.response_ids(out);
        let call_id = tool.get("toolUseId").and_then(Value::as_str).unwrap_or_default();
        let name = tool.get("toolName").and_then(Value::as_str).unwrap_or_default();
        let arguments = tool.get("content").and_then(Value::as_str).unwrap_or_default();
        let item = self.id("item");
        let index = self.item_count;
        self.item_count += 1;
        let added = json!({"id": item, "object": "realtime.item", "type": "function_call",
                           "status": "in_progress", "call_id": call_id, "name": name, "arguments": ""});
        out.push(json!({"type": "response.output_item.added", "event_id": self.id("event"),
                        "response_id": response, "output_index": index, "item": added}));
        out.push(json!({"type": "response.function_call_arguments.delta", "event_id": self.id("event"),
                        "response_id": response, "item_id": item, "output_index": index,
                        "call_id": call_id, "delta": arguments}));
        out.push(json!({"type": "response.function_call_arguments.done", "event_id": self.id("event"),
                        "response_id": response, "item_id": item, "output_index": index,
                        "call_id": call_id, "name": name, "arguments": arguments}));
        let completed = json!({"id": item, "object": "realtime.item", "type": "function_call",
                               "status": "completed", "call_id": call_id, "name": name,
                               "arguments": arguments});
        out.push(json!({"type": "response.output_item.done", "event_id": self.id("event"),
                        "response_id": response, "output_index": index, "item": completed}));
        self.items.push(completed);
        self.tool_pending = true;
    }

    /// One Nova event payload.
    pub(crate) fn server(&mut self, payload: &Value) -> Vec<Value> {
        let mut out = Vec::new();
        let Some((name, body)) = payload
            .get("event")
            .and_then(Value::as_object)
            .and_then(|event| event.iter().next())
        else {
            return out;
        };
        match name.as_str() {
            "contentStart" => self.content_start(body, &mut out),
            "textOutput" => self.text_output(body, &mut out),
            "audioOutput" => self.audio_output(body, &mut out),
            "contentEnd" => self.content_end(body, &mut out),
            "toolUse" => self.tool_use(body, &mut out),
            "usageEvent" => self.cumulative = Totals::of(body),
            "promptEnd" | "completionEnd" => self.done(&mut out),
            "userSpeechStart" | "userSpeechEnd" => {
                let start = name == "userSpeechStart";
                let item = self.user_item(start);
                let kind = if start {
                    "input_audio_buffer.speech_started"
                } else {
                    "input_audio_buffer.speech_stopped"
                };
                out.push(json!({"type": kind, "event_id": self.id("event"), "item_id": item}));
            }
            other => tracing::debug!(event = other, "nova_sonic_server_event_dropped"),
        }
        out
    }

    /// A `response.done` for usage Nova reported after the last one, when the stream ends.
    pub(crate) fn leftover(&mut self) -> Option<Value> {
        if self.cumulative == self.reported {
            return None;
        }
        let usage = self.take_usage();
        Some(json!({
            "type": "response.done", "event_id": self.id("event"),
            "response": {"object": "realtime.response", "id": self.id("resp"), "status": "completed",
                         "output": [], "conversation_id": self.id("conv"), "usage": usage},
        }))
    }
}

fn server_event(value: &Value) -> Result<UpstreamEvent, UpstreamError> {
    serde_json::from_str::<ServerEvent>(&value.to_string())
        .map(|event| UpstreamEvent::Event(Box::new(event)))
        .map_err(|_| malformed())
}

/// Sends `events` upstream in order, waiting while the bounded queue is full.
async fn send_all(tx: &Sender<Bytes>, events: Vec<Value>) -> Result<(), UpstreamError> {
    for event in events {
        tx.send(Bytes::from(event.to_string()))
            .await
            .map_err(|_| crate::sent_failure(UpstreamErrorClass::Connection))?;
    }
    Ok(())
}

/// Queues the events the gateway answers with itself. The engine does not read events while it
/// waits on the sink, so this queue cannot wait: a client that outruns its own replies past the
/// bound ends the session.
fn answer_locally(tx: &Sender<Value>, events: Vec<Value>) -> Result<(), UpstreamError> {
    events.into_iter().try_for_each(|event| {
        tx.try_send(event).map_err(|_| {
            tracing::warn!(event = "nova_sonic_local_queue_full");
            crate::sent_failure(UpstreamErrorClass::BadRequest)
        })
    })
}

type Shared = Arc<Mutex<NovaSession>>;

fn lock(session: &Shared) -> std::sync::MutexGuard<'_, NovaSession> {
    session.lock().unwrap_or_else(PoisonError::into_inner)
}

fn client_sink(
    session: Shared,
    upstream: Sender<Bytes>,
    local: Sender<Value>,
) -> impl Sink<ClientFrameBytes, Error = UpstreamError> + Send {
    sink::unfold((), move |(), ClientFrameBytes(frame)| {
        let step = serde_json::from_slice::<Value>(&frame)
            .map(|event| lock(&session).client(&event))
            .unwrap_or_else(|_| {
                tracing::debug!(event = "nova_sonic_client_frame_not_json");
                Step::default()
            });
        let upstream = upstream.clone();
        let local = local.clone();
        async move {
            send_all(&upstream, step.upstream).await?;
            answer_locally(&local, step.local)
        }
    })
}

impl BedrockAdapter {
    /// The checked target of a session: a Nova Sonic model, an endpoint the deployment may reach
    /// and the gateway's own SigV4 keys. Nothing else signs a bidirectional stream.
    async fn bidi_target(
        &self,
        d: &DeploymentView<'_>,
        c: &ResolvedCredentials,
        model: &str,
    ) -> Result<BidiTarget, UpstreamError> {
        if !serves(model) {
            return Err(refused(UpstreamErrorClass::BadRequest));
        }
        let global_ok = d.row.owner_org.is_some() || self.deps.global_policy.check_url(d.base_url).is_ok();
        if !endpoint_allowed(d, Host::BedrockRuntime) || !global_ok {
            tracing::error!(deployment = %d.row.id, "bedrock_realtime_endpoint_refused");
            return Err(refused(UpstreamErrorClass::BadRequest));
        }
        let ResolvedCredentials::AwsSigV4(signer) = c else {
            tracing::error!(deployment = %d.row.id, "bedrock_realtime_needs_sigv4_credentials");
            return Err(refused(UpstreamErrorClass::Auth));
        };
        let region = region_of(d, model).ok_or_else(|| {
            tracing::error!(deployment = %d.row.id, "bedrock_region_unresolved");
            refused(UpstreamErrorClass::Server)
        })?;
        let keys = signer.session_keys().await.map_err(|error| {
            tracing::error!(%error, "bedrock_realtime_keys_unavailable");
            refused(UpstreamErrorClass::Auth)
        })?;
        Ok(BidiTarget {
            endpoint: d.base_url.clone(),
            region,
            model: model.to_owned(),
            keys,
        })
    }

    async fn connect_session(
        &self,
        d: &DeploymentView<'_>,
        c: &ResolvedCredentials,
        open: SessionOpen,
    ) -> Result<UpstreamSession, UpstreamError> {
        let model = upstream_model_of(d.row, d.captured_model).into_owned();
        let target = self.bidi_target(d, c, &model).await?;
        let drop_params = d.row.params.unsupported_params == UnsupportedPolicy::Drop;
        let cap = open.max_response_output_tokens.map(|cap| u64::from(cap.get()));
        let session: Shared = Arc::new(Mutex::new(NovaSession::new(
            Arc::clone(&self.deps.ids),
            &model,
            cap,
            drop_params,
        )));
        let (upstream_tx, upstream_rx) = mpsc::channel::<Bytes>(UPSTREAM_QUEUE_FRAMES);
        let (local_tx, local_rx) = mpsc::channel::<Value>(UPSTREAM_QUEUE_FRAMES);
        let created = lock(&session).opened();
        answer_locally(&local_tx, vec![created])?;
        let upstream = tokio::select! {
            opened = self.bidi.open(target, upstream_rx) => opened?,
            () = open.cancel.cancelled() => return Err(refused(UpstreamErrorClass::Connection)),
        };
        let translated = {
            let session = Arc::clone(&session);
            upstream
                .map(move |payload| {
                    let payload = payload?;
                    let value: Value = serde_json::from_slice(&payload).map_err(|_| malformed())?;
                    Ok::<_, UpstreamError>(lock(&session).server(&value))
                })
                .chain(stream::once({
                    let session = Arc::clone(&session);
                    async move { Ok(lock(&session).leftover().into_iter().collect()) }
                }))
                .flat_map(|events: Result<Vec<Value>, UpstreamError>| match events {
                    Ok(events) => stream::iter(events.iter().map(server_event).collect::<Vec<_>>()),
                    Err(error) => stream::iter(vec![Err(error)]),
                })
        };
        let local = stream::unfold(local_rx, |mut rx| async move {
            rx.recv().await.map(|event| (server_event(&event), rx))
        });
        // The local events never end on their own (the sink holds their sender), so the session's
        // events end with the upstream's.
        let events = stream::select(local.map(Some), translated.map(Some).chain(stream::once(async { None })))
            .take_while(|event| std::future::ready(event.is_some()))
            .filter_map(std::future::ready)
            .boxed();
        let sink = client_sink(Arc::clone(&session), upstream_tx.clone(), local_tx);
        let closer = move || -> BoxFuture<'static, ()> {
            let closing = lock(&session).close();
            Box::pin(async move {
                if let Err(error) = send_all(&upstream_tx, closing).await {
                    tracing::debug!(?error, "nova_sonic_close_not_sent");
                }
            })
        };
        Ok(UpstreamSession::new(Box::pin(sink), events, closer))
    }
}

impl RealtimeProvider for BedrockAdapter {
    fn connect<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        open: SessionOpen,
    ) -> BoxFuture<'a, Result<UpstreamSession, UpstreamError>> {
        Box::pin(self.connect_session(d, c, open))
    }
}
