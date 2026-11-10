//! B10: A2A `message/send` and `message/stream` → chat / messages / responses (§7.5.3). The
//! method decides streaming; earlier turns of the context are expanded from the A2A task store
//! and passed as `history`, oldest first (§8.23).

use futures_util::Stream;
use litellm_protocol::{Extra, a2a, chat, messages, responses};
use serde::Serialize;
use serde_json::Value;

use super::{
    BridgeCx, BridgeError, LossyReport, Recorder,
    b7::{
        ChatReader, Dialog, Ev, Finish, Media, MediaData, MessagesReader, Out, Piece, Reply,
        ReplyCx, ResponseError, ResponsesReader, Role, StreamFault, Streamed, Turn, Writer,
        chat_request, drive, messages_request, only_choice, refuse_stream, reply_from_chat,
        reply_from_messages, reply_from_responses, respond, responses_request, unrepresentable,
    },
    from_raw, malformed,
};

pub fn to_chat(
    src: &a2a::MessageSendParams,
    history: &[a2a::Message],
    stream: bool,
    cx: &BridgeCx<'_>,
) -> Result<(chat::Request, LossyReport), BridgeError> {
    let mut rec = Recorder::new(cx.unsupported);
    let dialog = dialog(src, history, stream, cx, &mut rec)?;
    Ok((chat_request(dialog, cx, &mut rec)?, rec.finish()))
}

pub fn to_messages(
    src: &a2a::MessageSendParams,
    history: &[a2a::Message],
    stream: bool,
    cx: &BridgeCx<'_>,
) -> Result<(messages::Request, LossyReport), BridgeError> {
    let mut rec = Recorder::new(cx.unsupported);
    let dialog = dialog(src, history, stream, cx, &mut rec)?;
    Ok((messages_request(dialog, cx, &mut rec)?, rec.finish()))
}

pub fn to_responses(
    src: &a2a::MessageSendParams,
    history: &[a2a::Message],
    stream: bool,
    cx: &BridgeCx<'_>,
) -> Result<(responses::Request, LossyReport), BridgeError> {
    let mut rec = Recorder::new(cx.unsupported);
    let dialog = dialog(src, history, stream, cx, &mut rec)?;
    Ok((responses_request(dialog, cx, &mut rec)?, rec.finish()))
}

fn dialog(
    src: &a2a::MessageSendParams,
    history: &[a2a::Message],
    stream: bool,
    cx: &BridgeCx<'_>,
    rec: &mut Recorder,
) -> Result<Dialog, BridgeError> {
    rec.unknown("", &src.extra, &[])?;
    if src.metadata.is_some() {
        rec.lossy("metadata");
    }
    if let Some(configuration) = &src.configuration {
        configuration_fields(configuration, rec)?;
    }
    if stream {
        rec.mapped("message_stream");
    }
    let turns = history
        .iter()
        .chain(std::iter::once(&src.message))
        .map(|message| turn(message, rec))
        .collect::<Result<_, _>>()?;
    Ok(Dialog {
        model: cx.target_model.to_owned(),
        turns,
        stream: stream.then_some(true),
        ..Dialog::default()
    })
}

fn configuration_fields(
    configuration: &a2a::MessageSendConfiguration,
    rec: &mut Recorder,
) -> Result<(), BridgeError> {
    rec.unknown("configuration", &configuration.extra, &[])?;
    rec.unsupported_if(
        configuration.push_notification_config.is_some(),
        "configuration.pushNotificationConfig",
    )?;
    rec.unsupported_if(
        configuration
            .accepted_output_modes
            .as_ref()
            .is_some_and(|modes| !modes.is_empty() && !modes.iter().any(|mode| is_text(mode))),
        "configuration.acceptedOutputModes",
    )?;
    // Applied by the task store to the task it returns (§8.23).
    if configuration.history_length.is_some() {
        rec.mapped("configuration.historyLength");
    }
    // A model call has no intermediate state, so every call completes before it answers.
    if configuration.blocking.is_some() {
        rec.mapped("configuration.blocking");
    }
    Ok(())
}

fn is_text(mode: &str) -> bool {
    mode == "text" || mode.starts_with("text/")
}

fn turn(message: &a2a::Message, rec: &mut Recorder) -> Result<Turn, BridgeError> {
    rec.unknown("message", &message.extra, &[])?;
    let role = match message.role.as_str() {
        "user" => Role::User,
        "agent" => Role::Assistant,
        _ => return Err(malformed("message.role")),
    };
    if message.metadata.is_some() {
        rec.lossy("message.metadata");
    }
    rec.unsupported_if(
        message.extensions.as_ref().is_some_and(|e| !e.is_empty()),
        "message.extensions",
    )?;
    rec.unsupported_if(
        message
            .reference_task_ids
            .as_ref()
            .is_some_and(|ids| !ids.is_empty()),
        "message.referenceTaskIds",
    )?;
    // The session affinity key (§8.3) and the task the reply continues (§8.23).
    if message.context_id.is_some() {
        rec.mapped("message.contextId");
    }
    if message.task_id.is_some() {
        rec.mapped("message.taskId");
    }
    let mut pieces = Vec::new();
    for part in &message.parts {
        pieces.extend(piece(part, rec)?);
    }
    Ok(Turn { role, pieces })
}

fn piece(part: &a2a::Part, rec: &mut Recorder) -> Result<Option<Piece>, BridgeError> {
    match part {
        a2a::Part::Text(text) => {
            text_fields(text.metadata.as_ref(), &text.extra, rec)?;
            Ok(Some(Piece::Text(text.text.clone())))
        }
        a2a::Part::Data(data) => {
            rec.unknown("message.parts", &data.extra, &[])?;
            if data.metadata.is_some() {
                rec.lossy("message.parts.metadata");
            }
            rec.lossy("message.parts.data");
            Ok(Some(Piece::Text(data.data.get().to_owned())))
        }
        a2a::Part::File(file) => {
            rec.unknown("message.parts", &file.extra, &[])?;
            if file.metadata.is_some() {
                rec.lossy("message.parts.metadata");
            }
            file_piece(&file.file, rec)
        }
        a2a::Part::Other(raw) => kindless(&from_raw::<Value>(raw, "message.parts")?, rec),
    }
}

fn text_fields(
    metadata: Option<&Value>,
    extra: &litellm_protocol::Extra,
    rec: &mut Recorder,
) -> Result<(), BridgeError> {
    rec.unknown("message.parts", extra, &[])?;
    if metadata.is_some() {
        rec.lossy("message.parts.metadata");
    }
    Ok(())
}

/// A part without a `kind` (or with kind `text`) is a text part, as the reference reads it
/// (`a2a_protocol/litellm_completion_bridge/transformation.py`); any other kind is not
/// converted. A `text` that is not a string is malformed (`a2a::Part` already refuses a non-string
/// `kind`).
fn kindless(part: &Value, rec: &mut Recorder) -> Result<Option<Piece>, BridgeError> {
    let kind = part.get("kind").and_then(Value::as_str).unwrap_or_default();
    if !matches!(kind, "" | "text") {
        rec.unsupported(&format!("message.parts.{kind}"))?;
        return Ok(None);
    }
    let Some(Value::String(text)) = part.get("text") else {
        return Err(malformed("message.parts.text"));
    };
    let extra: litellm_protocol::Extra = part
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(key, _)| !matches!(key.as_str(), "kind" | "text" | "metadata"))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    text_fields(part.get("metadata"), &extra, rec)?;
    Ok(Some(Piece::Text(text.clone())))
}

/// Images and PDFs become content blocks; a URI is fetched under the URL policy (§8.4).
fn file_piece(file: &a2a::File, rec: &mut Recorder) -> Result<Option<Piece>, BridgeError> {
    const FIELD: &str = "message.parts.file";
    let (data, mime_type, name, extra) = match file {
        a2a::File::Bytes(bytes) => (
            MediaData::Base64(bytes.bytes.clone()),
            &bytes.mime_type,
            &bytes.name,
            &bytes.extra,
        ),
        a2a::File::Uri(uri) => (
            MediaData::Url(uri.uri.clone()),
            &uri.mime_type,
            &uri.name,
            &uri.extra,
        ),
    };
    rec.unknown(FIELD, extra, &[])?;
    let fetchable = match &data {
        MediaData::Url(url) => super::is_http_url(url),
        MediaData::Base64(_) => true,
    };
    match mime_type {
        Some(media_type) if fetchable => Ok(Some(Piece::Media(Media {
            field: FIELD,
            media_type: media_type.clone(),
            data,
            name: name.clone(),
        }))),
        _ => {
            rec.unsupported(FIELD)?;
            Ok(None)
        }
    }
}

/// The A2A task a response or stream belongs to; the task store assigns both ids (§8.23).
#[derive(Debug, Clone, Copy)]
pub struct TaskIds<'a> {
    pub task_id: &'a str,
    pub context_id: &'a str,
}

/// A streamed A2A result (`message/stream`): the events the design names (§7.5.3).
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind")]
pub enum StreamEvent {
    #[serde(rename = "status-update")]
    Status {
        #[serde(rename = "taskId")]
        task_id: String,
        #[serde(rename = "contextId")]
        context_id: String,
        status: a2a::TaskStatus,
        r#final: bool,
    },
    #[serde(rename = "artifact-update")]
    Artifact {
        #[serde(rename = "taskId")]
        task_id: String,
        #[serde(rename = "contextId")]
        context_id: String,
        artifact: a2a::Artifact,
        append: bool,
        #[serde(rename = "lastChunk")]
        last_chunk: bool,
    },
}

fn text_part(text: String) -> a2a::Part {
    a2a::Part::Text(a2a::TextPart {
        text,
        metadata: None,
        extra: Extra::new(),
    })
}

fn stamp(created: u64) -> Option<String> {
    let seconds = i64::try_from(created).ok()?;
    jiff::Timestamp::from_second(seconds)
        .ok()
        .map(|at| at.to_string())
}

/// The task state a generation ends in: only `completed` and `failed` exist for a model call.
fn state_of(finish: Finish, rec: &mut Recorder) -> &'static str {
    match finish {
        Finish::Stop | Finish::Other | Finish::ToolCalls => "completed",
        Finish::Length => {
            rec.lossy("finish_reason");
            "completed"
        }
        Finish::ContentFilter => "failed",
    }
}

fn text_parts(parts: Vec<Out>, rec: &mut Recorder) -> Result<Vec<a2a::Part>, BridgeError> {
    let mut out = Vec::new();
    for part in parts {
        match part {
            Out::Text(text) => out.push(text_part(text)),
            Out::Refusal(text) => {
                rec.lossy("refusal");
                out.push(text_part(text));
            }
            Out::Thought(_) => rec.lossy("reasoning"),
            Out::Sealed(state) => rec.lossy(state.lost()),
            Out::Call { .. } => unrepresentable(rec, "tool_calls")?,
        }
    }
    Ok(out)
}

fn agent_message(task: &TaskIds<'_>, parts: Vec<a2a::Part>) -> a2a::Message {
    a2a::Message {
        kind: Some("message".to_owned()),
        role: "agent".to_owned(),
        parts,
        message_id: format!("{}-message", task.task_id),
        task_id: Some(task.task_id.to_owned()),
        context_id: Some(task.context_id.to_owned()),
        metadata: None,
        extensions: None,
        reference_task_ids: None,
        extra: Extra::new(),
    }
}

fn task_status(state: &str, message: Option<a2a::Message>, created: u64) -> a2a::TaskStatus {
    a2a::TaskStatus {
        state: state.to_owned(),
        message,
        timestamp: stamp(created),
        extra: Extra::new(),
    }
}

fn artifact(task: &TaskIds<'_>, parts: Vec<a2a::Part>) -> a2a::Artifact {
    a2a::Artifact {
        artifact_id: format!("{}-artifact", task.task_id),
        name: None,
        description: None,
        parts,
        metadata: None,
        extensions: None,
        extra: Extra::new(),
    }
}

fn a2a_task(
    reply: Reply,
    task: &TaskIds<'_>,
    cx: &ReplyCx<'_>,
    rec: &mut Recorder,
) -> Result<a2a::Task, ResponseError> {
    if reply.usage.is_some() {
        rec.lossy("usage");
    }
    let choice = only_choice(reply.choices, rec)?;
    let state = state_of(choice.finish, rec);
    let parts = text_parts(choice.parts, rec)?;
    let (message, artifacts) = match state {
        "failed" => (Some(agent_message(task, parts)), None),
        _ => (
            None,
            (!parts.is_empty()).then(|| vec![artifact(task, parts)]),
        ),
    };
    Ok(a2a::Task {
        id: task.task_id.to_owned(),
        context_id: task.context_id.to_owned(),
        status: task_status(state, message, cx.created),
        history: None,
        artifacts,
        metadata: None,
        kind: "task".to_owned(),
        extra: Extra::new(),
    })
}

fn respond_task<D>(
    dst: D,
    task: &TaskIds<'_>,
    cx: &ReplyCx<'_>,
    read: impl FnOnce(D, &ReplyCx<'_>, &mut Recorder) -> Result<Reply, ResponseError>,
) -> Result<(a2a::Task, LossyReport), ResponseError> {
    respond(dst, cx, read, |reply, cx, rec| {
        a2a_task(reply, task, cx, rec)
    })
}

pub fn from_chat(
    dst: chat::Response,
    task: &TaskIds<'_>,
    cx: &ReplyCx<'_>,
) -> Result<(a2a::Task, LossyReport), ResponseError> {
    respond_task(dst, task, cx, reply_from_chat)
}

pub fn from_messages(
    dst: messages::Response,
    task: &TaskIds<'_>,
    cx: &ReplyCx<'_>,
) -> Result<(a2a::Task, LossyReport), ResponseError> {
    respond_task(dst, task, cx, reply_from_messages)
}

pub fn from_responses(
    dst: responses::Response,
    task: &TaskIds<'_>,
    cx: &ReplyCx<'_>,
) -> Result<(a2a::Task, LossyReport), ResponseError> {
    respond_task(dst, task, cx, reply_from_responses)
}

/// Text arrives as `artifact-update` chunks, the last marked `lastChunk`, so one chunk is held
/// back until the next one or the end shows whether it is the last.
pub(super) struct A2aWriter {
    task_id: String,
    context_id: String,
    created: u64,
    held: Option<String>,
    sent: bool,
    finish: Finish,
    refusal: String,
}

impl A2aWriter {
    pub(super) fn new(task: &TaskIds<'_>, created: u64) -> A2aWriter {
        A2aWriter {
            task_id: task.task_id.to_owned(),
            context_id: task.context_id.to_owned(),
            created,
            held: None,
            sent: false,
            finish: Finish::Stop,
            refusal: String::new(),
        }
    }

    fn ids(&self) -> TaskIds<'_> {
        TaskIds {
            task_id: &self.task_id,
            context_id: &self.context_id,
        }
    }

    fn status(&self, state: &str, message: Option<a2a::Message>, last: bool) -> StreamEvent {
        StreamEvent::Status {
            task_id: self.task_id.clone(),
            context_id: self.context_id.clone(),
            status: task_status(state, message, self.created),
            r#final: last,
        }
    }

    fn chunk(&mut self, text: String, last: bool) -> StreamEvent {
        let append = self.sent;
        self.sent = true;
        StreamEvent::Artifact {
            task_id: self.task_id.clone(),
            context_id: self.context_id.clone(),
            artifact: artifact(&self.ids(), vec![text_part(text)]),
            append,
            last_chunk: last,
        }
    }

    fn push_text(&mut self, text: String) -> Vec<StreamEvent> {
        match self.held.replace(text) {
            Some(previous) => vec![self.chunk(previous, false)],
            None => Vec::new(),
        }
    }
}

impl Writer for A2aWriter {
    type Event = StreamEvent;

    fn push(&mut self, ev: Ev, rec: &mut Recorder) -> Result<Vec<StreamEvent>, StreamFault> {
        match ev {
            Ev::Start { .. } => Ok(vec![self.status("working", None, false)]),
            Ev::Text { text, .. } => Ok(self.push_text(text)),
            Ev::Refusal { text, .. } => {
                rec.lossy("refusal");
                self.refusal.push_str(&text);
                Ok(self.push_text(text))
            }
            Ev::Thought { .. } => {
                rec.lossy("reasoning");
                Ok(Vec::new())
            }
            Ev::Sealed { state, .. } => {
                rec.lossy(state.lost());
                Ok(Vec::new())
            }
            Ev::ToolStart { .. } => {
                refuse_stream(rec, "tool_calls")?;
                Ok(Vec::new())
            }
            Ev::ToolArgs { .. } => Ok(Vec::new()),
            Ev::Finish { finish, .. } => {
                self.finish = finish;
                Ok(Vec::new())
            }
            Ev::Usage(_) => {
                rec.lossy("usage");
                Ok(Vec::new())
            }
            Ev::End => {
                let mut out = Vec::new();
                if let Some(last) = self.held.take() {
                    out.push(self.chunk(last, true));
                }
                let state = state_of(self.finish, rec);
                let message = (state == "failed")
                    .then(|| agent_message(&self.ids(), vec![text_part(self.refusal.clone())]));
                out.push(self.status(state, message, true));
                Ok(out)
            }
        }
    }
}

pub fn stream_from_chat<S>(
    dst: S,
    task: &TaskIds<'_>,
    cx: &ReplyCx<'_>,
) -> impl Stream<Item = Result<Streamed<StreamEvent>, StreamFault>> + use<S>
where
    S: Stream<Item = Result<chat::Chunk, StreamFault>>,
{
    drive(
        dst,
        ChatReader::new(cx.ids),
        A2aWriter::new(task, cx.created),
        cx.bridge.unsupported,
    )
}

pub fn stream_from_messages<S>(
    dst: S,
    task: &TaskIds<'_>,
    cx: &ReplyCx<'_>,
) -> impl Stream<Item = Result<Streamed<StreamEvent>, StreamFault>> + use<S>
where
    S: Stream<Item = Result<messages::StreamEvent, StreamFault>>,
{
    drive(
        dst,
        MessagesReader::new(cx.ids),
        A2aWriter::new(task, cx.created),
        cx.bridge.unsupported,
    )
}

pub fn stream_from_responses<S>(
    dst: S,
    task: &TaskIds<'_>,
    cx: &ReplyCx<'_>,
) -> impl Stream<Item = Result<Streamed<StreamEvent>, StreamFault>> + use<S>
where
    S: Stream<Item = Result<responses::StreamEvent, StreamFault>>,
{
    drive(
        dst,
        ResponsesReader::new(cx.ids),
        A2aWriter::new(task, cx.created),
        cx.bridge.unsupported,
    )
}
