//! B10: A2A `message/send` and `message/stream` → chat / messages / responses (§7.5.3). The
//! method decides streaming; earlier turns of the context are expanded from the A2A task store
//! and passed as `history`, oldest first (§8.23).

use litellm_protocol::{a2a, chat, messages, responses};
use serde_json::Value;

use super::{
    BridgeCx, BridgeError, LossyReport, Recorder,
    b7::{
        Dialog, Media, MediaData, Piece, Role, Turn, chat_request, messages_request,
        responses_request,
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
