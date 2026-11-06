//! The content-filter presentation of a guardrail block (§8.20.6): HTTP 200 with the protocol's
//! own "stopped by a content filter" ending (OpenAI `finish_reason = content_filter`, Anthropic
//! `stop_reason = refusal`, Responses `incomplete_details.reason = content_filter`). The usage is
//! what the call settled on.

use axum::body::Bytes;
use bytes::BytesMut;
use http::{HeaderMap, HeaderValue, StatusCode, header};
use litellm_domain::guardrails::block::GuardrailBlocked;
use litellm_util::framer::SseError;
use litellm_util::framer::sse::{SseEvent, encode_event};
use serde_json::{Value, json};

const DONE_DATA: &str = "[DONE]";
const FILTER_REASON: &str = "content_filter";
const REFUSAL: &str = "refusal";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentFilterProtocol {
    Chat,
    Messages,
    Responses,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SettledUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

impl SettledUsage {
    fn total(&self) -> u64 {
        self.input_tokens.saturating_add(self.output_tokens)
    }
}

/// The identity of the call the block ended; `created` is Unix seconds.
#[derive(Debug, Clone, Copy)]
pub struct CallIdentity<'a> {
    pub id: &'a str,
    pub model: &'a str,
    pub created: i64,
    pub usage: SettledUsage,
}

/// Where the client stands in the stream when the block ends it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamPosition {
    NotStarted,
    /// The opening events were sent; `open_block` is the Anthropic content block still open.
    Started {
        open_block: Option<u32>,
    },
}

fn json_headers() -> HeaderMap {
    HeaderMap::from_iter([(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    )])
}

fn chat_message(blocked: &GuardrailBlocked, call: &CallIdentity<'_>) -> Value {
    json!({
        "id": call.id,
        "object": "chat.completion",
        "created": call.created,
        "model": call.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": blocked.public_reason(), "refusal": null},
            "finish_reason": FILTER_REASON,
        }],
        "usage": {
            "prompt_tokens": call.usage.input_tokens,
            "completion_tokens": call.usage.output_tokens,
            "total_tokens": call.usage.total(),
        },
    })
}

fn messages_message(blocked: &GuardrailBlocked, call: &CallIdentity<'_>) -> Value {
    json!({
        "id": call.id,
        "type": "message",
        "role": "assistant",
        "model": call.model,
        "content": [{"type": "text", "text": blocked.public_reason()}],
        "stop_reason": REFUSAL,
        "stop_sequence": null,
        "usage": {
            "input_tokens": call.usage.input_tokens,
            "output_tokens": call.usage.output_tokens,
        },
    })
}

fn responses_object(blocked: Option<&GuardrailBlocked>, call: &CallIdentity<'_>) -> Value {
    let output: Vec<Value> = blocked
        .map(|b| {
            json!({
                "type": "message",
                "id": format!("msg_{}", call.id),
                "status": "incomplete",
                "role": "assistant",
                "content": [{"type": "output_text", "text": b.public_reason(), "annotations": []}],
            })
        })
        .into_iter()
        .collect();
    json!({
        "id": call.id,
        "object": "response",
        "created_at": call.created,
        "status": "incomplete",
        "model": call.model,
        "incomplete_details": {"reason": FILTER_REASON},
        "output": output,
        "usage": {
            "input_tokens": call.usage.input_tokens,
            "output_tokens": call.usage.output_tokens,
            "total_tokens": call.usage.total(),
        },
    })
}

/// The non-streaming answer: HTTP 200 with the protocol's content-filter ending.
pub fn response(
    blocked: &GuardrailBlocked,
    protocol: ContentFilterProtocol,
    call: &CallIdentity<'_>,
) -> (StatusCode, HeaderMap, Bytes) {
    let body = match protocol {
        ContentFilterProtocol::Chat => chat_message(blocked, call),
        ContentFilterProtocol::Messages => messages_message(blocked, call),
        ContentFilterProtocol::Responses => responses_object(Some(blocked), call),
    };
    (
        StatusCode::OK,
        json_headers(),
        Bytes::from(body.to_string()),
    )
}

fn raw_frame(name: Option<&str>, data: &str) -> Result<Bytes, SseError> {
    let mut out = BytesMut::new();
    encode_event(
        SseEvent {
            event: name.map(str::to_owned),
            data: data.to_owned(),
            id: None,
            retry: None,
        },
        &mut out,
    )?;
    Ok(out.freeze())
}

fn frame(name: Option<&str>, body: &Value) -> Result<Bytes, SseError> {
    raw_frame(name, &body.to_string())
}

fn chat_chunk(call: &CallIdentity<'_>, delta: Value, finish: Option<&str>) -> Value {
    let mut chunk = json!({
        "id": call.id,
        "object": "chat.completion.chunk",
        "created": call.created,
        "model": call.model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    });
    if finish.is_some() {
        chunk["usage"] = json!({
            "prompt_tokens": call.usage.input_tokens,
            "completion_tokens": call.usage.output_tokens,
            "total_tokens": call.usage.total(),
        });
    }
    chunk
}

fn chat_frames(
    blocked: &GuardrailBlocked,
    call: &CallIdentity<'_>,
    position: StreamPosition,
) -> Result<Vec<Bytes>, SseError> {
    let opening = match position {
        StreamPosition::NotStarted => Some(frame(
            None,
            &chat_chunk(
                call,
                json!({"role": "assistant", "content": blocked.public_reason()}),
                None,
            ),
        )?),
        StreamPosition::Started { .. } => None,
    };
    let finish = frame(None, &chat_chunk(call, json!({}), Some(FILTER_REASON)))?;
    let done = raw_frame(None, DONE_DATA)?;
    Ok(opening.into_iter().chain([finish, done]).collect())
}

fn messages_frames(
    blocked: &GuardrailBlocked,
    call: &CallIdentity<'_>,
    position: StreamPosition,
) -> Result<Vec<Bytes>, SseError> {
    let closing_block = match position {
        StreamPosition::NotStarted => Some(0),
        StreamPosition::Started { open_block } => open_block,
    };
    let opening: Vec<Bytes> = match position {
        StreamPosition::NotStarted => vec![
            frame(
                Some("message_start"),
                &json!({
                    "type": "message_start",
                    "message": {
                        "id": call.id,
                        "type": "message",
                        "role": "assistant",
                        "model": call.model,
                        "content": [],
                        "stop_reason": null,
                        "stop_sequence": null,
                        "usage": {"input_tokens": call.usage.input_tokens, "output_tokens": 0},
                    },
                }),
            )?,
            frame(
                Some("content_block_start"),
                &json!({
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                }),
            )?,
            frame(
                Some("content_block_delta"),
                &json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": blocked.public_reason()},
                }),
            )?,
        ],
        StreamPosition::Started { .. } => Vec::new(),
    };
    let block_stop = closing_block
        .map(|index| {
            frame(
                Some("content_block_stop"),
                &json!({"type": "content_block_stop", "index": index}),
            )
        })
        .transpose()?;
    let delta = frame(
        Some("message_delta"),
        &json!({
            "type": "message_delta",
            "delta": {"stop_reason": REFUSAL, "stop_sequence": null},
            "usage": {
                "input_tokens": call.usage.input_tokens,
                "output_tokens": call.usage.output_tokens,
            },
        }),
    )?;
    let stop = frame(Some("message_stop"), &json!({"type": "message_stop"}))?;
    Ok(opening
        .into_iter()
        .chain(block_stop)
        .chain([delta, stop])
        .collect())
}

fn responses_frames(
    blocked: &GuardrailBlocked,
    call: &CallIdentity<'_>,
    position: StreamPosition,
) -> Result<Vec<Bytes>, SseError> {
    let opening = match position {
        StreamPosition::NotStarted => {
            let mut created = responses_object(None, call);
            created["status"] = json!("in_progress");
            created["incomplete_details"] = Value::Null;
            created["usage"] = Value::Null;
            Some(frame(
                Some("response.created"),
                &json!({"type": "response.created", "response": created}),
            )?)
        }
        StreamPosition::Started { .. } => None,
    };
    let incomplete = frame(
        Some("response.incomplete"),
        &json!({
            "type": "response.incomplete",
            "response": responses_object(Some(blocked), call),
        }),
    )?;
    Ok(opening.into_iter().chain([incomplete]).collect())
}

/// The frames that end a stream with the protocol's content-filter ending. The caller writes
/// them as the whole stream (`NotStarted`) or after the frames the client already has.
pub fn stream_frames(
    blocked: &GuardrailBlocked,
    protocol: ContentFilterProtocol,
    call: &CallIdentity<'_>,
    position: StreamPosition,
) -> Result<Vec<Bytes>, SseError> {
    match protocol {
        ContentFilterProtocol::Chat => chat_frames(blocked, call, position),
        ContentFilterProtocol::Messages => messages_frames(blocked, call, position),
        ContentFilterProtocol::Responses => responses_frames(blocked, call, position),
    }
}
