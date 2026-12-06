//! `/v1/messages` (design §8.18.3).

use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::cache::{BreakpointDialect, CachePolicy, Marking, tool_marks};
use litellm_domain::controls::MockControls;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::continuation::{DeltaFacts, LastTurn, PrefillPlan, prefill_plan};
use litellm_ports::provider::{Call, CallResult, FrozenBody, Protocol, ProviderPorts};
use litellm_protocol::messages::{self, Content, ContentBlock, Delta, StreamEvent};
use litellm_protocol::{Extra, Nullable};
use serde_json::json;
use serde_json::value::RawValue;

use litellm_domain::router::commit::EventKind;

use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use litellm_protocol::{chat, responses};

use super::mock_stream::pieces;
use super::{CallEndpoint, Identity, Join, MOCK_TEXT, SeamOutput, decode_values, encode_values};
use crate::bridge::b7::{ReplyCx, ResponseError, StreamFault, Streamed};
use crate::bridge::{Bridge, BridgeCx, BridgeError, LossyReport, b3, b4};
use crate::error::AppError;

pub struct MessagesEndpoint;

impl CallEndpoint for MessagesEndpoint {
    type Req = messages::Request;
    type Resp = messages::Response;
    type Chunk = messages::StreamEvent;
    const PROTOCOL: Protocol = Protocol::Messages;
    const DONE: Option<&'static [u8]> = None;

    fn unknown_keys(req: &messages::Request) -> Vec<String> {
        super::extra_gate::messages_keys(req)
    }

    fn top_extra(req: &mut messages::Request) -> Option<&mut Extra> {
        Some(&mut req.extra)
    }

    fn model(req: &messages::Request) -> &str {
        &req.model
    }

    fn serves_bridge(bridge: Bridge) -> bool {
        matches!(bridge, Bridge::B3 | Bridge::B4)
    }

    fn to_chat(
        req: &messages::Request,
        cx: &BridgeCx<'_>,
    ) -> Option<Result<(chat::Request, LossyReport), BridgeError>> {
        Some(b3::request(req, cx))
    }

    fn from_chat_response(
        resp: chat::Response,
        cx: &ReplyCx<'_>,
    ) -> Option<Result<(messages::Response, LossyReport), ResponseError>> {
        Some(b3::response(resp, cx))
    }

    fn from_chat_stream(
        stream: BoxStream<'static, Result<chat::Chunk, StreamFault>>,
        cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<StreamEvent>, StreamFault>>> {
        Some(b3::stream(stream, cx).boxed())
    }

    fn to_responses(
        req: &messages::Request,
        cx: &BridgeCx<'_>,
    ) -> Option<Result<(responses::Request, LossyReport), BridgeError>> {
        Some(b4::request(req, cx))
    }

    fn from_responses_response(
        resp: responses::Response,
        cx: &ReplyCx<'_>,
    ) -> Option<Result<(messages::Response, LossyReport), ResponseError>> {
        Some(b4::response(resp, cx))
    }

    fn from_responses_stream(
        stream: BoxStream<'static, Result<responses::StreamEvent, StreamFault>>,
        cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<StreamEvent>, StreamFault>>> {
        Some(b4::stream(stream, cx).boxed())
    }

    fn max_tokens(req: &messages::Request) -> Option<u64> {
        Some(req.max_tokens)
    }

    fn n(_: &messages::Request) -> u32 {
        1
    }

    fn stream(req: &messages::Request) -> bool {
        req.stream == Some(true)
    }

    fn output_cap_param(_: &messages::Request) -> &'static str {
        "max_tokens"
    }

    fn set_output_cap(req: &mut messages::Request, cap: u64, _: &str) {
        req.max_tokens = cap;
    }

    fn frozen_body(req: &messages::Request) -> FrozenBody {
        FrozenBody::Messages(req.clone())
    }

    fn identities(req: &messages::Request) -> RequestIdentities {
        RequestIdentities {
            header: None,
            body_user: None,
            anthropic_user_id: req.metadata.as_ref().and_then(|m| m.user_id.clone()),
            safety_identifier: None,
        }
    }

    fn prefix_messages(req: &messages::Request) -> Vec<Vec<u8>> {
        req.messages
            .iter()
            .filter_map(|m| serde_json::to_vec(m).ok())
            .collect()
    }

    fn estimate_text(req: &messages::Request) -> String {
        let system = req.system.as_ref().map_or("", |s| s.get());
        let messages = serde_json::to_string(&req.messages).unwrap_or_default();
        format!("{system}{messages}")
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, messages::Request>,
    ) -> Option<CallResult<'a, messages::Response, messages::StreamEvent>> {
        ports.messages.as_ref().map(|port| port.messages(call))
    }

    fn kind(chunk: &StreamEvent) -> EventKind {
        match chunk {
            StreamEvent::ContentBlockDelta(_) => EventKind::Content,
            StreamEvent::MessageDelta(_) => EventKind::Usage,
            StreamEvent::MessageStop(_) => EventKind::Terminal,
            StreamEvent::Error(_) => EventKind::Error,
            StreamEvent::MessageStart(_)
            | StreamEvent::ContentBlockStart(_)
            | StreamEvent::ContentBlockStop(_)
            | StreamEvent::Ping(_)
            | StreamEvent::Other(_) => EventKind::Meta,
        }
    }

    fn in_band_error_class(chunk: &StreamEvent) -> UpstreamErrorClass {
        match chunk {
            StreamEvent::Error(event) => match event.error.kind.as_str() {
                "overloaded_error" => UpstreamErrorClass::Overloaded,
                "rate_limit_error" => UpstreamErrorClass::RateLimited,
                _ => UpstreamErrorClass::Server,
            },
            _ => UpstreamErrorClass::Server,
        }
    }

    fn event_name(chunk: &StreamEvent) -> Option<String> {
        let name = match chunk {
            StreamEvent::MessageStart(_) => "message_start",
            StreamEvent::ContentBlockStart(_) => "content_block_start",
            StreamEvent::ContentBlockDelta(_) => "content_block_delta",
            StreamEvent::ContentBlockStop(_) => "content_block_stop",
            StreamEvent::MessageDelta(_) => "message_delta",
            StreamEvent::MessageStop(_) => "message_stop",
            StreamEvent::Ping(_) => "ping",
            StreamEvent::Error(_) => "error",
            StreamEvent::Other(raw) => {
                return serde_json::from_str::<serde_json::Value>(raw.get())
                    .ok()
                    .and_then(|value| {
                        value
                            .get("type")
                            .and_then(|kind| kind.as_str().map(str::to_owned))
                    });
            }
        };
        Some(name.to_owned())
    }

    fn generated_text(chunk: &StreamEvent, out: &mut String) {
        let StreamEvent::ContentBlockDelta(event) = chunk else {
            return;
        };
        match &event.delta {
            Delta::Text(delta) => out.push_str(&delta.text),
            Delta::InputJson(delta) => out.push_str(&delta.partial_json),
            Delta::Thinking(delta) => out.push_str(&delta.thinking),
            Delta::Signature(_) | Delta::Citations(_) | Delta::Other(_) => {}
        }
    }

    fn observed_input(chunk: &StreamEvent) -> Option<u64> {
        let StreamEvent::MessageStart(event) = chunk else {
            return None;
        };
        event
            .message
            .usage
            .value()
            .and_then(|usage| usage.input_tokens.value().copied())
    }

    fn requested_usage(_: &messages::Request) -> bool {
        true
    }

    fn inject_usage(_: &mut messages::Request) {}

    fn inject_cache_control(
        req: &mut messages::Request,
        policy: &CachePolicy,
        dialect: BreakpointDialect,
    ) -> Result<usize, AppError> {
        if dialect != BreakpointDialect::Anthropic {
            return Ok(0);
        }
        let encoding = |_| AppError::Internal("request encoding");
        let mut messages = encode_values(&req.messages)?;
        let mut system = req
            .system
            .as_ref()
            .map(|raw| serde_json::from_str::<serde_json::Value>(raw.get()))
            .transpose()
            .map_err(encoding)?;
        let tools = req.tools.as_deref().map_or(Ok(0), |tools| {
            encode_values(tools).map(|tools| tool_marks(&tools))
        })?;
        let added = policy.inject_cache_control(Marking {
            messages: &mut messages,
            system: system.as_mut(),
            external: tools + usize::from(req.cache_control.is_some()),
            dialect,
        });
        if added == 0 {
            return Ok(0);
        }
        req.messages = decode_values(&messages)?;
        req.system = system
            .map(|system| RawValue::from_string(system.to_string()))
            .transpose()
            .map_err(encoding)?;
        Ok(added)
    }

    fn prompt_cache_body(req: &messages::Request) -> Option<serde_json::Value> {
        serde_json::to_value(req).ok()
    }

    fn strip_usage(chunk: StreamEvent) -> Option<StreamEvent> {
        Some(chunk)
    }

    fn delta_facts(chunk: &StreamEvent) -> DeltaFacts {
        match chunk {
            StreamEvent::ContentBlockStart(event) => match &event.content_block {
                ContentBlock::Text(_) => DeltaFacts::default(),
                ContentBlock::ToolUse(_) | ContentBlock::ServerToolUse(_) => DeltaFacts {
                    tool_call: true,
                    ..DeltaFacts::default()
                },
                ContentBlock::Thinking(_) | ContentBlock::RedactedThinking(_) => DeltaFacts {
                    reasoning: true,
                    ..DeltaFacts::default()
                },
                ContentBlock::Image(_)
                | ContentBlock::Document(_)
                | ContentBlock::SearchResult(_)
                | ContentBlock::ToolResult(_)
                | ContentBlock::Other(_) => DeltaFacts {
                    other_block: true,
                    ..DeltaFacts::default()
                },
            },
            StreamEvent::ContentBlockDelta(event) => match &event.delta {
                Delta::Text(_) => DeltaFacts::default(),
                Delta::InputJson(_) => DeltaFacts {
                    tool_call: true,
                    ..DeltaFacts::default()
                },
                Delta::Thinking(_) | Delta::Signature(_) => DeltaFacts {
                    reasoning: true,
                    ..DeltaFacts::default()
                },
                Delta::Citations(_) => DeltaFacts {
                    annotation: true,
                    ..DeltaFacts::default()
                },
                Delta::Other(_) => DeltaFacts {
                    other_block: true,
                    ..DeltaFacts::default()
                },
            },
            StreamEvent::MessageDelta(event) => DeltaFacts {
                finished: event.delta.stop_reason.value().is_some(),
                ..DeltaFacts::default()
            },
            StreamEvent::MessageStart(_)
            | StreamEvent::ContentBlockStop(_)
            | StreamEvent::MessageStop(_)
            | StreamEvent::Ping(_)
            | StreamEvent::Error(_)
            | StreamEvent::Other(_) => DeltaFacts::default(),
        }
    }

    fn answer_text(chunk: &StreamEvent) -> Option<&str> {
        match chunk {
            StreamEvent::ContentBlockDelta(event) => match &event.delta {
                Delta::Text(delta) => Some(delta.text.as_str()),
                _ => None,
            },
            _ => None,
        }
    }

    fn constrains_output(req: &messages::Request) -> bool {
        req.tool_choice
            .as_ref()
            .is_some_and(|choice| choice.kind == "any" || choice.kind == "tool")
            || req
                .thinking
                .as_ref()
                .is_some_and(|thinking| thinking.kind != "disabled")
            || req.output_config.is_some()
    }

    fn with_prefill(req: &messages::Request, written: &str) -> Option<(messages::Request, String)> {
        let last = req.messages.last().map(last_turn);
        let mut next = req.clone();
        let prefill = match prefill_plan(last.as_ref(), written)? {
            PrefillPlan::Append => {
                next.messages.push(assistant_turn(written)?);
                written.to_owned()
            }
            PrefillPlan::ExtendTrailingPrefix(text) => {
                *next.messages.last_mut()? = assistant_turn(&text)?;
                text
            }
        };
        Some((next, prefill))
    }

    fn join(chunk: StreamEvent, join: &mut Join) -> Option<StreamEvent> {
        match chunk {
            StreamEvent::MessageStart(_) => None,
            StreamEvent::ContentBlockStart(event)
                if event.index == 0 && matches!(event.content_block, ContentBlock::Text(_)) =>
            {
                None
            }
            StreamEvent::ContentBlockDelta(mut event) => {
                if let Delta::Text(delta) = &mut event.delta {
                    match join.seam.accept(&delta.text) {
                        SeamOutput::Emit(text) if !text.is_empty() => delta.text = text,
                        SeamOutput::Emit(_) | SeamOutput::Hold => return None,
                    }
                }
                Some(StreamEvent::ContentBlockDelta(event))
            }
            StreamEvent::MessageDelta(mut event) => {
                if let Some(usage) = &mut event.usage {
                    usage.output_tokens = usage
                        .output_tokens
                        .map(|n| n.saturating_add(join.prior.output));
                    if let Nullable::Value(input) = &mut usage.input_tokens {
                        *input = input.saturating_add(join.prior.prompt);
                    }
                }
                Some(StreamEvent::MessageDelta(event))
            }
            other => Some(other),
        }
    }

    fn ends_text(chunk: &StreamEvent) -> bool {
        matches!(
            chunk,
            StreamEvent::ContentBlockStop(_)
                | StreamEvent::MessageDelta(_)
                | StreamEvent::MessageStop(_)
        )
    }

    fn text_chunk(_: Option<&Identity>, text: &str) -> Option<StreamEvent> {
        serde_json::from_value(json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": { "type": "text_delta", "text": text },
        }))
        .ok()
    }

    fn mock_response(
        _: &messages::Request,
        model: &str,
        mock: &MockControls,
        id: &str,
        _: u64,
    ) -> Result<messages::Response, serde_json::Error> {
        let text = mock.response.as_deref().unwrap_or(MOCK_TEXT);
        serde_json::from_value(json!({
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{ "type": "text", "text": text }],
            "stop_reason": "end_turn",
            "usage": { "input_tokens": 0, "output_tokens": 0 },
        }))
    }

    fn mock_chunks(
        model: &str,
        mock: &MockControls,
        id: &str,
        _: u64,
    ) -> Result<Vec<StreamEvent>, serde_json::Error> {
        let text = mock.response.as_deref().unwrap_or(MOCK_TEXT);
        let mut values = vec![
            json!({
                "type": "message_start",
                "message": {
                    "id": id, "type": "message", "role": "assistant", "model": model,
                    "content": [], "stop_reason": null,
                    "usage": { "input_tokens": 0, "output_tokens": 0 },
                },
            }),
            json!({
                "type": "content_block_start", "index": 0,
                "content_block": { "type": "text", "text": "" },
            }),
        ];
        values.extend(pieces(text).into_iter().map(|piece| {
            json!({
                "type": "content_block_delta", "index": 0,
                "delta": { "type": "text_delta", "text": piece },
            })
        }));
        values.push(json!({ "type": "content_block_stop", "index": 0 }));
        values.push(json!({
            "type": "message_delta",
            "delta": { "stop_reason": "end_turn", "stop_sequence": null },
            "usage": { "output_tokens": 0 },
        }));
        values.push(json!({ "type": "message_stop" }));
        values.into_iter().map(serde_json::from_value).collect()
    }
}

/// The last turn of a messages request, as the continuation rules read it: a trailing assistant
/// turn is itself a prefill.
fn last_turn(message: &messages::Message) -> LastTurn {
    LastTurn {
        assistant: message.role == "assistant",
        prefix: true,
        text: match message.parsed_content() {
            Ok(Content::Text(text)) => Some(text),
            Ok(Content::Blocks(blocks)) => match blocks.as_slice() {
                [ContentBlock::Text(block)] => Some(block.text.clone()),
                _ => None,
            },
            Err(_) => None,
        },
    }
}

/// An assistant turn that continues `text`; the upstream is given it without trailing whitespace,
/// which Anthropic refuses and writes again itself.
fn assistant_turn(text: &str) -> Option<messages::Message> {
    let trimmed = text.trim_end();
    if trimmed.is_empty() {
        return None;
    }
    let content = RawValue::from_string(serde_json::to_string(trimmed).ok()?).ok()?;
    Some(messages::Message {
        role: "assistant".to_owned(),
        content,
        extra: Extra::new(),
    })
}
