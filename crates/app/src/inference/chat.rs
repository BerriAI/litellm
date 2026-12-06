//! `/v1/chat/completions` (design §8.18.3).

use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::cache::{BreakpointDialect, CachePolicy, Marking, tool_marks};
use litellm_domain::controls::MockControls;
use litellm_domain::router::continuation::{DeltaFacts, LastTurn, PrefillPlan, prefill_plan};
use litellm_ports::provider::{Call, CallResult, FrozenBody, Protocol, ProviderPorts};
use litellm_protocol::{Nullable, chat, messages, responses, sse};
use serde_json::json;
use serde_json::value::RawValue;

use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use litellm_domain::router::commit::EventKind;
use litellm_domain::usage::Usage;

use super::mock_stream::pieces;
use super::stream::{inject_include_usage, strip_usage_chunk};
use super::{CallEndpoint, Identity, Join, MOCK_TEXT, SeamOutput, decode_values, encode_values};
use crate::bridge::b1::JsonAnswer;
use crate::bridge::b7::{ReplyCx, ResponseError, StreamFault, Streamed};
use crate::bridge::{Bridge, BridgeCx, BridgeError, LossyReport, b1, b2};
use crate::error::AppError;

pub struct ChatEndpoint;

impl CallEndpoint for ChatEndpoint {
    type Req = chat::Request;
    type Resp = chat::Response;
    type Chunk = chat::Chunk;
    const PROTOCOL: Protocol = Protocol::Chat;
    const DONE: Option<&'static [u8]> = Some(sse::DONE);

    fn unknown_keys(req: &chat::Request) -> Vec<String> {
        super::extra_gate::chat_keys(req)
    }

    fn top_extra(req: &mut chat::Request) -> Option<&mut litellm_protocol::Extra> {
        Some(&mut req.extra)
    }

    fn model(req: &chat::Request) -> &str {
        &req.model
    }

    fn serves_bridge(bridge: Bridge) -> bool {
        matches!(bridge, Bridge::B1 | Bridge::B2)
    }

    fn to_messages(
        req: &chat::Request,
        cx: &BridgeCx<'_>,
    ) -> Option<Result<(messages::Request, LossyReport), BridgeError>> {
        Some(b1::request(req, cx))
    }

    fn json_answer(req: &chat::Request, sent: &messages::Request) -> JsonAnswer {
        JsonAnswer::of(req, sent)
    }

    fn from_messages_response(
        resp: messages::Response,
        cx: &ReplyCx<'_>,
    ) -> Option<Result<(chat::Response, LossyReport), ResponseError>> {
        Some(b1::response(resp, cx, cx.json_answer))
    }

    fn from_messages_stream(
        stream: BoxStream<'static, Result<messages::StreamEvent, StreamFault>>,
        cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<chat::Chunk>, StreamFault>>> {
        Some(b1::stream(stream, cx, cx.json_answer).boxed())
    }

    fn to_responses(
        req: &chat::Request,
        cx: &BridgeCx<'_>,
    ) -> Option<Result<(responses::Request, LossyReport), BridgeError>> {
        Some(b2::request(req, cx))
    }

    fn from_responses_response(
        resp: responses::Response,
        cx: &ReplyCx<'_>,
    ) -> Option<Result<(chat::Response, LossyReport), ResponseError>> {
        Some(b2::response(resp, cx))
    }

    fn from_responses_stream(
        stream: BoxStream<'static, Result<responses::StreamEvent, StreamFault>>,
        cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<chat::Chunk>, StreamFault>>> {
        Some(b2::stream(stream, cx).boxed())
    }

    fn max_tokens(req: &chat::Request) -> Option<u64> {
        match (req.max_completion_tokens, req.max_tokens) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    fn n(req: &chat::Request) -> u32 {
        req.n.unwrap_or(1)
    }

    fn stream(req: &chat::Request) -> bool {
        req.stream == Some(true)
    }

    fn output_cap_param(req: &chat::Request) -> &'static str {
        if req.max_completion_tokens.is_some() {
            "max_completion_tokens"
        } else {
            "max_tokens"
        }
    }

    fn set_output_cap(req: &mut chat::Request, cap: u64, param: &str) {
        let completion = param == "max_completion_tokens" || req.max_completion_tokens.is_some();
        let plain = param != "max_completion_tokens" || req.max_tokens.is_some();
        if completion {
            req.max_completion_tokens = Some(cap);
        }
        if plain {
            req.max_tokens = Some(cap);
        }
    }

    fn frozen_body(req: &chat::Request) -> FrozenBody {
        FrozenBody::Chat(req.clone())
    }

    fn identities(req: &chat::Request) -> RequestIdentities {
        RequestIdentities {
            header: None,
            body_user: req.user.clone(),
            anthropic_user_id: None,
            safety_identifier: req
                .extra
                .get("safety_identifier")
                .and_then(|v| v.as_str())
                .map(str::to_owned),
        }
    }

    fn prefix_messages(req: &chat::Request) -> Vec<Vec<u8>> {
        req.messages
            .iter()
            .filter_map(|m| serde_json::to_vec(m).ok())
            .collect()
    }

    fn estimate_text(req: &chat::Request) -> String {
        serde_json::to_string(&req.messages).unwrap_or_default()
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, chat::Request>,
    ) -> Option<CallResult<'a, chat::Response, chat::Chunk>> {
        ports.chat.as_ref().map(|port| port.chat(call))
    }

    fn kind(chunk: &chat::Chunk) -> EventKind {
        if chunk.carries_content() {
            EventKind::Content
        } else if chunk.choices.is_empty() {
            if chunk.usage.value().is_some() {
                EventKind::Usage
            } else {
                EventKind::Meta
            }
        } else {
            EventKind::Meta
        }
    }

    fn event_name(_: &chat::Chunk) -> Option<String> {
        None
    }

    fn generated_text(chunk: &chat::Chunk, out: &mut String) {
        chunk.choices.iter().for_each(|choice| {
            let delta = &choice.delta;
            [delta.content.value(), delta.refusal.value()]
                .into_iter()
                .flatten()
                .chain(delta.reasoning_content.as_ref())
                .for_each(|text| out.push_str(text));
            delta.tool_calls.iter().flatten().for_each(|call| {
                call.function.iter().for_each(|function| {
                    [function.name.as_ref(), function.arguments.as_ref()]
                        .into_iter()
                        .flatten()
                        .for_each(|text| out.push_str(text));
                });
            });
        });
    }

    fn observed_input(_: &chat::Chunk) -> Option<u64> {
        None
    }

    fn requested_usage(req: &chat::Request) -> bool {
        req.stream_options
            .as_ref()
            .is_some_and(|options| options.include_usage == Some(true))
    }

    fn inject_usage(req: &mut chat::Request) {
        inject_include_usage(req);
    }

    fn inject_cache_control(
        req: &mut chat::Request,
        policy: &CachePolicy,
        dialect: BreakpointDialect,
    ) -> Result<usize, AppError> {
        let mut messages = encode_values(&req.messages)?;
        let external = req.tools.as_deref().map_or(Ok(0), |tools| {
            encode_values(tools).map(|tools| tool_marks(&tools))
        })?;
        let added = policy.inject_cache_control(Marking {
            messages: &mut messages,
            system: None,
            external,
            dialect,
        });
        if added == 0 {
            return Ok(0);
        }
        req.messages = decode_values(&messages)?;
        if dialect == BreakpointDialect::OpenAi {
            req.extra
                .entry("prompt_cache_options".to_owned())
                .or_insert_with(|| json!({ "mode": "implicit" }));
        }
        Ok(added)
    }

    fn strip_usage(chunk: chat::Chunk) -> Option<chat::Chunk> {
        strip_usage_chunk(chunk)
    }

    fn carries_usage(chunk: &chat::Chunk) -> bool {
        chunk.usage.value().is_some()
    }

    fn usage_chunk(identity: Option<&Identity>, usage: &Usage) -> Option<chat::Chunk> {
        let prompt = usage.prompt_total().ok()?;
        let completion = usage.output_text.checked_add(usage.output_reasoning)?;
        let details = |count: u64| (count > 0).then_some(count);
        serde_json::from_value(json!({
            "id": identity.map(|identity| identity.id.as_str()),
            "object": "chat.completion.chunk",
            "created": identity.map(|identity| identity.created),
            "model": identity.and_then(|identity| identity.model.as_deref()),
            "choices": [],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt.checked_add(completion)?,
                "prompt_tokens_details": details(usage.cache_read)
                    .map(|cached| json!({ "cached_tokens": cached })),
                "completion_tokens_details": details(usage.output_reasoning)
                    .map(|reasoning| json!({ "reasoning_tokens": reasoning })),
            },
        }))
        .ok()
    }

    fn delta_facts(chunk: &chat::Chunk) -> DeltaFacts {
        chunk
            .choices
            .iter()
            .fold(DeltaFacts::default(), |facts, choice| {
                let delta = &choice.delta;
                let has = |key: &str| delta.extra.get(key).is_some_and(|value| !value.is_null());
                DeltaFacts {
                    tool_call: facts.tool_call
                        || delta
                            .tool_calls
                            .as_ref()
                            .is_some_and(|calls| !calls.is_empty())
                        || has("function_call"),
                    reasoning: facts.reasoning
                        || delta
                            .reasoning_content
                            .as_deref()
                            .is_some_and(|text| !text.is_empty())
                        || delta
                            .thinking_blocks
                            .as_ref()
                            .is_some_and(|blocks| !blocks.is_empty())
                        || has("reasoning_items"),
                    audio: facts.audio || has("audio"),
                    image: facts.image || has("images"),
                    annotation: facts.annotation || has("annotations"),
                    refusal: facts.refusal
                        || delta.refusal.value().is_some_and(|text| !text.is_empty()),
                    other_block: false,
                    finished: facts.finished || choice.finish_reason.value().is_some(),
                }
            })
    }

    fn answer_text(chunk: &chat::Chunk) -> Option<&str> {
        chunk
            .choices
            .first()
            .and_then(|choice| choice.delta.content.value())
            .map(String::as_str)
    }

    fn identity(chunk: &chat::Chunk) -> Option<Identity> {
        Some(Identity {
            id: chunk.id.clone()?,
            created: chunk.created?,
            model: chunk.model.clone(),
        })
    }

    fn constrains_output(req: &chat::Request) -> bool {
        req.n.unwrap_or(1) > 1
            || req
                .response_format
                .as_ref()
                .is_some_and(|format| format.kind != "text")
            || match &req.tool_choice {
                None => false,
                Some(chat::ToolChoice::Mode(mode)) => mode != "auto" && mode != "none",
                Some(chat::ToolChoice::Named(_) | chat::ToolChoice::Other(_)) => true,
            }
    }

    fn with_prefill(req: &chat::Request, written: &str) -> Option<(chat::Request, String)> {
        let last = req.messages.last().map(last_turn);
        let mut next = req.clone();
        let prefill = match prefill_plan(last.as_ref(), written)? {
            PrefillPlan::Append => {
                let mut turn =
                    chat::Message::new("assistant", &chat::Content::Text(written.to_owned()))
                        .ok()?;
                turn.extra.insert("prefix".to_owned(), json!(true));
                next.messages.push(turn);
                written.to_owned()
            }
            PrefillPlan::ExtendTrailingPrefix(text) => {
                let raw = RawValue::from_string(serde_json::to_string(&text).ok()?).ok()?;
                next.messages.last_mut()?.content = Nullable::Value(raw);
                text
            }
        };
        Some((next, prefill))
    }

    fn join(mut chunk: chat::Chunk, join: &mut Join) -> Option<chat::Chunk> {
        if let Some(identity) = &join.identity {
            chunk.id = Some(identity.id.clone());
            chunk.created = Some(identity.created);
        }
        for choice in &mut chunk.choices {
            let delta = &mut choice.delta;
            delta.role = Nullable::Absent;
            if let Some(text) = delta.content.value() {
                delta.content = match join.seam.accept(text) {
                    SeamOutput::Emit(text) if !text.is_empty() => Nullable::Value(text),
                    SeamOutput::Emit(_) | SeamOutput::Hold => Nullable::Absent,
                };
            }
        }
        if let Nullable::Value(usage) = &mut chunk.usage {
            usage.prompt_tokens = usage
                .prompt_tokens
                .map(|n| n.saturating_add(join.prior.prompt));
            usage.completion_tokens = usage
                .completion_tokens
                .map(|n| n.saturating_add(join.prior.output));
            usage.total_tokens = usage.total_tokens.map(|n| {
                n.saturating_add(join.prior.prompt)
                    .saturating_add(join.prior.output)
            });
        }
        let speaks = chunk.usage.value().is_some()
            || chunk.choices.iter().any(|choice| {
                choice.finish_reason.value().is_some()
                    || serde_json::to_value(&choice.delta).map_or(true, |delta| {
                        delta.as_object().is_none_or(|map| !map.is_empty())
                    })
            });
        speaks.then_some(chunk)
    }

    fn ends_text(chunk: &chat::Chunk) -> bool {
        chunk
            .choices
            .iter()
            .any(|choice| choice.finish_reason.value().is_some())
    }

    fn text_chunk(identity: Option<&Identity>, text: &str) -> Option<chat::Chunk> {
        serde_json::from_value(json!({
            "id": identity.map(|identity| identity.id.as_str()),
            "object": "chat.completion.chunk",
            "created": identity.map(|identity| identity.created),
            "choices": [{ "index": 0, "delta": { "content": text } }],
        }))
        .ok()
    }

    fn mock_response(
        _: &chat::Request,
        model: &str,
        mock: &MockControls,
        id: &str,
        created: u64,
    ) -> Result<chat::Response, serde_json::Error> {
        let text = mock.response.as_deref().unwrap_or(MOCK_TEXT);
        let mut message = json!({ "role": "assistant", "content": text });
        if let (Some(calls), Some(object)) = (&mock.tool_calls, message.as_object_mut()) {
            object.insert("tool_calls".to_owned(), json!(calls));
        }
        serde_json::from_value(json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{ "index": 0, "message": message, "finish_reason": "stop" }],
            "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 },
        }))
    }

    fn mock_chunks(
        model: &str,
        mock: &MockControls,
        id: &str,
        created: u64,
    ) -> Result<Vec<chat::Chunk>, serde_json::Error> {
        let text = mock.response.as_deref().unwrap_or(MOCK_TEXT);
        let chunk = |delta: serde_json::Value, finish: Option<&str>| {
            json!({
                "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }],
            })
        };
        let tool_calls: Vec<serde_json::Value> = mock
            .tool_calls
            .iter()
            .flatten()
            .zip(0u32..)
            .map(|(call, index)| {
                let mut call = call.clone();
                if let Some(object) = call.as_object_mut() {
                    object.insert("index".to_owned(), json!(index));
                }
                call
            })
            .collect();
        let mut values = vec![chunk(json!({ "role": "assistant", "content": "" }), None)];
        values.extend(
            pieces(text)
                .into_iter()
                .map(|piece| chunk(json!({ "content": piece }), None)),
        );
        if !tool_calls.is_empty() {
            values.push(chunk(json!({ "tool_calls": tool_calls }), None));
        }
        let finish = if tool_calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        };
        values.push(chunk(json!({}), Some(finish)));
        values.push(json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [],
            "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 },
        }));
        values.into_iter().map(serde_json::from_value).collect()
    }
}

/// The last turn of a chat request, as the continuation rules read it.
fn last_turn(message: &chat::Message) -> LastTurn {
    LastTurn {
        assistant: message.role == "assistant",
        prefix: message.extra.get("prefix").and_then(|v| v.as_bool()) == Some(true),
        text: match message.parsed_content() {
            Ok(Some(chat::Content::Text(text))) => Some(text),
            Ok(Some(chat::Content::Parts(_)) | None) | Err(_) => None,
        },
    }
}
