//! `/v1/completions` (design §8.18.3).

use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::controls::MockControls;
use litellm_ports::provider::{Call, CallResult, FrozenBody, Protocol, ProviderPorts};
use litellm_protocol::{completions, sse};
use serde_json::json;

use litellm_domain::router::commit::EventKind;
use litellm_protocol::Extra;
use litellm_protocol::chat::StreamOptions;

use super::mock_stream::pieces;
use std::num::NonZeroU32;
use std::ops::Range;

use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use litellm_protocol::{chat, messages, responses};

use super::{CallEndpoint, InferenceConfig, MOCK_TEXT, PartMerge, PartMergeFailed};
use crate::bridge::b7::{self, ReplyCx, ResponseError, StreamFault, Streamed};
use crate::bridge::{Bridge, BridgeCx, BridgeError, LossyReport};

pub struct CompletionsEndpoint;

/// The merge of the streams of a string-array prompt's parts (§8.7, UD-36).
struct CompletionsMerge(b7::FanOutStreamMerge);

impl PartMerge<completions::Chunk> for CompletionsMerge {
    fn push(
        &mut self,
        part: u32,
        chunk: completions::Chunk,
    ) -> Result<Vec<completions::Chunk>, PartMergeFailed> {
        self.0.push(part, chunk).map_err(|_| PartMergeFailed)
    }

    fn end(&mut self, part: u32) -> Result<Vec<completions::Chunk>, PartMergeFailed> {
        self.0.end(part).map_err(|_| PartMergeFailed)
    }

    fn finish(&mut self) -> Option<completions::Chunk> {
        self.0.finish()
    }
}

impl CallEndpoint for CompletionsEndpoint {
    type Req = completions::Request;
    type Resp = completions::Response;
    type Chunk = completions::Chunk;
    const PROTOCOL: Protocol = Protocol::TextCompletion;
    const DONE: Option<&'static [u8]> = Some(sse::DONE);
    // A string-array prompt is one call per element on a deployment that serves the endpoint only
    // through a bridge (§8.7, D32, UD-36).
    const BATCHED: bool = true;

    fn bridged_capacity() -> Option<NonZeroU32> {
        Some(NonZeroU32::MIN)
    }

    fn part_merge(
        parts: u32,
        n: u32,
        bound: usize,
    ) -> Option<Box<dyn PartMerge<completions::Chunk>>> {
        Some(Box::new(CompletionsMerge(b7::FanOutStreamMerge::new(
            parts, n, bound, true,
        ))))
    }

    fn serves_bridge(bridge: Bridge) -> bool {
        matches!(bridge, Bridge::B7a | Bridge::B7b | Bridge::B7c)
    }

    fn to_chat(
        req: &completions::Request,
        cx: &BridgeCx<'_>,
    ) -> Option<Result<(chat::Request, LossyReport), BridgeError>> {
        Some(b7::to_chat(req, cx))
    }

    fn from_chat_response(
        resp: chat::Response,
        cx: &ReplyCx<'_>,
    ) -> Option<Result<(completions::Response, LossyReport), ResponseError>> {
        Some(b7::from_chat(resp, cx))
    }

    fn from_chat_stream(
        stream: BoxStream<'static, Result<chat::Chunk, StreamFault>>,
        cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<completions::Chunk>, StreamFault>>> {
        Some(b7::stream_from_chat(stream, cx).boxed())
    }

    fn to_messages(
        req: &completions::Request,
        cx: &BridgeCx<'_>,
    ) -> Option<Result<(messages::Request, LossyReport), BridgeError>> {
        Some(b7::to_messages(req, cx))
    }

    fn from_messages_response(
        resp: messages::Response,
        cx: &ReplyCx<'_>,
    ) -> Option<Result<(completions::Response, LossyReport), ResponseError>> {
        Some(b7::from_messages(resp, cx))
    }

    fn from_messages_stream(
        stream: BoxStream<'static, Result<messages::StreamEvent, StreamFault>>,
        cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<completions::Chunk>, StreamFault>>> {
        Some(b7::stream_from_messages(stream, cx).boxed())
    }

    fn to_responses(
        req: &completions::Request,
        cx: &BridgeCx<'_>,
    ) -> Option<Result<(responses::Request, LossyReport), BridgeError>> {
        Some(b7::to_responses(req, cx))
    }

    fn from_responses_response(
        resp: responses::Response,
        cx: &ReplyCx<'_>,
    ) -> Option<Result<(completions::Response, LossyReport), ResponseError>> {
        Some(b7::from_responses(resp, cx))
    }

    fn from_responses_stream(
        stream: BoxStream<'static, Result<responses::StreamEvent, StreamFault>>,
        cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<completions::Chunk>, StreamFault>>> {
        Some(b7::stream_from_responses(stream, cx).boxed())
    }

    fn check(req: &completions::Request, cfg: &InferenceConfig) -> Result<(), String> {
        let prompts = match &req.prompt {
            completions::Prompt::Texts(texts) => texts.len(),
            _ => return Ok(()),
        };
        if prompts == 0 {
            return Err("the prompt array is empty".to_owned());
        }
        if req.stream == Some(true) && prompts > cfg.part_concurrency.get() {
            return Err(format!(
                "a streamed prompt array has at most {} prompts",
                cfg.part_concurrency
            ));
        }
        Ok(())
    }

    fn parts(req: &completions::Request, capacity: Option<NonZeroU32>) -> Vec<Range<usize>> {
        let (completions::Prompt::Texts(texts), Some(capacity)) = (&req.prompt, capacity) else {
            return Vec::new();
        };
        let size = usize::try_from(capacity.get()).unwrap_or(usize::MAX);
        (0..texts.len())
            .step_by(size)
            .map(|start| start..texts.len().min(start.saturating_add(size)))
            .collect()
    }

    fn part(req: &completions::Request, range: Range<usize>) -> completions::Request {
        let completions::Prompt::Texts(texts) = &req.prompt else {
            return req.clone();
        };
        let chosen = texts.get(range).unwrap_or_default();
        let prompt = match chosen {
            [one] => completions::Prompt::Text(one.clone()),
            many => completions::Prompt::Texts(many.to_vec()),
        };
        completions::Request {
            prompt,
            ..req.clone()
        }
    }

    fn merge(parts: Vec<(Range<usize>, completions::Response)>) -> Option<completions::Response> {
        let mut parts = parts;
        parts.sort_by_key(|(range, _)| range.start);
        let numbered = (0u32..)
            .zip(parts)
            .map(|(index, (_, response))| (index, response))
            .collect();
        b7::merge_fan_out(numbered).ok().map(|(merged, _)| merged)
    }

    fn unknown_keys(req: &completions::Request) -> Vec<String> {
        super::extra_gate::completions_keys(req)
    }

    fn top_extra(req: &mut completions::Request) -> Option<&mut Extra> {
        Some(&mut req.extra)
    }

    fn model(req: &completions::Request) -> &str {
        &req.model
    }

    fn max_tokens(req: &completions::Request) -> Option<u64> {
        req.max_tokens
    }

    fn n(req: &completions::Request) -> u32 {
        req.n.unwrap_or(1)
    }

    fn stream(req: &completions::Request) -> bool {
        req.stream == Some(true)
    }

    fn output_cap_param(_: &completions::Request) -> &'static str {
        "max_tokens"
    }

    fn set_output_cap(req: &mut completions::Request, cap: u64, _: &str) {
        req.max_tokens = Some(cap);
    }

    fn frozen_body(req: &completions::Request) -> FrozenBody {
        FrozenBody::Completions(req.clone())
    }

    fn identities(req: &completions::Request) -> RequestIdentities {
        RequestIdentities {
            header: None,
            body_user: req.user.clone(),
            anthropic_user_id: None,
            safety_identifier: None,
        }
    }

    fn prefix_messages(req: &completions::Request) -> Vec<Vec<u8>> {
        serde_json::to_vec(&req.prompt).into_iter().collect()
    }

    fn estimate_text(req: &completions::Request) -> String {
        serde_json::to_string(&req.prompt).unwrap_or_default()
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, completions::Request>,
    ) -> Option<CallResult<'a, completions::Response, completions::Chunk>> {
        ports.completions.as_ref().map(|port| port.complete(call))
    }

    fn kind(chunk: &completions::Chunk) -> EventKind {
        if chunk.chunk_carries_content() {
            EventKind::Content
        } else if chunk.choices.is_empty() {
            if chunk.usage.is_some() {
                EventKind::Usage
            } else {
                EventKind::Meta
            }
        } else {
            EventKind::Meta
        }
    }

    fn event_name(_: &completions::Chunk) -> Option<String> {
        None
    }

    fn generated_text(chunk: &completions::Chunk, out: &mut String) {
        chunk
            .choices
            .iter()
            .for_each(|choice| out.push_str(&choice.text));
    }

    fn observed_input(_: &completions::Chunk) -> Option<u64> {
        None
    }

    fn requested_usage(req: &completions::Request) -> bool {
        req.stream_options
            .as_ref()
            .is_some_and(|options| options.include_usage == Some(true))
    }

    fn inject_usage(req: &mut completions::Request) {
        req.stream_options
            .get_or_insert_with(|| StreamOptions {
                include_usage: None,
                extra: Extra::new(),
            })
            .include_usage = Some(true);
    }

    fn strip_usage(mut chunk: completions::Chunk) -> Option<completions::Chunk> {
        if chunk.choices.is_empty() && chunk.usage.is_some() {
            return None;
        }
        chunk.usage = None;
        Some(chunk)
    }

    fn mock_response(
        _: &completions::Request,
        model: &str,
        mock: &MockControls,
        id: &str,
        created: u64,
    ) -> Result<completions::Response, serde_json::Error> {
        let text = mock.response.as_deref().unwrap_or(MOCK_TEXT);
        serde_json::from_value(json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{ "index": 0, "text": text, "finish_reason": "stop" }],
            "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 },
        }))
    }

    fn mock_chunks(
        model: &str,
        mock: &MockControls,
        id: &str,
        created: u64,
    ) -> Result<Vec<completions::Chunk>, serde_json::Error> {
        let text = mock.response.as_deref().unwrap_or(MOCK_TEXT);
        let chunk = |text: &str, finish: Option<&str>| {
            json!({
                "id": id, "object": "text_completion", "created": created, "model": model,
                "choices": [{ "index": 0, "text": text, "finish_reason": finish }],
            })
        };
        let mut values: Vec<serde_json::Value> = pieces(text)
            .iter()
            .map(|piece| chunk(piece, None))
            .collect();
        values.push(chunk("", Some("stop")));
        values.push(json!({
            "id": id, "object": "text_completion", "created": created, "model": model,
            "choices": [],
            "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 },
        }));
        values.into_iter().map(serde_json::from_value).collect()
    }
}
