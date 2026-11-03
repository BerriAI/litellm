//! `/v1/chat/completions` (design §8.18.3).

use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::controls::MockControls;
use litellm_ports::provider::{Call, CallResult, FrozenBody, Protocol, ProviderPorts};
use litellm_protocol::{chat, sse};
use serde_json::json;

use litellm_domain::router::commit::EventKind;

use super::stream::{inject_include_usage, strip_usage_chunk};
use super::{CallEndpoint, MOCK_TEXT};

pub struct ChatEndpoint;

impl CallEndpoint for ChatEndpoint {
    type Req = chat::Request;
    type Resp = chat::Response;
    type Chunk = chat::Chunk;
    const PROTOCOL: Protocol = Protocol::Chat;
    const DONE: Option<&'static [u8]> = Some(sse::DONE);

    fn model(req: &chat::Request) -> &str {
        &req.model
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

    fn strip_usage(chunk: chat::Chunk) -> Option<chat::Chunk> {
        strip_usage_chunk(chunk)
    }

    fn mock_response(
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
}
