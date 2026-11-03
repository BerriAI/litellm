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
use super::{CallEndpoint, MOCK_TEXT};

pub struct CompletionsEndpoint;

impl CallEndpoint for CompletionsEndpoint {
    type Req = completions::Request;
    type Resp = completions::Response;
    type Chunk = completions::Chunk;
    const PROTOCOL: Protocol = Protocol::TextCompletion;
    const DONE: Option<&'static [u8]> = Some(sse::DONE);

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
