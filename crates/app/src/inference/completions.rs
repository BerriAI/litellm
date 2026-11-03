//! `/v1/completions` (design §8.18.3).

use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::controls::MockControls;
use litellm_ports::provider::{Call, CallResult, FrozenBody, Protocol, ProviderPorts};
use litellm_protocol::completions;
use serde_json::json;

use super::{CallEndpoint, MOCK_TEXT};

pub struct CompletionsEndpoint;

impl CallEndpoint for CompletionsEndpoint {
    type Req = completions::Request;
    type Resp = completions::Response;
    type Chunk = completions::Chunk;
    const PROTOCOL: Protocol = Protocol::TextCompletion;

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

    fn mock_response(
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
}
