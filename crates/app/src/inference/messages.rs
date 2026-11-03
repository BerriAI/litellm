//! `/v1/messages` (design §8.18.3).

use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::controls::MockControls;
use litellm_ports::provider::{Call, CallResult, FrozenBody, Protocol, ProviderPorts};
use litellm_protocol::messages;
use serde_json::json;

use super::{CallEndpoint, MOCK_TEXT};

pub struct MessagesEndpoint;

impl CallEndpoint for MessagesEndpoint {
    type Req = messages::Request;
    type Resp = messages::Response;
    type Chunk = messages::StreamEvent;
    const PROTOCOL: Protocol = Protocol::Messages;

    fn model(req: &messages::Request) -> &str {
        &req.model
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

    fn mock_response(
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
}
