//! `POST /v1beta/interactions` with `background=false` (design §8.18.3 A table, appendix A.2
//! g04): one turn against a model, answered whole or streamed, served by a deployment that
//! declares `InteractionsProvider` or, through B9 (§7.5.2), by one whose adapter speaks chat,
//! messages or responses, and billed like a chat call.
//!
//! The upstream is always called with `store=false`: the interaction exists for this call only,
//! so a `previous_interaction_id` (an id the gateway cannot prove belongs to the caller) is not
//! accepted here, and nothing the upstream stored can be read by someone else. A hosted agent and
//! a background run are jobs (`jobs::runs`), not calls.

use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::controls::MockControls;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::router::commit::EventKind;
use litellm_ports::provider::{Call, CallResult, FrozenBody, Protocol, ProviderPorts};
use litellm_protocol::interactions::{CreateRequest, GenerationConfig, Response, StreamEvent};
use litellm_protocol::{chat, messages, responses};
use serde_json::{Value, json};

use super::media_gate::pointer_free;
use super::mock_stream::pieces;
use super::responses::Prepared;
use super::services::PipelineServices;
use super::{CallEndpoint, InferenceConfig, MOCK_TEXT};
use crate::auth::Principal;
use crate::bridge::b7::{ReplyCx, ResponseError, StreamFault, Streamed};
use crate::bridge::{Bridge, BridgeCx, BridgeError, LossyReport, b9};
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;

const TOOL_TYPES: [&str; 4] = ["function", "google_search", "code_execution", "url_context"];

pub struct InteractionsEndpoint;

/// Why `req` may not go upstream: it names something the upstream would fetch or look up with the
/// gateway's account, or carries a field or a tool this gate does not recognize. Every
/// interactions entry point applies it.
pub(crate) fn reject_foreign_pointers(req: &CreateRequest) -> Result<(), String> {
    if !req.extra.is_empty() {
        return Err("the request has a field that is not accepted".to_owned());
    }
    let unknown_tool = req
        .tools
        .iter()
        .flatten()
        .any(|tool| !TOOL_TYPES.contains(&tool.kind.as_str()) || !tool.extra.is_empty());
    if unknown_tool {
        return Err("the request has a tool that is not accepted".to_owned());
    }
    if req
        .generation_config
        .as_ref()
        .is_some_and(|config| !config.extra.is_empty())
    {
        return Err("the request has a generation_config field that is not accepted".to_owned());
    }
    let mut checked =
        serde_json::to_value(req).map_err(|_| "the request cannot be read".to_owned())?;
    if let Some(map) = checked.as_object_mut() {
        map.remove("previous_interaction_id");
        if let Some(input) = map.remove("input") {
            map.insert("contents".to_owned(), input);
        }
    }
    pointer_free(&checked)
}

fn delta_text(chunk: &StreamEvent) -> Option<&str> {
    chunk.extra.get("delta")?.get("text")?.as_str()
}

impl CallEndpoint for InteractionsEndpoint {
    type Req = CreateRequest;
    type Resp = Response;
    type Chunk = StreamEvent;
    const PROTOCOL: Protocol = Protocol::Interactions;
    const DONE: Option<&'static [u8]> = None;
    const STRICT_BODY: bool = true;

    /// None: `check` refuses every key the request, its tools and its generation config do not
    /// name (`reject_foreign_pointers`).
    fn unknown_keys(_: &CreateRequest) -> Vec<String> {
        Vec::new()
    }

    fn model(req: &CreateRequest) -> &str {
        req.model.as_deref().unwrap_or_default()
    }

    fn serves_bridge(bridge: Bridge) -> bool {
        matches!(bridge, Bridge::B9a | Bridge::B9b | Bridge::B9c)
    }

    fn to_chat(
        req: &CreateRequest,
        cx: &BridgeCx<'_>,
    ) -> Option<Result<(chat::Request, LossyReport), BridgeError>> {
        Some(b9::to_chat(req, cx))
    }

    fn to_messages(
        req: &CreateRequest,
        cx: &BridgeCx<'_>,
    ) -> Option<Result<(messages::Request, LossyReport), BridgeError>> {
        Some(b9::to_messages(req, cx))
    }

    fn to_responses(
        req: &CreateRequest,
        cx: &BridgeCx<'_>,
    ) -> Option<Result<(responses::Request, LossyReport), BridgeError>> {
        Some(b9::to_responses(req, cx))
    }

    fn from_chat_response(
        resp: chat::Response,
        cx: &ReplyCx<'_>,
    ) -> Option<Result<(Response, LossyReport), ResponseError>> {
        Some(b9::from_chat(resp, cx))
    }

    fn from_messages_response(
        resp: messages::Response,
        cx: &ReplyCx<'_>,
    ) -> Option<Result<(Response, LossyReport), ResponseError>> {
        Some(b9::from_messages(resp, cx))
    }

    fn from_responses_response(
        resp: responses::Response,
        cx: &ReplyCx<'_>,
    ) -> Option<Result<(Response, LossyReport), ResponseError>> {
        Some(b9::from_responses(resp, cx))
    }

    fn from_chat_stream(
        stream: BoxStream<'static, Result<chat::Chunk, StreamFault>>,
        cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<StreamEvent>, StreamFault>>> {
        Some(b9::stream_from_chat(stream, cx).boxed())
    }

    fn from_messages_stream(
        stream: BoxStream<'static, Result<messages::StreamEvent, StreamFault>>,
        cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<StreamEvent>, StreamFault>>> {
        Some(b9::stream_from_messages(stream, cx).boxed())
    }

    fn from_responses_stream(
        stream: BoxStream<'static, Result<responses::StreamEvent, StreamFault>>,
        cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<StreamEvent>, StreamFault>>> {
        Some(b9::stream_from_responses(stream, cx).boxed())
    }

    fn max_tokens(req: &CreateRequest) -> Option<u64> {
        req.generation_config
            .as_ref()
            .and_then(|config| config.max_output_tokens)
    }

    fn n(_: &CreateRequest) -> u32 {
        1
    }

    fn stream(req: &CreateRequest) -> bool {
        req.stream == Some(true)
    }

    fn output_cap_param(_: &CreateRequest) -> &'static str {
        "max_output_tokens"
    }

    fn set_output_cap(req: &mut CreateRequest, cap: u64, _: &str) {
        req.generation_config
            .get_or_insert_with(GenerationConfig::default)
            .max_output_tokens = Some(cap);
    }

    fn frozen_body(req: &CreateRequest) -> FrozenBody {
        FrozenBody::Interactions(req.clone())
    }

    fn identities(_: &CreateRequest) -> RequestIdentities {
        RequestIdentities {
            header: None,
            body_user: None,
            anthropic_user_id: None,
            safety_identifier: None,
        }
    }

    fn prefix_messages(req: &CreateRequest) -> Vec<Vec<u8>> {
        vec![req.input.get().as_bytes().to_vec()]
    }

    fn estimate_text(req: &CreateRequest) -> String {
        let tools = req
            .tools
            .as_ref()
            .and_then(|tools| serde_json::to_string(tools).ok())
            .unwrap_or_default();
        format!(
            "{}{}{tools}",
            req.input.get(),
            req.system_instruction.as_deref().unwrap_or_default()
        )
    }

    fn check(req: &CreateRequest, _: &InferenceConfig) -> Result<(), String> {
        if req.background == Some(true) {
            return Err("a background interaction is created through the job route".to_owned());
        }
        if req.agent.is_some() {
            return Err("an agent interaction runs in the background".to_owned());
        }
        if req.previous_interaction_id.is_some() {
            return Err("previous_interaction_id is not supported on this route".to_owned());
        }
        if req.store == Some(true) {
            return Err("store must be false".to_owned());
        }
        reject_foreign_pointers(req)
    }

    fn prepare<'a, A: ApiAuthentication + 'static>(
        _: &'a PipelineServices<A>,
        _: &'a Principal,
        _: ModelGroupId,
        mut req: CreateRequest,
    ) -> BoxFuture<'a, Result<Prepared<CreateRequest>, AppError>> {
        req.store = Some(false);
        Box::pin(std::future::ready(Ok(Prepared::unchanged(req))))
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, CreateRequest>,
    ) -> Option<CallResult<'a, Response, StreamEvent>> {
        ports
            .families
            .interactions
            .as_ref()
            .map(|port| port.create(call))
    }

    fn kind(chunk: &StreamEvent) -> EventKind {
        match chunk.kind.as_str() {
            "error" => EventKind::Error,
            "interaction.completed" => EventKind::Terminal,
            _ if delta_text(chunk).is_some() => EventKind::Content,
            _ => EventKind::Meta,
        }
    }

    fn event_name(_: &StreamEvent) -> Option<String> {
        None
    }

    fn generated_text(chunk: &StreamEvent, out: &mut String) {
        if let Some(text) = delta_text(chunk) {
            out.push_str(text);
        }
    }

    fn observed_input(chunk: &StreamEvent) -> Option<u64> {
        chunk
            .usage
            .as_ref()
            .and_then(|usage| usage.total_input_tokens)
    }

    fn requested_usage(_: &CreateRequest) -> bool {
        true
    }

    fn inject_usage(_: &mut CreateRequest) {}

    fn strip_usage(chunk: StreamEvent) -> Option<StreamEvent> {
        Some(chunk)
    }

    fn mock_response(
        _: &CreateRequest,
        model: &str,
        mock: &MockControls,
        id: &str,
        _: u64,
    ) -> Result<Response, serde_json::Error> {
        let text = mock.response.as_deref().unwrap_or(MOCK_TEXT);
        serde_json::from_value(json!({
            "id": id,
            "object": "interaction",
            "model": model,
            "status": "completed",
            "outputs": [{ "type": "text", "text": text }],
            "usage": zero_usage(),
        }))
    }

    fn mock_chunks(
        model: &str,
        mock: &MockControls,
        id: &str,
        _: u64,
    ) -> Result<Vec<StreamEvent>, serde_json::Error> {
        let text = mock.response.as_deref().unwrap_or(MOCK_TEXT);
        let mut events: Vec<Value> = pieces(text)
            .into_iter()
            .map(|piece| {
                json!({
                    "event_type": "step.delta",
                    "interaction_id": id,
                    "delta": { "type": "text", "text": piece },
                })
            })
            .collect();
        events.push(json!({
            "event_type": "interaction.completed",
            "interaction_id": id,
            "status": "completed",
            "model": model,
            "usage": zero_usage(),
        }));
        events.into_iter().map(serde_json::from_value).collect()
    }
}

fn zero_usage() -> Value {
    json!({ "total_input_tokens": 0, "total_output_tokens": 0, "total_tokens": 0 })
}
