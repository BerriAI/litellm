//! `POST /v1/responses/compact` (design §8.18.3, §8.18.4.4): the compaction of a history by the
//! upstream, billed like a Responses call. It is served only by a deployment that declares
//! `CompactProvider` (`params.compact`); the gateway never summarizes on its own. A request that
//! names `previous_response_id` is sent with that history expanded from the stored snapshot, and
//! the compaction itself is not stored.

use futures_util::future::BoxFuture;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::controls::MockControls;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::router::commit::EventKind;
use litellm_ports::provider::{Call, CallResult, FrozenBody, Outcome, Protocol, ProviderPorts};
use litellm_protocol::responses::{CompactRequest, CompactResponse, Input, Request};
use serde_json::{Value, json};

use super::embeddings::Never;
use super::responses::{Prepared, check_history};
use super::services::PipelineServices;
use super::{CallEndpoint, MOCK_TEXT};
use crate::auth::Principal;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::responses::expand::{expand_history, find_parent, input_items, viewer_of};
use crate::router::{DeploymentNeeds, group_deployments};

/// Where the pipeline keeps the output cap of a request that has no field for it. The compaction
/// call does not carry it upstream; the cost bound reads it.
const OUTPUT_CAP: &str = "x_litellm_output_cap";
const CLIENT_OUTPUT_CAP: &str = "max_output_tokens";

pub struct CompactEndpoint;

fn cap_of(req: &CompactRequest, key: &str) -> Option<u64> {
    req.extra.get(key).and_then(Value::as_u64)
}

/// The Responses request the cost bound reads in place of the compaction request.
fn as_responses(req: &CompactRequest) -> Request {
    Request {
        model: req.model.clone(),
        input: req.input.clone(),
        instructions: req.instructions.clone(),
        previous_response_id: None,
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        temperature: None,
        top_p: None,
        max_output_tokens: cap_of(req, OUTPUT_CAP).or_else(|| cap_of(req, CLIENT_OUTPUT_CAP)),
        max_tool_calls: None,
        stream: None,
        stream_options: None,
        store: Some(false),
        metadata: None,
        reasoning: None,
        text: None,
        truncation: None,
        include: None,
        user: None,
        service_tier: req.service_tier.clone(),
        background: None,
        conversation: None,
        prompt_cache_key: req.prompt_cache_key.clone(),
        safety_identifier: None,
        extra: Default::default(),
    }
}

/// Step 2 of a compaction: the history of `previous_response_id` joins the input.
async fn prepare_compact<A: ApiAuthentication + 'static>(
    svc: &PipelineServices<A>,
    p: &Principal,
    group: ModelGroupId,
    mut req: CompactRequest,
) -> Result<Prepared<CompactRequest>, AppError> {
    let declared = group_deployments(&svc.snapshot.load(), p, group)
        .iter()
        .any(|row| row.params.compact);
    if !declared {
        return Err(AppError::InvalidRequest {
            reason: "the model does not support compaction".to_owned(),
        });
    }
    let mut continuity = None;
    if let Some(raw) = req.previous_response_id.take() {
        let store = &*svc.responses.store;
        let parent = find_parent(store, &viewer_of(p), &raw, svc.clock.now()).await?;
        let input = input_items(req.input.take())?;
        let mut items = expand_history(store, &parent, input).await?;
        continuity = check_history(svc, p, &mut items).await?;
        req.input = Some(Input::Items(items));
    }
    Ok(Prepared {
        req,
        meta: None,
        continuity,
        needs: DeploymentNeeds {
            compact: true,
            ..DeploymentNeeds::default()
        },
        resources: crate::resources::ResourceRefSet::default(),
    })
}

impl CallEndpoint for CompactEndpoint {
    type Req = CompactRequest;
    type Resp = CompactResponse;
    type Chunk = Never;
    const PROTOCOL: Protocol = Protocol::Responses;
    const DONE: Option<&'static [u8]> = None;

    fn unknown_keys(req: &CompactRequest) -> Vec<String> {
        super::extra_gate::compact_keys(req)
    }

    fn top_extra(req: &mut CompactRequest) -> Option<&mut litellm_protocol::Extra> {
        Some(&mut req.extra)
    }

    fn model(req: &CompactRequest) -> &str {
        &req.model
    }

    fn max_tokens(req: &CompactRequest) -> Option<u64> {
        cap_of(req, CLIENT_OUTPUT_CAP)
    }

    fn n(_: &CompactRequest) -> u32 {
        1
    }

    fn stream(_: &CompactRequest) -> bool {
        false
    }

    fn output_cap_param(_: &CompactRequest) -> &'static str {
        OUTPUT_CAP
    }

    fn set_output_cap(req: &mut CompactRequest, cap: u64, param: &str) {
        req.extra.insert(param.to_owned(), json!(cap));
    }

    fn frozen_body(req: &CompactRequest) -> FrozenBody {
        FrozenBody::Responses(as_responses(req))
    }

    fn identities(_: &CompactRequest) -> RequestIdentities {
        RequestIdentities {
            header: None,
            body_user: None,
            anthropic_user_id: None,
            safety_identifier: None,
        }
    }

    fn prefix_messages(req: &CompactRequest) -> Vec<Vec<u8>> {
        match &req.input {
            None => Vec::new(),
            Some(Input::Text(text)) => vec![text.clone().into_bytes()],
            Some(Input::Items(items)) => items
                .iter()
                .filter_map(|item| serde_json::to_vec(item).ok())
                .collect(),
        }
    }

    fn estimate_text(req: &CompactRequest) -> String {
        serde_json::to_string(&(&req.instructions, &req.input)).unwrap_or_default()
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        mut call: Call<'a, CompactRequest>,
    ) -> Option<CallResult<'a, CompactResponse, Never>> {
        ports
            .families
            .compact
            .as_ref()
            .map(|port| -> CallResult<'a, _, _> {
                call.request.extra.remove(OUTPUT_CAP);
                let compacted = port.compact(call);
                Box::pin(async move {
                    let (response, usage) = compacted.await?;
                    Ok(Outcome::Complete(response, usage))
                })
            })
    }

    fn kind(chunk: &Never) -> EventKind {
        match *chunk {}
    }

    fn event_name(chunk: &Never) -> Option<String> {
        match *chunk {}
    }

    fn generated_text(chunk: &Never, _: &mut String) {
        match *chunk {}
    }

    fn observed_input(chunk: &Never) -> Option<u64> {
        match *chunk {}
    }

    fn requested_usage(_: &CompactRequest) -> bool {
        false
    }

    fn inject_usage(_: &mut CompactRequest) {}

    fn strip_usage(chunk: Never) -> Option<Never> {
        match chunk {}
    }

    fn prepare<'a, A: ApiAuthentication + 'static>(
        svc: &'a PipelineServices<A>,
        p: &'a Principal,
        group: ModelGroupId,
        req: CompactRequest,
    ) -> BoxFuture<'a, Result<Prepared<CompactRequest>, AppError>> {
        Box::pin(prepare_compact(svc, p, group, req))
    }

    fn cacheable(_: &Value) -> bool {
        false
    }

    fn mock_response(
        _: &CompactRequest,
        _: &str,
        mock: &MockControls,
        id: &str,
        created: u64,
    ) -> Result<CompactResponse, serde_json::Error> {
        let text = mock.response.as_deref().unwrap_or(MOCK_TEXT);
        serde_json::from_value(json!({
            "id": id,
            "object": "response.compaction",
            "created_at": created,
            "output": [{
                "type": "message",
                "id": "msg_mock",
                "role": "assistant",
                "status": "completed",
                "content": [{ "type": "output_text", "text": text, "annotations": [] }],
            }],
            "usage": { "input_tokens": 0, "output_tokens": 0, "total_tokens": 0 },
        }))
    }

    fn mock_chunks(
        _: &str,
        _: &MockControls,
        _: &str,
        _: u64,
    ) -> Result<Vec<Never>, serde_json::Error> {
        Ok(Vec::new())
    }
}
