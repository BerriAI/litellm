//! `/v1/responses` (design §8.15, §8.18.3, §8.18.4.5): the Responses endpoint of the call
//! pipeline and the state a stored Response adds to it. The gateway keeps every Response itself
//! and calls the upstream with `store = false`: step 2 expands the history of `previous_response_id`
//! from the parent's snapshot, the admission transaction locks the parent, and the settlement
//! transaction saves the new resource, so a response that reaches the client is one that exists.

use jiff::Timestamp;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::controls::MockControls;
use litellm_domain::ids::{
    ApiKeyId, DeploymentId, ModelGroupId, OperationId, ResponseId, ServiceAccountId, TeamId, UserId,
};
use litellm_domain::responses::{ItemHash, ResponseProtocol, Viewer, effective_store, retention};
use litellm_domain::router::commit::EventKind;
use litellm_domain::state::response::ResponseState;
use litellm_domain::usage::Usage;
use litellm_ports::billing::{AdmitEffect, SettleEffect};
use litellm_ports::provider::{Call, CallResult, FrozenBody, Protocol, ProviderPorts};
use litellm_ports::responses::ResponseRecord;
use litellm_protocol::Nullable;
use litellm_protocol::responses::{Input, Item, Request, Response, Status, StreamEvent};
use serde_json::{Number, Value, json};

use super::mock_stream::pieces;
use super::pipeline::count_texts;
use super::services::PipelineServices;
use super::{CallEndpoint, MOCK_TEXT};
use crate::auth::Principal;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::responses::expand::{
    expand_history, find_parent, history_hashes, input_items, viewer_of,
};
use crate::responses::store_error;
use litellm_domain::router::ContinuityDomain;

pub struct ResponsesEndpoint;

/// What step 2 returns besides the request: the request as it goes upstream (history expanded,
/// nothing for the upstream to store), what the rest of the call needs to know about the stored
/// resource, and the continuity the replayed history imposes.
pub struct Prepared<R> {
    pub req: R,
    pub meta: Option<PreparedMeta>,
    pub continuity: Option<ContinuityDomain>,
}

impl<R> Prepared<R> {
    /// An endpoint with no state of its own.
    pub fn unchanged(req: R) -> Prepared<R> {
        Prepared {
            req,
            meta: None,
            continuity: None,
        }
    }
}

/// The parent a call continues, as the admission transaction must lock it.
#[derive(Clone)]
pub struct ParentLink {
    pub id: ResponseId,
    pub viewer: Viewer,
}

/// The request fields the response repeats back (§8.15: this request's own metadata and store,
/// never the cached or the upstream's).
#[derive(Clone)]
pub struct Echo {
    pub store: bool,
    pub metadata: Option<Value>,
    pub previous_response_id: Option<String>,
}

/// What a call that stores its Response keeps for the settlement.
#[derive(Clone)]
pub struct StoreTarget {
    pub team: TeamId,
    pub user: Option<UserId>,
    pub service_account: Option<ServiceAccountId>,
    pub key: ApiKeyId,
    pub previous: Option<ResponseId>,
    pub depth: u32,
    /// The hashes of the parent's history, already stored.
    pub history: Vec<ItemHash>,
    /// The items this request brought, stored with the settlement.
    pub fresh: Vec<Item>,
    pub expires_at: Timestamp,
}

/// Everything step 2 decided for one Responses call.
#[derive(Clone)]
pub struct PreparedMeta {
    pub response_id: ResponseId,
    pub created_at: Timestamp,
    pub parent: Option<ParentLink>,
    pub echo: Echo,
    /// `Some` when the Response is kept: the effective `store`, and a caller the resource can be
    /// owned by.
    pub store: Option<StoreTarget>,
}

/// How a call ended, as the stored Response records it.
pub struct Terminal<'a, R> {
    pub resp: &'a R,
    pub op: OperationId,
    pub deployment: Option<DeploymentId>,
    pub group: ModelGroupId,
    pub usage: &'a Usage,
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

/// The team's retention control, `honor` when the snapshot does not know the team.
fn team_policy(
    snapshot: &crate::config::Snapshot,
    p: &Principal,
) -> litellm_domain::responses::StorePolicy {
    snapshot
        .orgs
        .get(&p.org)
        .and_then(|org| org.teams.iter().find(|team| team.id == p.team))
        .map(|team| team.store_policy)
        .unwrap_or_default()
}

/// Step 2 of a Responses call (§8.15): the continuation's parent is read without a lock (the
/// admission transaction locks it), its history expanded from the parent's snapshot, and the
/// limits on depth and expanded size are checked before anything is admitted.
pub(super) async fn prepare_call<A: ApiAuthentication + 'static>(
    svc: &PipelineServices<A>,
    p: &Principal,
    mut req: Request,
) -> Result<Prepared<Request>, AppError> {
    if req.background == Some(true) {
        return Err(invalid("background mode is not available yet"));
    }
    if req.conversation.is_some() {
        return Err(invalid("conversation is not supported yet"));
    }
    let now = svc.clock.now();
    let policy = team_policy(&svc.snapshot.load(), p);
    let key = p
        .key
        .filter(|_| p.user.is_some() || p.service_account.is_some());
    let stores = effective_store(req.store, &policy) && key.is_some();
    let echo = Echo {
        store: stores,
        metadata: req.metadata.clone(),
        previous_response_id: req.previous_response_id.clone(),
    };
    let responses = &svc.responses;
    let mut continuity = None;
    let (parent, depth, history, fresh) = match req.previous_response_id.take() {
        None => {
            let fresh = if stores {
                input_items(req.input.clone())?
            } else {
                Vec::new()
            };
            (None, 0, Vec::new(), fresh)
        }
        Some(raw) => {
            let viewer = viewer_of(p);
            let row = find_parent(&*responses.store, &viewer, &raw, now).await?;
            let depth = row.depth.saturating_add(1);
            if depth > responses.cfg.max_depth {
                return Err(invalid("the conversation is too deep to continue"));
            }
            let input = input_items(req.input.take())?;
            let fresh = if stores { input.clone() } else { Vec::new() };
            let mut items = expand_history(&*responses.store, &row, input).await?;
            continuity = check_history(svc, p, &mut items).await?;
            req.input = Some(Input::Items(items));
            let link = ParentLink { id: row.id, viewer };
            (Some(link), depth, history_hashes(&row), fresh)
        }
    };
    req.store = Some(false);
    let created_at = now;
    let store = key
        .filter(|_| stores)
        .map(|key| {
            let expires_at = created_at
                .checked_add(retention(&policy, responses.cfg.default_retention))
                .map_err(|_| AppError::Internal("the retention overflows"))?;
            Ok::<_, AppError>(StoreTarget {
                team: p.team,
                user: p.user,
                service_account: p.service_account,
                key,
                previous: parent.as_ref().map(|link| link.id),
                depth,
                history,
                fresh,
                expires_at,
            })
        })
        .transpose()?;
    let meta = PreparedMeta {
        response_id: ResponseId::from_ulid(svc.ids.ulid()),
        created_at,
        parent,
        echo,
        store,
    };
    Ok(Prepared {
        req,
        meta: Some(meta),
        continuity,
    })
}

/// Checks the expanded history against the size limits and unwraps the opaque values it replays
/// (the stored items are the ones the client saw, §8.15): the continuity those values impose
/// constrains the routing like the ones a client sends itself.
async fn check_history<A: ApiAuthentication + 'static>(
    svc: &PipelineServices<A>,
    p: &Principal,
    items: &mut Vec<Item>,
) -> Result<Option<ContinuityDomain>, AppError> {
    let text = serde_json::to_string(&*items)
        .map_err(|_| AppError::Internal("the history cannot be encoded"))?;
    if text.len() > svc.responses.cfg.max_history_bytes {
        return Err(invalid("the conversation history is too large to continue"));
    }
    let tokens = count_texts(svc, vec![text.clone()])
        .await
        .first()
        .copied()
        .unwrap_or(u64::MAX);
    if tokens > svc.responses.cfg.max_history_tokens {
        return Err(invalid("the conversation history is too long to continue"));
    }
    if !text.contains("lcp1:") {
        return Ok(None);
    }
    let mut value =
        serde_json::to_value(&*items).map_err(|_| AppError::Internal("history encoding"))?;
    let found = super::continuity::unwrap_request(&*svc.sealer, p.team, &mut value);
    *items = serde_json::from_value(value)
        .map_err(|_| AppError::Internal("the history cannot be decoded"))?;
    Ok(found.domain)
}

fn stored_state(status: Option<&Status>) -> ResponseState {
    match status {
        None | Some(Status::Completed) => ResponseState::Completed,
        Some(Status::Failed) => ResponseState::Failed,
        Some(_) => ResponseState::Incomplete,
    }
}

/// The record the settlement transaction saves: the items of the request and of the answer go
/// into the team's item store (deduplicated), the record keeps their hashes, and the envelope
/// keeps everything else of the response, sealed.
pub(super) async fn save_effects<A: ApiAuthentication + 'static>(
    svc: &PipelineServices<A>,
    meta: &PreparedMeta,
    terminal: Terminal<'_, Response>,
) -> Result<Vec<SettleEffect>, AppError> {
    let Some(target) = &meta.store else {
        return Ok(Vec::new());
    };
    let store = &*svc.responses.store;
    let mut items = target.fresh.clone();
    items.extend(terminal.resp.output.iter().cloned());
    let hashes = store
        .put_items(target.team, &items)
        .await
        .map_err(store_error)?;
    let (input, output) = hashes
        .split_at_checked(target.fresh.len())
        .ok_or(AppError::Internal("the stored items do not line up"))?;
    let mut envelope = serde_json::to_value(terminal.resp)
        .map_err(|_| AppError::Internal("the response cannot be encoded"))?;
    if let Some(object) = envelope.as_object_mut() {
        object.remove("output");
    }
    let envelope = store
        .seal_envelope(target.team, &meta.response_id, &envelope)
        .await
        .map_err(store_error)?;
    let record = ResponseRecord {
        id: meta.response_id,
        team: target.team,
        user: target.user,
        service_account: target.service_account,
        key: target.key,
        model_group: terminal.group,
        origin_deployment: terminal.deployment,
        previous_response: target.previous,
        depth: target.depth,
        protocol: ResponseProtocol::Responses,
        background: false,
        status: stored_state(terminal.resp.status.as_ref()),
        input_snapshot: target.history.iter().chain(input).copied().collect(),
        output_items: output.to_vec(),
        envelope,
        usage: serde_json::to_value(terminal.usage).ok(),
        created_at: meta.created_at,
        expires_at: target.expires_at,
    };
    Ok(vec![SettleEffect::SaveResponse {
        op: terminal.op,
        record: Box::new(record),
    }])
}

fn echo_fields(meta: &PreparedMeta) -> [(&'static str, Value); 4] {
    [
        ("store", json!(meta.echo.store)),
        (
            "metadata",
            meta.echo.metadata.clone().unwrap_or_else(|| json!({})),
        ),
        (
            "previous_response_id",
            json!(meta.echo.previous_response_id),
        ),
        ("created_at", json!(meta.created_at.as_second())),
    ]
}

fn restamp_response(resp: &mut Response, meta: &PreparedMeta) {
    resp.id = meta.response_id.to_string();
    resp.object = Some("response".to_owned());
    resp.created_at = Some(Number::from(meta.created_at.as_second()));
    for (name, value) in echo_fields(meta) {
        if name != "created_at" {
            resp.extra.insert(name.to_owned(), value);
        }
    }
}

fn restamp_event(event: &mut StreamEvent, meta: &PreparedMeta) {
    let Some(Value::Object(response)) = event.data.get_mut("response") else {
        return;
    };
    response.insert("id".to_owned(), json!(meta.response_id.to_string()));
    for (name, value) in echo_fields(meta) {
        response.insert(name.to_owned(), value);
    }
}

fn skeleton(model: &str, id: &str, created: u64, status: &str, output: Vec<Value>) -> Value {
    json!({
        "id": id,
        "object": "response",
        "created_at": created,
        "model": model,
        "status": status,
        "output": output,
        "usage": { "input_tokens": 0, "output_tokens": 0, "total_tokens": 0 },
    })
}

fn mock_message(text: &str) -> Value {
    json!({
        "type": "message",
        "id": "msg_mock",
        "role": "assistant",
        "status": "completed",
        "content": [{ "type": "output_text", "text": text, "annotations": [] }],
    })
}

impl CallEndpoint for ResponsesEndpoint {
    type Req = Request;
    type Resp = Response;
    type Chunk = StreamEvent;
    const PROTOCOL: Protocol = Protocol::Responses;
    const DONE: Option<&'static [u8]> = None;

    fn model(req: &Request) -> &str {
        &req.model
    }

    fn max_tokens(req: &Request) -> Option<u64> {
        req.max_output_tokens
    }

    fn n(_: &Request) -> u32 {
        1
    }

    fn stream(req: &Request) -> bool {
        req.stream == Some(true)
    }

    fn output_cap_param(_: &Request) -> &'static str {
        "max_output_tokens"
    }

    fn set_output_cap(req: &mut Request, cap: u64, _: &str) {
        req.max_output_tokens = Some(cap);
    }

    fn frozen_body(req: &Request) -> FrozenBody {
        FrozenBody::Responses(req.clone())
    }

    fn identities(req: &Request) -> RequestIdentities {
        RequestIdentities {
            header: None,
            body_user: req.user.clone(),
            anthropic_user_id: None,
            safety_identifier: req.safety_identifier.clone(),
        }
    }

    fn prefix_messages(req: &Request) -> Vec<Vec<u8>> {
        match &req.input {
            None => Vec::new(),
            Some(Input::Text(text)) => vec![text.clone().into_bytes()],
            Some(Input::Items(items)) => items
                .iter()
                .filter_map(|item| serde_json::to_vec(item).ok())
                .collect(),
        }
    }

    fn estimate_text(req: &Request) -> String {
        serde_json::to_string(&(&req.instructions, &req.input)).unwrap_or_default()
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, Request>,
    ) -> Option<CallResult<'a, Response, StreamEvent>> {
        ports.responses.as_ref().map(|port| port.responses(call))
    }

    fn kind(chunk: &StreamEvent) -> EventKind {
        match chunk.kind.as_str() {
            "error" | "response.failed" => EventKind::Error,
            "response.completed" | "response.incomplete" => EventKind::Terminal,
            _ if chunk.carries_content() => EventKind::Content,
            _ => EventKind::Meta,
        }
    }

    fn event_name(chunk: &StreamEvent) -> Option<String> {
        Some(chunk.kind.clone())
    }

    fn generated_text(chunk: &StreamEvent, out: &mut String) {
        if chunk.carries_content()
            && let Some(Value::String(delta)) = chunk.data.get("delta")
        {
            out.push_str(delta);
        }
    }

    fn observed_input(_: &StreamEvent) -> Option<u64> {
        None
    }

    fn requested_usage(_: &Request) -> bool {
        true
    }

    fn inject_usage(_: &mut Request) {}

    fn strip_usage(chunk: StreamEvent) -> Option<StreamEvent> {
        Some(chunk)
    }

    fn prepare<'a, A: ApiAuthentication + 'static>(
        svc: &'a PipelineServices<A>,
        p: &'a Principal,
        req: Request,
    ) -> futures_util::future::BoxFuture<'a, Result<Prepared<Request>, AppError>> {
        Box::pin(prepare_call(svc, p, req))
    }

    fn admit_effects(meta: &PreparedMeta) -> Vec<AdmitEffect> {
        meta.parent
            .iter()
            .map(|parent| AdmitEffect::LockParentResponse {
                id: parent.id,
                viewer: parent.viewer.clone(),
            })
            .collect()
    }

    fn settle_effects<'a, A: ApiAuthentication + 'static>(
        svc: &'a PipelineServices<A>,
        meta: &'a PreparedMeta,
        terminal: Terminal<'a, Response>,
    ) -> futures_util::future::BoxFuture<'a, Result<Vec<SettleEffect>, AppError>> {
        Box::pin(save_effects(svc, meta, terminal))
    }

    fn restamp(resp: &mut Response, meta: &PreparedMeta) {
        restamp_response(resp, meta);
    }

    fn restamp_chunk(chunk: &mut StreamEvent, meta: &PreparedMeta) {
        restamp_event(chunk, meta);
    }

    fn terminal_response(chunk: &StreamEvent) -> Option<Response> {
        let completed = matches!(
            chunk.kind.as_str(),
            "response.completed" | "response.incomplete"
        );
        chunk
            .data
            .get("response")
            .filter(|_| completed)
            .and_then(|response| serde_json::from_value(response.clone()).ok())
    }

    fn output_item(chunk: &StreamEvent) -> Option<Value> {
        (chunk.kind == "response.output_item.done")
            .then(|| chunk.data.get("item").cloned())
            .flatten()
    }

    fn partial_response(
        req: &Request,
        meta: &PreparedMeta,
        items: Vec<Value>,
        reason: &str,
    ) -> Option<Response> {
        let output = items
            .into_iter()
            .filter_map(|item| serde_json::from_value::<Item>(item).ok())
            .collect();
        let mut resp = Response {
            id: meta.response_id.to_string(),
            model: req.model.clone(),
            output,
            object: Some("response".to_owned()),
            created_at: Some(Number::from(meta.created_at.as_second())),
            status: Some(Status::Incomplete),
            usage: Nullable::Absent,
            error: Nullable::Absent,
            incomplete_details: Nullable::Value(json!({ "reason": reason })),
            extra: Default::default(),
        };
        restamp_response(&mut resp, meta);
        Some(resp)
    }

    fn cacheable(body: &Value) -> bool {
        body.get("output")
            .and_then(Value::as_array)
            .is_some_and(|output| {
                output
                    .iter()
                    .all(|item| item.get("type").and_then(Value::as_str) == Some("message"))
            })
    }

    fn mock_response(
        _: &Request,
        model: &str,
        mock: &MockControls,
        id: &str,
        created: u64,
    ) -> Result<Response, serde_json::Error> {
        let text = mock.response.as_deref().unwrap_or(MOCK_TEXT);
        serde_json::from_value(skeleton(
            model,
            id,
            created,
            "completed",
            vec![mock_message(text)],
        ))
    }

    fn mock_chunks(
        model: &str,
        mock: &MockControls,
        id: &str,
        created: u64,
    ) -> Result<Vec<StreamEvent>, serde_json::Error> {
        let text = mock.response.as_deref().unwrap_or(MOCK_TEXT);
        let mut events = vec![json!({
            "type": "response.created",
            "response": skeleton(model, id, created, "in_progress", Vec::new()),
        })];
        events.extend(pieces(text).into_iter().map(|piece| {
            json!({
                "type": "response.output_text.delta",
                "item_id": "msg_mock",
                "output_index": 0,
                "content_index": 0,
                "delta": piece,
            })
        }));
        events.push(json!({
            "type": "response.output_item.done",
            "output_index": 0,
            "item": mock_message(text),
        }));
        events.push(json!({
            "type": "response.completed",
            "response": skeleton(model, id, created, "completed", vec![mock_message(text)]),
        }));
        events.into_iter().map(serde_json::from_value).collect()
    }
}
