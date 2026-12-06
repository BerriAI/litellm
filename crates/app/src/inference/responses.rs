//! `/v1/responses` (design §8.15, §8.18.3, §8.18.4.5): the Responses endpoint of the call
//! pipeline and the state a stored Response adds to it. The gateway keeps every Response itself
//! and calls the upstream with `store = false`: step 2 expands the history of `previous_response_id`
//! from the parent's snapshot, the admission transaction locks the parent, and the settlement
//! transaction saves the new resource, so a response that reaches the client is one that exists.

use jiff::Timestamp;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::controls::MockControls;
use litellm_domain::ids::{
    ApiKeyId, CredentialId, DeploymentId, ModelGroupId, OperationId, ResponseId, ServiceAccountId,
    TeamId, UserId,
};
use litellm_domain::responses::background::{GATEWAY_SHUTDOWN, admit_background};
use litellm_domain::responses::{
    Access, ItemHash, ResponseProtocol, Viewer, can_access, effective_store, retention,
};
use litellm_domain::router::commit::EventKind;
use litellm_domain::state::response::ResponseState;
use litellm_domain::usage::Usage;
use litellm_ports::billing::{AdmitEffect, SettleEffect};
use litellm_ports::provider::{Call, CallResult, FrozenBody, Protocol, ProviderPorts};
use litellm_ports::responses::{ConversationRecord, NewResponseRow, ResponseRecord};
use litellm_protocol::Nullable;
use litellm_protocol::responses::{Input, Item, Request, Response, Status, StreamEvent};
use serde_json::{Number, Value, json};
use std::sync::Arc;

use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use litellm_protocol::{chat, messages};

use super::mock_stream::pieces;
use super::pipeline::count_texts;
use super::services::PipelineServices;
use super::{CallEndpoint, MOCK_TEXT};
use crate::auth::Principal;
use crate::bridge::b7::{ReplyCx, ResponseError, StreamFault, Streamed};
use crate::bridge::{Bridge, BridgeCx, BridgeError, LossyReport, b5, b6};
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::resources::ResourceRefSet;
use crate::responses::background::{BackgroundRun, Registration, ReserveError, SEQ_KEY, Stop};
use crate::responses::expand::{
    expand_history, find_parent, history_hashes, input_items, viewer_of,
};
use crate::responses::store_error;
use crate::router::{DeploymentNeeds, group_deployments};
use litellm_domain::router::ContinuityDomain;

pub struct ResponsesEndpoint;

/// What step 2 returns besides the request: the request as it goes upstream (history expanded,
/// nothing for the upstream to store), what the rest of the call needs to know about the stored
/// resource, and the continuity the replayed history imposes.
pub struct Prepared<R> {
    pub req: R,
    pub meta: Option<PreparedMeta>,
    pub continuity: Option<ContinuityDomain>,
    /// What the request needs of the deployment that serves it.
    pub needs: DeploymentNeeds,
    /// The managed resources the request references, resolved and authorized for the caller.
    pub resources: ResourceRefSet,
}

impl<R> Prepared<R> {
    /// An endpoint with no state of its own.
    pub fn unchanged(req: R) -> Prepared<R> {
        Prepared {
            req,
            meta: None,
            continuity: None,
            needs: DeploymentNeeds::default(),
            resources: ResourceRefSet::default(),
        }
    }
}

/// The parent a call continues, as the admission transaction must lock it, and the deployment that
/// served it: the router tries that deployment first (appendix A.3.6 `responses_api_deployment`).
/// It is read only from a parent the caller passed the visibility checks for.
#[derive(Clone)]
pub struct ParentLink {
    pub id: ResponseId,
    pub viewer: Viewer,
    pub origin: Option<DeploymentId>,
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
    /// `Some` when the request runs against a conversation the provider stores (§8.18.4.6).
    pub conversation: Option<ConversationUse>,
    /// `Some` when the request runs in the background (§8.18.4.1).
    pub background: Option<BackgroundRun>,
    /// `Some` for a streamed assistants run, whose job row the settlement writes (§8.18.6.8).
    pub run: Option<super::assistants_runs::RunMeta>,
}

impl PreparedMeta {
    /// Whether the settlement of the call writes state: a stored resource or a conversation record.
    pub fn persists(&self) -> bool {
        self.store.is_some() || self.conversation.is_some() || self.run.is_some()
    }
}

/// The provider-stored conversation a request names, and who used it.
#[derive(Clone)]
pub struct ConversationUse {
    pub id: String,
    /// The gateway has not seen the conversation yet: the settlement records its first use.
    pub first_use: bool,
    pub team: TeamId,
    pub user: Option<UserId>,
    pub service_account: Option<ServiceAccountId>,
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
    group: ModelGroupId,
    mut req: Request,
) -> Result<Prepared<Request>, AppError> {
    let background = req.background == Some(true);
    if req.conversation.is_some() {
        if background {
            return Err(invalid("background cannot be combined with conversation"));
        }
        return prepare_conversation(svc, p, group, req).await;
    }
    let now = svc.clock.now();
    let policy = team_policy(&svc.snapshot.load(), p);
    let key = p
        .key
        .filter(|_| p.user.is_some() || p.service_account.is_some());
    let stores = effective_store(req.store, &policy) && key.is_some();
    let response_id = ResponseId::from_ulid(svc.ids.ulid());
    let registration = if background {
        admit_background(req.store, &policy, key.is_some())
            .map_err(|_| AppError::BackgroundRequiresStore)?;
        Some(Arc::new(
            svc.responses
                .registry
                .reserve(response_id)
                .map_err(|error| match error {
                    ReserveError::Capacity => AppError::BackgroundCapacity,
                    ReserveError::Closing => AppError::ShuttingDown,
                })?,
        ))
    } else {
        None
    };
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
            let link = ParentLink {
                id: row.id,
                viewer,
                origin: row.origin_deployment,
            };
            (Some(link), depth, history_hashes(&row), fresh)
        }
    };
    req.store = Some(false);
    if background {
        req.background = None;
        req.stream = Some(true);
    }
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
    let mut meta = PreparedMeta {
        response_id,
        created_at,
        parent,
        echo,
        store,
        conversation: None,
        background: None,
        run: None,
    };
    if let Some(registration) = registration {
        meta.background = Some(queue(svc, &req, &meta, group, registration).await?);
    }
    Ok(Prepared {
        req,
        meta: Some(meta),
        continuity,
        needs: DeploymentNeeds::default(),
        resources: ResourceRefSet::default(),
    })
}

const MAX_CONVERSATION_ID_BYTES: usize = 256;

/// The conversation id of the `conversation` field: a string, or an object with an `id`.
fn conversation_id(raw: &Value) -> Result<String, AppError> {
    let id = match raw {
        Value::String(id) => id.as_str(),
        Value::Object(object) => object.get("id").and_then(Value::as_str).unwrap_or_default(),
        _ => "",
    };
    if id.is_empty() || id.len() > MAX_CONVERSATION_ID_BYTES {
        return Err(invalid(
            "conversation must be an id or an object with an id",
        ));
    }
    Ok(id.to_owned())
}

/// Step 2 of a call against a conversation the provider stores (§8.18.4.6): the upstream keeps
/// the history, so the gateway stores no resource and sends the request as it is. It only goes to
/// deployments that declare conversation storage, and once the gateway has seen the conversation
/// only to deployments of the credential that first served it.
async fn prepare_conversation<A: ApiAuthentication + 'static>(
    svc: &PipelineServices<A>,
    p: &Principal,
    group: ModelGroupId,
    req: Request,
) -> Result<Prepared<Request>, AppError> {
    if req.previous_response_id.is_some() {
        return Err(invalid(
            "conversation and previous_response_id cannot be used together",
        ));
    }
    let id = req
        .conversation
        .as_ref()
        .map(conversation_id)
        .transpose()?
        .ok_or(AppError::Internal("a conversation request names none"))?;
    let snapshot = svc.snapshot.load();
    let declared = group_deployments(&snapshot, p, group)
        .iter()
        .any(|row| row.params.conversation_store);
    if !declared || !effective_store(Some(true), &team_policy(&snapshot, p)) {
        return Err(AppError::ConversationNotSupported);
    }
    let known = svc
        .responses
        .store
        .conversation(&id)
        .await
        .map_err(store_error)?;
    let continuity = match &known {
        None => None,
        Some(row) => {
            if can_access(&viewer_of(p), &row.owner, ResponseState::Completed) == Access::NotFound {
                return Err(AppError::NotFound);
            }
            Some(ContinuityDomain::Credential(row.credential))
        }
    };
    let now = svc.clock.now();
    let meta = PreparedMeta {
        response_id: ResponseId::from_ulid(svc.ids.ulid()),
        created_at: now,
        parent: None,
        echo: Echo {
            store: req.store.unwrap_or(true),
            metadata: req.metadata.clone(),
            previous_response_id: None,
        },
        background: None,
        run: None,
        store: None,
        conversation: Some(ConversationUse {
            id,
            first_use: known.is_none(),
            team: p.team,
            user: p.user,
            service_account: p.service_account,
        }),
    };
    Ok(Prepared {
        req,
        meta: Some(meta),
        continuity,
        needs: DeploymentNeeds {
            conversation_store: true,
            ..DeploymentNeeds::default()
        },
        resources: ResourceRefSet::default(),
    })
}

/// The credential of deployment `id`, wherever the snapshot holds it.
fn credential_of(snapshot: &crate::config::Snapshot, id: DeploymentId) -> Option<CredentialId> {
    snapshot
        .global
        .deployments
        .iter()
        .chain(snapshot.orgs.values().flat_map(|org| &org.deployments))
        .find(|row| row.id == id)
        .and_then(|row| row.credential_id)
}

/// Checks the expanded history against the size limits and unwraps the opaque values it replays
/// (the stored items are the ones the client saw, §8.15): the continuity those values impose
/// constrains the routing like the ones a client sends itself.
pub(super) async fn check_history<A: ApiAuthentication + 'static>(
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
        Some(Status::Cancelled) => ResponseState::Cancelled,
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
    let mut effects = Vec::new();
    if let Some(target) = &meta.store {
        effects.push(stored_effect(svc, meta, target, &terminal).await?);
    }
    effects.extend(conversation_effect(svc, meta, &terminal));
    Ok(effects)
}

/// The record of a conversation the gateway sees for the first time, when the deployment that
/// served it has a credential to pin later requests to.
fn conversation_effect<A: ApiAuthentication + 'static>(
    svc: &PipelineServices<A>,
    meta: &PreparedMeta,
    terminal: &Terminal<'_, Response>,
) -> Option<SettleEffect> {
    let used = meta.conversation.as_ref().filter(|used| used.first_use)?;
    if used.user.is_none() && used.service_account.is_none() {
        return None;
    }
    let credential = credential_of(&svc.snapshot.load(), terminal.deployment?)?;
    Some(SettleEffect::RecordConversation(Box::new(
        ConversationRecord {
            id: used.id.clone(),
            team: used.team,
            user: used.user,
            service_account: used.service_account,
            credential,
        },
    )))
}

async fn stored_effect<A: ApiAuthentication + 'static>(
    svc: &PipelineServices<A>,
    meta: &PreparedMeta,
    target: &StoreTarget,
    terminal: &Terminal<'_, Response>,
) -> Result<SettleEffect, AppError> {
    let record = stored_record(
        svc,
        meta,
        target,
        terminal.resp,
        terminal.group,
        terminal.deployment,
        serde_json::to_value(terminal.usage).ok(),
    )
    .await?;
    Ok(SettleEffect::SaveResponse {
        op: terminal.op,
        record: Box::new(record),
    })
}

/// The record of a response in a terminal state: its items go into the team's item store, the
/// record keeps their hashes and the sealed envelope keeps the rest. The one place that builds it,
/// for a settled call and for the final answer of a tool loop.
async fn stored_record<A: ApiAuthentication + 'static>(
    svc: &PipelineServices<A>,
    meta: &PreparedMeta,
    target: &StoreTarget,
    resp: &Response,
    group: ModelGroupId,
    deployment: Option<DeploymentId>,
    usage: Option<Value>,
) -> Result<ResponseRecord, AppError> {
    let store = &*svc.responses.store;
    let mut items = target.fresh.clone();
    items.extend(resp.output.iter().cloned());
    let hashes = store
        .put_items(target.team, &items)
        .await
        .map_err(store_error)?;
    let (input, output) = hashes
        .split_at_checked(target.fresh.len())
        .ok_or(AppError::Internal("the stored items do not line up"))?;
    let mut envelope = serde_json::to_value(resp)
        .map_err(|_| AppError::Internal("the response cannot be encoded"))?;
    if let Some(object) = envelope.as_object_mut() {
        object.remove("output");
        if let Some(run) = &meta.background {
            object.insert(SEQ_KEY.to_owned(), json!(run.seq.table()));
        }
    }
    let envelope = store
        .seal_envelope(target.team, &meta.response_id, &envelope)
        .await
        .map_err(store_error)?;
    Ok(ResponseRecord {
        id: meta.response_id,
        team: target.team,
        user: target.user,
        service_account: target.service_account,
        key: target.key,
        model_group: group,
        origin_deployment: deployment,
        previous_response: target.previous,
        depth: target.depth,
        protocol: ResponseProtocol::Responses,
        background: meta.background.is_some(),
        status: stored_state(resp.status.as_ref()),
        input_snapshot: target.history.iter().chain(input).copied().collect(),
        output_items: output.to_vec(),
        envelope,
        usage,
        created_at: meta.created_at,
        expires_at: target.expires_at,
    })
}

/// The identity and the storage of the Responses answer a tool loop ends with (design §8.10.17).
/// The loop's rounds are steps, each called with `store = false`; the answer is the one resource
/// the caller can fetch and continue. It is prepared by the same step 2 as a single call (parent,
/// depth, history, retention), so a continuation that a single call refuses is refused before the
/// first round, and saved once the loop has ended, before the client sees the answer.
pub struct LoopAnswer {
    meta: PreparedMeta,
    group: ModelGroupId,
}

impl LoopAnswer {
    /// Step 2 for the request `body` the client sent (its `litellm` controls and guardrail fields
    /// stay with the loop; the tools, streaming and background run are the loop's own).
    pub async fn open<A: ApiAuthentication + 'static>(
        svc: &PipelineServices<A>,
        p: &Principal,
        group: ModelGroupId,
        mut body: serde_json::Map<String, Value>,
    ) -> Result<LoopAnswer, AppError> {
        for owned in ["litellm", "tools", "stream", "stream_options", "background"] {
            body.remove(owned);
        }
        litellm_domain::guardrails::mounts::RequestGuardrails::take_from(&mut body)
            .map_err(|_| invalid("the guardrails or policies field of the request is malformed"))?;
        let req: Request = serde_json::from_value(Value::Object(body))
            .map_err(|_| invalid("the request is not a valid Responses request"))?;
        let meta = prepare_call(svc, p, group, req)
            .await?
            .meta
            .ok_or(AppError::Internal("a Responses call is always prepared"))?;
        Ok(LoopAnswer { meta, group })
    }

    pub fn id(&self) -> ResponseId {
        self.meta.response_id
    }

    pub fn created_at(&self) -> Timestamp {
        self.meta.created_at
    }

    /// The request fields the answer repeats back (`store`, `metadata`, `previous_response_id`).
    pub fn echo(&self) -> Vec<(&'static str, Value)> {
        echo_fields(&self.meta)
            .into_iter()
            .filter(|(name, _)| *name != "created_at")
            .collect()
    }

    /// Saves `answer`, the response as the client sees it, when the call keeps its response.
    pub async fn keep<A: ApiAuthentication + 'static>(
        &self,
        svc: &PipelineServices<A>,
        answer: &Value,
    ) -> Result<(), AppError> {
        let Some(target) = &self.meta.store else {
            return Ok(());
        };
        let resp: Response = serde_json::from_value(answer.clone())
            .map_err(|_| AppError::Internal("the answer of a tool loop is not a response"))?;
        let record = stored_record(
            svc,
            &self.meta,
            target,
            &resp,
            self.group,
            None,
            answer.get("usage").cloned(),
        )
        .await?;
        svc.responses
            .store
            .persist_terminal(&record)
            .await
            .map(|_| ())
            .map_err(store_error)
    }
}

fn echo_fields(meta: &PreparedMeta) -> Vec<(&'static str, Value)> {
    let mut fields = vec![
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
    ];
    if meta.background.is_some() {
        fields.push(("background", json!(true)));
    }
    fields
}

/// The resource as a poll sees it while it waits for its executor: what the request echoes and no
/// output yet.
fn queued_body(req: &Request, meta: &PreparedMeta) -> Value {
    let mut body = skeleton(
        &req.model,
        &meta.response_id.to_string(),
        u64::try_from(meta.created_at.as_second()).unwrap_or_default(),
        "queued",
        Vec::new(),
    );
    if let Some(object) = body.as_object_mut() {
        object.insert("usage".to_owned(), Value::Null);
        object.extend(
            echo_fields(meta)
                .into_iter()
                .map(|(name, value)| (name.to_owned(), value)),
        );
    }
    body
}

/// Step 2 of a request that runs in the background: its input is stored now (the `queued` row
/// needs the snapshot), and the row the admission transaction writes is sealed with the body a
/// poll answers with.
async fn queue<A: ApiAuthentication + 'static>(
    svc: &PipelineServices<A>,
    req: &Request,
    meta: &PreparedMeta,
    group: ModelGroupId,
    registration: Arc<Registration>,
) -> Result<BackgroundRun, AppError> {
    let target = meta
        .store
        .as_ref()
        .ok_or(AppError::Internal("a background call keeps its response"))?;
    let store = &*svc.responses.store;
    let input = store
        .put_items(target.team, &target.fresh)
        .await
        .map_err(store_error)?;
    let envelope = store
        .seal_envelope(target.team, &meta.response_id, &queued_body(req, meta))
        .await
        .map_err(store_error)?;
    let row = NewResponseRow {
        id: meta.response_id,
        team: target.team,
        user: target.user,
        service_account: target.service_account,
        key: target.key,
        model_group: group,
        previous_response: target.previous,
        depth: target.depth,
        protocol: ResponseProtocol::Responses,
        input_snapshot: target.history.iter().chain(&input).copied().collect(),
        envelope,
        created_at: meta.created_at,
        expires_at: target.expires_at,
    };
    Ok(BackgroundRun {
        registration,
        seq: Arc::default(),
        queued: Arc::new(row),
    })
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

    fn unknown_keys(req: &Request) -> Vec<String> {
        super::extra_gate::responses_keys(req)
    }

    fn top_extra(req: &mut Request) -> Option<&mut litellm_protocol::Extra> {
        Some(&mut req.extra)
    }

    fn model(req: &Request) -> &str {
        &req.model
    }

    fn serves_bridge(bridge: Bridge) -> bool {
        matches!(bridge, Bridge::B5 | Bridge::B6)
    }

    fn to_chat(
        req: &Request,
        cx: &BridgeCx<'_>,
    ) -> Option<Result<(chat::Request, LossyReport), BridgeError>> {
        Some(b5::request(req, cx))
    }

    fn from_chat_response(
        resp: chat::Response,
        cx: &ReplyCx<'_>,
    ) -> Option<Result<(Response, LossyReport), ResponseError>> {
        Some(b5::response(resp, cx))
    }

    fn from_chat_stream(
        stream: BoxStream<'static, Result<chat::Chunk, StreamFault>>,
        cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<StreamEvent>, StreamFault>>> {
        Some(b5::stream(stream, cx).boxed())
    }

    fn to_messages(
        req: &Request,
        cx: &BridgeCx<'_>,
    ) -> Option<Result<(messages::Request, LossyReport), BridgeError>> {
        Some(b6::request(req, cx))
    }

    fn from_messages_response(
        resp: messages::Response,
        cx: &ReplyCx<'_>,
    ) -> Option<Result<(Response, LossyReport), ResponseError>> {
        Some(b6::response(resp, cx))
    }

    fn from_messages_stream(
        stream: BoxStream<'static, Result<messages::StreamEvent, StreamFault>>,
        cx: &ReplyCx<'_>,
    ) -> Option<BoxStream<'static, Result<Streamed<StreamEvent>, StreamFault>>> {
        Some(b6::stream(stream, cx).boxed())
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
        group: ModelGroupId,
        req: Request,
    ) -> futures_util::future::BoxFuture<'a, Result<Prepared<Request>, AppError>> {
        Box::pin(prepare_call(svc, p, group, req))
    }

    fn admit_effects(meta: &PreparedMeta, attempt: u16) -> Vec<AdmitEffect> {
        let bind = meta.store.iter().map(|_| AdmitEffect::BindResponse {
            id: meta.response_id,
        });
        if attempt > 0 {
            return bind.collect();
        }
        let lock = meta
            .parent
            .iter()
            .map(|parent| AdmitEffect::LockParentResponse {
                id: parent.id,
                viewer: parent.viewer.clone(),
            });
        let queued = meta
            .background
            .iter()
            .map(|run| AdmitEffect::InsertQueuedResponse(Box::new((*run.queued).clone())));
        bind.chain(lock).chain(queued).collect()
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
        if let Some(run) = &meta.background {
            let seq = run.seq.stamp(&chunk.kind);
            chunk.data.insert("sequence_number".to_owned(), json!(seq));
        }
    }

    fn queued(req: &Request, meta: &PreparedMeta) -> Option<Response> {
        meta.background
            .as_ref()
            .and_then(|_| serde_json::from_value(queued_body(req, meta)).ok())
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

    fn chunk_from_data(data: &str) -> Option<StreamEvent> {
        serde_json::from_str(data).ok()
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
        let stop = meta
            .background
            .as_ref()
            .and_then(|run| run.registration.execution().stop());
        let (status, error, incomplete_details) = match stop {
            Some(Stop::Cancelled) => (Status::Cancelled, Nullable::Absent, Nullable::Absent),
            Some(Stop::Shutdown) => (
                Status::Failed,
                Nullable::Value(json!({
                    "code": GATEWAY_SHUTDOWN,
                    "message": "the gateway shut down before this response was complete",
                })),
                Nullable::Absent,
            ),
            None => (
                Status::Incomplete,
                Nullable::Absent,
                Nullable::Value(json!({ "reason": reason })),
            ),
        };
        let mut resp = Response {
            id: meta.response_id.to_string(),
            model: req.model.clone(),
            output,
            object: Some("response".to_owned()),
            created_at: Some(Number::from(meta.created_at.as_second())),
            status: Some(status),
            usage: Nullable::Absent,
            error,
            incomplete_details,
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
