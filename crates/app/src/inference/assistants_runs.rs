//! `POST /v1/threads/{id}/runs` with `stream=true` (design §8.18.3 D table, §8.18.6.8 item 6): a
//! run the client watches as a stream is a call of the pipeline, billed as one operation whatever
//! phases it goes through, and recorded as a job so that `GET`, `cancel` and `submit_tool_outputs`
//! work on it like on any run.
//!
//! The call is tried once (`SINGLE_ATTEMPT`): a second try would start a second run that is paid
//! for. The stream ends one of three ways. A terminal run event carries the cumulative usage, which
//! settles the operation (`Authoritative`) together with the job row (`RecordStreamedRun`). A stop
//! for tool outputs (`requires_action`) settles nothing: the operation is handed over to a job in
//! `awaiting_input` (`accept_stopped_run`), never priced at zero tokens. A client that leaves
//! cancels the run upstream and settles what it was sent as `PartialEvidence`.
//!
//! No provider id reaches the client: every event is rebuilt from an allowlist of fields with the
//! gateway's ids in place of the provider's (`RunShown::restamp`).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::controls::MockControls;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::{ApiKeyId, DeploymentId, ModelGroupId, ResponseId};
use litellm_domain::jobs::JobKind;
use litellm_domain::managed::ManagedId;
use litellm_domain::responses::Owner;
use litellm_domain::router::commit::EventKind;
use litellm_ports::billing::SettleEffect;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, CallResult, FrozenBody, FrozenRequest, Protocol, ProviderJobRef, ProviderPorts,
};
use litellm_protocol::assistants::{CreateRunRequest, Run, RunEvent, RunStage};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use ulid::Ulid;

use super::responses::{Echo, Prepared, PreparedMeta, Terminal};
use super::services::PipelineServices;
use super::stream::{InputStop, ParkedRun, Parking};
use super::{CallEndpoint, InferenceConfig};
use crate::auth::Principal;
use crate::config::Snapshot;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::jobs::async_jobs::{JobEndpoint, StreamedRunSpec, sanitize_status};
use crate::jobs::runs::{AssistantsRunsEndpoint, RunRefs, run_bound, run_refs, shown_run};
use crate::resources::misc::rewritten;
use crate::resources::{ResourceRefSet, owner_of};
use crate::router::DeploymentNeeds;

/// The frame that ends a run's stream, as the upstream ends it.
pub const DONE_FRAME: &[u8] = b"event: done\ndata: [DONE]\n\n";

/// The request of a streamed run, built by the edge from the route's thread and the client's body.
/// `model` is the group the assistant is placed in, chosen by the gateway: it is never read from
/// the client.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunStart {
    pub model: String,
    /// The gateway id of the thread, replaced by the deployment's own id before it is sent.
    pub thread: String,
    pub body: CreateRunRequest,
}

/// What the gateway knows of a run while its stream goes by: the provider ids seen in the events
/// and the opaque ids handed out for the steps and messages.
#[derive(Debug, Default)]
struct RunState {
    provider_thread: Option<String>,
    provider_run: Option<String>,
    opaque: BTreeMap<String, String>,
}

/// The ids a run is shown under, and the state that maps what the provider says onto them.
#[derive(Debug, Clone)]
pub struct RunShown {
    job: String,
    thread: String,
    assistant: String,
    state: Arc<Mutex<RunState>>,
}

impl RunShown {
    pub fn new(job: &ManagedId, thread: &str, assistant: &str) -> RunShown {
        RunShown {
            job: job.to_string(),
            thread: thread.to_owned(),
            assistant: assistant.to_owned(),
            state: Arc::default(),
        }
    }

    /// The thread and the run as the provider names them, once an event has shown them.
    pub fn provider_ids(&self) -> Option<(String, String)> {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state
            .provider_thread
            .clone()
            .zip(state.provider_run.clone())
    }

    fn opaque(&self, provider: &str, prefix: &str) -> String {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let issued = state.opaque.len();
        state
            .opaque
            .entry(provider.to_owned())
            .or_insert_with(|| format!("{prefix}_{}_{issued}", self.job))
            .clone()
    }

    /// Rebuilds `event` so that it carries only fields the gateway vouches for, under the
    /// gateway's ids. An event of a kind the gateway does not know keeps its name and nothing else.
    pub fn restamp(&self, event: &mut RunEvent) {
        let name = event.event.as_str();
        let data = if let Some(run) = event.run() {
            {
                let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                state.provider_thread = run.thread_id.clone().or(state.provider_thread.take());
                state.provider_run = Some(run.id.clone());
            }
            let shown = shown_run(
                self.job.clone(),
                sanitize_status(&run.status),
                (Some(self.thread.clone()), Some(self.assistant.clone())),
                Some(&run),
                0,
            );
            serde_json::to_value(shown).unwrap_or(Value::Null)
        } else if name.starts_with("thread.run.step") {
            self.step(&event.data)
        } else if name.starts_with("thread.message") {
            self.message(&event.data)
        } else {
            json!({ "object": name })
        };
        event.data = data;
    }

    fn own_ids(&self, object: &mut serde_json::Map<String, Value>) {
        for (key, shown) in [
            ("thread_id", &self.thread),
            ("run_id", &self.job),
            ("assistant_id", &self.assistant),
        ] {
            if object.get(key).is_some_and(Value::is_string) {
                object.insert(key.to_owned(), Value::String(shown.clone()));
            }
        }
    }

    fn step(&self, data: &Value) -> Value {
        let mut shown = pick(
            data,
            &[
                "object",
                "created_at",
                "type",
                "status",
                "completed_at",
                "cancelled_at",
                "failed_at",
                "expired_at",
                "usage",
                "thread_id",
                "run_id",
                "assistant_id",
            ],
        );
        self.own_ids(&mut shown);
        if let Some(id) = data.get("id").and_then(Value::as_str) {
            shown.insert("id".to_owned(), Value::String(self.opaque(id, "step")));
        }
        if let Some(details) = data.get("step_details") {
            shown.insert("step_details".to_owned(), self.details(details));
        }
        if let Some(delta) = data.pointer("/delta/step_details") {
            shown.insert(
                "delta".to_owned(),
                json!({ "step_details": self.details(delta) }),
            );
        }
        Value::Object(shown)
    }

    /// The step details rebuilt from an allowlist: a message creation shows its type and the
    /// opaque message id, the tool calls show what the client needs to answer them. Output that
    /// can carry a provider file id (code interpreter images, file search results) is dropped, and
    /// a kind the gateway does not know keeps its type only.
    fn details(&self, details: &Value) -> Value {
        let kind = details
            .get("type")
            .and_then(Value::as_str)
            .or_else(|| details.get("tool_calls").map(|_| "tool_calls"))
            .or_else(|| details.get("message_creation").map(|_| "message_creation"));
        match kind {
            Some("message_creation") => {
                let mut shown = json!({ "type": "message_creation" });
                if let Some(message) = details
                    .pointer("/message_creation/message_id")
                    .and_then(Value::as_str)
                {
                    let opaque = self.opaque(message, "msg");
                    if let Some(map) = shown.as_object_mut() {
                        map.insert(
                            "message_creation".to_owned(),
                            json!({ "message_id": opaque }),
                        );
                    }
                }
                shown
            }
            Some("tool_calls") => {
                let calls = details
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                json!({
                    "type": "tool_calls",
                    "tool_calls": calls.iter().map(shown_call).collect::<Vec<_>>(),
                })
            }
            Some(other) => json!({ "type": other }),
            None => json!({}),
        }
    }

    fn message(&self, data: &Value) -> Value {
        let mut shown = pick(
            data,
            &[
                "object",
                "created_at",
                "completed_at",
                "incomplete_at",
                "incomplete_details",
                "role",
                "status",
                "thread_id",
                "run_id",
                "assistant_id",
            ],
        );
        self.own_ids(&mut shown);
        if let Some(id) = data.get("id").and_then(Value::as_str) {
            shown.insert("id".to_owned(), Value::String(self.opaque(id, "msg")));
        }
        if let Some(content) = data.get("content") {
            shown.insert("content".to_owned(), text_only(content));
        }
        if let Some(delta) = data.get("delta") {
            let mut out = pick(delta, &["role"]);
            if let Some(content) = delta.get("content") {
                out.insert("content".to_owned(), text_only(content));
            }
            shown.insert("delta".to_owned(), Value::Object(out));
        }
        Value::Object(shown)
    }
}

/// One tool call of a step as the client sees it. A function call carries its name, arguments and
/// output; a code interpreter call its input and text logs; any other call (file search included)
/// only its id and type.
fn shown_call(call: &Value) -> Value {
    let mut shown = pick(call, &["id", "type", "index"]);
    match call.get("type").and_then(Value::as_str) {
        Some("function") => {
            if let Some(function) = call.get("function") {
                shown.insert(
                    "function".to_owned(),
                    Value::Object(pick(function, &["name", "arguments", "output"])),
                );
            }
        }
        Some("code_interpreter") => {
            let interpreter = call.get("code_interpreter");
            let mut kept = interpreter
                .map(|body| pick(body, &["input"]))
                .unwrap_or_default();
            let logs: Vec<Value> = interpreter
                .and_then(|body| body.get("outputs"))
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or_default()
                .iter()
                .filter(|output| output.get("type").and_then(Value::as_str) == Some("logs"))
                .map(|output| Value::Object(pick(output, &["type", "index", "logs"])))
                .collect();
            kept.insert("outputs".to_owned(), Value::Array(logs));
            shown.insert("code_interpreter".to_owned(), Value::Object(kept));
        }
        _ => {}
    }
    Value::Object(shown)
}

/// The listed fields of `value` that are present.
fn pick(value: &Value, keys: &[&str]) -> serde_json::Map<String, Value> {
    keys.iter()
        .filter_map(|key| Some(((*key).to_owned(), value.get(*key)?.clone())))
        .collect()
}

/// The text and refusal parts of message content without their annotations: a part that names a
/// file or an image would carry a provider id.
fn text_only(content: &Value) -> Value {
    let parts = content.as_array().map(Vec::as_slice).unwrap_or_default();
    Value::Array(
        parts
            .iter()
            .filter_map(|part| match part.get("type").and_then(Value::as_str)? {
                "text" => {
                    let mut kept = pick(part, &["type", "index"]);
                    kept.insert(
                        "text".to_owned(),
                        json!({
                            "value": part.pointer("/text/value").cloned().unwrap_or(Value::Null),
                            "annotations": [],
                        }),
                    );
                    Some(Value::Object(kept))
                }
                "refusal" => Some(Value::Object(pick(part, &["type", "index", "refusal"]))),
                _ => None,
            })
            .collect(),
    )
}

/// What a streamed run is recorded with: whose it is, the id the client knows it by and the
/// state its events build.
#[derive(Debug, Clone)]
pub struct RunMeta {
    pub job: ManagedId,
    pub internal_id: Ulid,
    pub owner: Owner,
    pub key: ApiKeyId,
    pub max_completion_tokens: Option<u64>,
    pub shown: RunShown,
}

impl RunMeta {
    /// What the job row records of the run: the facts a continuation and a settlement are judged by.
    fn metadata(&self) -> Value {
        json!({
            "thread": self.shown.thread,
            "assistant": self.shown.assistant,
            "max_completion_tokens": self.max_completion_tokens,
        })
    }
}

pub struct AssistantsRunCreate;

fn delta_text(chunk: &RunEvent) -> Option<&str> {
    if chunk.event != "thread.message.delta" {
        return None;
    }
    chunk
        .data
        .pointer("/delta/content/0/text/value")
        .and_then(Value::as_str)
}

impl CallEndpoint for AssistantsRunCreate {
    type Req = RunStart;
    type Resp = Run;
    type Chunk = RunEvent;
    const PROTOCOL: Protocol = Protocol::AssistantsRuns;
    const DONE: Option<&'static [u8]> = Some(DONE_FRAME);
    const SINGLE_ATTEMPT: bool = true;

    fn unknown_keys(req: &RunStart) -> Vec<String> {
        super::extra_gate::top_level(&req.body.extra)
    }

    fn top_extra(req: &mut RunStart) -> Option<&mut litellm_protocol::Extra> {
        Some(&mut req.body.extra)
    }

    fn model(req: &RunStart) -> &str {
        &req.model
    }

    fn max_tokens(req: &RunStart) -> Option<u64> {
        req.body.max_completion_tokens
    }

    fn n(_: &RunStart) -> u32 {
        1
    }

    fn stream(_: &RunStart) -> bool {
        true
    }

    fn output_cap_param(_: &RunStart) -> &'static str {
        "max_completion_tokens"
    }

    fn set_output_cap(req: &mut RunStart, cap: u64, _: &str) {
        req.body.max_completion_tokens = Some(cap);
    }

    fn frozen_body(req: &RunStart) -> FrozenBody {
        FrozenBody::AssistantsRun(req.body.clone())
    }

    fn identities(_: &RunStart) -> RequestIdentities {
        RequestIdentities {
            header: None,
            body_user: None,
            anthropic_user_id: None,
            safety_identifier: None,
        }
    }

    fn prefix_messages(_: &RunStart) -> Vec<Vec<u8>> {
        Vec::new()
    }

    fn estimate_text(req: &RunStart) -> String {
        let body = &req.body;
        let listed = |value: &Option<Vec<Value>>| {
            value
                .as_ref()
                .and_then(|items| serde_json::to_string(items).ok())
                .unwrap_or_default()
        };
        format!(
            "{}{}{}{}",
            body.instructions.as_deref().unwrap_or_default(),
            body.additional_instructions.as_deref().unwrap_or_default(),
            listed(&body.additional_messages),
            listed(&body.tools),
        )
    }

    fn check(req: &RunStart, _: &InferenceConfig) -> Result<(), String> {
        if req.body.stream != Some(true) {
            return Err("a run that is not streamed is created as a job".to_owned());
        }
        if req.body.thread.is_some() {
            return Err("a run is started on a thread that already exists".to_owned());
        }
        if req.body.max_completion_tokens.is_none() {
            return Err(
                "a streamed run needs max_completion_tokens: it bounds what it costs".to_owned(),
            );
        }
        Ok(())
    }

    fn prepare<'a, A: ApiAuthentication + 'static>(
        svc: &'a PipelineServices<A>,
        principal: &'a Principal,
        group: ModelGroupId,
        req: RunStart,
    ) -> BoxFuture<'a, Result<Prepared<RunStart>, AppError>> {
        Box::pin(async move {
            let RunRefs {
                refs,
                assistant,
                placement,
            } = run_refs(&svc.resources, principal, &req.thread, &req.body).await?;
            if !placement.contains(&group) {
                return Err(AppError::NotFound);
            }
            let (owner, key) = owner_of(principal)?;
            let (job, internal_id) = svc.jobs.new_run_id()?;
            let meta = PreparedMeta {
                response_id: ResponseId::from_ulid(svc.ids.ulid()),
                created_at: svc.clock.now(),
                parent: None,
                echo: Echo {
                    store: false,
                    metadata: None,
                    previous_response_id: None,
                },
                store: None,
                conversation: None,
                background: None,
                run: Some(RunMeta {
                    shown: RunShown::new(&job, &req.thread, &assistant),
                    job,
                    internal_id,
                    owner,
                    key,
                    max_completion_tokens: req.body.max_completion_tokens,
                }),
            };
            Ok(Prepared {
                req,
                meta: Some(meta),
                continuity: None,
                needs: DeploymentNeeds::default(),
                resources: refs,
            })
        })
    }

    fn bind_resources(
        req: &RunStart,
        resources: &ResourceRefSet,
        deployment: DeploymentId,
    ) -> Result<RunStart, AppError> {
        let thread = resources
            .rewriter_for(deployment)
            .to_provider(&req.thread)
            .map_err(|_| AppError::NotFound)?
            .expose()
            .to_owned();
        let body = rewritten(&req.body, resources, deployment).map_err(AppError::Upstream)?;
        Ok(RunStart {
            model: req.model.clone(),
            thread,
            body,
        })
    }

    fn own_bound(
        snapshot: &Snapshot,
        frozen: &FrozenRequest,
        row: &DeploymentRow,
        price: PriceVersion,
        now: Timestamp,
    ) -> Option<Result<UpperBound, Unboundable>> {
        let FrozenBody::AssistantsRun(body) = &frozen.body else {
            return None;
        };
        Some(run_bound(snapshot, row, body.max_completion_tokens, price, now).0)
    }

    fn invoke<'a>(
        ports: &'a ProviderPorts,
        call: Call<'a, RunStart>,
    ) -> Option<CallResult<'a, Run, RunEvent>> {
        let port = ports.families.assistants.as_ref()?;
        Some(Box::pin(async move {
            let Call {
                request,
                deployment,
                credentials,
                timeouts,
                request_budget,
                cancel,
                span,
                attempt_index,
                session_id,
                client_headers,
            } = call;
            let thread = litellm_ports::provider::ProviderResourceRef::new(request.thread);
            port.stream_run(
                &thread,
                Call {
                    request: request.body,
                    deployment,
                    credentials,
                    timeouts,
                    request_budget,
                    cancel,
                    span,
                    attempt_index,
                    session_id,
                    client_headers,
                },
            )
            .await
        }))
    }

    fn kind(chunk: &RunEvent) -> EventKind {
        match chunk.run().map(|run| run.stage()) {
            Some(RunStage::Active | RunStage::Unknown) => EventKind::Meta,
            Some(
                RunStage::RequiresAction
                | RunStage::Completed
                | RunStage::Failed
                | RunStage::Cancelled
                | RunStage::Expired,
            ) => EventKind::Terminal,
            None if delta_text(chunk).is_some() => EventKind::Content,
            None => EventKind::Meta,
        }
    }

    fn event_name(chunk: &RunEvent) -> Option<String> {
        Some(chunk.event.clone())
    }

    fn generated_text(chunk: &RunEvent, out: &mut String) {
        if let Some(text) = delta_text(chunk) {
            out.push_str(text);
        }
    }

    fn observed_input(_: &RunEvent) -> Option<u64> {
        None
    }

    fn requested_usage(_: &RunStart) -> bool {
        true
    }

    fn inject_usage(_: &mut RunStart) {}

    fn strip_usage(chunk: RunEvent) -> Option<RunEvent> {
        Some(chunk)
    }

    fn restamp_chunk(chunk: &mut RunEvent, meta: &PreparedMeta) {
        if let Some(run) = &meta.run {
            run.shown.restamp(chunk);
        }
    }

    fn terminal_response(chunk: &RunEvent) -> Option<Run> {
        chunk
            .run()
            .filter(|run| !matches!(run.stage(), RunStage::Active | RunStage::Unknown))
    }

    fn input_stop(chunk: &RunEvent) -> Option<InputStop> {
        let run = chunk.run()?;
        let awaiting = <AssistantsRunsEndpoint as JobEndpoint>::awaiting_input(&run)?;
        Some(InputStop {
            expires_at: awaiting.expires_at,
            observed_usage: awaiting.observed_usage,
        })
    }

    fn parked<'a, A: ApiAuthentication + 'static>(
        svc: &'a PipelineServices<A>,
        meta: &'a PreparedMeta,
        parking: &'a Parking<'a>,
    ) -> BoxFuture<'a, Result<Option<ParkedRun>, AppError>> {
        Box::pin(async move {
            let Some(run) = &meta.run else {
                return Ok(None);
            };
            let (thread, provider_run) = run.shown.provider_ids().ok_or(AppError::Internal(
                "a stream stopped for input before it showed its run",
            ))?;
            let reference = ProviderJobRef::nested(&thread, &provider_run);
            let streamed = svc
                .jobs
                .streamed_run(
                    StreamedRunSpec {
                        job: run.job.clone(),
                        internal_id: run.internal_id,
                        owner: run.owner,
                        key: run.key,
                        deployment: parking.deployment,
                        group: parking.group,
                        reference: &reference,
                        metadata: run.metadata(),
                    },
                    if parking.cut {
                        "in_progress"
                    } else {
                        "requires_action"
                    },
                )
                .await?;
            Ok(Some(ParkedRun {
                run: streamed,
                abandon_at: svc.jobs.input_deadline(parking.stop.expires_at),
                observed_usage: parking.stop.observed_usage.clone(),
                cancel_after: parking
                    .cut
                    .then(|| (JobKind::AssistantsRun, run.job.clone())),
            }))
        })
    }

    fn settle_effects<'a, A: ApiAuthentication + 'static>(
        svc: &'a PipelineServices<A>,
        meta: &'a PreparedMeta,
        terminal: Terminal<'a, Run>,
    ) -> BoxFuture<'a, Result<Vec<SettleEffect>, AppError>> {
        Box::pin(async move {
            let Some(run) = &meta.run else {
                return Ok(Vec::new());
            };
            let deployment = terminal.deployment.ok_or(AppError::Internal(
                "a streamed run settled without a deployment",
            ))?;
            let thread = terminal
                .resp
                .thread_id
                .as_deref()
                .ok_or(AppError::Internal(
                    "a streamed run does not name its thread",
                ))?;
            let reference = ProviderJobRef::nested(thread, &terminal.resp.id);
            let streamed = svc
                .jobs
                .streamed_run(
                    StreamedRunSpec {
                        job: run.job.clone(),
                        internal_id: run.internal_id,
                        owner: run.owner,
                        key: run.key,
                        deployment,
                        group: terminal.group,
                        reference: &reference,
                        metadata: run.metadata(),
                    },
                    &terminal.resp.status,
                )
                .await?;
            Ok(vec![SettleEffect::RecordStreamedRun {
                op: terminal.op,
                run: Box::new(streamed),
            }])
        })
    }

    fn mock_response(
        _: &RunStart,
        _: &str,
        _: &MockControls,
        _: &str,
        _: u64,
    ) -> Result<Run, serde_json::Error> {
        Err(not_mockable())
    }

    fn mock_chunks(
        _: &str,
        _: &MockControls,
        _: &str,
        _: u64,
    ) -> Result<Vec<RunEvent>, serde_json::Error> {
        Err(not_mockable())
    }
}

/// A run is a job at a provider: there is nothing a `mock` control could stand in for.
fn not_mockable() -> serde_json::Error {
    <serde_json::Error as serde::de::Error>::custom("an assistants run cannot be mocked")
}
