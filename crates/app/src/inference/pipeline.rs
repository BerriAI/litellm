//! `CallPipeline`: one non-streaming call in the order of design §4.2 — authenticate, parse and
//! check the controls, light gate, resolve the model, plugins, freeze, bound, admit (concurrently
//! with the affinity read), cache, attempts (retries and fallbacks, `attempt.rs`), post-call
//! plugins, settle, cache write, respond. The streaming variant is plan Task 22.

use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use litellm_domain::admission::end_user::{DEFAULT_SOURCES, RequestIdentities, pick_end_user};
use litellm_domain::admission::models::{
    ModelGroupKind, Resolution, ResolvedModel, names_several_models,
};
use litellm_domain::billing::{ChargePolicy, OperationRole, SettlementContract, Slot, UsageOrigin};
use litellm_domain::controls::rules::{ControlField, ControlRule};
use litellm_domain::controls::{
    ControlError, RequestControls, apply_caching_flag, check_controls, check_root_fields,
    parse_controls,
};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::guardrails::mounts::RequestGuardrails;
use litellm_domain::ids::{AgentId, DeploymentId, EndUserRef, ModelGroupId, RequestId, ResponseId};
use litellm_domain::money::Money;
use litellm_domain::ratelimit::InputTokens;
use litellm_domain::resource::ResourceRef;
use litellm_domain::router::ContinuityDomain;
use litellm_domain::router::fallback::opens_budget_chain;
use litellm_domain::usage::Usage;
use litellm_domain::usage::event::{EventControls, TraceRef};
use litellm_ports::billing::{AdmitEffect, OperationKey};
use litellm_ports::config::{DeploymentRow, GroupSettings, ModelGroupRow};
use litellm_ports::plugin::{CallContextView, RejectDetail, ResponseView};
use litellm_ports::provider::{
    ClientHeaders, DeploymentView, FrozenRequest, Protocol, ProviderId, upstream_model_of,
};
use litellm_ports::telemetry::{
    RequestLabels, RequestOutcome, RoutingEvent, StatusClass, Surface, TenantDims, TokenDirections,
};
use rust_decimal::Decimal;
use serde_json::Value;
use tokio_util::sync::CancellationToken;
use tracing::Instrument;

use super::attached::{AttachedPlan, RequestEdge};
use super::attempt::Produced;
use super::call_scope::CallScope;
use super::continuity::unwrap_request;
use super::controls::{
    CallPolicy, bypass, cache_controls, call_policy, control_context, keyed_controls,
    with_agentic_cli_default,
};
use super::prompt::ExpandedPrompt;
use super::services::PipelineServices;
use super::settle::{Admitted, OwnedPricing, llm_detail, settle_with_retries, tokens_of};
use super::{
    CallEndpoint, CallResponse, Inbound, Prepared, PreparedMeta, ResponseBody, ResponseHeaders,
};
use crate::admission::{AdmissionFailure, AdmissionShape, CallPlan, JobBudget, PlannedOp, Ticket};
use crate::auth::{AuthError, Principal, resolve_requested_model};
use crate::billing::settle_item_mock;
use crate::cache::{CacheDecision, CacheRequest, MissReason};
use crate::catalog::{lookup, prices_capture};
use crate::config::Snapshot;
use crate::error::AppError;
use crate::guardrails::binder::{BindCtx, BoundGuardrails, CallerFacts};
use crate::identity::api_auth::ApiAuthentication;
use crate::platform::error::PlatformError;
use crate::plugins::{PluginBinding, PluginChain, principal_summary};
use crate::resources::ResourceRefSet;
use crate::responses::background::{BackgroundRun, Close, Stop, close_generating};
use crate::router::smart::hook::{
    SmartFailure, SmartRequest, SmartState, SmartTurn, bound_rows, serves,
};
use crate::router::smart::shadow_stage::PendingShadow;
use crate::router::{RoutingControls, group_deployments, group_row};
use litellm_domain::responses::background::is_generating;
use litellm_domain::smart_routing::shadow::Surface as ShadowSurface;
use litellm_ports::billing::EventMeta;

/// Where a call's request comes from: the JSON the client sent, or a request the edge built
/// itself (a multipart upload).
pub(super) enum Source<R> {
    Json(Value),
    Typed(R),
}

/// The request-level fallback lists, resolved to group ids.
#[derive(Debug, Clone, Default)]
pub(super) struct RequestFallbacks {
    pub(super) generic: Vec<ModelGroupId>,
    pub(super) context_window: Vec<ModelGroupId>,
    pub(super) content_policy: Vec<ModelGroupId>,
}

/// Everything step 2 froze for one call.
pub(super) struct Frozen<E: CallEndpoint> {
    pub(super) principal: Arc<Principal>,
    pub(super) request_id: RequestId,
    pub(super) controls: RequestControls,
    pub(super) client_headers: ClientHeaders,
    /// The `User-Agent` the client sent, for tag routing; never forwarded upstream.
    pub(super) user_agent: Option<String>,
    pub(super) policy: CallPolicy,
    pub(super) requested: ResolvedModel,
    pub(super) requested_name: String,
    pub(super) req: E::Req,
    pub(super) body: Value,
    pub(super) frozen: FrozenRequest,
    pub(super) max_output: u64,
    /// The output cap the client asked for (`max_tokens` or its protocol's equivalent); `None` when
    /// the gateway chose `max_output` itself. A client cap is never lowered: a fallback group
    /// whose capacity is below it is skipped (user ruling 2026-12-06, ruling 97).
    pub(super) requested_output: Option<u64>,
    pub(super) input: InputTokens,
    pub(super) price: PriceVersion,
    /// The snapshot the price version and the catalog rows of this call come from.
    pub(super) snapshot: Arc<Snapshot>,
    pub(super) fallbacks: RequestFallbacks,
    pub(super) continuity: Option<ContinuityDomain>,
    pub(super) identities: RequestIdentities,
    pub(super) routing: RoutingControls,
    /// The managed resources the request references; every attempt routes against them.
    pub(super) resources: ResourceRefSet,
    pub(super) dropped: Vec<String>,
    pub(super) bound: UpperBound,
    pub(super) unboundable: Option<Unboundable>,
    /// The attached operations the request triggers (§8.18.8).
    pub(super) attached: AttachedPlan,
    /// The guardrails bound to the request; the ones whose `pre_call` check is an attached
    /// operation run from here once the request is admitted.
    pub(super) guardrails: Arc<BoundGuardrails>,
    /// Set for a call the gateway makes for another request: whose operation it belongs to, the
    /// origin its usage is booked under and whether it is limited to one attempt.
    pub(super) internal: Option<InternalCall>,
    /// The `Capability` controls the request used, for the usage event (§8.4.1.4).
    pub(super) controls_used: Vec<Value>,
    /// What the request asked of the destinations that receive its events, once the policy and the
    /// licence allow it.
    pub(super) event_controls: EventControls,
    pub(super) cancel: CancellationToken,
    pub(super) started: Instant,
    pub(super) deadline: Instant,
    /// When the request reached the gateway, for the usage event's timeline.
    pub(super) received: jiff::Timestamp,
    /// Where the request came from, for what a pre-call operation needs of the caller.
    pub(super) edge: Option<Arc<RequestEdge>>,
    /// The headers the attached operations of the request add to its response.
    pub(super) response_headers: Vec<(String, String)>,
    pub(super) trace: Option<TraceRef>,
    pub(super) streaming: bool,
    /// Whether the client asked for usage in the stream; when it did not, the usage the gateway
    /// asked for is stripped before the chunks reach it (§8.4).
    pub(super) client_usage: bool,
    pub(super) keepalive: Option<Duration>,
    pub(super) chain: Arc<PluginChain>,
    pub(super) view: Arc<CallContextView>,
    /// What a failed call had already been billed for, for the request metrics.
    pub(super) spent: Arc<Mutex<Spent>>,
    /// Set when a routing of this call waited in the group's priority queue (§8.24.8).
    pub(super) prioritized: Arc<std::sync::atomic::AtomicBool>,
    /// The stored-resource state of an endpoint that keeps one (§8.15).
    pub(super) meta: Option<PreparedMeta>,
    /// The embedding of the final question, made by the semantic lookup and used by the store.
    pub(super) semantic: Arc<Mutex<Option<crate::cache::semantic::QueryEmbedding>>>,
    /// Set while the request names a smart router group: the group, the candidates its bound
    /// was taken over, and once step 0 ran, the decision (§8.24.1). `requested` is then the
    /// group the router chose.
    pub(super) smart: Option<SmartState>,
    /// The group the client asked for when a budget on it refused the first admission and its
    /// budget chain serves the call instead (design §8.3, ruling 126); `requested` is then the
    /// budget fallback.
    pub(super) budget_from: Option<ModelGroupId>,
}

impl<E: CallEndpoint> Frozen<E> {
    /// Whether the call may be tried once only: a call the gateway makes for another request, or
    /// an endpoint whose calls start something that cannot be repeated.
    pub(super) fn single_attempt(&self) -> bool {
        E::SINGLE_ATTEMPT || self.internal.is_some_and(|call| call.single_attempt)
    }

    /// The `part_index` the call's own operations are booked under.
    pub(super) fn part(&self) -> u32 {
        self.internal.map_or(0, |call| call.part_index)
    }

    /// The group the client asked for: the router group of a routed call, the group a budget
    /// fallback stands in for, `requested` otherwise (`requested_group` of the usage event).
    pub(super) fn requested_group_id(&self) -> ModelGroupId {
        self.smart
            .as_ref()
            .map_or(self.budget_from.unwrap_or(self.requested.group), |state| {
                state.router.id
            })
    }
}

/// The group a request was routed to: its row, settings, resolution, fallbacks and the controls
/// it used.
type RouteTarget = (
    ModelGroupRow,
    GroupSettings,
    ResolvedModel,
    RequestFallbacks,
    Vec<Value>,
);

/// Tokens and cost of the parts of a fan-out that were billed although the call failed.
#[derive(Default)]
pub(super) struct Spent {
    pub(super) tokens_in: u64,
    pub(super) tokens_out: u64,
    pub(super) cost: Decimal,
    pub(super) extra_tokens: TokenDirections,
}

/// What the request metrics need of a run.
#[derive(Default)]
pub(super) struct Observed {
    pub(super) labels: Option<RequestLabels>,
    /// The tenant dimensions of the caller, merged into `labels` when the request is recorded.
    pub(super) tenant: TenantDims,
    pub(super) upstream: Option<Duration>,
    pub(super) tokens_in: u64,
    pub(super) tokens_out: u64,
    pub(super) cost: Decimal,
    pub(super) extra_tokens: TokenDirections,
    pub(super) spent: Arc<Mutex<Spent>>,
}

pub struct CallPipeline<E: CallEndpoint, A: ApiAuthentication> {
    pub(super) svc: Arc<PipelineServices<A>>,
    pub(super) shape: AdmissionShape,
    marker: PhantomData<fn() -> E>,
}

/// The metric label of a refused control: a known control's own path, `other` for anything the
/// client invented (the label set must stay closed, design §8.9).
fn control_label(error: &ControlError) -> &'static str {
    let name = match error {
        ControlError::Unknown { name, .. }
        | ControlError::Conflict { name }
        | ControlError::Widening { name }
        | ControlError::NotPermitted { name, .. }
        | ControlError::Rejected { name }
        | ControlError::CacheControlForbidden { name }
        | ControlError::TooLarge { name, .. }
        | ControlError::Invalid { name } => name.as_str(),
    };
    let root = name.split('.').next().unwrap_or(name);
    ControlField::from_path(name)
        .or_else(|| ControlField::from_path(root))
        .map_or("other", ControlField::path)
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

/// User ruling 2026-12-06 (ruling 77): an output cap the client asks for (`max_tokens` or its
/// protocol's equivalent) above the most the group's models can produce is refused with 400
/// naming the limit, never lowered to it. A group whose capacity is unknown takes the value as
/// asked.
fn check_requested_output(requested: Option<u64>, capacity: Option<u64>) -> Result<(), AppError> {
    match (requested, capacity) {
        (Some(asked), Some(limit)) if asked > limit => Err(AppError::InvalidRequest {
            reason: format!(
                "the requested output cap of {asked} tokens is above the model's limit of {limit} tokens"
            ),
        }),
        _ => Ok(()),
    }
}

/// Whether a request offers the model tools or functions to call.
fn offers_tools(request: &Value) -> bool {
    ["tools", "functions"].iter().any(|key| {
        request.get(key).is_some_and(|offered| {
            !offered.is_null() && offered.as_array().is_none_or(|list| !list.is_empty())
        })
    })
}

pub(super) fn plugin_error(error: crate::plugins::PluginRejection) -> AppError {
    match error {
        crate::plugins::PluginRejection::Rejected { ref code, .. } if code == "plugin_aborted" => {
            AppError::PluginAborted
        }
        crate::plugins::PluginRejection::Rejected {
            detail: Some(detail),
            ..
        } => match detail {
            RejectDetail::GuardrailBlocked(blocked) => AppError::GuardrailBlocked(blocked),
            RejectDetail::GuardrailUnavailable(unavailable) => AppError::GuardrailUnavailable {
                cause: unavailable.cause,
                retry_after: unavailable.retry_after,
            },
            RejectDetail::PipelineBlocked(blocked) => AppError::GuardrailPipelineBlocked(blocked),
        },
        other => AppError::Plugin(other),
    }
}

/// The tenant dimensions of a call, for the request counters that were configured to carry them
/// (`telemetry.prometheus.tenant_labels`), taken from the authenticated principal only. `key_alias`
/// is the key id and `tag` the first requested tag the key is allowed to use, else its first
/// default tag. `end_user` stays unset: the request's own end-user identity is not authenticated
/// and the resolved one is not part of the principal.
pub(super) fn tenant_dims(principal: &Principal, tags: &[String]) -> TenantDims {
    let admission = &principal.key_admission;
    TenantDims {
        org: Some(principal.org),
        team: Some(principal.team.to_string()),
        key_alias: principal.key.map(|key| key.to_string()),
        user: principal.user.map(|user| user.to_string()),
        end_user: None,
        tag: tags
            .iter()
            .find(|tag| admission.allowed_tags.contains(tag))
            .or_else(|| admission.default_tags.first())
            .cloned(),
    }
}

/// What `freeze` takes of the inbound call: its id, cancellation, client-chosen values, trace, the parent
/// operation of a guardrail sub-call and the request headers.
pub(super) type FreezeOrigin<'a> = (
    RequestId,
    &'a CancellationToken,
    ClientHeaders,
    Option<TraceRef>,
    Option<InternalCall>,
    &'a [(String, String)],
    Option<Arc<RequestEdge>>,
);

/// The `User-Agent` among the request headers.
fn user_agent_of(headers: &[(String, String)]) -> Option<String> {
    headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("user-agent"))
        .map(|(_, value)| value.clone())
}

/// A call the gateway makes for another request (a guardrail, a classifier, an embedding, a
/// judge). It skips authentication only: the gate, admission, hard budgets and rate limits apply
/// as to any call, and its usage is booked under `origin` as a child of `parent`. With
/// `single_attempt` the call is tried once, on the group asked for: no retry and no fallback.
#[derive(Debug, Clone, Copy)]
pub struct InternalCall {
    pub parent: Option<OperationKey>,
    pub origin: UsageOrigin,
    pub single_attempt: bool,
    /// The `part_index` of the call's operations: the round of a tool loop whose rounds share one
    /// request id. Zero for every other call.
    pub part_index: u32,
    /// Whether the guardrails of the request run on the call: the rounds of a tool loop carry the
    /// caller's own guardrails, so every round is checked as the request is. Every other internal
    /// call skips them.
    pub guarded: bool,
    /// Whether the gateway plugins run on the call. Off for every internal call but the turns of a
    /// tool loop that serve a client: a guardrail's own model call must not be rewritten by a
    /// plugin, a sub call is not the client's request, and the rerun a plugin asked for would
    /// meet that plugin. A call that is not internal always runs them.
    pub run_gateway_plugins: bool,
    /// The hard budget of a shadow evaluation leg the call is also admitted against; every other
    /// call has none.
    pub job_budget: Option<JobBudget>,
}

impl InternalCall {
    /// Whether the call is a round after the first of a tool loop (only loop rounds are guarded).
    /// The loop counts once in the request metrics, with its first round; every round's tokens
    /// and cost are counted in the token and spend counters.
    fn later_round(&self) -> bool {
        self.guarded && self.part_index > 0
    }
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    pub fn new(svc: Arc<PipelineServices<A>>) -> CallPipeline<E, A> {
        CallPipeline::with_shape(svc, AdmissionShape::CALL)
    }

    /// A pipeline whose calls are counted as `shape` (a turn of a session whose request and permit
    /// the session holds counts only its tokens).
    pub fn with_shape(svc: Arc<PipelineServices<A>>, shape: AdmissionShape) -> CallPipeline<E, A> {
        CallPipeline {
            svc,
            shape,
            marker: PhantomData,
        }
    }

    /// Runs one non-streaming call (§4.2). A client disconnect (`inbound.cancel`) before the
    /// upstream call starts abandons it; once dispatched, the call is carried to its settlement
    /// whatever the client does (§8.4: the upstream bills the full generation).
    pub async fn run(&self, inbound: Inbound) -> Result<CallResponse<E>, AppError> {
        self.run_source(inbound, None, None).await
    }

    /// [`CallPipeline::run`] for the model call of the stored agent definition `agent`
    /// (§8.23.7.1): the caller authenticates as for any call and pays for it, and its usage events
    /// name `agent` as the target of their agent attribution.
    pub async fn run_for_agent(
        &self,
        inbound: Inbound,
        agent: AgentId,
    ) -> Result<CallResponse<E>, AppError> {
        self.run_source(inbound, None, Some(agent)).await
    }

    /// [`CallPipeline::run`] for a request the edge already holds as a typed value (a multipart
    /// upload, whose bytes have no JSON form). The inbound body carries only the controls.
    pub async fn run_staged(
        &self,
        inbound: Inbound,
        request: E::Req,
    ) -> Result<CallResponse<E>, AppError> {
        self.run_source(inbound, Some(request), None).await
    }

    async fn run_source(
        &self,
        inbound: Inbound,
        staged: Option<E::Req>,
        agent_target: Option<AgentId>,
    ) -> Result<CallResponse<E>, AppError> {
        let started = Instant::now();
        let span = tracing::info_span!("request", request_id = %inbound.request_id);
        let mut seen = Observed::default();
        let result = Box::pin(self.execute(inbound, staged, agent_target, started, &mut seen))
            .instrument(span)
            .await;
        self.record(&seen, &result, started, false);
        result
    }

    /// Counts the call in the request metrics; a later round of a tool loop adds only its tokens
    /// and spend to the loop's request, which its first round counted.
    fn record(
        &self,
        seen: &Observed,
        result: &Result<CallResponse<E>, AppError>,
        started: Instant,
        later_round: bool,
    ) {
        let Some(labels) = &seen.labels else {
            return;
        };
        let labels = RequestLabels {
            tenant: seen.tenant.clone(),
            ..labels.clone()
        };
        if matches!(
            result,
            Ok(CallResponse {
                body: ResponseBody::Stream(_),
                ..
            })
        ) {
            return;
        }
        let status_class = match result {
            Ok(_) => StatusClass::Success,
            Err(AppError::Cancelled) => StatusClass::Cancelled,
            Err(error) if error.is_client_fault() => StatusClass::ClientError,
            Err(_) => StatusClass::ServerError,
        };
        let e2e = started.elapsed();
        let spent = seen.spent.lock().unwrap_or_else(PoisonError::into_inner);
        let outcome = RequestOutcome {
            status_class,
            e2e,
            upstream: seen.upstream,
            ttft: None,
            overhead: e2e.saturating_sub(seen.upstream.unwrap_or_default()),
            tokens_in: seen.tokens_in.saturating_add(spent.tokens_in),
            tokens_out: seen.tokens_out.saturating_add(spent.tokens_out),
            cost: seen.cost.checked_add(spent.cost).unwrap_or(Decimal::MAX),
            extra_tokens: seen.extra_tokens.plus(spent.extra_tokens),
        };
        if later_round {
            self.svc.metrics.loop_round(&labels, &outcome);
        } else {
            self.svc.metrics.request(&labels, &outcome);
        }
    }

    async fn execute(
        &self,
        inbound: Inbound,
        staged: Option<E::Req>,
        agent_target: Option<AgentId>,
        started: Instant,
        seen: &mut Observed,
    ) -> Result<CallResponse<E>, AppError> {
        let svc = &*self.svc;
        let mut principal = svc
            .auth
            .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
            .await?;
        if let Some(agent) = agent_target {
            Arc::make_mut(&mut principal).agent_target = Some(agent);
        }
        Box::pin(self.execute_as(principal, inbound, staged, started, seen, None)).await
    }

    /// A call the gateway makes for a guardrail, as the caller of the request it belongs to and
    /// as a child of that request's operation `parent`. It skips authentication only: the gate,
    /// admission, budgets and rate limits apply as to any call, and the guardrails of the calling
    /// request are not run on it again.
    pub async fn run_internal(
        &self,
        principal: Arc<Principal>,
        inbound: Inbound,
        request: E::Req,
        call: InternalCall,
    ) -> Result<CallResponse<E>, AppError> {
        let started = Instant::now();
        let span = tracing::info_span!("request", request_id = %inbound.request_id);
        let mut seen = Observed::default();
        let result = Box::pin(self.execute_as(
            principal,
            inbound,
            Some(request),
            started,
            &mut seen,
            Some(call),
        ))
        .instrument(span)
        .await;
        self.record(&seen, &result, started, call.later_round());
        result
    }

    async fn execute_as(
        &self,
        principal: Arc<Principal>,
        inbound: Inbound,
        staged: Option<E::Req>,
        started: Instant,
        seen: &mut Observed,
        internal: Option<InternalCall>,
    ) -> Result<CallResponse<E>, AppError> {
        let svc = &*self.svc;
        let (mut body, controls) = self.parse_body(&inbound)?;
        svc.admission.gate(&principal, self.shape).await?;
        let (source, domain, invalid_values) = match staged {
            Some(request) => (Source::Typed(request), None, 0),
            None => {
                let provenance = unwrap_request(&*svc.sealer, principal.team, &mut body);
                (Source::Json(body), provenance.domain, provenance.invalid)
            }
        };
        let (frozen, row) = Box::pin(self.freeze(
            (
                inbound.request_id,
                &inbound.cancel,
                inbound.client_headers(),
                inbound.trace,
                internal,
                inbound.headers.as_slice(),
                Some(Arc::new(RequestEdge {
                    ctx: inbound.ctx.clone(),
                    headers: inbound.headers.clone(),
                })),
            ),
            started,
            principal,
            source,
            controls,
            domain,
        ))
        .await?;
        seen.labels = Some(self.labels(&row, "none"));
        seen.tenant = tenant_dims(&frozen.principal, &frozen.controls.tags);
        seen.spent = Arc::clone(&frozen.spent);
        (0..invalid_values).for_each(|_| {
            svc.metrics
                .routing(&self.labels(&row, "none"), RoutingEvent::ProvenanceInvalid);
        });
        Box::pin(self.serve(frozen, &row, seen)).await
    }

    fn parse_body(&self, inbound: &Inbound) -> Result<(Value, RequestControls), AppError> {
        if E::STRICT_BODY {
            super::media_gate::unique_keys(&inbound.body)
                .map_err(|reason| AppError::InvalidRequest { reason })?;
        }
        let mut body: Value = serde_json::from_slice(&inbound.body)
            .map_err(|_| invalid("the request body is not valid JSON"))?;
        let object = body
            .as_object_mut()
            .ok_or_else(|| invalid("the request body must be a JSON object"))?;
        let litellm = object.remove("litellm");
        let caching = object.remove("caching");
        check_root_fields(object).map_err(|error| self.control_refused(error))?;
        let guardrails = RequestGuardrails::take_from(object)
            .map_err(|_| invalid("the guardrails or policies field of the request is malformed"))?;
        let mut controls = parse_controls(&inbound.headers, litellm.as_ref())
            .map_err(|error| self.control_refused(error))?;
        apply_caching_flag(&mut controls, caching.as_ref())
            .map_err(|error| self.control_refused(error))?;
        controls.guardrails = guardrails;
        Ok((body, controls))
    }

    fn control_refused(&self, error: ControlError) -> AppError {
        self.svc.metrics.control_rejected(control_label(&error));
        AppError::Control(error)
    }

    pub(super) fn labels(&self, row: &ModelGroupRow, provider: &str) -> RequestLabels {
        RequestLabels {
            org: row.owner_org,
            model_group: row.name.clone(),
            provider: provider.to_owned(),
            surface: Surface::Call(E::PROTOCOL),
            tenant: TenantDims::default(),
        }
    }

    /// Steps 2: resolve the model, judge the controls, run the `pre_call` plugins and freeze the
    /// request and its bound (§4.2, §8.4).
    /// Tells the request log that the guardrails of this request are known to be none, which is what
    /// lets it keep the body read before the plugin stage if the request is refused before the guardrails
    /// are bound. The scopes known by now are resolved (the principal's own, the model group when the
    /// name resolves to one); a resolution that fails or finds anything leaves the state unknown, and
    /// the body is then not kept. Only a request whose policy keeps bodies pays for it.
    async fn note_guardrails_free(
        &self,
        principal: &Principal,
        controls: &RequestControls,
        model: &str,
        resolution: &Resolution,
    ) {
        let mut wants = false;
        crate::request_log::RequestLogContext::with_current(|log| wants = log.wants_bodies());
        if !wants {
            return;
        }
        let group = match resolution {
            Resolution::Resolved(resolved) => Some(resolved.group),
            Resolution::Unavailable(group) => Some(*group),
            Resolution::NotFound => None,
        };
        let none = self
            .svc
            .guardrails
            .none_apply(&crate::guardrails::binder::EarlyBindCtx {
                principal,
                group,
                controls,
                model: Some(model),
            })
            .await;
        if none {
            crate::request_log::RequestLogContext::with_current(|log| log.set_guardrails_free());
        }
    }

    pub(super) async fn freeze(
        &self,
        origin: FreezeOrigin<'_>,
        started: Instant,
        principal: Arc<Principal>,
        source: Source<E::Req>,
        controls: RequestControls,
        continuity: Option<ContinuityDomain>,
    ) -> Result<(Frozen<E>, ModelGroupRow), AppError> {
        let svc = &*self.svc;
        let snapshot = svc.snapshot.load();
        let mut expanded = None;
        let mut req: E::Req = match source {
            Source::Json(mut body) => {
                expanded = svc
                    .prompts
                    .expand(&principal, E::PROTOCOL, &mut body)
                    .await?;
                serde_json::from_value(body)
                    .map_err(|_| invalid("the request does not match the endpoint's schema"))?
            }
            Source::Typed(request) => request,
        };
        // A request refused before the plugin stage (an unknown model, a limit, a rule) still has its
        // body kept where the policy of its team keeps bodies of failures; the plugin stage replaces
        // this with the version the guardrails left, and a policy that keeps only masked bodies keeps
        // nothing of this one.
        log_body(|log, body| log.set_early_request(body), &req);
        // A.3.13.1 "`model` 逗号分隔": a list of models is refused before any group resolution,
        // never fanned out and never sent upstream as one name.
        if names_several_models(E::model(&req)) {
            return Err(invalid(
                "`model` must name one model; a comma-separated list of models is refused",
            ));
        }
        // A.3.13.1 `x-litellm-agent-id` (ruling 138): the agent must be one the caller's key and
        // team may call, or the request is 403 before any upstream call.
        if let Some(agent) = controls.headers.agent_id.as_deref() {
            svc.agents.may_call(&principal, agent).await?;
        }
        let resolution = resolve_requested_model(&snapshot, &principal, E::model(&req));
        if origin.4.is_none() {
            let asked = match &resolution {
                Resolution::Resolved(resolved) => Some(resolved.group),
                Resolution::Unavailable(group) => Some(*group),
                Resolution::NotFound => None,
            };
            crate::request_log::RequestLogContext::with_current(|log| {
                log.set_route(E::model(&req), asked, None, None, None);
                log.set_session(
                    controls.session_id.as_deref(),
                    origin.3.map(|t| hex::encode(t.trace_id)).as_deref(),
                );
            });
        }
        self.note_guardrails_free(&principal, &controls, E::model(&req), &resolution)
            .await;
        E::check(&req, &svc.cfg).map_err(|reason| AppError::InvalidRequest { reason })?;
        let requested = match resolution {
            Resolution::Resolved(resolved) => resolved,
            Resolution::Unavailable(group) => return Err(AppError::ModelUnavailable { group }),
            Resolution::NotFound => return Err(AppError::ModelNotFound),
        };
        let row = group_row(&snapshot, &principal, requested.group)
            .cloned()
            .ok_or(AppError::ModelNotFound)?;
        let settings = row
            .settings
            .clone()
            .ok_or(AppError::ModelUnavailable { group: row.id })?;
        if row.kind == ModelGroupKind::SmartRouter && !serves(E::PROTOCOL) {
            return Err(AppError::ModelUnavailable { group: row.id });
        }
        check_wildcard(&snapshot, &principal, &row, &requested)?;
        let (fallbacks, controls_used) =
            self.judge_controls(&snapshot, &principal, &row, &controls)?;
        let controls = with_agentic_cli_default(controls, &settings, origin.5);
        let guardrails = if origin.4.is_some_and(|call| !call.guarded) {
            BoundGuardrails::none()
        } else {
            let ids = identities::<E>(&req, &controls);
            let sources = match principal.key_admission.end_user_sources.as_slice() {
                [] => DEFAULT_SOURCES.as_slice(),
                own => own,
            };
            let end_user = pick_end_user(sources, &ids);
            svc.guardrails
                .bind(&BindCtx {
                    caller: CallerFacts {
                        headers: origin.5,
                        end_user: end_user.as_ref().map(EndUserRef::as_str),
                        email: None,
                        model: Some(E::model(&req)),
                    },
                    request_id: origin.0,
                    principal: &principal,
                    group: &row,
                    controls: &controls,
                    protocol: E::PROTOCOL,
                    stream: E::stream(&req),
                })
                .await?
        };
        crate::request_log::RequestLogContext::with_current(|log| {
            if guardrails.is_bound() {
                log.set_guardrails_bound();
            } else {
                log.set_guardrails_free();
            }
        });
        let scope = CallScope::new(Arc::clone(&principal), origin.0, origin.1.clone());
        let (chain, view) = scope
            .run(self.run_pre_call(
                &principal,
                &row,
                &mut req,
                &controls,
                (
                    &guardrails,
                    origin.4.is_none_or(|call| call.run_gateway_plugins),
                ),
            ))
            .await?;
        let plugin_controls = scope.take_controls();
        let (row, settings, requested, fallbacks, controls_used) = match guardrails
            .route()
            .filter(|decision| decision.group != row.id)
        {
            None => (row, settings, requested, fallbacks, controls_used),
            Some(decision) => {
                let target = self.reroute(&snapshot, &principal, &controls, decision.group)?;
                guardrails.pin(&decision).await;
                target
            }
        };
        let dropped = drop_params(&mut req, &controls)?;
        let Prepared {
            req: prepared,
            meta,
            continuity: replayed,
            needs,
            resources,
        } = E::prepare(svc, &principal, row.id, req).await?;
        req = prepared;
        let continuity = continuity.or(replayed);
        let price = price_version(&snapshot)?;
        // A router group has no deployment of its own: its bound and output cap are taken over
        // the candidate groups the caller may use, never over an empty set (§8.24.1).
        let smart = self.smart_state(&snapshot, &principal, &row, E::max_tokens(&req))?;
        let rows = bound_rows(&snapshot, &principal, row.id, smart.as_ref());
        let requested_output = E::GENERATES.then(|| E::max_tokens(&req)).flatten();
        let max_output = if E::GENERATES {
            let cap = self.output_cap_over(
                &snapshot,
                &principal,
                (row.id, requested.captured.as_deref()),
                E::max_tokens(&req),
                (&rows, smart.as_ref()),
            )?;
            let param = E::output_cap_param(&req);
            E::set_output_cap(&mut req, cap, param);
            cap
        } else {
            0
        };
        let input = self.estimate_input(&req).await;
        let value =
            serde_json::to_value(&req).map_err(|_| AppError::Internal("request encoding"))?;
        // One instant per call: the bound resolves the cost adjustment there, the operation keeps
        // it, and the settlement reads it back (§8.8).
        let priced_at = svc.clock.now();
        let frozen = frozen_request::<E>(&req, &value, input, priced_at);
        let Bound { bound, unboundable } = self.bound_over(
            &snapshot,
            &frozen,
            price,
            &rows,
            requested.captured.as_deref(),
        );
        let event_controls = svc.event_controls.resolve(&principal, &controls);
        let policy = call_policy(&settings, &controls);
        let deadline = started + Duration::from_millis(policy.budget_ms);
        let attached = self
            .freeze_attached(
                &principal,
                requested.group,
                &value,
                (&guardrails, &controls),
                (origin.1, deadline, origin.6.as_deref()),
                (&snapshot, price, max_output, priced_at),
            )
            .await?;
        let frozen = Frozen {
            attached,
            smart,
            budget_from: None,
            guardrails: Arc::new(guardrails),
            internal: origin.4,
            spent: Arc::default(),
            prioritized: Arc::default(),
            meta,
            semantic: Arc::default(),
            client_headers: origin.2,
            user_agent: user_agent_of(origin.5),
            request_id: origin.0,
            identities: identities::<E>(&req, &controls),
            routing: RoutingControls {
                deployment_id: controls.deployment_id,
                needs,
            },
            resources,
            requested_name: row.name.clone(),
            input: InputTokens {
                uncached: input,
                cache_read: 0,
            },
            cancel: origin.1.clone(),
            started,
            received: svc
                .clock
                .now()
                .checked_sub(started.elapsed())
                .unwrap_or_else(|_| svc.clock.now()),
            trace: origin.3,
            edge: origin.6,
            response_headers: Vec::new(),
            streaming: E::stream(&req),
            client_usage: E::requested_usage(&req),
            keepalive: controls.keepalive_seconds,
            principal,
            controls,
            policy,
            requested,
            req,
            body: value,
            frozen,
            max_output,
            requested_output,
            price,
            snapshot: Arc::clone(&snapshot),
            fallbacks,
            continuity,
            dropped,
            bound,
            unboundable,
            controls_used: controls_used
                .into_iter()
                .chain(expanded.iter().map(ExpandedPrompt::control))
                .chain(plugin_controls)
                .collect(),
            event_controls,
            deadline,
            chain: Arc::new(chain),
            view: Arc::new(view),
        };
        Ok((frozen, row))
    }

    /// The group a guardrail's `Route` verdict names, authorized for the caller as if the client
    /// had asked for it, with the controls judged against it again. A target the caller may not
    /// use, or one that is a wildcard group, is one 403 that does not name the target (§8.20.1).
    fn reroute(
        &self,
        snapshot: &Snapshot,
        principal: &Principal,
        controls: &RequestControls,
        target: ModelGroupId,
    ) -> Result<RouteTarget, AppError> {
        let refused = || AppError::Auth(AuthError::Forbidden);
        let row = group_row(snapshot, principal, target)
            .filter(|row| row.kind == ModelGroupKind::Exact)
            .cloned()
            .ok_or_else(refused)?;
        let settings = row.settings.clone().ok_or_else(refused)?;
        let (fallbacks, controls_used) =
            self.judge_controls(snapshot, principal, &row, controls)?;
        let requested = ResolvedModel {
            group: row.id,
            captured: None,
        };
        Ok((row, settings, requested, fallbacks, controls_used))
    }

    /// Judges every set control against the caller and the group (step 1) and resolves the
    /// request's fallback lists to group ids.
    fn judge_controls(
        &self,
        snapshot: &Snapshot,
        principal: &Principal,
        row: &ModelGroupRow,
        controls: &RequestControls,
    ) -> Result<(RequestFallbacks, Vec<Value>), AppError> {
        let svc = &*self.svc;
        let ctx = control_context(
            snapshot,
            principal,
            row,
            svc.capabilities.capabilities(principal),
            svc.cfg.allow_fault_injection,
        )
        .ok_or(AppError::ModelUnavailable { group: row.id })?;
        let used = check_controls(controls, &ctx).map_err(|error| self.control_refused(error))?;
        if controls.logging.redact == Some(true) {
            crate::request_log::RequestLogContext::with_current(|log| log.set_redact_bodies());
        }
        let controls_used = used
            .iter()
            .filter(|control| matches!(control.rule, ControlRule::Capability(_)))
            .map(|control| Value::String(control.field.path().to_owned()))
            .collect();
        let resolve = |names: &[String]| -> Result<Vec<ModelGroupId>, AppError> {
            names
                .iter()
                .map(
                    |name| match resolve_requested_model(snapshot, principal, name) {
                        Resolution::Resolved(resolved) => Ok(resolved.group),
                        Resolution::Unavailable(_) | Resolution::NotFound => {
                            Err(invalid("a fallback names an unknown model"))
                        }
                    },
                )
                .collect()
        };
        let fallbacks = RequestFallbacks {
            generic: resolve(&controls.fallbacks)?,
            context_window: resolve(&controls.context_window_fallbacks)?,
            content_policy: resolve(&controls.content_policy_fallbacks)?,
        };
        Ok((fallbacks, controls_used))
    }

    /// The `pre_call` plugins. A changed request is taken over (its bound is computed after
    /// this step, which is the recomputation E-T18-1 asks for); a changed model would need a new
    /// authorization and is refused.
    pub(super) async fn run_pre_call(
        &self,
        principal: &Principal,
        row: &ModelGroupRow,
        req: &mut E::Req,
        controls: &RequestControls,
        (bound, run_plugins): (&BoundGuardrails, bool),
    ) -> Result<(PluginChain, CallContextView), AppError> {
        // An internal call runs the gateway plugins only when it says so ([`InternalCall`]). The
        // guardrails are bound apart from them (`bound`, from `svc.guardrails`), so they do not
        // depend on this choice.
        let own: &[PluginBinding] = if run_plugins { &self.svc.plugins } else { &[] };
        let bindings: Vec<PluginBinding> = own.iter().chain(&bound.bindings).cloned().collect();
        if E::stream(req)
            && bindings.iter().any(|binding| {
                binding.requires_full_response && !bound.buffers_response_for(binding.plugin.id())
            })
        {
            return Err(invalid(
                "a configured plugin needs the complete response, which a stream does not have",
            ));
        }
        let chain = PluginChain::new(bindings.clone(), false)
            .map_err(|_| AppError::Internal("plugin chain"))?;
        let mut view = CallContextView {
            principal: principal_summary(principal),
            group: row.name.clone(),
            model: E::model(req).to_owned(),
            tags: controls.tags.clone(),
            request: serde_json::to_value(&*req)
                .map_err(|_| AppError::Internal("request encoding"))?,
        };
        if E::stream(req) && bound.buffers_any_response() && offers_tools(&view.request) {
            return Err(invalid(
                "a streamed request cannot offer tools while a post_call policy pipeline checks the response, because the pipeline cannot inspect tool calls",
            ));
        }
        let before = view.request.clone();
        chain.pre_call(&mut view).await.map_err(plugin_error)?;
        if view.request != before {
            let changed: E::Req = serde_json::from_value(view.request.clone())
                .map_err(|_| invalid("a plugin produced a request the endpoint cannot serve"))?;
            if E::model(&changed) != E::model(req) {
                return Err(AppError::Plugin(
                    crate::plugins::PluginRejection::RequiresReauthorization {
                        plugin_id: bindings
                            .iter()
                            .map(|binding| binding.plugin.id())
                            .collect::<Vec<_>>()
                            .join(","),
                    },
                ));
            }
            *req = changed;
        }
        log_body(|log, body| log.set_bodies(Some(body), None), &view.request);
        Ok((chain, view))
    }

    /// The input tokens of the request, counted with the configured public tokenizer (an upper
    /// bound for any deployment's own count); the request's byte length without one.
    pub(super) async fn estimate_input(&self, req: &E::Req) -> u64 {
        self.count_text(E::estimate_text(req)).await
    }

    /// The tokens of `text` under the configured public tokenizer, its byte length without one.
    pub(super) async fn count_text(&self, text: String) -> u64 {
        self.count_each(vec![text])
            .await
            .first()
            .copied()
            .unwrap_or_default()
    }

    /// The tokens of each of `texts`, counted on one blocking thread; a text that cannot be
    /// counted counts its byte length.
    pub(super) async fn count_each(&self, texts: Vec<String>) -> Vec<u64> {
        count_texts(&self.svc, texts).await
    }

    /// The largest bound over the group's deployments (the router picks one later). A
    /// deployment that cannot be bounded makes the group unboundable (§8.4.2.3): a deployment
    /// without a price refuses the call under every scope, so the router can never pick it on a
    /// zero reservation (user ruling 2026-12-06), and any other refusal is refused by a hard-budget
    /// scope while the call proceeds on a zero bound under the others. The refusal that holds under
    /// every scope wins over one that does not, whatever the order of the deployments.
    pub(super) fn bound_over(
        &self,
        snapshot: &Snapshot,
        frozen: &FrozenRequest,
        price: PriceVersion,
        rows: &[DeploymentRow],
        captured: Option<&str>,
    ) -> Bound {
        let mut bounds = Vec::with_capacity(rows.len());
        let mut refusal: Option<Unboundable> = None;
        for row in rows {
            match self.bound_of(snapshot, frozen, price, row, captured) {
                Ok(bound) => bounds.push(bound),
                Err(reason) => refusal = Some(Unboundable::stricter(refusal, reason)),
            }
        }
        let unbounded = |reason: Unboundable| Bound {
            bound: zero_bound(price),
            unboundable: Some(reason),
        };
        if let Some(reason) = refusal {
            return unbounded(reason);
        }
        match bounds.into_iter().max_by(|a, b| a.amount.cmp(&b.amount)) {
            Some(bound) => Bound {
                bound,
                unboundable: None,
            },
            None => unbounded(Unboundable {
                unit: "requests",
                reason: "no_deployment",
            }),
        }
    }

    /// The bound of one call to exactly `row`.
    pub(super) fn bound_of(
        &self,
        snapshot: &Snapshot,
        frozen: &FrozenRequest,
        price: PriceVersion,
        row: &DeploymentRow,
        captured: Option<&str>,
    ) -> Result<UpperBound, Unboundable> {
        if let Some(own) = E::own_bound(snapshot, frozen, row, price, frozen.priced_at) {
            return own;
        }
        let unregistered = Unboundable {
            unit: "requests",
            reason: "unregistered_provider",
        };
        let ports = self
            .svc
            .providers
            .get(&ProviderId(row.provider.clone()))
            .ok_or(unregistered)?;
        let base = deployment_url(row).ok_or(unregistered)?;
        let view = DeploymentView {
            row,
            captured_model: captured,
            base_url: &base,
            provider_params: &row.params.provider,
            flags: None,
        };
        ports.bound.bound(&view, frozen, &price)
    }
}

/// The tokens of each of `texts` under the configured public tokenizer, counted on one blocking
/// thread; a text that cannot be counted counts its byte length.
pub(super) async fn count_texts<A: ApiAuthentication>(
    svc: &PipelineServices<A>,
    texts: Vec<String>,
) -> Vec<u64> {
    let lengths: Vec<u64> = texts
        .iter()
        .map(|text| u64::try_from(text.len()).unwrap_or(u64::MAX))
        .collect();
    let Some(tokenizer) = svc.tokenizers.get(svc.cfg.estimate_tokenizer) else {
        return lengths;
    };
    let tokenizer = Arc::clone(tokenizer);
    let counted = tokio::task::spawn_blocking(move || {
        texts
            .iter()
            .map(|text| tokenizer.count(text).ok())
            .collect::<Vec<_>>()
    })
    .await;
    match counted {
        Ok(counts) => counts
            .into_iter()
            .zip(lengths)
            .map(|(count, length)| count.unwrap_or(length))
            .collect(),
        Err(_) => lengths,
    }
}

/// The URL a call to `row` is made against: the base URL, or the Service URL of a K8s endpoint.
pub(crate) fn deployment_url(row: &DeploymentRow) -> Option<url::Url> {
    match &row.endpoint {
        litellm_domain::router::policy::Endpoint::Url { base_url } => Some(base_url.clone()),
        litellm_domain::router::policy::Endpoint::K8sService(service) => service.service_url().ok(),
    }
}

/// A call's upper bound; `unboundable` says why it is only a placeholder (admission refuses the
/// call under any hard budget of its scopes, tags and end user included, §8.4.2.3).
pub(super) struct Bound {
    pub(super) bound: UpperBound,
    pub(super) unboundable: Option<Unboundable>,
}

pub(crate) fn zero_bound(price: PriceVersion) -> UpperBound {
    UpperBound {
        amount: Money::ZERO,
        units: BTreeMap::new(),
        price_version: price,
    }
}

/// The price version the call is priced under: the snapshot's active catalog and its newest
/// price-override revision.
pub(crate) fn price_version(snapshot: &Snapshot) -> Result<PriceVersion, AppError> {
    let catalog = snapshot
        .global
        .active_catalog
        .as_ref()
        .ok_or(AppError::Admission(AdmissionFailure::NotReady))?;
    Ok(PriceVersion {
        catalog: catalog.id,
        overrides: OverridesRevision(snapshot.global.overrides_revision),
    })
}

/// A wildcard group serves a model only when the catalog prices it on one of the group's
/// deployments (§8.4.2.2); an unpriced model is not found (user ruling 2026-12-06 removed
/// `allow_unpriced`).
pub(crate) fn check_wildcard(
    snapshot: &Snapshot,
    p: &Principal,
    row: &ModelGroupRow,
    resolved: &ResolvedModel,
) -> Result<(), AppError> {
    let Some(captured) = resolved.captured.as_deref() else {
        return Ok(());
    };
    let priced = group_deployments(snapshot, p, row.id)
        .iter()
        .any(|deployment| {
            prices_capture(
                snapshot.catalog_for(deployment.owner_org),
                deployment,
                captured,
            )
        });
    if priced {
        Ok(())
    } else {
        Err(AppError::ModelNotFound)
    }
}

/// The largest output the group's models can produce when the catalog knows all of them.
pub(super) fn context_capacity(
    snapshot: &Snapshot,
    rows: &[DeploymentRow],
    captured: Option<&str>,
) -> Option<u64> {
    let catalog = snapshot.catalog.as_deref()?;
    rows.iter()
        .map(|row| {
            lookup(catalog, &row.provider, &upstream_model_of(row, captured))
                .and_then(|entry| entry.capabilities.max_output_tokens)
        })
        .try_fold(0u64, |max, capacity| capacity.map(|c| max.max(c)))
        .filter(|max| *max > 0)
}

/// The largest output the models of `group` can produce for `principal` (its deployments the
/// caller may be routed to), when the catalog knows all of them: the one capacity a client's
/// output cap is held to on fallbacks and smart-router tiers (user ruling 97, coordinator
/// ruling 100).
pub(crate) fn group_output_capacity(
    snapshot: &Snapshot,
    principal: &Principal,
    group: ModelGroupId,
    captured: Option<&str>,
) -> Option<u64> {
    context_capacity(
        snapshot,
        &group_deployments(snapshot, principal, group),
        captured,
    )
}

/// Whether `target`'s models can produce the output cap the client asked for; a call without one,
/// or a group whose capacity is unknown, is covered.
pub(super) fn covers_requested_output<E: CallEndpoint>(
    f: &Frozen<E>,
    target: &ResolvedModel,
) -> bool {
    f.requested_output.is_none_or(|asked| {
        group_output_capacity(
            &f.snapshot,
            &f.principal,
            target.group,
            target.captured.as_deref(),
        )
        .is_none_or(|capacity| capacity >= asked)
    })
}

/// Makes the admitted budget fallback `target` the call's requested group, with the bound it was
/// admitted at and its output cap; the request is re-encoded only when the cap changed.
fn retarget<E: CallEndpoint>(
    f: &mut Frozen<E>,
    target: ResolvedModel,
    (bound, unboundable): (UpperBound, Option<Unboundable>),
    cap: u64,
) -> Result<(), AppError> {
    if E::GENERATES && cap != f.max_output {
        let param = E::output_cap_param(&f.req);
        E::set_output_cap(&mut f.req, cap, param);
        f.body =
            serde_json::to_value(&f.req).map_err(|_| AppError::Internal("request encoding"))?;
        f.frozen = frozen_request::<E>(&f.req, &f.body, f.input.uncached, f.frozen.priced_at);
    }
    f.max_output = cap;
    f.requested = target;
    f.bound = bound;
    f.unboundable = unboundable;
    Ok(())
}

/// Removes the parameters the client asked to drop (`litellm.drop`, a `GroupOpt` control) from
/// the request; the names that were present are reported in `x-litellm-dropped-params`.
fn drop_params<R: serde::Serialize + serde::de::DeserializeOwned>(
    req: &mut R,
    controls: &RequestControls,
) -> Result<Vec<String>, AppError> {
    if controls.drop.is_empty() {
        return Ok(Vec::new());
    }
    let mut value =
        serde_json::to_value(&*req).map_err(|_| AppError::Internal("request encoding"))?;
    let removed: Vec<String> = value
        .as_object_mut()
        .map(|object| {
            controls
                .drop
                .iter()
                .filter(|name| object.remove(name.as_str()).is_some())
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    *req = serde_json::from_value(value)
        .map_err(|_| invalid("the request cannot drop that parameter"))?;
    Ok(removed)
}

fn identities<E: CallEndpoint>(req: &E::Req, controls: &RequestControls) -> RequestIdentities {
    RequestIdentities {
        header: controls.end_user.clone(),
        ..E::identities(req)
    }
}

/// The request as the cost bound reads it: input tokens, images and tool schemas counted from
/// the request body.
pub(super) fn frozen_request<E: CallEndpoint>(
    req: &E::Req,
    value: &Value,
    input: u64,
    priced_at: jiff::Timestamp,
) -> FrozenRequest {
    let images = count_images(value);
    FrozenRequest {
        body: E::frozen_body(req),
        raw: bytes::Bytes::from(serde_json::to_vec(value).unwrap_or_default()),
        input_tokens: Some(input),
        n: E::n(req),
        has_images: images > 0,
        image_count: images,
        tool_schema_bytes: value
            .get("tools")
            .and_then(|tools| serde_json::to_vec(tools).ok())
            .map_or(0, |bytes| u64::try_from(bytes.len()).unwrap_or(u64::MAX)),
        streaming: E::stream(req),
        priced_at,
    }
}

fn count_images(value: &Value) -> u32 {
    match value {
        Value::Array(items) => items.iter().map(count_images).sum(),
        Value::Object(map) => {
            let is_image = matches!(
                map.get("type").and_then(Value::as_str),
                Some("image_url" | "image" | "input_image")
            );
            u32::from(is_image) + map.values().map(count_images).sum::<u32>()
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => 0,
    }
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// Steps 3–10 of a frozen call.
    async fn serve(
        &self,
        f: Frozen<E>,
        row: &ModelGroupRow,
        seen: &mut Observed,
    ) -> Result<CallResponse<E>, AppError> {
        let svc = &*self.svc;
        let first = OperationKey {
            request_id: f.request_id,
            attempt_index: 0,
            part_index: f.part(),
            slot: Slot::PRIMARY,
        };
        let plan = self.plan(
            &f,
            f.requested.group,
            None,
            None,
            first,
            (f.bound.clone(), f.unboundable),
        );
        let plan = self.with_parts(&f, &f.requested, None, plan).await?;
        let plan = self.with_attached(&f, plan, 0);
        let excluded = BTreeSet::new();
        let route_request = self.route_request(&f, &f.requested, &excluded);
        let (ticket, affinity) = tokio::join!(
            self.admit_plan(&f, plan)
                .instrument(tracing::info_span!("admission")),
            svc.router.affinity_lookup(&route_request)
        );
        let (f, ticket, affinity, budget_row) = match ticket {
            Ok(ticket) => (f, ticket, affinity, None),
            Err(refusal) => {
                let (f, ticket, target) = Box::pin(self.budget_fallback(f, refusal)).await?;
                let route_request = self.route_request(&f, &f.requested, &excluded);
                let affinity = svc.router.affinity_lookup(&route_request).await;
                (f, ticket, affinity, Some(target))
            }
        };
        let row = budget_row.as_ref().unwrap_or(row);
        let (f, ticket) = self.run_pre_phase(f, ticket).await?;
        if f.smart.is_none() {
            let pending = self.shadow_pending(&f, None);
            let served = self.serve_admitted(f, row, ticket, affinity, seen).await;
            self.stage_shadow(pending, &row.name, &served);
            return served;
        }
        // ⓪ (§8.24.1): the router group was admitted at the bound over its candidates, and the
        // ticket now carries the call to the group the strategy chose; the difference between
        // the bound and the target's actual is released when the call settles.
        match Box::pin(self.route_smart(f, row)).await {
            Ok((f, target, affinity)) => {
                let turn = self.smart_turn(&f, &target);
                let pending = self.shadow_pending(
                    &f,
                    f.smart.as_ref().and_then(|state| state.decision.as_ref()),
                );
                let served = self
                    .serve_admitted(f, &target, ticket, affinity, seen)
                    .await;
                if let Some(turn) = turn {
                    self.observe_smart(turn, &served);
                }
                self.stage_shadow(pending, &target.name, &served);
                served
            }
            Err(error) => {
                svc.admission.abandon(ticket).await;
                Err(error)
            }
        }
    }

    /// The answer to a refused first admission (design §8.3 `budget_fallbacks`, ruling 126). A
    /// refusal by a budget on the requested group itself opens the group's budget chain: nothing
    /// of the request was written (the refused admission rolled back and compensated its
    /// counters) and nothing was dispatched, so the original is provably unbilled. Each target is
    /// authorized for the caller again, skipped when it cannot produce the client's output cap
    /// (ruling 97), and admitted on its own bound; one whose own budget refuses too is passed
    /// over, any other refusal (a missing price, a limit) is the answer. Without a target that
    /// admits, the original refusal stands. The admitted target becomes the requested group.
    async fn budget_fallback(
        &self,
        mut f: Frozen<E>,
        refusal: AdmissionFailure,
    ) -> Result<(Frozen<E>, Ticket, ModelGroupRow), AppError> {
        let opens = matches!(
            &refusal,
            AdmissionFailure::BudgetExceeded { scope }
                if opens_budget_chain(scope, f.requested.group)
        );
        if !opens
            || f.smart.is_some()
            || f.controls.disable_fallbacks == Some(true)
            || f.single_attempt()
        {
            return Err(refusal.into());
        }
        let first = OperationKey {
            request_id: f.request_id,
            attempt_index: 0,
            part_index: f.part(),
            slot: Slot::PRIMARY,
        };
        let targets = self.svc.router.budget_fallback_targets(
            &f.principal,
            f.requested.group,
            f.requested.captured.as_deref(),
        );
        for target in targets {
            if !covers_requested_output(&f, &target) {
                tracing::info!(target = %target.group, "budget fallback below the client output cap skipped");
                continue;
            }
            let Some(row) = group_row(&f.snapshot, &f.principal, target.group).cloned() else {
                continue;
            };
            let rows = group_deployments(&f.snapshot, &f.principal, target.group);
            let Bound { bound, unboundable } = self.bound_over(
                &f.snapshot,
                &f.frozen,
                f.price,
                &rows,
                target.captured.as_deref(),
            );
            let cap = self.output_cap_for(&f, &target)?;
            let mut plan = self.plan(
                &f,
                target.group,
                None,
                None,
                first,
                (bound.clone(), unboundable),
            );
            plan.max_output = cap;
            let plan = self.with_parts(&f, &target, None, plan).await?;
            let plan = self.with_attached(&f, plan, 0);
            let admitted = self.admit_plan(&f, plan).await;
            match admitted {
                Ok(ticket) => {
                    let from = f.requested.group;
                    if let Err(error) = retarget(&mut f, target, (bound, unboundable), cap) {
                        self.svc.admission.abandon(ticket).await;
                        return Err(error);
                    }
                    f.budget_from = Some(from);
                    tracing::info!(event = "budget_fallback", from = %from, to = %row.id);
                    return Ok((f, ticket, row));
                }
                Err(AdmissionFailure::BudgetExceeded { scope }) => {
                    tracing::info!(target = %target.group, %scope, "budget fallback over budget too");
                }
                Err(other) => return Err(other.into()),
            }
        }
        Err(refusal.into())
    }

    /// Steps 5b to 10 of a call whose operations are admitted and whose pre-call operations ran.
    async fn serve_admitted(
        &self,
        f: Frozen<E>,
        row: &ModelGroupRow,
        ticket: Ticket,
        affinity: Option<DeploymentId>,
        seen: &mut Observed,
    ) -> Result<CallResponse<E>, AppError> {
        if f.meta
            .as_ref()
            .is_some_and(|meta| meta.background.is_some())
        {
            return Box::pin(self.serve_background(f, row, ticket, affinity)).await;
        }
        if f.streaming {
            if let Some(mock) = f.controls.mock.clone() {
                return Box::pin(self.serve_mock_stream(f, row, ticket, mock, seen)).await;
            }
            return Box::pin(self.serve_upstream(f, row, ticket, affinity, seen)).await;
        }
        if let Some(mock) = f.controls.mock.clone() {
            return Box::pin(self.serve_mock(f, row, ticket, mock, seen)).await;
        }
        match Box::pin(self.serve_cached(&f, row, ticket, seen)).await? {
            Cached::Served(response) => Ok(response),
            Cached::Miss(ticket) => {
                Box::pin(self.serve_upstream(f, row, ticket, affinity, seen)).await
            }
        }
    }

    /// Admits `plan` as the pipeline's call: against the hard budget of a shadow evaluation leg as
    /// well when the call belongs to one, so the leg is never taken past its limit.
    pub(super) fn admit_plan<'a>(
        &'a self,
        f: &'a Frozen<E>,
        plan: CallPlan,
    ) -> futures_util::future::BoxFuture<'a, Result<Ticket, AdmissionFailure>> {
        let admission = &self.svc.admission;
        match f
            .internal
            .as_ref()
            .and_then(|call| call.job_budget.as_ref())
        {
            Some(job) => admission.admit_job(&f.principal, self.shape, plan, job),
            None => admission.admit(&f.principal, self.shape, plan),
        }
    }

    /// The `CallPlan` of one attempt on `group` against `deployment` (`None` before routing).
    pub(super) fn plan(
        &self,
        f: &Frozen<E>,
        group: ModelGroupId,
        deployment: Option<&DeploymentRow>,
        captured: Option<&str>,
        key: OperationKey,
        (bound, unboundable): (UpperBound, Option<Unboundable>),
    ) -> CallPlan {
        CallPlan {
            admit_effects: f
                .meta
                .iter()
                .flat_map(|meta| E::admit_effects(meta, key.attempt_index))
                .chain((f.event_controls != EventControls::default()).then(|| {
                    AdmitEffect::StoreEventControls {
                        controls: f.event_controls.clone(),
                    }
                }))
                .collect(),
            served_group: group,
            deployment: deployment.map(|d| d.id),
            provider: deployment.map(|d| d.provider.clone()),
            captured_model: deployment.and(captured).map(str::to_owned),
            tags: f.controls.tags.clone(),
            requested_class: f.controls.priority.clone(),
            end_user: f.identities.clone(),
            input: f.input,
            max_output: f.max_output,
            unboundable,
            n: E::n(&f.req),
            ops: vec![PlannedOp {
                key,
                role: OperationRole::Primary,
                parent: f.internal.and_then(|call| call.parent),
                origin: f.internal.map_or(UsageOrigin::User, |call| call.origin),
                resource: ResourceRef::ModelGroup(group),
                contract: SettlementContract::Metered,
                charge: charge_of(deployment),
                bound,
                priced_at: f.frozen.priced_at,
            }],
        }
    }

    /// The cache's view of the request (E-T19-1): the typed controls, the bypass predicate and
    /// the plugin influence are filled here, since the cache cannot derive them.
    pub(super) fn cache_request<'a>(
        &self,
        f: &'a Frozen<E>,
        keyed: &'a crate::cache::KeyedControls,
        influence: &'a BTreeMap<String, String>,
        row: &ModelGroupRow,
    ) -> CacheRequest<'a> {
        CacheRequest {
            protocol: E::PROTOCOL,
            group: f.requested.group,
            captured: f.requested.captured.as_deref(),
            routing_version: row.version,
            plugin_policy_version: self.svc.cfg.plugin_policy_version,
            normalized: &f.body,
            controls: keyed,
            plugin_influence: influence,
            bypass: bypass(&f.controls),
        }
    }

    pub(super) fn keyed(&self, f: &Frozen<E>) -> crate::cache::KeyedControls {
        let fallbacks = [
            ("fallbacks", &f.fallbacks.generic),
            ("context_window_fallbacks", &f.fallbacks.context_window),
            ("content_policy_fallbacks", &f.fallbacks.content_policy),
        ]
        .into_iter()
        .filter(|(_, groups)| !groups.is_empty())
        .map(|(name, groups)| (name.to_owned(), groups.clone()))
        .collect();
        crate::cache::KeyedControls {
            router_group: f.smart.as_ref().map(|state| state.router.id),
            ..keyed_controls(&f.controls, fallbacks)
        }
    }

    /// The value of the request attributes a plugin may shape its result with (`user`,
    /// `metadata`), by plugin id: part of the cache key, since a plugin cannot declare which it
    /// reads (§8.5).
    pub(super) fn plugin_influence(&self, f: &Frozen<E>) -> BTreeMap<String, String> {
        let shaping = serde_json::json!({
            "user": f.body.get("user"),
            "metadata": f.body.get("metadata"),
        })
        .to_string();
        self.svc
            .plugins
            .iter()
            .map(|binding| (binding.plugin.id().to_owned(), shaping.clone()))
            .collect()
    }
}

/// The session a call belongs to: the one its controls name, else the one its metadata does.
fn smart_session<E: CallEndpoint>(f: &Frozen<E>) -> Option<String> {
    f.controls.session_id.clone().or_else(|| {
        f.body
            .pointer("/metadata/session_id")
            .and_then(Value::as_str)
            .map(str::to_owned)
    })
}

/// What a refused step 0 is to the client: an unusable router is an unavailable group, a router
/// with no target the caller may use is one 403 that names no target.
fn smart_refusal(failure: SmartFailure, router: ModelGroupId) -> AppError {
    match failure {
        SmartFailure::Unavailable => AppError::ModelUnavailable { group: router },
        SmartFailure::TargetForbidden => {
            AppError::Platform(PlatformError::SmartRouteTargetForbidden)
        }
    }
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// The router state of a call that names a smart router group: its candidates, over which
    /// the bound is taken. `None` for any other group.
    pub(super) fn smart_state(
        &self,
        snapshot: &Snapshot,
        principal: &Principal,
        row: &ModelGroupRow,
        max_tokens: Option<u64>,
    ) -> Result<Option<SmartState>, AppError> {
        if row.kind != ModelGroupKind::SmartRouter {
            return Ok(None);
        }
        let mut candidates = self
            .svc
            .smart
            .candidates(snapshot, principal, row)
            .map_err(|failure| smart_refusal(failure, row.id))?;
        // User ruling 97, coordinator ruling 100: with a client output cap, only the candidates
        // whose models can produce it are eligible (the strategy itself picks among them through
        // `SmartCtx::resolve`); none eligible is a 400 naming the largest limit.
        if let Some(asked) = max_tokens {
            let capacity_of =
                |group: ModelGroupId| group_output_capacity(snapshot, principal, group, None);
            let largest = candidates.iter().filter_map(|c| capacity_of(*c)).max();
            candidates.retain(|candidate| capacity_of(*candidate).is_none_or(|cap| cap >= asked));
            if candidates.is_empty() {
                check_requested_output(Some(asked), largest)?;
            }
        }
        Ok(Some(SmartState {
            router: row.clone(),
            candidates,
            max_tokens,
            decision: None,
            caller_parameters: None,
        }))
    }

    /// What a call routed by a router that learns leaves for it, taken before the call runs because
    /// the call consumes its request. `None` for a call no router learns from.
    fn smart_turn(&self, f: &Frozen<E>, served: &ModelGroupRow) -> Option<SmartTurn> {
        let state = f.smart.as_ref()?;
        let decision = state.decision.clone()?;
        if !self.svc.smart.learns(decision.router_type) {
            return None;
        }
        Some(SmartTurn {
            principal: Arc::clone(&f.principal),
            router: state.router.clone(),
            decision,
            served_group: served.name.clone(),
            session_id: smart_session(f),
            body: f.body.clone(),
            response: None,
            status: 200,
            request_id: f.request_id,
            protocol: E::PROTOCOL,
            started_at: jiff::Timestamp::now(),
            served_deployment: None,
            caller_parameters: state.caller_parameters.clone(),
        })
    }

    /// Hands a finished call to its router to learn from, on a task of its own. A call that failed
    /// at the upstream teaches with the status it failed with; a call the client left, a refusal of
    /// the gateway and a stream whose text is not kept teach no more than they carry.
    fn observe_smart(&self, mut turn: SmartTurn, served: &Result<CallResponse<E>, AppError>) {
        match served {
            Ok(CallResponse {
                status,
                headers,
                body: ResponseBody::Complete(response),
            }) => {
                turn.status = *status;
                turn.served_deployment = headers.deployment;
                turn.response = serde_json::to_value(response).ok();
            }
            Ok(CallResponse {
                status, headers, ..
            }) => {
                turn.status = *status;
                turn.served_deployment = headers.deployment;
            }
            Err(AppError::Upstream(error)) => turn.status = error.status.unwrap_or(502),
            Err(_) => return,
        }
        let smart = Arc::clone(&self.svc.smart);
        self.svc
            .tasks
            .spawn(async move { smart.observe(turn).await });
    }

    /// What a call of a shadowed target keeps for its replay (§8.24.7), taken before the call runs
    /// because the call consumes its request. `None` for a call of the gateway itself (a replay is
    /// never replayed), one no active leg targets and an endpoint the evaluation does not sample.
    fn shadow_pending(
        &self,
        f: &Frozen<E>,
        decision: Option<&litellm_domain::smart_routing::decision::RoutingDecision>,
    ) -> Option<PendingShadow> {
        if f.internal.is_some() || !self.svc.shadow.wants(&f.principal) {
            return None;
        }
        let surface = match E::PROTOCOL {
            Protocol::Chat => ShadowSurface::Chat,
            Protocol::Messages => ShadowSurface::Messages,
            Protocol::Responses => ShadowSurface::Responses,
            _ => return None,
        };
        let chat = (!f.streaming).then(|| self.shadow_chat(f)).flatten();
        Some(PendingShadow {
            principal: Arc::clone(&f.principal),
            request_id: f.request_id,
            controls: f.event_controls.clone(),
            surface,
            chat,
            requested_model: f.requested_name.clone(),
            router: decision.map(|decision| decision.router_group_id),
            tier: decision.and_then(|decision| decision.tier.clone()),
            classifier_cost: decision
                .and_then(|decision| decision.classifier_cost)
                .map(|cost| cost.amount()),
        })
    }

    /// The request as a chat request: the body itself for the chat endpoint, the bridge's chat
    /// form for the others; `None` when it has none.
    fn shadow_chat(&self, f: &Frozen<E>) -> Option<Value> {
        if E::PROTOCOL == Protocol::Chat {
            return Some(f.body.clone());
        }
        let cx = crate::bridge::BridgeCx {
            target_model: &f.requested_name,
            target_model_caps: crate::bridge::ModelCaps::default(),
            same_provider_family: false,
            unsupported: litellm_domain::router::policy::UnsupportedPolicy::default(),
            catalog_max_output: None,
            effort_table: &self.svc.effort,
        };
        let (chat, _) = E::to_chat(&f.req, &cx)?.ok()?;
        serde_json::to_value(chat).ok()
    }

    /// Stages the finished call of a shadowed target on a task of its own. A call that failed has
    /// no reply and no settled usage, so nothing is staged for it.
    fn stage_shadow(
        &self,
        pending: Option<PendingShadow>,
        served_model: &str,
        served: &Result<CallResponse<E>, AppError>,
    ) {
        let Some(pending) = pending else {
            return;
        };
        let response = match served {
            Ok(CallResponse {
                body: ResponseBody::Complete(response),
                ..
            }) => serde_json::to_value(response).ok(),
            Ok(_) => None,
            Err(_) => return,
        };
        let turn = pending.into_turn(served_model, response.as_ref());
        let shadow = Arc::clone(&self.svc.shadow);
        self.svc
            .tasks
            .spawn(async move { shadow.stage(turn).await });
    }

    /// The output cap the admission bound of the call is taken at: the group's own cap, and for a
    /// router group the largest cap over its candidates. A candidate that refuses the request is
    /// skipped, because the router may not choose it; a capacity the catalog does not know stays
    /// unknown for that candidate, so the bound is never lower than the candidate's.
    fn output_cap_over(
        &self,
        snapshot: &Snapshot,
        principal: &Principal,
        (group, captured): (ModelGroupId, Option<&str>),
        max_tokens: Option<u64>,
        (rows, smart): (&[DeploymentRow], Option<&SmartState>),
    ) -> Result<u64, AppError> {
        let admission = &self.svc.admission;
        let Some(state) = smart else {
            let capacity = context_capacity(snapshot, rows, captured);
            check_requested_output(max_tokens, capacity)?;
            return Ok(admission.max_output(principal, group, max_tokens, capacity)?);
        };
        let mut largest: Option<u64> = None;
        let mut refusal = None;
        // A tier may set an output cap above the caller's (a tier's own `max_tokens`, or the tier model's
        // cap when the caller sent none): the router's bound is taken at the largest one, so the call it
        // serves never settles past what was reserved.
        let allowance =
            self.svc
                .smart
                .output_allowance(snapshot, principal, &state.router, max_tokens);
        for candidate in &state.candidates {
            let own = group_deployments(snapshot, principal, *candidate);
            let capacity = context_capacity(snapshot, &own, None);
            let raised = allowance.and_then(|allowed| {
                let asked = max_tokens.map_or(allowed, |caller| caller.max(allowed));
                admission
                    .max_output(principal, *candidate, Some(asked), capacity)
                    .ok()
            });
            match admission
                .max_output(principal, *candidate, max_tokens, capacity)
                .map(|cap| cap.max(raised.unwrap_or(0)))
            {
                Ok(cap) => largest = Some(largest.map_or(cap, |best| best.max(cap))),
                Err(error) => refusal = refusal.or(Some(error)),
            }
        }
        match (largest, refusal) {
            (Some(cap), _) => Ok(cap),
            (None, Some(error)) => Err(error.into()),
            (None, None) => Err(smart_refusal(SmartFailure::TargetForbidden, group)),
        }
    }

    /// ⓪ (§8.24.1): the strategy names the group that serves the call, and the call is carried on
    /// as if the client had asked for that group by name. The target is authorized again here
    /// (⓪-c), its controls are judged against it, the tier's parameter overrides are laid over the
    /// request and the output cap is taken again at the target's own limits. The ticket admitted
    /// at the router's bound is kept; `requested_group` of the usage event stays the router group.
    async fn route_smart(
        &self,
        mut f: Frozen<E>,
        router: &ModelGroupRow,
    ) -> Result<(Frozen<E>, ModelGroupRow, Option<DeploymentId>), AppError> {
        let svc = &*self.svc;
        let Some(mut state) = f.smart.clone() else {
            return Err(AppError::Internal("a call without a router was routed"));
        };
        let session = smart_session(&f);
        let routed = svc
            .smart
            .route(SmartRequest {
                snapshot: &f.snapshot,
                principal: &f.principal,
                router,
                protocol: E::PROTOCOL,
                caller_max_tokens: state.max_tokens,
                body: &f.body,
                tags: &f.controls.tags,
                session_id: session.as_deref(),
                headers: f
                    .edge
                    .as_ref()
                    .map_or(&[][..], |edge| edge.headers.as_slice()),
                request_id: f.request_id,
                cancel: &f.cancel,
                deadline: f.deadline,
                dry_run: false,
            })
            .await;
        let outcome = match routed {
            Ok(outcome) => outcome,
            Err(SmartFailure::TargetForbidden) => self
                .router_fallback(&f, router)
                .ok_or_else(|| smart_refusal(SmartFailure::TargetForbidden, router.id))?,
            Err(failure) => return Err(smart_refusal(failure, router.id)),
        };
        let (row, _, requested, fallbacks, controls_used) = self.smart_target(
            &f.snapshot,
            &f.principal,
            &f.controls,
            outcome.target.clone(),
        )?;
        // An invariant (user ruling 97, coordinator ruling 100): the strategy and the router's
        // fallback only pick tiers that can produce the client's output cap, so this never refuses;
        // if it did, the call is refused with 400 naming the limit rather than served lower.
        if !covers_requested_output(&f, &requested) {
            tracing::error!(
                event = "smart_tier_below_client_output_cap",
                group = %requested.group
            );
            check_requested_output(
                f.requested_output,
                group_output_capacity(
                    &f.snapshot,
                    &f.principal,
                    requested.group,
                    requested.captured.as_deref(),
                ),
            )?;
        }
        if E::PROTOCOL == Protocol::Messages && svc.smart.learns(outcome.decision.router_type) {
            state.caller_parameters = f.body.as_object().and_then(|body| {
                litellm_domain::smart_routing::baseline::capture_parameters(body, true)
            });
        }
        let mut value = match &outcome.rewritten_body {
            Some(rewritten) => rewritten.clone(),
            None => {
                serde_json::to_value(&f.req).map_err(|_| AppError::Internal("request encoding"))?
            }
        };
        crate::router::smart::params::overlay(&mut value, &outcome.params, E::PROTOCOL);
        let mut req: E::Req = serde_json::from_value(value)
            .map_err(|_| invalid("the router's tier parameters do not fit the request"))?;
        if outcome.rewritten_body.is_some() {
            // The reservation was taken for the request as it came in; a rewrite may only make it
            // smaller, so the bound stays an upper bound and the settlement is the actual usage.
            let rewritten_input = self.estimate_input(&req).await;
            if rewritten_input > f.input.uncached {
                tracing::error!(
                    event = "smart_rewrite_over_reservation",
                    rewritten_input,
                    reserved = f.input.uncached,
                );
                return Err(AppError::Internal(
                    "the router's rewritten request is larger than the reserved bound",
                ));
            }
            f.input.uncached = rewritten_input;
        }
        let max_output = if E::GENERATES {
            let rows = group_deployments(&f.snapshot, &f.principal, requested.group);
            let cap = svc.admission.max_output(
                &f.principal,
                requested.group,
                // A tier's own cap may raise the client's, never lower it (ruling 97).
                match (outcome.params.max_tokens.map(u64::from), state.max_tokens) {
                    (Some(tier), Some(client)) => Some(tier.max(client)),
                    (tier, client) => tier.or(client),
                },
                context_capacity(&f.snapshot, &rows, requested.captured.as_deref()),
            )?;
            if cap > f.max_output {
                tracing::error!(
                    event = "smart_output_cap_over_reservation",
                    cap,
                    reserved = f.max_output,
                );
                return Err(AppError::Internal(
                    "the router's output cap is above the reserved bound",
                ));
            }
            let param = E::output_cap_param(&req);
            E::set_output_cap(&mut req, cap, param);
            cap
        } else {
            0
        };
        let value =
            serde_json::to_value(&req).map_err(|_| AppError::Internal("request encoding"))?;
        f.frozen = frozen_request::<E>(&req, &value, f.input.uncached, f.frozen.priced_at);
        f.req = req;
        f.body = value;
        f.max_output = max_output;
        f.requested = requested;
        f.fallbacks = fallbacks;
        for control in controls_used {
            if !f.controls_used.contains(&control) {
                f.controls_used.push(control);
            }
        }
        f.response_headers.extend(outcome.response_headers);
        svc.service_metrics.smart_route(
            outcome.decision.router_type.name(),
            outcome.decision.cause.name(),
        );
        state.decision = Some(outcome.decision);
        f.smart = Some(state);
        let excluded = BTreeSet::new();
        let route_request = self.route_request(&f, &f.requested, &excluded);
        let affinity = svc.router.affinity_lookup(&route_request).await;
        Ok((f, row, affinity))
    }

    /// The target ⓪ chose, as a group the caller may use: not a router group, its settings load,
    /// a wildcard group prices the model, and the request's controls are judged against it. The
    /// client never learns which target was refused.
    fn smart_target(
        &self,
        snapshot: &Snapshot,
        principal: &Principal,
        controls: &RequestControls,
        target: ResolvedModel,
    ) -> Result<RouteTarget, AppError> {
        let refused = || smart_refusal(SmartFailure::TargetForbidden, target.group);
        let row = group_row(snapshot, principal, target.group)
            .filter(|row| row.kind != ModelGroupKind::SmartRouter)
            .cloned()
            .ok_or_else(refused)?;
        let settings = row.settings.clone().ok_or_else(refused)?;
        check_wildcard(snapshot, principal, &row, &target).map_err(|_| refused())?;
        // The routing hints were judged against the router group that reads them (step 0); the
        // target group never opted in to them and does not read them.
        let mut judged = controls.clone();
        judged.headers.min_quality_tier = None;
        judged.headers.adaptive_router_model = None;
        let (fallbacks, controls_used) = self.judge_controls(snapshot, principal, &row, &judged)?;
        Ok((row, settings, target, fallbacks, controls_used))
    }

    /// The router group's own fallback, used when no tier of the profile is available to the
    /// caller (§8.24.1): the first group of its fallback list that is not a router group.
    fn router_fallback(
        &self,
        f: &Frozen<E>,
        router: &ModelGroupRow,
    ) -> Option<crate::router::smart::hook::SmartOutcome> {
        let profile = crate::router::smart::hook::profile_of(&f.snapshot, router)?;
        let target = self
            .svc
            .router
            .fallback_targets(
                &f.principal,
                router.id,
                litellm_domain::router::UpstreamErrorClass::Server,
                None,
                &[],
            )
            .into_iter()
            .find(|target| {
                group_row(&f.snapshot, &f.principal, target.group)
                    .is_some_and(|row| row.kind != ModelGroupKind::SmartRouter)
                    && covers_requested_output(f, target)
            })?;
        Some(crate::router::smart::hook::SmartOutcome {
            target,
            decision: litellm_domain::smart_routing::decision::RoutingDecision {
                router_group_id: router.id,
                router_type: profile.kind,
                profile_version: profile.version,
                cause: litellm_domain::smart_routing::decision::Cause::DefaultFallback,
                tier: None,
                classifier_model: None,
                classifier_cost: None,
                savings_baseline_model: None,
                savings_baseline_deployment_id: None,
                classifier_failure: None,
            },
            params: litellm_domain::smart_routing::tiers::TierParams::default(),
            affinity_ttl: None,
            response_headers: Vec::new(),
            rewritten_body: None,
        })
    }
}

/// Whether a miss came from a lookup that ran, as opposed to one the request or the group skipped.
fn cache_lookup_ran(reason: MissReason) -> bool {
    !matches!(
        reason,
        MissReason::Bypass | MissReason::NoCache | MissReason::NotEnabled
    )
}

/// The outcome of the cache step.
enum Cached<E: CallEndpoint> {
    Served(CallResponse<E>),
    Miss(Ticket),
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// Step 5b: the exact cache. A hit settles the reserved operation at zero (`cache_hit_settle`)
    /// and answers without an upstream call.
    async fn serve_cached(
        &self,
        f: &Frozen<E>,
        row: &ModelGroupRow,
        mut ticket: Ticket,
        seen: &mut Observed,
    ) -> Result<Cached<E>, AppError> {
        let svc = &*self.svc;
        let keyed = self.keyed(f);
        let influence = self.plugin_influence(f);
        let request = self.cache_request(f, &keyed, &influence, row);
        let controls = cache_controls(&f.controls);
        let mut decision = svc.cache.lookup(&f.principal, request, &controls).await;
        if let CacheDecision::Miss(reason) = decision
            && cache_lookup_ran(reason)
            && f.internal.is_none()
        {
            decision = self.semantic_lookup(f, request, &controls, reason).await;
        }
        let (entry, served_group, provider) = match decision {
            CacheDecision::Hit {
                entry,
                served_group,
                provider,
                ..
            } => (entry, served_group, provider),
            CacheDecision::Miss(reason) => {
                if cache_lookup_ran(reason) {
                    svc.metrics.cache(&self.labels(row, "none"), false);
                }
                return Ok(Cached::Miss(ticket));
            }
        };
        let labels = self.labels(row, &provider);
        svc.metrics.cache(&labels, true);
        let response: E::Resp = match serde_json::from_value(entry.body.clone()) {
            Ok(response) => response,
            Err(_) => return Ok(Cached::Miss(ticket)),
        };
        let dispatched = self.dispatch_attempt(f, &mut ticket, &[], 0).await;
        let response = match dispatched {
            Ok(()) => self.after_upstream(f, response, &mut ticket, 0).await,
            Err(failure) => Err(failure.into()),
        };
        let response = match response {
            Ok(response) => response,
            Err(error) => {
                svc.admission.abandon(ticket).await;
                return Err(error);
            }
        };
        let produced = Admitted::of(&ticket, &first_key(f)).map(|admitted| Produced {
            op: admitted.op,
            deployment: Some(entry.provenance.deployment),
            usage: &entry.usage,
        });
        let response = match produced {
            Ok(produced) => self.seal(f, response, None, &mut ticket, produced).await,
            Err(error) => Err(error),
        };
        let response = match response {
            Ok(response) => response,
            Err(error) => {
                svc.admission.abandon(ticket).await;
                return Err(error);
            }
        };
        let item = match Self::cache_hit_item(f, &ticket, &entry, &provider) {
            Ok(item) => item,
            Err(error) => {
                svc.admission.abandon(ticket).await;
                return Err(error);
            }
        };
        let mut headers = self.headers(f, served_group, None, false, &ticket, row);
        headers.response_cost = self.total_cost(f, &ticket, (Some(Money::ZERO), 0));
        let tokens = tokens_of(&entry.usage);
        settle_with_retries(
            &*svc.admission,
            svc.cfg.settle_retries,
            ticket,
            vec![item],
            tokens,
        )
        .await?;
        self.note_session(f, served_group, &row.name, Decimal::ZERO);
        seen.tokens_in = entry.usage.input_uncached;
        seen.tokens_out = entry.usage.output_text;
        seen.labels = Some(labels);
        Ok(Cached::Served(CallResponse {
            status: 200,
            headers,
            body: ResponseBody::Complete(response),
        }))
    }

    /// The semantic layer after an exact miss (§8.5): the question is embedded as a child of this
    /// request, so the embedding is admitted and billed like any other call. A call the gateway
    /// makes for another request never uses the layer. A miss keeps the exact cache's reason.
    async fn semantic_lookup(
        &self,
        f: &Frozen<E>,
        request: CacheRequest<'_>,
        controls: &crate::cache::CacheControls,
        exact: MissReason,
    ) -> CacheDecision {
        let runner = crate::subcall::SubCallRunner::new(Arc::clone(&self.svc));
        let parent = crate::subcall::SubCallParent {
            principal: Arc::clone(&f.principal),
            request_id: Some(f.request_id),
            origin: UsageOrigin::System,
            cancel: f.cancel.clone(),
            deadline: f.deadline,
        };
        let found = self
            .svc
            .semantic
            .lookup(
                &f.principal,
                request,
                controls,
                crate::cache::semantic::Embed {
                    embedder: &runner,
                    parent: &parent,
                },
            )
            .await;
        *f.semantic.lock().unwrap_or_else(PoisonError::into_inner) = found.embedded;
        match found.decision {
            hit @ CacheDecision::Hit { .. } => hit,
            CacheDecision::Miss(_) => CacheDecision::Miss(exact),
        }
    }

    /// A mock response (A.3.13.6): no upstream call, the reserved operation settles at zero.
    async fn serve_mock(
        &self,
        f: Frozen<E>,
        row: &ModelGroupRow,
        mut ticket: Ticket,
        mock: litellm_domain::controls::MockControls,
        seen: &mut Observed,
    ) -> Result<CallResponse<E>, AppError> {
        let svc = &*self.svc;
        let (deployment, id, created) = match self.mock_target(&f) {
            Ok(target) => target,
            Err(error) => {
                svc.admission.abandon(ticket).await;
                return Err(error);
            }
        };
        let response = E::mock_response(&f.req, E::model(&f.req), &mock, &id, created)
            .map_err(|_| AppError::Internal("mock response"))?;
        let dispatched = self.dispatch_attempt(&f, &mut ticket, &[], 0).await;
        let response = match dispatched {
            Ok(()) => self.after_upstream(&f, response, &mut ticket, 0).await,
            Err(failure) => Err(failure.into()),
        };
        let response = match response {
            Ok(response) => response,
            Err(error) => {
                svc.admission.abandon(ticket).await;
                return Err(error);
            }
        };
        let none = Usage::default();
        let produced = Admitted::of(&ticket, &first_key(&f)).map(|admitted| Produced {
            op: admitted.op,
            deployment: Some(deployment.id),
            usage: &none,
        });
        let response = match produced {
            Ok(produced) => self.seal(&f, response, None, &mut ticket, produced).await,
            Err(error) => Err(error),
        };
        let response = match response {
            Ok(response) => response,
            Err(error) => {
                svc.admission.abandon(ticket).await;
                return Err(error);
            }
        };
        let item = match Self::mock_item(&f, &ticket, &deployment) {
            Ok(item) => item,
            Err(error) => {
                svc.admission.abandon(ticket).await;
                return Err(error);
            }
        };
        let headers = self.headers(
            &f,
            f.requested.group,
            Some(deployment.id),
            false,
            &ticket,
            row,
        );
        settle_with_retries(
            &*svc.admission,
            svc.cfg.settle_retries,
            ticket,
            vec![item],
            0,
        )
        .await?;
        self.note_session(&f, f.requested.group, &row.name, Decimal::ZERO);
        seen.labels = Some(self.labels(row, &deployment.provider));
        Ok(CallResponse {
            status: 200,
            headers,
            body: ResponseBody::Complete(response),
        })
    }

    /// What a mock is served as: the deployment its usage event names, the response id and the
    /// creation time. A `timeout` mock fails as an upstream timeout would.
    pub(super) fn mock_target(
        &self,
        f: &Frozen<E>,
    ) -> Result<(DeploymentRow, String, u64), AppError> {
        let svc = &*self.svc;
        if let Some(error) = super::controls::mock_timeout(&f.controls) {
            return Err(AppError::Upstream(error));
        }
        let deployment = svc
            .router
            .any_deployment(&f.principal, f.requested.group)
            .ok_or(AppError::Routing(
                crate::router::RouterError::NoAuthorizedCandidate,
            ))?;
        let created = u64::try_from(svc.clock.now().as_second()).unwrap_or(0);
        let id = format!("chatcmpl-mock-{}", svc.ids.ulid());
        Ok((deployment, id, created))
    }

    /// Step 7: the checks of the `during_call` plugins, then the `post_call` plugins on the
    /// complete response.
    pub(super) async fn after_upstream(
        &self,
        f: &Frozen<E>,
        response: E::Resp,
        ticket: &mut Ticket,
        attempt: u16,
    ) -> Result<E::Resp, AppError> {
        let checked = if f.chain.is_empty() {
            Ok(response)
        } else {
            let checked = self.check_response(f, response).await;
            self.record_plugin_settlements(f, ticket, attempt);
            checked
        };
        // What a guardrail let through is what the log may keep; a refused response is never kept.
        if let Ok(response) = &checked {
            log_body(|log, body| log.set_bodies(None, Some(body)), response);
        }
        checked
    }

    async fn check_response(&self, f: &Frozen<E>, response: E::Resp) -> Result<E::Resp, AppError> {
        f.chain.await_during().await.map_err(plugin_error)?;
        let body =
            serde_json::to_value(&response).map_err(|_| AppError::Internal("response encoding"))?;
        let scope = CallScope::new(Arc::clone(&f.principal), f.request_id, f.cancel.clone());
        let out = scope
            .run(
                f.chain
                    .post_call(&f.view, ResponseView { status: 200, body }),
            )
            .await
            .map_err(plugin_error)?;
        serde_json::from_value(out.body)
            .map_err(|_| AppError::Internal("a plugin produced an invalid response"))
    }

    /// Adds a served call to its session's summary (§8.26.3): the served group's name, or the
    /// requested one's when the served group is not in the snapshot.
    pub(super) fn note_session(
        &self,
        f: &Frozen<E>,
        served: ModelGroupId,
        requested_name: &str,
        cost: Decimal,
    ) {
        let snapshot = self.svc.snapshot.load();
        let name = group_row(&snapshot, &f.principal, served)
            .map_or(requested_name, |row| row.name.as_str());
        self.svc
            .sessions
            .note(&f.principal, f.controls.session_id.as_deref(), name, cost);
    }

    /// The headers of a response (§4.3).
    pub(super) fn headers(
        &self,
        f: &Frozen<E>,
        served: ModelGroupId,
        deployment: Option<DeploymentId>,
        fallback: bool,
        ticket: &Ticket,
        requested_row: &ModelGroupRow,
    ) -> ResponseHeaders {
        let snapshot = self.svc.snapshot.load();
        let model_group = group_row(&snapshot, &f.principal, served)
            .map_or_else(|| requested_row.name.clone(), |row| row.name.clone());
        ResponseHeaders {
            request_id: f.request_id,
            model_group,
            deployment,
            fallback,
            dropped_params: f.dropped.clone(),
            prioritized: f.prioritized.load(std::sync::atomic::Ordering::Relaxed),
            policies: f.guardrails.policies.clone(),
            response_cost: Some(Money::ZERO),
            ratelimit: ticket.headers().clone(),
            extra: f.response_headers.clone(),
        }
    }
}

pub(super) fn first_key<E: CallEndpoint>(f: &Frozen<E>) -> OperationKey {
    OperationKey {
        request_id: f.request_id,
        attempt_index: 0,
        part_index: f.part(),
        slot: Slot::PRIMARY,
    }
}

pub(super) fn event_at(ticket: &Ticket, key: &OperationKey) -> Result<jiff::Timestamp, AppError> {
    ticket
        .operations()
        .iter()
        .find(|op| op.key == *key)
        .map(|op| op.event_at)
        .ok_or(AppError::Internal("the operation was not admitted"))
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// The zero-cost settlement of a cache hit on the call's reserved operation.
    fn cache_hit_item(
        f: &Frozen<E>,
        ticket: &Ticket,
        entry: &crate::cache::CachedResponse,
        provider: &str,
    ) -> Result<litellm_ports::billing::SettleItem, AppError> {
        let key = first_key(f);
        let pricing = OwnedPricing::new(None, event_at(ticket, &key)?, f.price);
        let op = ticket.operation(&key).ok_or(AppError::Internal(
            "the cache-hit operation was not admitted",
        ))?;
        entry
            .settle_item(op, provider, &pricing.view())
            .map_err(|_| AppError::Internal("the cache hit cannot be settled"))
    }

    /// The zero-cost settlement of a mock response on the call's reserved operation.
    fn mock_item(
        f: &Frozen<E>,
        ticket: &Ticket,
        deployment: &DeploymentRow,
    ) -> Result<litellm_ports::billing::SettleItem, AppError> {
        let key = first_key(f);
        let pricing = OwnedPricing::new(None, event_at(ticket, &key)?, f.price);
        let op = ticket
            .operation(&key)
            .ok_or(AppError::Internal("the mock operation was not admitted"))?;
        let detail = llm_detail(
            f.requested_group_id(),
            f.requested.group,
            deployment.id,
            &deployment.provider,
            f.requested.captured.as_deref(),
            Usage::default(),
        );
        let mut item = settle_item_mock(op, detail, &pricing.view())
            .map_err(|_| AppError::Internal("the mock cannot be settled"))?;
        item.meta = Self::mock_meta(f, deployment, f.requested.group);
        Ok(item)
    }

    /// The usage-event columns of a mock (A.3.13.6): no credential, attempt 0 on any deployment.
    pub(super) fn mock_meta(
        f: &Frozen<E>,
        deployment: &DeploymentRow,
        served: ModelGroupId,
    ) -> EventMeta {
        EventMeta {
            mock: true,
            controls_used: f.controls_used.clone(),
            credential_source: None,
            routing_decision: Some(super::attempt::routing_decision_json(
                f,
                served,
                deployment.id,
                (0, false),
            )),
            trace: f.trace,
            timeline: None,
            error: None,
            payload: None,
            agent: f.principal.agent_attribution(),
        }
    }
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// A request that runs in the background (§8.18.4.1), admitted with its `queued` row: the
    /// client is answered with the queued resource at once, and a task of this instance carries
    /// the call, whatever the client does, to a settlement.
    pub(super) async fn serve_background(
        &self,
        f: Frozen<E>,
        row: &ModelGroupRow,
        ticket: Ticket,
        affinity: Option<DeploymentId>,
    ) -> Result<CallResponse<E>, AppError> {
        let queued = f.meta.as_ref().and_then(|meta| E::queued(&f.req, meta));
        let run = f.meta.as_ref().and_then(|meta| meta.background.clone());
        let (Some(queued), Some(run)) = (queued, run) else {
            self.svc.admission.abandon(ticket).await;
            return Err(AppError::Internal("a background call has no run"));
        };
        let headers = self.headers(&f, f.requested.group, None, false, &ticket, row);
        let pipeline = CallPipeline::<E, A>::new(Arc::clone(&self.svc));
        let row = row.clone();
        self.svc.tasks.spawn(
            async move { pipeline.run_background(f, row, ticket, affinity, run).await }
                .instrument(tracing::Span::current()),
        );
        Ok(CallResponse {
            status: 200,
            headers,
            body: ResponseBody::Complete(queued),
        })
    }

    /// Steps 6 to 9 of a background call as a stream (the client is not waiting for it): the
    /// events are recorded as they come, and a call that ends without a settled resource ends the
    /// row by what stopped it.
    async fn run_background(
        &self,
        mut f: Frozen<E>,
        row: ModelGroupRow,
        ticket: Ticket,
        affinity: Option<DeploymentId>,
        run: BackgroundRun,
    ) {
        let svc = &*self.svc;
        let (id, team) = (run.queued.id, run.queued.team);
        let request_id = f.request_id;
        f.cancel = run.registration.execution().token();
        f.keepalive = None;
        let recorder = svc.responses.recorder(team, id);
        let mut seen = Observed::default();
        let served = match f.controls.mock.clone() {
            Some(mock) => {
                self.serve_mock_stream(f, &row, ticket, mock, &mut seen)
                    .await
            }
            None => {
                self.serve_upstream(f, &row, ticket, affinity, &mut seen)
                    .await
            }
        };
        let failure = match served {
            Ok(CallResponse {
                body: ResponseBody::Stream(frames),
                ..
            }) => {
                recorder.record(frames).await;
                None
            }
            Ok(_) => Some(Close::Failed {
                code: "gateway_error".to_owned(),
                message: "the background call produced no stream".to_owned(),
            }),
            Err(error) => {
                tracing::error!(
                    event = "background_call_failed",
                    response = %id,
                    request = %request_id,
                    %error
                );
                Some(failed_close(&error))
            }
        };
        self.end_unsettled(id, run.registration.execution().stop(), failure)
            .await;
    }

    /// Ends the row of a background call that is still generating after its execution stopped: by
    /// the stop that ended it, otherwise by the failure the call ended with.
    async fn end_unsettled(&self, id: ResponseId, stop: Option<Stop>, failure: Option<Close>) {
        let responses = &self.svc.responses;
        let row = match responses.store.get(&id).await {
            Ok(Some(row)) if is_generating(row.status) => row,
            Ok(_) => return,
            Err(error) => {
                tracing::error!(event = "background_end_unreadable", response = %id, %error);
                return;
            }
        };
        let how = stop
            .map(Close::Stopped)
            .or(failure)
            .unwrap_or(Close::Failed {
                code: "gateway_error".to_owned(),
                message: "the background call ended without a response".to_owned(),
            });
        if let Err(error) =
            close_generating(&*responses.store, &row, how, responses.cfg.background.page).await
        {
            tracing::error!(event = "background_end_failed", response = %id, %error);
        }
    }
}

/// How a background call that failed before it could settle a response ends its row.
fn failed_close(error: &AppError) -> Close {
    let code = match error {
        AppError::Upstream(_) => "upstream_error",
        AppError::Admission(_) | AppError::Routing(_) => "gateway_unavailable",
        _ => "gateway_error",
    };
    Close::Failed {
        code: code.to_owned(),
        message: error.client_message(),
    }
}

/// Hands the request log the body as the guardrail stage left it (masked when a guardrail masked
/// it), only when the request's retention policy keeps bodies: nothing is serialized otherwise.
fn log_body(
    set: impl FnOnce(&crate::request_log::RequestLogContext, bytes::Bytes),
    body: &impl serde::Serialize,
) {
    crate::request_log::RequestLogContext::with_current(|log| {
        if !log.wants_bodies() {
            return;
        }
        match serde_json::to_vec(body) {
            Ok(bytes) => set(log, bytes::Bytes::from(bytes)),
            Err(error) => tracing::warn!(event = "request_log_body_not_encoded", %error),
        }
    });
}

/// How calls served by any of `deployments` are charged, the one decision of §8.23.20: when every
/// deployment a call may be served by is covered by a subscription account, the call settles as
/// `MeteredOnly` (the amount is recorded but never reaches a budget account or billed spend). A
/// call whose deployment is not known, or may be an uncovered one, is billable.
pub(crate) fn charge_of_group(deployments: &[DeploymentRow]) -> ChargePolicy {
    if !deployments.is_empty() && deployments.iter().all(|d| d.subscription_account.is_some()) {
        ChargePolicy::MeteredOnly
    } else {
        ChargePolicy::Billable
    }
}

/// How a call served by `deployment` is charged (`None` before a deployment is chosen).
pub(crate) fn charge_of(deployment: Option<&DeploymentRow>) -> ChargePolicy {
    deployment.map_or(ChargePolicy::Billable, |d| {
        charge_of_group(std::slice::from_ref(d))
    })
}
