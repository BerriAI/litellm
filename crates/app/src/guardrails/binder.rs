//! Per-request guardrail binding (§8.20.3, D8): resolves the frozen set for the request, builds
//! one plugin per mounted instance and hands the pipeline the bindings to append to its static
//! plugins. A `Route` verdict is not a plugin outcome: the pipeline asks [`BoundGuardrails::route`]
//! after `pre_call`, re-authorizes the target and recomputes the bound, and
//! [`BoundGuardrails::pin`] records a sticky session's target for the requests that follow.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::controls::RequestControls;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::block::{GuardrailBlocked, GuardrailRef};
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::{
    DriverFailure, FailurePolicy, GuardrailUnavailable, OnFail,
};
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, RequestFacts, ScanScope, TextPath, TextRef, is_credential_name,
};
use litellm_domain::guardrails::mounts::{
    FrozenGuardrailSet, MountSource, RequestGuardrailFields, ResolveOptions, TeamGuardrailFlags,
};
use litellm_domain::guardrails::price_override;
use litellm_domain::guardrails::stream::StreamPolicy;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_domain::ids::{GuardrailId, ModelGroupId, OrgId, RequestId};
use litellm_domain::integrations::IntegrationScope;
use litellm_ports::config::{GuardrailConfigRow, ModelGroupRow};
use litellm_ports::guardrail::{
    GuardrailVerdict, MAX_TOKEN_CHARS, Metering, ModelCallError, ModelCallReply, ModelCallRequest,
    ModelCaller, PiiVault, PolicyFacts, ResolveCtx, ResolvedGuardrail, RoutePins,
};
use litellm_ports::plugin::Plugin;
use litellm_ports::provider::Protocol;
use serde_json::{Map, Value};
use url::Url;

use super::plugin::{GuardrailPlugin, GuardrailPluginSpec, GuardrailReport};
use super::resolver::{
    AppliedPolicy, Disclosure, GuardrailBindError, GuardrailResolver, ResolveRequest, ResolveStage,
    ResolvedGuardrails,
};
use super::retrieval::{Retrieval, RetrievalBackend};
use super::runner::{GuardrailInstance, GuardrailRunner, RequestModels, RunCtx};
use super::stream::{
    AbortCause, StageSpec, StreamAbort, StreamGuard, StreamGuardConfig, StreamLimits,
    StreamRecording,
};
use super::verdicts::{VerdictRecorder, VerdictSink};
use crate::auth::Principal;
use crate::error::AppError;
use crate::plugins::{PluginBinding, PluginMode, principal_summary};
use crate::policy::pipeline::{PipelineExecutor, PipelinePlugin};
use crate::session::{TranscriptionCheck, TranscriptionCx};
use tokio_util::sync::CancellationToken;

/// What the inference pipeline knows of the caller that a guardrail may be given, once the
/// instance declares the class and the organization consented to it ([`Disclosure`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct CallerFacts<'a> {
    pub headers: &'a [(String, String)],
    pub end_user: Option<&'a str>,
    pub email: Option<&'a str>,
    /// The model name the client asked for.
    pub model: Option<&'a str>,
}

/// What the binder needs of one request. The guardrail fields of the body are in
/// `controls.guardrails`.
/// What is known of a request before its model group is settled.
pub struct EarlyBindCtx<'a> {
    pub principal: &'a Principal,
    pub group: Option<ModelGroupId>,
    pub controls: &'a RequestControls,
    /// The model name the client asked for.
    pub model: Option<&'a str>,
}

pub struct BindCtx<'a> {
    pub caller: CallerFacts<'a>,
    pub request_id: RequestId,
    pub principal: &'a Principal,
    pub group: &'a ModelGroupRow,
    pub controls: &'a RequestControls,
    pub protocol: Protocol,
    pub stream: bool,
}

/// The target of a `Route` verdict. `sticky` asks for the session to be pinned to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteDecision {
    pub group: ModelGroupId,
    pub sticky: bool,
}

struct SessionPin {
    pins: Arc<dyn RoutePins>,
    org: OrgId,
    session: String,
    ttl: Duration,
}

struct Bound {
    plugin: Arc<GuardrailPlugin>,
    sticky: bool,
    /// Set when the guardrail costs money: its `pre_call` check is an attached operation run
    /// after admission, its `during_call` and `post_call` checks settle as attached operations.
    metering: Option<Metering>,
    /// How the guardrail checks the response of a stream; `None` when it does not.
    stream: Option<StreamPolicy>,
    /// The guardrail masks into the request's vault: its response is restored, not checked.
    restores: bool,
}

/// A guardrail that costs money, with how it is metered.
pub struct MeteredGuardrail<'a> {
    pub plugin: &'a Arc<GuardrailPlugin>,
    pub metering: &'a Metering,
}

pub struct BoundGuardrails {
    pub bindings: Vec<PluginBinding>,
    pub set: FrozenGuardrailSet,
    /// The policies that apply to the request, in application order.
    pub policies: Vec<AppliedPolicy>,
    plugins: Vec<Bound>,
    pinned: Option<ModelGroupId>,
    session: Option<SessionPin>,
    stream: Mutex<Option<StreamGuard>>,
    /// The ids of the `post_call` pipelines the stream guard runs over the buffered response.
    buffered: BTreeSet<String>,
    recorder: Option<VerdictRecorder>,
}

/// The sources a bound guardrail was mounted from.
fn mount_sources(bound: &Bound) -> Vec<MountSource> {
    bound
        .plugin
        .set()
        .members()
        .iter()
        .flat_map(|member| member.sources.iter().copied())
        .collect()
}

fn closed() -> AppError {
    AppError::GuardrailUnavailable {
        cause: GuardrailUnavailable {
            cause: DriverFailure::ForcedClosed,
        },
        retry_after: None,
    }
}

impl Drop for BoundGuardrails {
    fn drop(&mut self) {
        if let Some(recorder) = &self.recorder {
            recorder.spawn(self.verdicts());
        }
    }
}

impl BoundGuardrails {
    /// Whether any guardrail is bound for the request.
    pub fn is_bound(&self) -> bool {
        !self.plugins.is_empty()
    }

    pub fn none() -> BoundGuardrails {
        BoundGuardrails {
            bindings: Vec::new(),
            set: FrozenGuardrailSet::default(),
            policies: Vec::new(),
            plugins: Vec::new(),
            pinned: None,
            session: None,
            stream: Mutex::new(None),
            buffered: BTreeSet::new(),
            recorder: None,
        }
    }

    /// What every guardrail check of the request ended with so far, for the usage record.
    pub fn verdicts(&self) -> Vec<GuardrailVerdict> {
        let Some(recorder) = &self.recorder else {
            return Vec::new();
        };
        self.plugins
            .iter()
            .flat_map(|bound| {
                let sources = mount_sources(bound);
                bound
                    .plugin
                    .recorded()
                    .into_iter()
                    .map(move |(mode, result)| recorder.verdict(mode, &result, sources.clone()))
            })
            .collect()
    }

    /// The guard that checks the response of the stream, handed out once to the call that serves
    /// it.
    pub fn take_stream_guard(&self) -> Option<StreamGuard> {
        self.stream
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }

    /// Whether the stream guard holds the response of a stream until the plugin `plugin_id`, a
    /// `post_call` pipeline, has checked all of it, so the stream cannot skip the plugin.
    pub fn buffers_response_for(&self, plugin_id: &str) -> bool {
        self.buffered.contains(plugin_id)
    }

    /// Whether a `post_call` pipeline holds the response of this stream. Such a pipeline reads the
    /// text of the response only, so a request that offers the model tools cannot be streamed.
    pub fn buffers_any_response(&self) -> bool {
        !self.buffered.is_empty()
    }

    /// The error a stream the guard stopped ends with. A stop no guardrail's check caused, or one
    /// caused by a guardrail this request is not bound to, fails closed.
    pub fn stream_abort_error(&self, abort: StreamAbort) -> AppError {
        let StreamAbort {
            cause, guardrail, ..
        } = abort;
        match (cause, guardrail) {
            (AbortCause::Unavailable(refusal), _) => AppError::GuardrailUnavailable {
                cause: refusal.error,
                retry_after: refusal.retry_after,
            },
            (AbortCause::Blocked(blocked), Some(id)) => self
                .plugins
                .iter()
                .find(|bound| bound.plugin.guardrail() == id)
                .map_or_else(closed, |bound| {
                    AppError::GuardrailBlocked(Box::new(GuardrailBlocked::new(
                        GuardrailRef {
                            id,
                            name: bound.plugin.name().to_owned(),
                            mode: Mode::PostCall,
                        },
                        *blocked,
                    )))
                }),
            (AbortCause::Blocked(_), None) => closed(),
        }
    }

    /// The guardrails that cost money and check in `mode`, in set order.
    pub fn metered(&self, mode: Mode) -> impl Iterator<Item = MeteredGuardrail<'_>> {
        self.plugins.iter().filter_map(move |bound| {
            bound
                .metering
                .as_ref()
                .filter(|_| bound.plugin.runs(mode))
                .map(|metering| MeteredGuardrail {
                    plugin: &bound.plugin,
                    metering,
                })
        })
    }

    /// The first `Route` verdict of the run, in set order; without one, the group the session
    /// is already pinned to. Read after every guardrail finished.
    pub fn route(&self) -> Option<RouteDecision> {
        self.plugins
            .iter()
            .find_map(|bound| {
                bound.plugin.route().map(|group| RouteDecision {
                    group,
                    sticky: bound.sticky,
                })
            })
            .or_else(|| {
                self.pinned.map(|group| RouteDecision {
                    group,
                    sticky: false,
                })
            })
    }

    /// Pins the session to an authorized route target when the verdict asked for it. A store
    /// that cannot be written costs the pin, never the request.
    pub async fn pin(&self, decision: &RouteDecision) {
        let Some(session) = self.session.as_ref().filter(|_| decision.sticky) else {
            return;
        };
        if let Err(error) = session
            .pins
            .set(session.org, &session.session, decision.group, session.ttl)
            .await
        {
            tracing::warn!(%error, org = %session.org, "a session route pin was not stored");
        }
    }
}

/// The model caller of each request: one that bills to the request's own scope.
pub trait RequestModelsFactory: Send + Sync {
    fn for_request(&self, principal: &Principal, parent: RequestId) -> RequestModels;
}

/// A factory whose callers all refuse (a gateway with no model-backed guardrails).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoModelCalls;

/// A model caller that refuses every call, for the uses that have no request to bill to.
pub struct RefusingModels;

impl ModelCaller for RefusingModels {
    fn call<'a>(
        &'a self,
        _group: &'a str,
        _req: ModelCallRequest,
    ) -> BoxFuture<'a, Result<ModelCallReply, ModelCallError>> {
        Box::pin(std::future::ready(Err(ModelCallError::Unavailable)))
    }
}

impl RequestModelsFactory for NoModelCalls {
    fn for_request(&self, _principal: &Principal, _parent: RequestId) -> RequestModels {
        RequestModels(Arc::new(RefusingModels))
    }
}

pub trait GuardrailBinder: Send + Sync {
    fn bind<'a>(
        &'a self,
        ctx: &'a BindCtx<'a>,
    ) -> BoxFuture<'a, Result<BoundGuardrails, GuardrailBindError>>;

    /// Whether resolution of the guardrails of a request completes with nothing to run, for the
    /// scopes known before the request is routed: the principal's own (global, organization, team,
    /// project, key, policies, what the request names) and the model group when there is one. A
    /// resolution that fails or cannot be done answers `false`: unknown is not "none".
    fn none_apply<'a>(&'a self, _ctx: &'a EarlyBindCtx<'a>) -> BoxFuture<'a, bool> {
        Box::pin(std::future::ready(false))
    }
}

/// The binder of a request that has no guardrails (static pipelines, tests of other features).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoGuardrails;

impl GuardrailBinder for NoGuardrails {
    fn bind<'a>(
        &'a self,
        _ctx: &'a BindCtx<'a>,
    ) -> BoxFuture<'a, Result<BoundGuardrails, GuardrailBindError>> {
        Box::pin(std::future::ready(Ok(BoundGuardrails::none())))
    }

    fn none_apply<'a>(&'a self, _ctx: &'a EarlyBindCtx<'a>) -> BoxFuture<'a, bool> {
        Box::pin(std::future::ready(true))
    }
}

pub struct SnapshotGuardrailBinder {
    resolver: Arc<GuardrailResolver>,
    pub(super) runner: Arc<GuardrailRunner>,
    pins: Arc<dyn RoutePins>,
    pin_ttl: Duration,
    pub(super) models: Arc<dyn RequestModelsFactory>,
    stream_limits: StreamLimits,
    pub(super) default_timeout: Duration,
    verdicts: Option<VerdictSink>,
    retrieval: Option<Arc<RetrievalBackend>>,
}

impl SnapshotGuardrailBinder {
    pub fn new(
        resolver: Arc<GuardrailResolver>,
        runner: Arc<GuardrailRunner>,
        pins: Arc<dyn RoutePins>,
        pin_ttl: Duration,
        models: Arc<dyn RequestModelsFactory>,
        stream_limits: StreamLimits,
    ) -> SnapshotGuardrailBinder {
        SnapshotGuardrailBinder {
            resolver,
            runner,
            pins,
            pin_ttl,
            models,
            stream_limits,
            default_timeout: FailurePolicy::default().timeout(),
            verdicts: None,
            retrieval: None,
        }
    }

    /// Lets the instances whose driver adds a retrieve tool serve it on `backend`.
    pub fn with_retrieval(mut self, backend: Arc<RetrievalBackend>) -> SnapshotGuardrailBinder {
        self.retrieval = Some(backend);
        self
    }

    /// Records what the guardrail checks of each request ended with, after the request is done.
    pub fn with_verdict_sink(mut self, sink: VerdictSink) -> SnapshotGuardrailBinder {
        self.verdicts = Some(sink);
        self
    }

    /// The bound on a vendor call of an instance that sets no `timeout_ms`.
    pub fn with_default_timeout(mut self, timeout: Duration) -> SnapshotGuardrailBinder {
        self.default_timeout = timeout;
        self
    }

    async fn resolve(&self, ctx: &BindCtx<'_>) -> Result<ResolvedGuardrails, GuardrailBindError> {
        let facts = ResolveCtx {
            org: Some(ctx.principal.org),
            team: Some(ctx.principal.team),
            project: ctx.principal.project,
            key: ctx.principal.key,
            model_group: Some(ctx.group.id),
            tags: ctx.controls.tags.clone(),
            policy: PolicyFacts {
                key_alias: ctx.principal.key_alias.clone(),
                model: ctx.caller.model.map(str::to_owned),
                route: None,
                metadata: ctx.controls.metadata.clone().unwrap_or_default(),
                direct: ctx.principal.policies.clone(),
                requested: ctx.controls.guardrails.policies.clone(),
                may_test: may_test_policies(ctx.principal),
            },
        };
        let (team, opts) = self.controls_of(ctx.principal);
        self.resolver
            .resolve(&ResolveRequest {
                ctx: &facts,
                stage: ResolveStage::PreCall,
                team,
                opts,
                fields: ctx.controls.guardrails.fields,
                requested: &ctx.controls.guardrails.requested,
            })
            .await
    }

    /// What the management plane says about the principal's team and key: whether a request may
    /// carry guardrail fields, and the global guardrails they opted out of.
    fn controls_of(&self, principal: &Principal) -> (TeamGuardrailFlags, ResolveOptions) {
        self.resolver.controls(
            principal.org,
            principal.team,
            principal.key_admission.disable_global_guardrails,
        )
    }

    async fn pinned(&self, session: Option<&SessionPin>) -> Option<ModelGroupId> {
        let session = session?;
        match session.pins.get(session.org, &session.session).await {
            Ok(pinned) => pinned,
            Err(error) => {
                tracing::warn!(%error, org = %session.org, "a session route pin was not read");
                None
            }
        }
    }
}

const REQUEST_PATH_MODES: [Mode; 3] = [Mode::PreCall, Mode::DuringCall, Mode::PostCall];

/// Whether the caller holds `policy:test`, which naming a policy version by id needs (§8.23.2).
fn may_test_policies(principal: &Principal) -> bool {
    let target = Target {
        org: Some(principal.org),
        ..Target::default()
    };
    authorize(
        &principal.subject,
        &Action::Test(AdminResource::Policies),
        &target,
    ) == Decision::Allow
}

/// Whether the fees of an instance count toward spend: its own `in_spend` column, then the
/// `in_spend` parameter, then the driver's default.
pub(super) fn effective_in_spend(row: &GuardrailConfigRow, params: &Value, default: bool) -> bool {
    row.in_spend
        .or_else(|| params.get("in_spend").and_then(Value::as_bool))
        .unwrap_or(default)
}

pub(crate) fn params_of(row: &GuardrailConfigRow, overrides: Option<&Map<String, Value>>) -> Value {
    let mut params = match &row.params {
        Value::Object(params) => params.clone(),
        _ => Map::new(),
    };
    if let Some(overrides) = overrides {
        params.extend(
            overrides
                .iter()
                .map(|(key, value)| (key.clone(), value.clone())),
        );
    }
    params.remove("price_override");
    Value::Object(params)
}

fn failure_of(
    row: &GuardrailConfigRow,
    default_timeout: Duration,
) -> Result<FailurePolicy, GuardrailBindError> {
    FailurePolicy::new(
        row.on_unreachable.unwrap_or(OnFail::Closed),
        row.on_error.unwrap_or(OnFail::Closed),
        row.timeout_ms
            .map_or(default_timeout, |ms| Duration::from_millis(u64::from(ms))),
        row.num_retries.unwrap_or(0),
    )
    .map_err(|_| GuardrailBindError::InvalidInstance { guardrail: row.id })
}

fn endpoint_of(
    row: &GuardrailConfigRow,
    params: &Value,
) -> Result<Option<Url>, GuardrailBindError> {
    match params.get("api_base") {
        None | Some(Value::Null) => DriverKind::from_name(&row.driver)
            .and_then(DriverKind::default_api_base)
            .map(Url::parse)
            .transpose()
            .map_err(|_| GuardrailBindError::InvalidInstance { guardrail: row.id }),
        Some(Value::String(base)) => Url::parse(base)
            .map(Some)
            .map_err(|_| GuardrailBindError::InvalidInstance { guardrail: row.id }),
        Some(_) => Err(GuardrailBindError::InvalidInstance { guardrail: row.id }),
    }
}

pub(super) fn facts_of(
    principal: &Principal,
    (caller, tags): (CallerFacts<'_>, &[String]),
    open: Disclosure,
) -> RequestFacts {
    RequestFacts {
        key: principal.key,
        org: Some(principal.org),
        team: Some(principal.team),
        user: principal.user,
        end_user: caller.end_user.filter(|_| open.identity).map(str::to_owned),
        email: caller.email.filter(|_| open.identity).map(str::to_owned),
        tags: tags.to_vec(),
        model: caller.model.map(str::to_owned),
        headers: if open.headers {
            caller
                .headers
                .iter()
                .filter(|(name, _)| !is_credential_name(&name.to_ascii_lowercase()))
                .cloned()
                .collect()
        } else {
            Vec::new()
        },
        ..RequestFacts::default()
    }
}

fn stream_policy_of(
    row: &GuardrailConfigRow,
    params: &Value,
) -> Result<StreamPolicy, GuardrailBindError> {
    match StreamPolicy::from_config(row.stream_policy.as_deref(), params) {
        Ok(StreamPolicy::Reversible { .. }) | Err(_) => {
            Err(GuardrailBindError::InvalidInstance { guardrail: row.id })
        }
        Ok(policy) => Ok(policy),
    }
}

fn sticky_of(params: &Value) -> bool {
    params
        .get("sticky_session_routing")
        .and_then(Value::as_bool)
        .unwrap_or(true)
}

pub(crate) fn instance_of(
    row: &GuardrailConfigRow,
    params: Value,
    (models, request, vault): (RequestModels, RequestFacts, PiiVault),
    default_timeout: Duration,
) -> Result<GuardrailInstance, GuardrailBindError> {
    let invalid = |_| GuardrailBindError::InvalidInstance { guardrail: row.id };
    let scan = ScanScope::from_params(&params).map_err(invalid)?;
    price_override(&row.params)
        .map_err(|_| GuardrailBindError::InvalidInstance { guardrail: row.id })?;
    Ok(GuardrailInstance {
        scope: row
            .owner_org
            .map_or(IntegrationScope::Global, IntegrationScope::Org),
        endpoint: endpoint_of(row, &params)?,
        credential: row.credential_id,
        failure: failure_of(row, default_timeout)?,
        scan,
        models,
        request,
        vault,
        cfg: ResolvedGuardrail {
            id: row.id,
            driver: row.driver.clone(),
            config: params,
            secrets: Default::default(),
        },
    })
}

impl SnapshotGuardrailBinder {
    /// One plugin per policy pipeline, over the guardrails its steps name. Those guardrails run in
    /// the pipeline and nowhere else, and a guardrail that costs money cannot be a step: its checks
    /// settle as attached operations of their own, which a pipeline step does not have.
    fn pipeline_plugins(
        &self,
        resolved: &ResolvedGuardrails,
        plugins: &[Bound],
    ) -> Result<Vec<Arc<PipelinePlugin>>, GuardrailBindError> {
        let managed = |bound: &Bound| resolved.managed.contains(&bound.plugin.guardrail());
        if let Some(paid) = plugins
            .iter()
            .find(|bound| managed(bound) && bound.metering.is_some())
        {
            let guardrail = paid.plugin.guardrail();
            tracing::error!(
                event = "pipeline_step_guardrail_metered",
                %guardrail,
                "a guardrail that costs money cannot be a pipeline step"
            );
            return Err(GuardrailBindError::InvalidInstance { guardrail });
        }
        Ok(resolved
            .pipelines
            .iter()
            .map(|plan| {
                let steps = plan
                    .guardrails
                    .iter()
                    .filter_map(|(name, id)| {
                        plugins
                            .iter()
                            .find(|bound| bound.plugin.guardrail() == *id)
                            .map(|bound| (name.clone(), Arc::clone(&bound.plugin)))
                    })
                    .collect();
                Arc::new(PipelinePlugin::new(
                    plan.policy.clone(),
                    plan.pipeline.clone(),
                    steps,
                    PipelineExecutor::new(self.runner.metrics()),
                ))
            })
            .collect())
    }

    fn plugin_for(
        &self,
        ctx: &BindCtx<'_>,
        resolved: &ResolvedGuardrails,
        (models, vault): (&RequestModels, &PiiVault),
        id: GuardrailId,
    ) -> Result<Option<Bound>, GuardrailBindError> {
        let row = resolved
            .instances
            .get(&id)
            .ok_or(GuardrailBindError::InvalidInstance { guardrail: id })?;
        let modes: BTreeSet<Mode> = row.modes.iter().copied().collect();
        if row.logging_only || !REQUEST_PATH_MODES.iter().any(|mode| modes.contains(mode)) {
            return Ok(None);
        }
        let member = resolved
            .set
            .members()
            .iter()
            .find(|member| member.guardrail == id)
            .cloned()
            .ok_or(GuardrailBindError::InvalidInstance { guardrail: id })?;
        let params = params_of(row, resolved.overrides.get(&id));
        let sticky = sticky_of(&params);
        let open = resolved.disclosure.get(&id).copied().unwrap_or_default();
        let facts = facts_of(ctx.principal, (ctx.caller, &ctx.controls.tags), open);
        let instance = instance_of(
            row,
            params.clone(),
            (models.clone(), facts, vault.clone()),
            self.default_timeout,
        )?;
        let restores = self.runner.restores(&instance);
        if restores && !(modes.contains(&Mode::PreCall) && modes.contains(&Mode::PostCall)) {
            return Err(GuardrailBindError::InvalidInstance { guardrail: id });
        }
        let stream = (ctx.stream && modes.contains(&Mode::PostCall) && !restores)
            .then(|| stream_policy_of(row, &params))
            .transpose()?;
        let unit_prices = price_override(&row.params)
            .map_err(|_| GuardrailBindError::InvalidInstance { guardrail: id })?;
        let metering = self.runner.metering(&instance).map(|mut metering| {
            metering.in_spend = effective_in_spend(row, &params, metering.in_spend);
            metering.unit_prices.extend(unit_prices);
            metering
        });
        let pre_attached = metering.is_some() && modes.contains(&Mode::PreCall);
        let retrieve = self.runner.retrieve_tool(&instance);
        let mut plugin = GuardrailPlugin::new(
            Arc::clone(&self.runner),
            GuardrailPluginSpec {
                name: row.name.clone(),
                member,
                instance,
                modes,
                protocol: ctx.protocol,
                model: ctx.group.id,
                streaming: ctx.stream,
                pre_attached,
                metered: metering.is_some(),
            },
        )?;
        let serves = retrieve
            .filter(|_| !ctx.stream)
            .zip(self.retrieval.as_ref())
            .and_then(|(tool, backend)| {
                Retrieval::new(
                    Arc::clone(backend),
                    principal_summary(ctx.principal),
                    (tool, ctx.protocol),
                )
            });
        if let Some(retrieval) = serves {
            plugin = plugin.with_retrieval(retrieval);
        }
        Ok(Some(Bound {
            stream: stream.filter(|_| plugin.checks_stream()),
            restores,
            plugin: Arc::new(plugin),
            sticky,
            metering,
        }))
    }

    /// The guard of a stream. A guardrail a pipeline names is run by the pipeline and by nothing
    /// else, and a `post_call` pipeline gets a stage that holds the whole response.
    fn stream_guard(
        &self,
        ctx: &BindCtx<'_>,
        (plugins, managed): (&[Bound], &BTreeSet<GuardrailId>),
        pipelines: &[Arc<PipelinePlugin>],
        vault: &PiiVault,
        recorder: Option<&VerdictRecorder>,
    ) -> Result<Option<StreamGuard>, GuardrailBindError> {
        let checked: Vec<(&Bound, StreamPolicy)> = plugins
            .iter()
            .filter(|bound| !managed.contains(&bound.plugin.guardrail()))
            .filter_map(|bound| bound.stream.map(|policy| (bound, policy)))
            .collect();
        let buffered: Vec<&Arc<PipelinePlugin>> = pipelines
            .iter()
            .filter(|plugin| ctx.stream && plugin.checks_response())
            .collect();
        let restores = ctx.stream && plugins.iter().any(|bound| bound.restores);
        if checked.is_empty() && buffered.is_empty() && !restores {
            return Ok(None);
        }
        let instances: BTreeMap<GuardrailId, GuardrailInstance> = checked
            .iter()
            .filter_map(|(bound, _)| {
                bound
                    .plugin
                    .instance()
                    .map(|instance| (bound.plugin.guardrail(), instance.clone()))
            })
            .collect();
        let stages = checked
            .iter()
            .map(|(bound, policy)| StageSpec::Checked {
                set: bound.plugin.set().clone(),
                policy: *policy,
                requires_full_response: false,
                full_buffer_limit: None,
            })
            .chain(buffered.iter().map(|plugin| StageSpec::Pipeline {
                plugin: Arc::clone(plugin),
            }))
            .chain(restores.then(|| StageSpec::Reversible {
                holdback_chars: u32::try_from(MAX_TOKEN_CHARS).unwrap_or(u32::MAX),
                vault: vault.clone(),
            }))
            .collect();
        StreamGuard::new(StreamGuardConfig {
            protocol: ctx.protocol,
            runner: Arc::clone(&self.runner),
            instances: Arc::new(instances),
            stages,
            model: ctx.group.id,
            limits: self.stream_limits,
            upstream: CancellationToken::new(),
        })
        .map(|guard| {
            Some(match recorder {
                Some(recorder) => guard.with_recording(StreamRecording {
                    recorder: recorder.clone(),
                    sources: checked
                        .iter()
                        .map(|(bound, _)| (bound.plugin.guardrail(), mount_sources(bound)))
                        .collect(),
                }),
                None => guard,
            })
        })
        .map_err(GuardrailBindError::from)
    }
}

impl GuardrailBinder for SnapshotGuardrailBinder {
    fn none_apply<'a>(&'a self, ctx: &'a EarlyBindCtx<'a>) -> BoxFuture<'a, bool> {
        Box::pin(async move {
            let facts = ResolveCtx {
                org: Some(ctx.principal.org),
                team: Some(ctx.principal.team),
                project: ctx.principal.project,
                key: ctx.principal.key,
                model_group: ctx.group,
                tags: ctx.controls.tags.clone(),
                policy: PolicyFacts {
                    key_alias: ctx.principal.key_alias.clone(),
                    model: ctx.model.map(str::to_owned),
                    route: None,
                    metadata: ctx.controls.metadata.clone().unwrap_or_default(),
                    direct: ctx.principal.policies.clone(),
                    requested: ctx.controls.guardrails.policies.clone(),
                    may_test: may_test_policies(ctx.principal),
                },
            };
            let (team, opts) = self.controls_of(ctx.principal);
            let resolved = self
                .resolver
                .resolve(&ResolveRequest {
                    ctx: &facts,
                    stage: ResolveStage::PreCall,
                    team,
                    opts,
                    fields: ctx.controls.guardrails.fields,
                    requested: &ctx.controls.guardrails.requested,
                })
                .await;
            matches!(resolved, Ok(resolved)
                if resolved.set.members().is_empty()
                    && resolved.pipelines.is_empty()
                    && resolved.policies.is_empty())
        })
    }

    fn bind<'a>(
        &'a self,
        ctx: &'a BindCtx<'a>,
    ) -> BoxFuture<'a, Result<BoundGuardrails, GuardrailBindError>> {
        Box::pin(async move {
            let resolved = self.resolve(ctx).await?;
            if resolved.set.members().is_empty() {
                let mut bound = BoundGuardrails::none();
                bound.policies = resolved.policies;
                return Ok(bound);
            }
            let models = self.models.for_request(ctx.principal, ctx.request_id);
            let vault = PiiVault::default();
            let plugins = resolved
                .set
                .members()
                .iter()
                .map(|member| self.plugin_for(ctx, &resolved, (&models, &vault), member.guardrail))
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .flatten()
                .collect::<Vec<_>>();
            tracing::info!(
                members = ?resolved
                    .set
                    .members()
                    .iter()
                    .map(|member| (member.guardrail.to_string(), source_names(&member.sources)))
                    .collect::<Vec<_>>(),
                "guardrails bound"
            );
            let session = ctx.controls.session_id.as_ref().map(|session| SessionPin {
                pins: Arc::clone(&self.pins),
                org: ctx.principal.org,
                session: session.clone(),
                ttl: self.pin_ttl,
            });
            let pinned = self.pinned(session.as_ref()).await;
            let pipelines = self.pipeline_plugins(&resolved, &plugins)?;
            let recorder = self
                .verdicts
                .as_ref()
                .map(|sink| sink.recorder(ctx.request_id, ctx.principal.org, ctx.principal.team));
            let stream = Mutex::new(self.stream_guard(
                ctx,
                (&plugins, &resolved.managed),
                &pipelines,
                &vault,
                recorder.as_ref(),
            )?);
            let buffered = pipelines
                .iter()
                .filter(|plugin| ctx.stream && plugin.checks_response())
                .map(|plugin| plugin.id().to_owned())
                .collect();
            // A stream has no complete response to carry the report (as in the reference).
            let report = (ctx.controls.include_guardrail_response == Some(true) && !ctx.stream)
                .then(|| {
                    GuardrailReport::new(
                        plugins
                            .iter()
                            .map(|bound| Arc::clone(&bound.plugin))
                            .collect(),
                    )
                    .binding()
                });
            Ok(BoundGuardrails {
                stream,
                buffered,
                recorder,
                bindings: plugins
                    .iter()
                    .filter(|bound| !resolved.managed.contains(&bound.plugin.guardrail()))
                    .map(|bound| bound.plugin.binding(PluginMode::Blocking))
                    .chain(pipelines.iter().map(PipelinePlugin::binding))
                    .chain(report)
                    .collect(),
                set: resolved.set,
                policies: resolved.policies,
                plugins,
                pinned,
                session,
            })
        })
    }
}

fn source_names(sources: &[MountSource]) -> Vec<String> {
    sources
        .iter()
        .map(|source| source.as_str().to_owned())
        .collect()
}

const TRANSCRIPT_PATH: &str = "/transcript";

impl SnapshotGuardrailBinder {
    /// The guardrails mounted for a caller outside a model request: no request body, so no
    /// requested guardrails, tags or metadata.
    pub(super) async fn resolve_standalone(
        &self,
        principal: &Principal,
        model_group: Option<ModelGroupId>,
    ) -> Result<ResolvedGuardrails, GuardrailBindError> {
        let facts = ResolveCtx {
            org: Some(principal.org),
            team: Some(principal.team),
            project: principal.project,
            key: principal.key,
            model_group,
            tags: Vec::new(),
            policy: PolicyFacts {
                key_alias: principal.key_alias.clone(),
                direct: principal.policies.clone(),
                ..PolicyFacts::default()
            },
        };
        let (team, opts) = self.controls_of(principal);
        self.resolver
            .resolve(&ResolveRequest {
                ctx: &facts,
                stage: ResolveStage::PreCall,
                team,
                opts,
                fields: RequestGuardrailFields::default(),
                requested: &[],
            })
            .await
    }

    async fn transcription_members(
        &self,
        cx: &TranscriptionCx<'_>,
    ) -> Result<(ResolvedGuardrails, FrozenGuardrailSet), GuardrailBindError> {
        let resolved = self
            .resolve_standalone(cx.principal, Some(cx.model))
            .await?;
        let set = resolved.set.filtered(|member| {
            resolved
                .instances
                .get(&member.guardrail)
                .is_some_and(|row| row.modes.contains(&Mode::RealtimeInputTranscription))
        });
        Ok((resolved, set))
    }

    fn transcription_instances(
        &self,
        cx: &TranscriptionCx<'_>,
        resolved: &ResolvedGuardrails,
        set: &FrozenGuardrailSet,
    ) -> Option<BTreeMap<GuardrailId, GuardrailInstance>> {
        let models = self.models.for_request(cx.principal, cx.request);
        set.members()
            .iter()
            .map(|member| {
                let id = member.guardrail;
                let row = resolved.instances.get(&id)?;
                let open = resolved.disclosure.get(&id).copied().unwrap_or_default();
                let facts = facts_of(cx.principal, (CallerFacts::default(), &[]), open);
                let params = params_of(row, resolved.overrides.get(&id));
                let instance = instance_of(
                    row,
                    params,
                    (models.clone(), facts, PiiVault::default()),
                    self.default_timeout,
                )
                .ok()?;
                if self.runner.metering(&instance).is_some() {
                    tracing::warn!(guardrail = %id, "a metered guardrail cannot check a realtime transcription");
                    return None;
                }
                Some((id, instance))
            })
            .collect()
    }

    /// Whether the guardrails mounted for `realtime_input_transcription` allow `transcript`. A
    /// block, an edit request (the audio cannot be redacted), a failed check, a metered driver
    /// and any resolution failure refuse it.
    async fn transcription_allows(&self, cx: &TranscriptionCx<'_>, transcript: &str) -> bool {
        let (resolved, set) = match self.transcription_members(cx).await {
            Ok(found) => found,
            Err(error) => {
                tracing::error!(%error, "transcription guardrails were not resolved");
                return false;
            }
        };
        if set.members().is_empty() {
            return true;
        }
        let Some(instances) = self.transcription_instances(cx, &resolved, &set) else {
            return false;
        };
        let input = GuardrailInput {
            direction: Direction::Request,
            texts: vec![TextRef {
                path: TextPath::new(TRANSCRIPT_PATH),
                text: transcript.to_owned(),
            }],
            images: Vec::new(),
            unscannable: Vec::new(),
            tools: Vec::new(),
            tool_calls: Vec::new(),
            structured_messages: None,
            mcp: None,
            model: cx.model,
            stream_holdback_chars: None,
        };
        let outcome = self
            .runner
            .run(
                &set,
                Mode::RealtimeInputTranscription,
                &input,
                &RunCtx {
                    instances: &instances,
                    streaming: false,
                },
            )
            .await;
        matches!(outcome.verdict, Ok(Verdict::Allow)) && outcome.edits.is_none()
    }
}

/// The transcription check of a gateway with guardrails: runs the instances mounted for
/// `realtime_input_transcription` on what the upstream transcribed.
pub struct GuardrailTranscriptionCheck {
    binder: Arc<SnapshotGuardrailBinder>,
}

impl GuardrailTranscriptionCheck {
    pub fn new(binder: Arc<SnapshotGuardrailBinder>) -> GuardrailTranscriptionCheck {
        GuardrailTranscriptionCheck { binder }
    }
}

impl TranscriptionCheck for GuardrailTranscriptionCheck {
    fn inspects<'a>(&'a self, cx: &'a TranscriptionCx<'a>) -> BoxFuture<'a, bool> {
        Box::pin(async move {
            match self.binder.transcription_members(cx).await {
                Ok((_, set)) => !set.members().is_empty(),
                Err(error) => {
                    tracing::error!(%error, "transcription guardrails were not resolved");
                    true
                }
            }
        })
    }

    fn allow<'a>(
        &'a self,
        cx: &'a TranscriptionCx<'a>,
        transcript: &'a str,
    ) -> BoxFuture<'a, bool> {
        Box::pin(self.binder.transcription_allows(cx, transcript))
    }
}
