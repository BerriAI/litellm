//! Step 0 of the call pipeline (design §8.24.1): a smart router group has no deployment, so a
//! strategy picks the group the request is served by after admission and before the cache and the
//! candidate selection. The pipeline sees only [`SmartRouting`]; the strategies behind it are
//! registered by profile kind.
//!
//! The caller's authorization is the one `group_row` applies to any group. A tier the caller may
//! not use is unavailable to the strategy ([`SmartCtx::available`]), and a decision whose target
//! the caller may not use is a 403 that never names the target.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_domain::admission::models::{ModelGroupKind, Resolution, ResolvedModel};
use litellm_domain::billing::UsageOrigin;
use litellm_domain::ids::{DeploymentId, ModelGroupId, RequestId};
use litellm_domain::money::Money;
use litellm_domain::smart_routing::decision::{Cause, ClassifierFailureReason, RoutingDecision};
use litellm_domain::smart_routing::profile::{RouterKind, RouterProfileConfig};
use litellm_domain::smart_routing::text::Message;
use litellm_domain::smart_routing::tiers::TierParams;
use litellm_ports::config::{DeploymentRow, ModelGroupRow, RouterProfileRow};
use litellm_ports::provider::Protocol;
use litellm_ports::smart_state::{AffinityEntry, SmartAffinity};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::auth::{Principal, resolve_requested_model};
use crate::config::Snapshot;
use crate::router::{group_deployments, group_row};
use crate::subcall::SubCallParent;

use super::savings::SavingsBaselines;

/// Why step 0 gave no target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmartFailure {
    /// The router cannot be used at all: its profile does not load, no strategy serves its kind,
    /// or the endpoint is not one a router serves. The group is unavailable (503).
    Unavailable,
    /// No target the caller may use (403 `smart_route_target_forbidden`).
    TargetForbidden,
}

/// What the pipeline gives step 0.
pub struct SmartRequest<'a> {
    pub snapshot: &'a Snapshot,
    pub principal: &'a Arc<Principal>,
    pub router: &'a ModelGroupRow,
    /// The endpoint the request came in on: the shape of `body`.
    pub protocol: Protocol,
    /// The output limit the caller asked for, before any cap was set on the request.
    pub caller_max_tokens: Option<u64>,
    /// The request as the endpoint's JSON, after the plugins ran.
    pub body: &'a Value,
    pub tags: &'a [String],
    pub session_id: Option<&'a str>,
    pub headers: &'a [(String, String)],
    pub request_id: RequestId,
    pub cancel: &'a CancellationToken,
    pub deadline: Instant,
    /// A routing that is not followed by a call (`test-routing`): no session state is written and
    /// no savings baseline is derived.
    pub dry_run: bool,
}

/// What step 0 decided: the group that serves the request, resolved and authorized as if the
/// caller had asked for it by name.
#[derive(Debug, Clone)]
pub struct SmartOutcome {
    pub target: ResolvedModel,
    pub decision: RoutingDecision,
    pub params: TierParams,
    pub affinity_ttl: Option<Duration>,
    /// Labels only, never content (`x-litellm-adaptive-router-model`, `x-litellm-quality-router-*`).
    pub response_headers: Vec<(String, String)>,
    /// The request the target is called with when the strategy rewrote it (a compacted history):
    /// the endpoint's JSON, which the pipeline counts again and freezes in place of the original.
    pub rewritten_body: Option<Value>,
}

/// What a call a smart router routed leaves for the router to learn from, owned so the learning
/// runs after the response has left. A failed call has no `response`.
#[derive(Debug, Clone)]
pub struct SmartTurn {
    pub principal: Arc<Principal>,
    pub router: ModelGroupRow,
    pub decision: RoutingDecision,
    /// The name of the group that served the call.
    pub served_group: String,
    pub session_id: Option<String>,
    /// The request as the endpoint's JSON, after the plugins ran.
    pub body: Value,
    /// The complete response; `None` for a stream, whose text is not kept, and for a failure.
    pub response: Option<Value>,
    pub status: u16,
    pub request_id: RequestId,
    pub protocol: Protocol,
    pub started_at: jiff::Timestamp,
    /// The deployment that served the call; `None` for a call no deployment answered.
    pub served_deployment: Option<DeploymentId>,
    /// The caller's request parameters as they were before the tier's overrides, kept only when
    /// a recorder of the router's kind needs them (the savings baseline projection).
    pub caller_parameters: Option<Map<String, Value>>,
}

/// The pipeline's view of smart routing.
pub trait SmartRouting: Send + Sync {
    /// Every group the router may route to that `principal` may use, the default target included.
    /// The admission bound of the router group is taken over these.
    fn candidates(
        &self,
        snapshot: &Snapshot,
        principal: &Principal,
        router: &ModelGroupRow,
    ) -> Result<Vec<ModelGroupId>, SmartFailure>;

    /// [`SmartStrategy::output_allowance`] of the router's strategy; `None` for a router that
    /// never raises the caller's cap.
    fn output_allowance(
        &self,
        _snapshot: &Snapshot,
        _principal: &Principal,
        _router: &ModelGroupRow,
        _caller: Option<u64>,
    ) -> Option<u64> {
        None
    }

    fn route<'a>(
        &'a self,
        request: SmartRequest<'a>,
    ) -> BoxFuture<'a, Result<SmartOutcome, SmartFailure>>;

    /// Whether routers of `kind` learn from the calls they routed, so the call keeps what the
    /// learning needs.
    fn learns(&self, _kind: RouterKind) -> bool {
        false
    }

    /// Lets the router learn from a finished call. Nothing it does reaches the client, and a
    /// failure of the learning is never the call's.
    fn observe<'a>(&'a self, _turn: SmartTurn) -> BoxFuture<'a, ()> {
        Box::pin(async {})
    }
}

/// Smart routing switched off: every router group is unavailable.
pub struct NoSmartRouting;

impl SmartRouting for NoSmartRouting {
    fn candidates(
        &self,
        _: &Snapshot,
        _: &Principal,
        _: &ModelGroupRow,
    ) -> Result<Vec<ModelGroupId>, SmartFailure> {
        Err(SmartFailure::Unavailable)
    }

    fn route<'a>(
        &'a self,
        _: SmartRequest<'a>,
    ) -> BoxFuture<'a, Result<SmartOutcome, SmartFailure>> {
        Box::pin(async { Err(SmartFailure::Unavailable) })
    }
}

/// What a frozen call keeps of its router group: the group, and the candidates its bound and
/// output cap were taken over. The decision is set once step 0 ran.
#[derive(Debug, Clone)]
pub struct SmartState {
    pub router: ModelGroupRow,
    pub candidates: Vec<ModelGroupId>,
    /// The `max_tokens` the client asked for, before any output cap was set: the target group
    /// caps the request again from it.
    pub max_tokens: Option<u64>,
    pub decision: Option<RoutingDecision>,
    /// The caller's request parameters before the tier's overrides, taken at step 0 for a router
    /// kind whose recorder projects the baseline request.
    pub caller_parameters: Option<Map<String, Value>>,
}

/// The deployments the bound of a call is taken over: the group's own, or for a router group the
/// union over its candidate groups.
pub fn bound_rows(
    snapshot: &Snapshot,
    principal: &Principal,
    group: ModelGroupId,
    smart: Option<&SmartState>,
) -> Vec<DeploymentRow> {
    match smart {
        Some(state) => state
            .candidates
            .iter()
            .flat_map(|candidate| group_deployments(snapshot, principal, *candidate))
            .collect(),
        None => group_deployments(snapshot, principal, group),
    }
}

/// One strategy's answer, before the target name is resolved.
#[derive(Debug, Clone, PartialEq)]
pub struct StrategyDecision {
    /// A model group name, resolved with the caller's own resolution rules.
    pub target: String,
    pub cause: Cause,
    pub tier: Option<String>,
    pub classifier_model: Option<String>,
    pub classifier_cost: Option<Money>,
    pub classifier_failure: Option<ClassifierFailureReason>,
    pub params: TierParams,
    pub affinity_ttl: Option<Duration>,
    pub response_headers: Vec<(String, String)>,
    /// See [`SmartOutcome::rewritten_body`].
    pub rewritten_body: Option<Value>,
}

impl StrategyDecision {
    pub fn to(target: impl Into<String>, cause: Cause) -> StrategyDecision {
        StrategyDecision {
            target: target.into(),
            cause,
            tier: None,
            classifier_model: None,
            classifier_cost: None,
            classifier_failure: None,
            params: TierParams::default(),
            affinity_ttl: None,
            response_headers: Vec::new(),
            rewritten_body: None,
        }
    }
}

/// Why a strategy gave no decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SmartError {
    #[error("the profile has no default target")]
    NoDefaultTarget,
    #[error("the profile does not load")]
    Config,
    /// Every target the strategy may pick is one the caller may not use.
    #[error("no target the caller may use")]
    Forbidden,
}

/// What a strategy reads of the request and the caller.
pub struct SmartCtx<'a> {
    pub profile: &'a RouterProfileRow,
    pub config: &'a RouterProfileConfig,
    pub snapshot: &'a Snapshot,
    pub principal: &'a Arc<Principal>,
    pub protocol: Protocol,
    pub caller_max_tokens: Option<u64>,
    pub body: &'a Value,
    pub messages: &'a [Message],
    pub tags: &'a [String],
    pub session_id: Option<&'a str>,
    pub headers: &'a [(String, String)],
    pub request_id: RequestId,
    pub cancel: &'a CancellationToken,
    pub deadline: Instant,
    pub dry_run: bool,
}

impl SmartCtx<'_> {
    /// The group `name` resolves to for the caller, when the caller may use it, it is not a router
    /// group itself, and its models can produce the output cap the caller asked for: a tier that
    /// cannot is not eligible, so every strategy chooses among the eligible tiers only and the
    /// caller's cap is never lowered (user ruling 97, coordinator ruling 100).
    pub fn resolve(&self, name: &str) -> Option<ResolvedModel> {
        resolve_target(self.snapshot, self.principal, name).filter(|resolved| {
            self.caller_max_tokens.is_none_or(|asked| {
                crate::inference::group_output_capacity(
                    self.snapshot,
                    self.principal,
                    resolved.group,
                    resolved.captured.as_deref(),
                )
                .is_none_or(|capacity| capacity >= asked)
            })
        })
    }

    /// Whether the caller may be routed to `name`; a tier that is not available is skipped by the
    /// strategy's own rule.
    pub fn available(&self, name: &str) -> bool {
        self.resolve(name).is_some()
    }

    /// The parent of a model call the router makes for this request: a child of the request,
    /// booked under `origin`, bounded by the request's deadline and cancellation.
    pub fn parent(&self, origin: UsageOrigin) -> SubCallParent {
        SubCallParent {
            principal: Arc::clone(self.principal),
            request_id: Some(self.request_id),
            origin,
            cancel: self.cancel.clone(),
            deadline: self.deadline,
        }
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }
}

pub trait SmartStrategy: Send + Sync {
    /// The group names the profile may route to, the default target included.
    fn candidate_groups(&self, profile: &RouterProfileRow) -> Vec<String>;

    fn route<'a>(
        &'a self,
        cx: &'a SmartCtx<'a>,
    ) -> BoxFuture<'a, Result<StrategyDecision, SmartError>>;

    /// Whether a live session pin must not serve this request and the request is placed afresh
    /// (`modality_pin_override`: an image turn whose pinned group cannot take images).
    fn displaces_pin<'a>(
        &'a self,
        _cx: &'a SmartCtx<'a>,
        _pinned: &'a StrategyDecision,
    ) -> BoxFuture<'a, bool> {
        Box::pin(async { false })
    }

    /// The overrides of `tier` in the profile, for a call routed by a session pin that carries no
    /// decision of its own.
    fn tier_params(&self, _config: &RouterProfileConfig, _tier: &str) -> TierParams {
        TierParams::default()
    }

    /// The largest output cap a tier of this router may set on a request of a caller who asked for
    /// `caller` (`None`: no cap), which can be above it. The router's admission reserves for it, so
    /// a call the router serves with a raised cap never settles past what was reserved. `None` when
    /// the router never raises the cap.
    fn output_allowance(
        &self,
        _snapshot: &Snapshot,
        _principal: &Principal,
        _profile: &RouterProfileRow,
        _caller: Option<u64>,
    ) -> Option<u64> {
        None
    }
}

/// The group `name` names for `principal`, when the principal may use it (§6.3 resolution, then
/// the same authorization every request goes through) and it is not a router group.
pub fn resolve_target(
    snapshot: &Snapshot,
    principal: &Principal,
    name: &str,
) -> Option<ResolvedModel> {
    let Resolution::Resolved(resolved) = resolve_requested_model(snapshot, principal, name) else {
        return None;
    };
    group_row(snapshot, principal, resolved.group)
        .filter(|row| row.kind != ModelGroupKind::SmartRouter && row.settings.is_some())
        .map(|_| resolved)
}

/// The profile a router group points at, in the group's own scope.
pub fn profile_of<'a>(
    snapshot: &'a Snapshot,
    router: &ModelGroupRow,
) -> Option<&'a RouterProfileRow> {
    let id = router.router_profile_id?;
    let scope = match router.owner_org {
        Some(org) => snapshot.orgs.get(&org)?.router_profiles.as_slice(),
        None => snapshot.global.router_profiles.as_slice(),
    };
    scope.iter().find(|profile| profile.id == id)
}

/// The kinds of request a router group serves: the text generation endpoints.
pub fn serves(protocol: litellm_ports::provider::Protocol) -> bool {
    use litellm_ports::provider::Protocol;
    matches!(
        protocol,
        Protocol::Chat | Protocol::Messages | Protocol::Responses
    )
}

pub struct SmartRuntime {
    strategies: BTreeMap<RouterKind, Arc<dyn SmartStrategy>>,
    affinity: Option<Arc<dyn SmartAffinity>>,
    feedback: BTreeMap<RouterKind, Arc<dyn SmartFeedback>>,
    savings: SavingsBaselines,
}

/// What learns from the calls a router of one profile kind routed.
pub trait SmartFeedback: Send + Sync {
    fn learn<'a>(&'a self, turn: SmartTurn) -> BoxFuture<'a, ()>;
}

impl SmartRuntime {
    pub fn new(strategies: BTreeMap<RouterKind, Arc<dyn SmartStrategy>>) -> SmartRuntime {
        SmartRuntime {
            strategies,
            affinity: None,
            feedback: BTreeMap::new(),
            savings: SavingsBaselines::default(),
        }
    }

    /// Session pins live in `store`; without it no profile routes with affinity.
    pub fn with_affinity(mut self, store: Arc<dyn SmartAffinity>) -> SmartRuntime {
        self.affinity = Some(store);
        self
    }

    /// Calls a router of `kind` routed are learned from by `feedback`.
    pub fn with_feedback(
        mut self,
        kind: RouterKind,
        feedback: Arc<dyn SmartFeedback>,
    ) -> SmartRuntime {
        self.feedback.insert(kind, feedback);
        self
    }

    fn strategy_of<'a>(
        &'a self,
        snapshot: &'a Snapshot,
        router: &ModelGroupRow,
    ) -> Option<(
        &'a Arc<dyn SmartStrategy>,
        &'a RouterProfileRow,
        &'a RouterProfileConfig,
    )> {
        let profile = profile_of(snapshot, router)?;
        let config = profile.config.as_ref()?;
        let strategy = self.strategies.get(&profile.kind)?;
        Some((strategy, profile, config))
    }
}

impl SmartRouting for SmartRuntime {
    fn candidates(
        &self,
        snapshot: &Snapshot,
        principal: &Principal,
        router: &ModelGroupRow,
    ) -> Result<Vec<ModelGroupId>, SmartFailure> {
        let (strategy, profile, _) = self
            .strategy_of(snapshot, router)
            .ok_or(SmartFailure::Unavailable)?;
        let mut groups: Vec<ModelGroupId> = Vec::new();
        for resolved in strategy
            .candidate_groups(profile)
            .iter()
            .filter_map(|name| resolve_target(snapshot, principal, name))
        {
            if !groups.contains(&resolved.group) {
                groups.push(resolved.group);
            }
        }
        if groups.is_empty() {
            return Err(SmartFailure::TargetForbidden);
        }
        Ok(groups)
    }

    fn output_allowance(
        &self,
        snapshot: &Snapshot,
        principal: &Principal,
        router: &ModelGroupRow,
        caller: Option<u64>,
    ) -> Option<u64> {
        let (strategy, profile, _) = self.strategy_of(snapshot, router)?;
        strategy.output_allowance(snapshot, principal, profile, caller)
    }

    fn route<'a>(
        &'a self,
        request: SmartRequest<'a>,
    ) -> BoxFuture<'a, Result<SmartOutcome, SmartFailure>> {
        Box::pin(async move {
            let (strategy, profile, config) = self
                .strategy_of(request.snapshot, request.router)
                .ok_or(SmartFailure::Unavailable)?;
            let messages = super::params::messages_of(request.body);
            let cx = SmartCtx {
                profile,
                config,
                snapshot: request.snapshot,
                principal: request.principal,
                protocol: request.protocol,
                caller_max_tokens: request.caller_max_tokens,
                body: request.body,
                messages: &messages,
                tags: request.tags,
                session_id: request.session_id,
                headers: request.headers,
                request_id: request.request_id,
                cancel: request.cancel,
                deadline: request.deadline,
                dry_run: request.dry_run,
            };
            let pin = match (
                &self.affinity,
                request.session_id,
                super::affinity::ttl_of(config),
            ) {
                (Some(store), Some(session), Some(ttl)) => Some((store.as_ref(), session, ttl)),
                _ => None,
            };
            let reused = match pin {
                Some((store, session, ttl)) => {
                    super::affinity::pinned(
                        store,
                        strategy.as_ref(),
                        &cx,
                        request.router.id,
                        session,
                        ttl,
                    )
                    .await
                }
                None => None,
            };
            let mut displaced_pin = false;
            let reused = match reused {
                Some(kept) if strategy.displaces_pin(&cx, &kept).await => {
                    displaced_pin = true;
                    None
                }
                other => other,
            };
            let reused_pin = reused.is_some();
            let mut decided = match reused {
                Some(decided) => decided,
                None => strategy.route(&cx).await.map_err(|error| match error {
                    SmartError::Forbidden | SmartError::NoDefaultTarget => {
                        SmartFailure::TargetForbidden
                    }
                    SmartError::Config => SmartFailure::Unavailable,
                })?,
            };
            if displaced_pin {
                decided.cause = Cause::ModalityPinOverride;
            }
            let target = cx
                .resolve(&decided.target)
                .ok_or(SmartFailure::TargetForbidden)?;
            if let (Some((store, session, ttl)), false, false, false) = (
                pin,
                reused_pin || displaced_pin,
                request.dry_run,
                super::affinity::is_stand_in(decided.cause),
            ) {
                let entry = AffinityEntry {
                    target: target.group,
                    tier: decided.tier.clone(),
                };
                super::affinity::remember(store, &cx, request.router.id, session, entry, ttl).await;
            }
            let baseline = (!request.dry_run)
                .then(|| self.savings.of(request.snapshot, profile))
                .flatten();
            Ok(SmartOutcome {
                decision: RoutingDecision {
                    router_group_id: request.router.id,
                    router_type: profile.kind,
                    profile_version: profile.version,
                    cause: decided.cause,
                    tier: decided.tier,
                    classifier_model: decided.classifier_model,
                    classifier_cost: decided.classifier_cost,
                    savings_baseline_model: baseline.as_ref().map(|b| b.model.clone()),
                    savings_baseline_deployment_id: baseline.and_then(|b| b.deployment_id),
                    classifier_failure: decided.classifier_failure,
                },
                target,
                params: decided.params,
                affinity_ttl: decided.affinity_ttl,
                response_headers: decided.response_headers,
                rewritten_body: decided.rewritten_body,
            })
        })
    }

    fn learns(&self, kind: RouterKind) -> bool {
        self.feedback.contains_key(&kind)
    }

    fn observe<'a>(&'a self, turn: SmartTurn) -> BoxFuture<'a, ()> {
        match self.feedback.get(&turn.decision.router_type) {
            Some(feedback) => feedback.learn(turn),
            None => Box::pin(async {}),
        }
    }
}
