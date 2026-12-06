//! The router (design §8.3): picks the deployment of a model group for one attempt through the
//! fixed candidate pipeline, lists the fallback groups a failure may move to, and feeds what
//! the attempts observed back into health and load.

pub mod budget_window;
mod candidates;
pub mod deployment_metrics;
pub mod health;
mod load;
pub mod provenance;
pub mod queue;
pub mod smart;

use std::collections::BTreeSet;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::join_all;
use litellm_domain::admission::models::{ModelGroupKind, ResolvedModel};
use litellm_domain::cache::CachePolicy;
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId};
use litellm_domain::router::ContinuityDomain;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::affinity::AffinityKey;
use litellm_domain::router::continuity::{ContinuityOutcome, ContinuityPolicy, continuity_outcome};
use litellm_domain::router::cooldown::AllowedFails;
use litellm_domain::router::fallback::{FallbackPolicy, budget_chain, fallback_chain};
use litellm_domain::router::health::{Admission, admission};
use litellm_domain::router::lar1::{Lar1Meta, Thresholds, target_type};
use litellm_domain::router::policy::{AffinityPolicy, RoutingPolicy};
use litellm_domain::router::select::{
    CandidateFacts, FilterReason, Selection, SelectionInput, select,
};
use litellm_domain::router::strategy::Strategy;
use litellm_domain::router::timeouts::RequestBudget;
use litellm_domain::router::unavailable::{Unavailable, all_unavailable};
use litellm_ports::clock::{Clock, RandomDraw};
use litellm_ports::config::{DeploymentRow, GroupSettings, ModelGroupRow};
use litellm_ports::health::{HealthKey, HealthStore};
use litellm_ports::provider::{Protocol, ProviderRegistry};

use crate::auth::Principal;
use crate::bridge::Bridge;
use crate::config::{Snapshot, SnapshotHandle};
use crate::resources::ResourceRefSet;
use budget_window::BudgetWindows;
use candidates::{Candidate, authorized, build, credential_owner_allows, find_group};
use health::{Failure, HealthView, Outcome};
use litellm_domain::router::tag_filter::{self, TagCfg, TagFacts, TagRequest};
use litellm_domain::usage::detail::EndpointFamily;
pub use load::InFlight;
use load::Load;
use queue::{QueueRuntime, Turn};

/// The shortest sleep of a continuity wait, so that a deployment whose probe right another
/// caller holds (recovery "now") is polled instead of spun on (E-T6-1).
const MIN_WAIT_MS: u64 = 50;

/// What a request needs of a deployment beyond the protocol it speaks: a deployment that does
/// not declare it is not a candidate (§8.18.4.4, §8.18.4.6).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeploymentNeeds {
    /// The deployment serves `CompactProvider` natively.
    pub compact: bool,
    /// The provider stores conversations for the deployment.
    pub conversation_store: bool,
    /// The deployment declares `webrtc_allowed` (§8.18.3).
    pub webrtc: bool,
    /// The endpoint family of the request: a deployment whose catalog entry contradicts it is
    /// not a candidate (§8.18.2).
    pub family: Option<EndpointFamily>,
}

/// Controls of the request that narrow routing beyond the group's own policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RoutingControls {
    /// Route to exactly this deployment of the group.
    pub deployment_id: Option<DeploymentId>,
    pub needs: DeploymentNeeds,
}

/// One routing question.
#[derive(Debug, Clone)]
pub struct RouteRequest<'a> {
    pub principal: &'a Principal,
    pub group: ResolvedModel,
    pub protocol: Protocol,
    pub controls: &'a RoutingControls,
    pub continuity: Option<ContinuityDomain>,
    /// The deployment that served the stored parent Response this request continues (§8.15,
    /// appendix A.3.6 `responses_api_deployment`), read only after the parent passed its
    /// visibility checks. It is tried first when it is a candidate of this group that passes
    /// every filter, and otherwise ignored: it never widens the group or the continuity domain.
    pub origin: Option<DeploymentId>,
    pub affinity: Option<AffinityKey>,
    pub estimated_tokens: u64,
    /// The request-wide budget that retries, fallbacks and continuity waits share.
    pub budget: RequestBudget,
    pub tags: Vec<String>,
    pub region: Option<String>,
    /// Deployments this request already failed on.
    pub excluded: &'a BTreeSet<DeploymentId>,
    /// The `User-Agent` the client sent, matched by the tag regex fallback (§8.24.8).
    pub user_agent: Option<String>,
    /// The request's `metadata.lar1` (§8.24.6), read by the `lar1` strategy only.
    pub lar1: Option<Lar1Meta>,
    /// The managed resources the request references: only a deployment with an active binding
    /// of each of them is a candidate (§8.18.7.3).
    pub resources: &'a ResourceRefSet,
}

/// The deployment to call. `probe` marks the attempt that holds the probe right of a deployment
/// whose cooldown ended; `continuity_stripped` that the continuity constraint was dropped under
/// the group's `strip` policy, so the caller must remove the state bound to it (lossy).
#[derive(Debug)]
pub struct RouteDecision {
    pub deployment: DeploymentRow,
    pub target_protocol: Protocol,
    pub bridge: Option<Bridge>,
    pub affinity_hit: bool,
    pub probe: bool,
    pub continuity_stripped: bool,
    /// The request waited in the priority queue before this decision (§8.24.8).
    pub prioritized: bool,
    /// The attempt in flight; pass it to [`Router::observe`] when the attempt ends. Dropping it
    /// releases the count.
    pub in_flight: InFlight,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RouterError {
    #[error("no deployment is available")]
    Unavailable(Unavailable),
    #[error("the deployments that can replay the request's state are unavailable")]
    PinnedTargetUnavailable,
    #[error("no deployment of the group is authorized for the caller")]
    NoAuthorizedCandidate,
    #[error("no deployment matches the tags of the request")]
    NoDeploymentsWithTagRouting,
    #[error("every deployment of the group is over its provider budget")]
    NoDeploymentsWithProviderBudgetRouting,
    #[error("the request queue of the group is full")]
    QueueFull { retry_after_s: u64 },
    #[error("the request priority is not an integer from 0 to 255")]
    InvalidPriority,
}

/// Why an attempt failed, as the provider reported it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttemptFailure {
    pub status: Option<u16>,
    pub class: UpstreamErrorClass,
}

/// What one attempt came to. `group`, `captured` and `org` are the ones the attempt was routed
/// with. `probe` is [`RouteDecision::probe`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttemptOutcome {
    pub group: ModelGroupId,
    pub captured: Option<String>,
    pub org: OrgId,
    pub probe: bool,
    pub latency: Duration,
    /// Tokens the attempt used, for tpm capacity.
    pub tokens: u64,
    pub failure: Option<AttemptFailure>,
}

/// Why a fallback target was left out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Skipped {
    NotAuthorized,
    Unavailable,
    CaptureMismatch,
}

struct Context<'a> {
    req: &'a RouteRequest<'a>,
    settings: &'a GroupSettings,
    candidates: &'a [Candidate<'a>],
    affinity_target: Option<DeploymentId>,
}

impl Context<'_> {
    fn remaining_ms(&self, now_ms: u64) -> u64 {
        self.req.budget.deadline_ms.saturating_sub(now_ms)
    }
}

/// What changes while one request is routed.
struct Attempt {
    continuity: Option<ContinuityDomain>,
    stripped: bool,
    lost_probe: BTreeSet<DeploymentId>,
}

pub struct Router {
    snapshot: SnapshotHandle,
    providers: Arc<ProviderRegistry>,
    health: Arc<HealthView>,
    store: Arc<dyn HealthStore>,
    clock: Arc<dyn Clock>,
    rng: Arc<dyn RandomDraw>,
    load: Load,
    tag_cfg: TagCfg,
    windows: Option<BudgetWindows>,
    queue: Option<QueueRuntime>,
}

impl Router {
    pub fn new(
        snapshot: SnapshotHandle,
        providers: Arc<ProviderRegistry>,
        health: Arc<HealthView>,
        store: Arc<dyn HealthStore>,
        clock: Arc<dyn Clock>,
        rng: Arc<dyn RandomDraw>,
    ) -> Router {
        Router {
            snapshot,
            providers,
            health,
            store,
            clock,
            rng,
            load: Load::default(),
            tag_cfg: TagCfg::default(),
            windows: None,
            queue: None,
        }
    }

    /// The router-level tag routing settings (§8.24.8).
    pub fn with_tag_routing(mut self, cfg: TagCfg) -> Router {
        self.tag_cfg = cfg;
        self
    }

    /// Leaves deployments over their budget window out of routing (§8.24.8).
    pub fn with_budget_windows(mut self, windows: BudgetWindows) -> Router {
        self.windows = Some(windows);
        self
    }

    /// Queues a request that finds no usable deployment (§8.24.8).
    pub fn with_priority_queue(mut self, queue: QueueRuntime) -> Router {
        self.queue = Some(queue);
        self
    }

    /// The attempts of this instance in flight on `deployment`.
    pub fn in_flight(&self, deployment: DeploymentId) -> u64 {
        self.load.stats(deployment).in_flight
    }

    /// Chooses the deployment for one attempt (§8.3, ADR-017). The decision holds the attempt's
    /// in-flight count until it is dropped or passed to [`Router::observe`].
    pub async fn route(&self, req: &RouteRequest<'_>) -> Result<RouteDecision, RouterError> {
        let affinity_target = self.affinity_lookup(req).await;
        self.route_with_affinity(req, affinity_target).await
    }

    /// The deployment the request's affinity key maps to, if the group has an affinity policy.
    /// The pipeline reads it while the admission runs (D21) and passes it to
    /// [`Router::route_with_affinity`].
    pub async fn affinity_lookup(&self, req: &RouteRequest<'_>) -> Option<DeploymentId> {
        let snapshot = self.snapshot.load();
        let group = find_group(&snapshot, req.principal.org, req.group.group)?;
        let settings = group.row.settings.as_ref()?;
        self.affinity_target(req, settings).await
    }

    /// [`Router::route`] with the affinity target already read by [`Router::affinity_lookup`].
    pub async fn route_with_affinity(
        &self,
        req: &RouteRequest<'_>,
        affinity_target: Option<DeploymentId>,
    ) -> Result<RouteDecision, RouterError> {
        let snapshot = self.snapshot.load();
        let group = find_group(&snapshot, req.principal.org, req.group.group)
            .filter(|group| authorized(&snapshot, req.principal, group.row))
            .ok_or(RouterError::NoAuthorizedCandidate)?;
        let settings = group
            .row
            .settings
            .as_ref()
            .ok_or_else(|| RouterError::Unavailable(all_unavailable(None, false, 0)))?;
        let candidates = build(&snapshot, req, &group, &self.providers, |deployment| {
            self.load.stats(deployment)
        });
        let candidates = self.apply_controls(&snapshot, req, candidates)?;
        let ctx = Context {
            req,
            settings,
            candidates: &candidates,
            affinity_target,
        };
        let mut attempt = Attempt {
            continuity: req.continuity.clone(),
            stripped: false,
            lost_probe: BTreeSet::new(),
        };
        loop {
            if let Some(decision) = self.step(&ctx, &mut attempt).await? {
                return Ok(decision);
            }
        }
    }

    async fn step(
        &self,
        ctx: &Context<'_>,
        attempt: &mut Attempt,
    ) -> Result<Option<RouteDecision>, RouterError> {
        let now_ms = self.now_ms();
        let input = self.selection_input(ctx, attempt, now_ms).await;
        let remaining_ms = ctx.remaining_ms(now_ms);
        let policy = ctx.settings.routing.continuity_unavailable;
        match continuity_outcome(&input, now_ms, remaining_ms, policy) {
            ContinuityOutcome::Proceed => self.pick(ctx, attempt, &input, now_ms).await,
            ContinuityOutcome::WaitUntil(at_ms) => {
                let wait_ms = at_ms.saturating_sub(now_ms).max(MIN_WAIT_MS);
                if wait_ms > remaining_ms {
                    return unavailable_continuity(policy, attempt);
                }
                tokio::time::sleep(Duration::from_millis(wait_ms)).await;
                attempt.lost_probe.clear();
                Ok(None)
            }
            ContinuityOutcome::Strip => Ok(strip(attempt)),
            ContinuityOutcome::PinnedUnavailable => Err(RouterError::PinnedTargetUnavailable),
        }
    }

    /// The selection facts of every candidate with its current health. A deployment whose cooldown
    /// ended counts as admitted for a probe; the probe right is only taken for the deployment
    /// that is chosen, so a right is never held by a deployment that gets no request.
    async fn selection_input(
        &self,
        ctx: &Context<'_>,
        attempt: &Attempt,
        now_ms: u64,
    ) -> SelectionInput {
        let reads = join_all(ctx.candidates.iter().map(|c| self.health.read(&c.key))).await;
        let candidates = ctx
            .candidates
            .iter()
            .zip(reads)
            .map(|(candidate, read)| {
                let lost = attempt.lost_probe.contains(&candidate.facts.deployment);
                let health = if lost {
                    Admission::Reject {
                        retry_at_ms: now_ms,
                    }
                } else {
                    admission(&read.state, now_ms, true)
                };
                let remaining =
                    |capacity: Option<u64>, used: u64| capacity.map(|c| c.saturating_sub(used));
                let in_flight = candidate.facts.in_flight;
                let remaining_rpm = remaining(
                    candidate.row.rpm,
                    read.usage.requests.saturating_add(in_flight),
                );
                let remaining_tpm = remaining(candidate.row.tpm, read.usage.tokens);
                CandidateFacts {
                    health,
                    capacity_ok: remaining_rpm.is_none_or(|left| left > 0)
                        && remaining_tpm.is_none_or(|left| left > 0),
                    remaining_rpm,
                    remaining_tpm,
                    ..candidate.facts.clone()
                }
            })
            .collect();
        SelectionInput {
            candidates,
            continuity: attempt.continuity.clone(),
            region: ctx.req.region.clone(),
            estimated_tokens: ctx.req.estimated_tokens,
            origin_target: ctx.req.origin,
            affinity_target: ctx.affinity_target,
            strategy: ctx.settings.routing.strategy,
            lar1_target: lar1_target(ctx),
        }
    }

    async fn pick(
        &self,
        ctx: &Context<'_>,
        attempt: &mut Attempt,
        input: &SelectionInput,
        now_ms: u64,
    ) -> Result<Option<RouteDecision>, RouterError> {
        let (deployment, affinity_hit) = match select(input, self.rng.draw()) {
            Selection::Chosen {
                deployment,
                affinity_hit,
                ..
            } => (deployment, affinity_hit),
            Selection::Empty {
                reasons,
                earliest_recovery_ms,
                all_rate_limited,
            } => {
                return Err(empty(
                    &reasons,
                    earliest_recovery_ms,
                    all_rate_limited,
                    now_ms,
                ));
            }
        };
        let (facts, candidate, (target_protocol, bridge)) = input
            .candidates
            .iter()
            .zip(ctx.candidates)
            .find_map(|(facts, c)| {
                (facts.deployment == deployment)
                    .then_some(c.target)
                    .flatten()
                    .map(|target| (facts, c, target))
            })
            .ok_or_else(|| invariant_broken(deployment))?;
        let probe = facts.health == Admission::Probe;
        if probe && !self.take_probe(candidate, ctx.settings).await {
            attempt.lost_probe.insert(deployment);
            return Ok(None);
        }
        if ctx.req.origin == Some(deployment) {
            tracing::debug!(%deployment, group = %ctx.req.group.group, "routed to the deployment of the parent response");
        }
        self.remember_affinity(ctx, deployment).await;
        Ok(Some(RouteDecision {
            deployment: candidate.row.clone(),
            target_protocol,
            bridge,
            affinity_hit,
            probe,
            continuity_stripped: attempt.stripped,
            prioritized: false,
            in_flight: self.load.begin(deployment),
        }))
    }

    /// The probe right of a deployment whose cooldown ended, held for one non-streaming attempt.
    async fn take_probe(&self, candidate: &Candidate<'_>, settings: &GroupSettings) -> bool {
        let ttl = settings.routing.timeouts.timeouts.total_non_stream;
        match self.store.try_probe(&candidate.key, ttl).await {
            Ok(won) => {
                if won {
                    let health = Arc::clone(&self.health);
                    let key = candidate.key.clone();
                    tokio::spawn(async move { health.record_half_open(&key).await });
                }
                won
            }
            Err(error) => {
                tracing::warn!(%error, deployment = %candidate.key.deployment, "probe right unavailable, the deployment stays cooling down");
                false
            }
        }
    }

    #[tracing::instrument(name = "router.affinity_get", skip_all)]
    async fn affinity_target(
        &self,
        req: &RouteRequest<'_>,
        settings: &GroupSettings,
    ) -> Option<DeploymentId> {
        let (_, key) = affinity_of(req, settings)?;
        match self.store.affinity_get(key, req.group.group).await {
            Ok(target) => target,
            Err(error) => {
                tracing::warn!(%error, group = %req.group.group, "affinity lookup failed, routing without it");
                None
            }
        }
    }

    async fn remember_affinity(&self, ctx: &Context<'_>, deployment: DeploymentId) {
        let Some((policy, key)) = affinity_of(ctx.req, ctx.settings) else {
            return;
        };
        let ttl = Duration::from_secs(u64::from(policy.ttl_s.get()));
        if let Err(error) = self
            .store
            .affinity_set(key, ctx.req.group.group, deployment, ttl)
            .await
        {
            tracing::warn!(%error, group = %ctx.req.group.group, "affinity mapping not stored");
        }
    }

    /// The groups to try after `from` failed with `class`, in order, each one authorized for `p`
    /// again (§6.3); a target the caller may not use is skipped and traced. A wildcard target
    /// needs `captured` and is only used when its allow and deny lists admit that model. Targets
    /// of the request replace the group's generic chain.
    pub fn fallback_targets(
        &self,
        p: &Principal,
        from: ModelGroupId,
        class: UpstreamErrorClass,
        captured: Option<&str>,
        request_fallbacks: &[ModelGroupId],
    ) -> Vec<ResolvedModel> {
        let snapshot = self.snapshot.load();
        let configured = find_group(&snapshot, p.org, from)
            .and_then(|group| group.row.settings.as_ref())
            .map(|settings| settings.routing.fallbacks.clone())
            .unwrap_or_default();
        let policy = if request_fallbacks.is_empty() {
            configured
        } else {
            FallbackPolicy {
                generic: request_fallbacks.to_vec(),
                ..configured
            }
        };
        let chain = fallback_chain(class, &policy)
            .into_iter()
            .map(|(_, target)| target)
            .collect();
        authorized_targets(&snapshot, p, from, captured, chain)
    }

    /// The groups of `from`'s budget chain, in order, each one authorized for `p` again by the
    /// rules of every fallback target (§6.3, design §8.3 `budget_fallbacks`, ruling 126). The
    /// chain is the group's own; a request cannot add to it.
    pub fn budget_fallback_targets(
        &self,
        p: &Principal,
        from: ModelGroupId,
        captured: Option<&str>,
    ) -> Vec<ResolvedModel> {
        let snapshot = self.snapshot.load();
        let chain = find_group(&snapshot, p.org, from)
            .and_then(|group| group.row.settings.as_ref())
            .map(|settings| budget_chain(&settings.routing.fallbacks))
            .unwrap_or_default();
        authorized_targets(&snapshot, p, from, captured, chain)
    }

    /// The first enabled deployment of `group` that `p` may use, for an answer produced without
    /// an upstream call (a mock response); health and load are not consulted.
    pub fn any_deployment(&self, p: &Principal, group: ModelGroupId) -> Option<DeploymentRow> {
        let snapshot = self.snapshot.load();
        let view = find_group(&snapshot, p.org, group)
            .filter(|view| authorized(&snapshot, p, view.row))?;
        view.enabled(p.org)
            .find(|row| credential_owner_allows(&snapshot, p, row))
            .cloned()
    }

    /// Settles one attempt: releases its in-flight count, folds a success's latency into the
    /// deployment's average and reports the outcome and its tokens to the shared health state.
    pub fn observe(&self, in_flight: InFlight, outcome: AttemptOutcome) {
        let key = HealthKey {
            deployment: in_flight.deployment(),
            captured: outcome.captured.clone(),
            org: Some(outcome.org),
        };
        let latency_ms = outcome
            .failure
            .is_none()
            .then(|| u64::try_from(outcome.latency.as_millis()).unwrap_or(u64::MAX));
        in_flight.settle(latency_ms);
        if let Some(runtime) = &self.queue {
            let runtime = runtime.clone();
            let group = outcome.group;
            tokio::spawn(async move { runtime.wake(group).await });
        }
        let health = match outcome.failure {
            None => Outcome::Success {
                probe: outcome.probe,
            },
            Some(failure) => Outcome::Failure {
                failure: self.failure_of(&outcome, failure),
                probe: outcome.probe,
            },
        };
        self.health.record(&key, health);
        self.health.record_latency(&key, outcome.latency);
        self.health.add_tokens(&key, outcome.tokens);
    }

    /// The failure with the group's cooldown rules: `single` when the group has one enabled
    /// deployment, `lone` when it also has no fallback for this class.
    fn failure_of(&self, outcome: &AttemptOutcome, failure: AttemptFailure) -> Failure {
        let snapshot = self.snapshot.load();
        let group = find_group(&snapshot, outcome.org, outcome.group);
        let policy = group
            .as_ref()
            .and_then(|group| group.row.settings.as_ref())
            .map(|settings| settings.routing.clone())
            .unwrap_or_default();
        let single = group
            .as_ref()
            .is_some_and(|group| group.enabled_deployments() == 1);
        Failure {
            status: failure.status.unwrap_or(0),
            class: failure.class,
            single,
            lone: single && fallback_chain(failure.class, &policy.fallbacks).is_empty(),
            allowed_fails: allowed_fails(&policy, failure.class),
            cooldown_ms: policy.cooldown.cooldown_ms,
        }
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.clock.now().as_millisecond()).unwrap_or(0)
    }
}

/// The cache settings of `group` for `p`; `None` when `p` may not use the group or its settings
/// are unavailable.
pub fn group_cache_policy<'a>(
    snapshot: &'a Snapshot,
    p: &Principal,
    group: ModelGroupId,
) -> Option<&'a CachePolicy> {
    find_group(snapshot, p.org, group)
        .filter(|view| authorized(snapshot, p, view.row))
        .and_then(|view| Some(&view.row.settings.as_ref()?.cache))
}

/// The response-cache lifetime of `group` for `p`; `None` when `p` may not use the group, its
/// settings are unavailable, or the group does not cache (§8.5).
pub fn group_cache_ttl(
    snapshot: &Snapshot,
    p: &Principal,
    group: ModelGroupId,
) -> Option<NonZeroU32> {
    group_cache_policy(snapshot, p, group)?.ttl()
}

/// The semantic cache policy of `group` for `p`; `None` when `p` may not use the group, its
/// settings are unavailable, or the group has no semantic layer (§8.5).
pub fn group_semantic_policy(
    snapshot: &Snapshot,
    p: &Principal,
    group: ModelGroupId,
) -> Option<litellm_domain::cache::SemanticPolicy> {
    find_group(snapshot, p.org, group)
        .filter(|view| authorized(snapshot, p, view.row))
        .and_then(|view| view.row.settings.as_ref()?.cache.semantic())
}

/// The name of `group` when `p` may use it: what a request names to reach the group.
pub fn group_name(snapshot: &Snapshot, p: &Principal, group: ModelGroupId) -> Option<String> {
    find_group(snapshot, p.org, group)
        .filter(|view| authorized(snapshot, p, view.row))
        .map(|view| view.row.name.clone())
}

/// Where a cached result came from: the groups its path needed, the group that served it and
/// the deployment that produced it.
#[derive(Debug, Clone, Copy)]
pub struct Origin<'a> {
    pub groups: &'a [ModelGroupId],
    pub served: ModelGroupId,
    pub deployment: DeploymentId,
}

/// The routing narrowing of the request a cached result is served to.
#[derive(Debug, Clone, Copy, Default)]
pub struct OriginPins<'a> {
    pub deployment: Option<DeploymentId>,
    pub region: Option<&'a str>,
    pub tags: &'a [String],
}

/// The provider of the origin deployment when `p` may still be served a result from `origin`
/// (§8.5): every group is present and authorized for `p` by the rule the router uses, and the
/// deployment still exists in the serving group, is enabled, is visible to `p` and satisfies the
/// request's pinned deployment, region and tags as the router's candidate filter does.
pub fn origin_provider(
    snapshot: &Snapshot,
    p: &Principal,
    origin: &Origin<'_>,
    pins: &OriginPins<'_>,
) -> Option<String> {
    let groups_ok = origin.groups.iter().all(|id| {
        find_group(snapshot, p.org, *id).is_some_and(|view| authorized(snapshot, p, view.row))
    });
    if !groups_ok {
        return None;
    }
    let view = find_group(snapshot, p.org, origin.served)?;
    let row = view.deployment(origin.deployment)?;
    let usable = row.enabled
        && row.owner_org.is_none_or(|owner| owner == p.org)
        && credential_owner_allows(snapshot, p, row)
        && pins.deployment.is_none_or(|pinned| pinned == row.id)
        && pins
            .region
            .is_none_or(|region| row.region.as_deref() == Some(region))
        && (pins.tags.is_empty() || pins.tags.iter().any(|tag| row.tags.contains(tag)));
    usable.then(|| row.provider.clone())
}

fn affinity_of<'a>(
    req: &'a RouteRequest<'_>,
    settings: &'a GroupSettings,
) -> Option<(&'a AffinityPolicy, &'a AffinityKey)> {
    settings
        .routing
        .affinity
        .as_ref()
        .zip(req.affinity.as_ref())
}

fn strip(attempt: &mut Attempt) -> Option<RouteDecision> {
    attempt.continuity = None;
    attempt.stripped = true;
    None
}

/// A continuity wait that no longer fits the budget ends as the group's policy says.
fn unavailable_continuity(
    policy: ContinuityPolicy,
    attempt: &mut Attempt,
) -> Result<Option<RouteDecision>, RouterError> {
    match policy {
        ContinuityPolicy::Strip => Ok(strip(attempt)),
        ContinuityPolicy::Fail => Err(RouterError::PinnedTargetUnavailable),
    }
}

/// No candidate passed the pipeline: not authorized when every one was refused at step ①,
/// otherwise unavailable (429 when only cooldown and capacity kept them out).
fn empty(
    reasons: &[(DeploymentId, FilterReason)],
    earliest_recovery_ms: Option<u64>,
    all_rate_limited: bool,
    now_ms: u64,
) -> RouterError {
    let unauthorized = |reason: &FilterReason| matches!(reason, FilterReason::Unauthorized);
    if !reasons.is_empty() && reasons.iter().all(|(_, reason)| unauthorized(reason)) {
        return RouterError::NoAuthorizedCandidate;
    }
    RouterError::Unavailable(all_unavailable(
        earliest_recovery_ms,
        all_rate_limited,
        now_ms,
    ))
}

/// The groups of `chain` other than `from` that `p` may use as fallbacks, in order; a target the
/// caller may not use is skipped and traced.
fn authorized_targets(
    snapshot: &Snapshot,
    p: &Principal,
    from: ModelGroupId,
    captured: Option<&str>,
    chain: Vec<ModelGroupId>,
) -> Vec<ResolvedModel> {
    chain
        .into_iter()
        .filter(|target| *target != from)
        .filter_map(|target| match fallback_target(snapshot, p, target, captured) {
            Ok(resolved) => Some(resolved),
            Err(reason) => {
                tracing::info!(from = %from, target = %target, ?reason, "fallback target skipped");
                None
            }
        })
        .collect()
}

fn fallback_target(
    snapshot: &Snapshot,
    p: &Principal,
    target: ModelGroupId,
    captured: Option<&str>,
) -> Result<ResolvedModel, Skipped> {
    let group = find_group(snapshot, p.org, target)
        .filter(|group| authorized(snapshot, p, group.row))
        .ok_or(Skipped::NotAuthorized)?;
    let settings = group.row.settings.as_ref().ok_or(Skipped::Unavailable)?;
    match (group.row.kind, captured) {
        (ModelGroupKind::Exact, _) => Ok(ResolvedModel {
            group: target,
            captured: None,
        }),
        (ModelGroupKind::Wildcard, Some(model))
            if settings
                .wildcard
                .as_ref()
                .is_some_and(|policy| policy.admits(model)) =>
        {
            Ok(ResolvedModel {
                group: target,
                captured: Some(model.to_owned()),
            })
        }
        (ModelGroupKind::Wildcard, _) => Err(Skipped::CaptureMismatch),
        (ModelGroupKind::SmartRouter, _) => Err(Skipped::Unavailable),
    }
}

/// Deployment-level `allowed_fails` does not exist; the group's policy is its numeric limit, or
/// the limit of the failure's class, and a policy without a numeric limit when only other classes
/// are configured.
fn allowed_fails(policy: &RoutingPolicy, class: UpstreamErrorClass) -> Option<AllowedFails> {
    let cooldown = &policy.cooldown;
    match (
        cooldown.allowed_fails_per_class.get(&class),
        cooldown.allowed_fails,
    ) {
        (Some(limit), _) => Some(AllowedFails {
            limit: Some(*limit),
            configured_for_class: true,
        }),
        (None, Some(limit)) => Some(AllowedFails {
            limit: Some(limit),
            configured_for_class: false,
        }),
        (None, None) if !cooldown.allowed_fails_per_class.is_empty() => Some(AllowedFails {
            limit: None,
            configured_for_class: false,
        }),
        (None, None) => None,
    }
}

/// The chosen deployment is always among the candidates and reachable; if that ever fails the
/// request is unavailable and the broken invariant is logged.
fn invariant_broken(deployment: DeploymentId) -> RouterError {
    tracing::error!(%deployment, "selection chose a deployment that is not a reachable candidate");
    RouterError::Unavailable(all_unavailable(None, false, 0))
}

/// The row of `group` when `p` may use it (own private group, or a granted global one that its
/// `allowed_models` admit).
pub fn group_row<'a>(
    snapshot: &'a Snapshot,
    p: &Principal,
    group: ModelGroupId,
) -> Option<&'a ModelGroupRow> {
    find_group(snapshot, p.org, group)
        .filter(|view| authorized(snapshot, p, view.row))
        .map(|view| view.row)
}

/// The enabled deployments of `group` that `p` may use, in snapshot order; none when `p` may not
/// use the group.
pub fn group_deployments(
    snapshot: &Snapshot,
    p: &Principal,
    group: ModelGroupId,
) -> Vec<DeploymentRow> {
    find_group(snapshot, p.org, group)
        .filter(|view| authorized(snapshot, p, view.row))
        .map(|view| {
            view.enabled(p.org)
                .filter(|row| credential_owner_allows(snapshot, p, row))
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

/// The deployment `id` as `org` sees it, enabled or not: the gateway-wide ones and the
/// organization's own. A resource's copy stays on a deployment that was switched off.
pub fn deployment_row(snapshot: &Snapshot, org: OrgId, id: DeploymentId) -> Option<&DeploymentRow> {
    snapshot
        .global
        .deployments
        .iter()
        .find(|row| row.id == id && row.owner_org.is_none_or(|owner| owner == org))
        .or_else(|| {
            snapshot
                .orgs
                .get(&org)?
                .deployments
                .iter()
                .find(|row| row.id == id)
        })
}

/// The deployment type the `lar1` strategy looks for: the request's `metadata.lar1` against the
/// group's thresholds (invalid thresholds are refused when the group is written, so the defaults
/// here only cover a group stored before that rule).
fn lar1_target(ctx: &Context<'_>) -> Option<&'static str> {
    let routing = &ctx.settings.routing;
    (routing.strategy == Strategy::Lar1).then(|| {
        let thresholds = Thresholds::from_args(&routing.strategy_args).unwrap_or_default();
        let meta = ctx.req.lar1.clone().unwrap_or_default();
        target_type(&meta, &thresholds)
    })
}

/// What the router adds to selection beyond the fixed pipeline of the domain: tag routing and
/// the budget window (§8.24.8), and the priority queue.
impl Router {
    /// Narrows the candidates by the request's tags and then by the budget windows. Candidates
    /// the caller is not authorized for stay in the list (step ① rejects them with its own
    /// reason); only the authorized ones take part in either filter.
    fn apply_controls<'a>(
        &self,
        snapshot: &Snapshot,
        req: &RouteRequest<'_>,
        candidates: Vec<Candidate<'a>>,
    ) -> Result<Vec<Candidate<'a>>, RouterError> {
        let pool: Vec<usize> = candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| c.facts.authorized)
            .map(|(index, _)| index)
            .collect();
        if pool.is_empty() {
            return Ok(candidates);
        }
        let facts: Vec<TagFacts> = pool
            .iter()
            .filter_map(|index| candidates.get(*index))
            .map(|c| {
                let routing = &c.row.params.tag_routing;
                TagFacts {
                    tags: c.row.tags.clone(),
                    enable_tag_filtering: routing.enable_tag_filtering,
                    tag_regex: routing.tag_regex.clone(),
                    allow_fail_open: routing.allow_fail_open,
                }
            })
            .collect();
        let request = TagRequest {
            requested: req.tags.clone(),
            inherited: inherited_tags(snapshot, req.principal),
            // A request that names tags asks for tag filtering; it has no separate flag.
            enable_tag_filtering: (!req.tags.is_empty()).then_some(true),
            user_agent: req.user_agent.clone(),
        };
        let by_tag = tag_filter::select(&facts, &request, &self.tag_cfg)
            .map_err(|_| RouterError::NoDeploymentsWithTagRouting)?;
        let tagged: BTreeSet<usize> = by_tag
            .into_iter()
            .filter_map(|position| pool.get(position).copied())
            .collect();
        let mut kept = Vec::new();
        let mut budget_dropped = false;
        let mut authorized_kept = false;
        for (index, candidate) in candidates.into_iter().enumerate() {
            if !candidate.facts.authorized {
                kept.push(candidate);
            } else if !tagged.contains(&index) {
                continue;
            } else if !self
                .windows
                .as_ref()
                .is_some_and(|windows| windows.excludes(candidate.row))
            {
                authorized_kept = true;
                kept.push(candidate);
            } else {
                budget_dropped = true;
            }
        }
        if budget_dropped && !authorized_kept {
            return Err(RouterError::NoDeploymentsWithProviderBudgetRouting);
        }
        Ok(kept)
    }
}

/// The tags the key, team and project always bring (§6.1 `default_tags`).
fn inherited_tags(snapshot: &Snapshot, principal: &Principal) -> Vec<String> {
    let team = snapshot
        .orgs
        .get(&principal.org)
        .and_then(|config| config.teams.iter().find(|team| team.id == principal.team));
    principal
        .key_admission
        .default_tags
        .iter()
        .chain(team.iter().flat_map(|team| team.default_tags.iter()))
        .cloned()
        .collect()
}

impl Router {
    /// [`Router::route_with_affinity`], and when every deployment is cooling down or at capacity
    /// and a queue is configured, the wait in the group's priority queue (§8.24.8). The wait
    /// counts against `req.budget`; when it ends the failure is the 429 of the original
    /// refusal. `priority` is the request's raw priority.
    pub async fn route_queued(
        &self,
        req: &RouteRequest<'_>,
        affinity_target: Option<DeploymentId>,
        priority: Option<&str>,
        drop_params: bool,
    ) -> Result<RouteDecision, RouterError> {
        let refusal = match self.route_with_affinity(req, affinity_target).await {
            Err(RouterError::Unavailable(refusal)) if refusal.status == 429 => refusal,
            other => return other,
        };
        let Some(runtime) = &self.queue else {
            return Err(RouterError::Unavailable(refusal));
        };
        let priority = runtime
            .parse(priority, drop_params)
            .map_err(|_| RouterError::InvalidPriority)?;
        let now_ms = self.now_ms();
        let group = req.group.group;
        let member = runtime.next_member(now_ms);
        let entered = runtime
            .enter(group, principal_id(req.principal), member, priority, now_ms)
            .await;
        let place = match entered {
            Ok(Some(place)) => place,
            Ok(None) => return Err(RouterError::Unavailable(refusal)),
            Err(_) => {
                return Err(RouterError::QueueFull {
                    retry_after_s: refusal.retry_after_s.max(1),
                });
            }
        };
        let mut wakes = runtime.subscribe(group).await;
        loop {
            let left = Duration::from_millis(req.budget.deadline_ms.saturating_sub(self.now_ms()));
            match runtime.head(&place, &mut wakes, left).await {
                Turn::Head => match self.route_with_affinity(req, affinity_target).await {
                    Ok(mut decision) => {
                        decision.prioritized = true;
                        drop(place);
                        runtime.wake(group).await;
                        return Ok(decision);
                    }
                    Err(RouterError::Unavailable(again)) if again.status == 429 => {
                        // A head that only its own constraints (tags, region, pin, resources)
                        // keep without a deployment must not hold the places behind it while
                        // the group has an open deployment: it leaves with its 429.
                        if self.open_for_others(req).await {
                            drop(place);
                            runtime.wake(group).await;
                            return Err(RouterError::Unavailable(again));
                        }
                        let left = Duration::from_millis(
                            req.budget.deadline_ms.saturating_sub(self.now_ms()),
                        );
                        if left.is_zero() {
                            return Err(RouterError::Unavailable(again));
                        }
                        runtime.idle(&mut wakes, left).await;
                    }
                    Err(other) => return Err(other),
                },
                Turn::TimedOut => return Err(RouterError::Unavailable(refusal)),
                Turn::Unavailable => return Err(RouterError::Unavailable(refusal)),
            }
        }
    }
}

/// An opaque id of the caller for the per-principal queue cap: its key, else its user, else its
/// organization.
fn principal_id(principal: &Principal) -> String {
    principal
        .key
        .map(|key| key.to_string())
        .or_else(|| principal.user.map(|user| user.to_string()))
        .unwrap_or_else(|| principal.org.to_string())
}

impl Router {
    /// Whether the request's group has a deployment that selection would take for a request
    /// without constraints of its own (no tags, region, pinned deployment, referenced resources
    /// or excluded deployments). Nothing is taken: no probe right, no in-flight count.
    async fn open_for_others(&self, req: &RouteRequest<'_>) -> bool {
        let snapshot = self.snapshot.load();
        let controls = RoutingControls::default();
        let excluded = BTreeSet::new();
        let resources = ResourceRefSet::default();
        let mut neutral: RouteRequest<'_> = req.clone();
        neutral.tags = Vec::new();
        neutral.region = None;
        neutral.continuity = None;
        neutral.affinity = None;
        neutral.controls = &controls;
        neutral.excluded = &excluded;
        neutral.resources = &resources;
        let Some(group) = find_group(&snapshot, req.principal.org, req.group.group)
            .filter(|group| authorized(&snapshot, req.principal, group.row))
        else {
            return false;
        };
        let Some(settings) = group.row.settings.as_ref() else {
            return false;
        };
        let built = build(&snapshot, &neutral, &group, &self.providers, |deployment| {
            self.load.stats(deployment)
        });
        let Ok(candidates) = self.apply_controls(&snapshot, &neutral, built) else {
            return false;
        };
        let ctx = Context {
            req: &neutral,
            settings,
            candidates: &candidates,
            affinity_target: None,
        };
        let attempt = Attempt {
            continuity: None,
            stripped: false,
            lost_probe: BTreeSet::new(),
        };
        let input = self.selection_input(&ctx, &attempt, self.now_ms()).await;
        matches!(select(&input, self.rng.draw()), Selection::Chosen { .. })
    }
}
