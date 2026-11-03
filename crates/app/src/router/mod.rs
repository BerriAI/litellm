//! The router (design §8.3): picks the deployment of a model group for one attempt through the
//! fixed candidate pipeline, lists the fallback groups a failure may move to, and feeds what
//! the attempts observed back into health and load.

mod candidates;
pub mod health;
pub mod provenance;

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::join_all;
use litellm_domain::admission::models::{ModelGroupKind, ResolvedModel};
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId};
use litellm_domain::router::ContinuityDomain;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::affinity::AffinityKey;
use litellm_domain::router::continuity::{ContinuityOutcome, ContinuityPolicy, continuity_outcome};
use litellm_domain::router::cooldown::AllowedFails;
use litellm_domain::router::fallback::{FallbackPolicy, fallback_chain};
use litellm_domain::router::health::{Admission, admission};
use litellm_domain::router::policy::{AffinityPolicy, RoutingPolicy};
use litellm_domain::router::select::{
    CandidateFacts, FilterReason, Selection, SelectionInput, select,
};
use litellm_domain::router::unavailable::{Unavailable, all_unavailable};
use litellm_ports::clock::{Clock, RandomDraw};
use litellm_ports::config::{DeploymentRow, GroupSettings};
use litellm_ports::health::{HealthKey, HealthStore};
use litellm_ports::provider::{Protocol, ProviderRegistry};
use tokio::time::Instant;

use crate::auth::Principal;
use crate::bridge::Bridge;
use crate::config::{Snapshot, SnapshotHandle};
use candidates::{Candidate, LocalStats, authorized, build, find_group};
use health::{Failure, HealthView, Outcome};

/// The shortest sleep of a continuity wait, so that a deployment whose probe right another
/// caller holds (recovery "now") is polled instead of spun on (E-T6-1).
const MIN_WAIT_MS: u64 = 50;
/// Weight of the newest latency sample in the moving average, in percent.
const EWMA_NEW_PERCENT: u64 = 20;
const EWMA_OLD_PERCENT: u64 = 100 - EWMA_NEW_PERCENT;

/// Controls of the request that narrow routing beyond the group's own policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RoutingControls {
    /// Route to exactly this deployment of the group.
    pub deployment_id: Option<DeploymentId>,
}

/// One routing question.
#[derive(Debug, Clone)]
pub struct RouteRequest<'a> {
    pub principal: &'a Principal,
    pub group: ResolvedModel,
    pub protocol: Protocol,
    pub controls: &'a RoutingControls,
    pub continuity: Option<ContinuityDomain>,
    pub affinity: Option<AffinityKey>,
    pub estimated_tokens: u64,
    pub tags: Vec<String>,
    pub region: Option<String>,
    /// Deployments this request already failed on.
    pub excluded: &'a BTreeSet<DeploymentId>,
}

/// The deployment to call. `probe` marks the attempt that holds the probe right of a deployment
/// whose cooldown ended; `continuity_stripped` that the continuity constraint was dropped under
/// the group's `strip` policy, so the caller must remove the state bound to it (lossy).
#[derive(Debug, Clone, PartialEq)]
pub struct RouteDecision {
    pub deployment: DeploymentRow,
    pub target_protocol: Protocol,
    pub bridge: Option<Bridge>,
    pub affinity_hit: bool,
    pub probe: bool,
    pub continuity_stripped: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RouterError {
    #[error("no deployment is available")]
    Unavailable(Unavailable),
    #[error("the deployments that can replay the request's state are unavailable")]
    PinnedTargetUnavailable,
    #[error("no deployment of the group is authorized for the caller")]
    NoAuthorizedCandidate,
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
    started: Instant,
}

impl Context<'_> {
    fn remaining_ms(&self) -> u64 {
        let left = self
            .settings
            .routing
            .timeouts
            .timeouts
            .ttft
            .saturating_sub(self.started.elapsed());
        u64::try_from(left.as_millis()).unwrap_or(u64::MAX)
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
    local: Mutex<HashMap<DeploymentId, LocalStats>>,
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
            local: Mutex::new(HashMap::new()),
        }
    }

    /// Chooses the deployment for one attempt (§8.3, ADR-017). Every decision must be settled
    /// with [`Router::observe`], which releases the in-flight count it took.
    pub async fn route(&self, req: &RouteRequest<'_>) -> Result<RouteDecision, RouterError> {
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
            self.local_stats(deployment)
        });
        let ctx = Context {
            req,
            settings,
            candidates: &candidates,
            affinity_target: self.affinity_target(req, settings).await,
            started: Instant::now(),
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
        let remaining_ms = ctx.remaining_ms();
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
        let states = join_all(ctx.candidates.iter().map(|c| self.health.state(&c.key))).await;
        let candidates = ctx
            .candidates
            .iter()
            .zip(states)
            .map(|(candidate, state)| {
                let lost = attempt.lost_probe.contains(&candidate.facts.deployment);
                let health = if lost {
                    Admission::Reject {
                        retry_at_ms: now_ms,
                    }
                } else {
                    admission(&state, now_ms, true)
                };
                CandidateFacts {
                    health,
                    ..candidate.facts.clone()
                }
            })
            .collect();
        SelectionInput {
            candidates,
            continuity: attempt.continuity.clone(),
            request_tags: ctx.req.tags.clone(),
            region: ctx.req.region.clone(),
            estimated_tokens: ctx.req.estimated_tokens,
            affinity_target: ctx.affinity_target,
            strategy: ctx.settings.routing.strategy,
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
        let (facts, candidate) = input
            .candidates
            .iter()
            .zip(ctx.candidates)
            .find(|(facts, _)| facts.deployment == deployment)
            .ok_or(RouterError::NoAuthorizedCandidate)?;
        let probe = facts.health == Admission::Probe;
        if probe && !self.take_probe(candidate, ctx.settings).await {
            attempt.lost_probe.insert(deployment);
            return Ok(None);
        }
        let (target_protocol, bridge) =
            candidate.target.ok_or(RouterError::NoAuthorizedCandidate)?;
        if !affinity_hit {
            self.remember_affinity(ctx, deployment).await;
        }
        self.begin(deployment);
        Ok(Some(RouteDecision {
            deployment: candidate.row.clone(),
            target_protocol,
            bridge,
            affinity_hit,
            probe,
            continuity_stripped: attempt.stripped,
        }))
    }

    /// The probe right of a deployment whose cooldown ended, held for one non-streaming attempt.
    async fn take_probe(&self, candidate: &Candidate<'_>, settings: &GroupSettings) -> bool {
        let ttl = settings.routing.timeouts.timeouts.total_non_stream;
        match self.store.try_probe(&candidate.key, ttl).await {
            Ok(won) => won,
            Err(error) => {
                tracing::warn!(%error, deployment = %candidate.key.deployment, "probe right unavailable, the deployment stays cooling down");
                false
            }
        }
    }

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
        fallback_chain(class, &policy)
            .into_iter()
            .map(|(_, target)| target)
            .filter(|target| *target != from)
            .filter_map(|target| match fallback_target(&snapshot, p, target, captured) {
                Ok(resolved) => Some(resolved),
                Err(reason) => {
                    tracing::info!(from = %from, target = %target, ?reason, "fallback target skipped");
                    None
                }
            })
            .collect()
    }

    /// Settles one attempt: releases its in-flight count, folds a success's latency into the
    /// deployment's average and reports the outcome to the shared health state.
    pub fn observe(&self, d: DeploymentId, outcome: AttemptOutcome) {
        let latency_ms = outcome
            .failure
            .is_none()
            .then(|| u64::try_from(outcome.latency.as_millis()).unwrap_or(u64::MAX));
        self.settle(d, latency_ms);
        let key = HealthKey {
            deployment: d,
            captured: outcome.captured.clone(),
            org: Some(outcome.org),
        };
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

    fn local_stats(&self, d: DeploymentId) -> LocalStats {
        self.local
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&d)
            .copied()
            .unwrap_or_default()
    }

    fn begin(&self, d: DeploymentId) {
        let mut local = self.local.lock().unwrap_or_else(PoisonError::into_inner);
        let stats = local.entry(d).or_default();
        stats.in_flight = stats.in_flight.saturating_add(1);
    }

    fn settle(&self, d: DeploymentId, latency_ms: Option<u64>) {
        let mut local = self.local.lock().unwrap_or_else(PoisonError::into_inner);
        let stats = local.entry(d).or_default();
        stats.in_flight = stats.in_flight.saturating_sub(1);
        if let Some(sample) = latency_ms {
            stats.ewma_latency_ms = Some(stats.ewma_latency_ms.map_or(sample, |average| {
                average
                    .saturating_mul(EWMA_OLD_PERCENT)
                    .saturating_add(sample.saturating_mul(EWMA_NEW_PERCENT))
                    / 100
            }));
        }
    }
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
