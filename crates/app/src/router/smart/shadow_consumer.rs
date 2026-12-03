//! The consumer that decides which settled user turns a shadow evaluation replays (design §8.24.7).
//! It reads `usage` events from the event log like any internal consumer, keeps only the turns of
//! the caller itself (a sub-call of the router, of a replay or of a judge has another origin and is
//! never sampled), and for each active leg whose target the turn belongs to applies the sampling
//! formula, reads the staged body and hands the replay to the runner. Every request that falls out
//! on the way is counted in the funnel of its leg, never dropped silently.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::billing::UsageOrigin;
use litellm_domain::ids::{ModelGroupId, OrgId};
use litellm_domain::integrations::{DeliveryError, EventBody, EventKind, IntegrationEvent};
use litellm_domain::smart_routing::shadow::{Staged, StagedTurn};
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::event::{UsageEvent, UsageEventStatus};
use litellm_ports::shadow_evals::{ActiveLeg, ShadowEvalRunRepo};

use super::shadow_jobs::{ActiveLegs, FunnelCounters, Stage};
use super::shadow_runner::{Arm, ReplayCalls, ReplayWork, ShadowRunner};
use super::shadow_stage::{StagedTurns, sampled};
use crate::auth::{Principal, key_allows_model};
use crate::config::SnapshotHandle;
use crate::guardrails::logging::LoggedPrincipals;
use crate::integrations::InternalConsumer;

pub const SHADOW_EVAL_CONSUMER_NAME: &str = "smart_router_shadow_eval";

const CONSUMED: &[EventKind] = &[EventKind::Usage];

/// The names a model group answers to as the model of a call.
pub trait GroupNames: Send + Sync {
    /// The name of `group` among the groups visible to `org`; `None` when there is no such group.
    fn name_of(&self, org: OrgId, group: ModelGroupId) -> Option<String>;
}

/// Group names from the published configuration snapshot.
pub struct SnapshotGroupNames(pub SnapshotHandle);

impl GroupNames for SnapshotGroupNames {
    fn name_of(&self, org: OrgId, group: ModelGroupId) -> Option<String> {
        let snapshot = self.0.load();
        let own = snapshot
            .orgs
            .get(&org)
            .map(|config| config.model_groups.as_slice())
            .unwrap_or_default();
        snapshot
            .global
            .model_groups
            .iter()
            .chain(own)
            .find(|row| row.id == group)
            .map(|row| row.name.clone())
    }
}

/// Which arms the key of the sampled request may call: a replay never reaches a model the original
/// key may not use.
pub trait ArmAccess: Send + Sync {
    /// One answer per model, in order. A key whose allow-list cannot be read (deleted, or the read
    /// failed) allows none.
    fn allowed<'a>(
        &'a self,
        principal: &'a Principal,
        models: &'a [String],
    ) -> BoxFuture<'a, Vec<bool>>;
}

/// [`ArmAccess`] from the key row and the configuration snapshot.
pub struct KeyArmAccess<R> {
    pub repo: R,
    pub snapshot: SnapshotHandle,
}

impl<R: ShadowEvalRunRepo> ArmAccess for KeyArmAccess<R> {
    fn allowed<'a>(
        &'a self,
        principal: &'a Principal,
        models: &'a [String],
    ) -> BoxFuture<'a, Vec<bool>> {
        Box::pin(async move {
            let Some(key) = principal.key else {
                return vec![true; models.len()];
            };
            let listed = match self.repo.key_allowed_models(key).await {
                Ok(Some(listed)) => listed,
                Ok(None) => {
                    tracing::warn!(%key, "the key of a sampled request is gone; its replays are withheld");
                    return vec![false; models.len()];
                }
                Err(error) => {
                    tracing::warn!(%key, %error, "the key allow-list is unreadable; its replays are withheld");
                    return vec![false; models.len()];
                }
            };
            let snapshot = self.snapshot.load();
            models
                .iter()
                .map(|model| key_allows_model(&snapshot, principal, &listed, model))
                .collect()
        })
    }
}

/// A settled turn of the caller itself on a model group, or `None` for anything else.
fn turn_of(event: &IntegrationEvent) -> Option<UsageEvent> {
    let usage = match &event.body {
        EventBody::Usage(usage) => usage.as_ref().clone(),
        EventBody::Other(value) => serde_json::from_value(value.clone()).ok()?,
    };
    (usage.origin == UsageOrigin::User
        && usage.status == UsageEventStatus::Settled
        && matches!(usage.detail, UsageDetail::Llm { .. }))
    .then_some(usage)
}

/// The arms of `leg` that replay the turn, or `None` when the leg does not apply to it: a forward
/// leg replays the requests no candidate router served, through every candidate router and within
/// its request models; a reverse leg replays the requests its router served, on the fixed
/// baseline model.
fn arms_of(
    leg: &ActiveLeg,
    staged: &StagedTurn,
    (names, org): (&dyn GroupNames, OrgId),
) -> Option<Vec<Arm>> {
    if leg.reverse {
        let router = *leg.routers.first()?;
        if staged.router != Some(router) {
            return None;
        }
        let model = leg.baseline_model.clone()?;
        return Some(vec![Arm { router, model }]);
    }
    if staged
        .router
        .is_some_and(|router| leg.routers.contains(&router))
    {
        return None;
    }
    if !leg.models.is_empty() && !leg.models.contains(&staged.requested_model) {
        return None;
    }
    Some(
        leg.routers
            .iter()
            .filter_map(|router| {
                names.name_of(org, *router).map(|model| Arm {
                    router: *router,
                    model,
                })
            })
            .collect(),
    )
}

/// The stores the consumer reads a turn, its principal, group names and arm access from.
type TurnSources = (
    Arc<dyn StagedTurns>,
    Arc<dyn LoggedPrincipals>,
    Arc<dyn GroupNames>,
    Arc<dyn ArmAccess>,
);

/// Samples settled user turns for the active shadow evaluation legs and hands them to the runner.
pub struct ShadowEvalConsumer<C, R> {
    legs: Arc<ActiveLegs>,
    staged: Arc<dyn StagedTurns>,
    principals: Arc<dyn LoggedPrincipals>,
    names: Arc<dyn GroupNames>,
    access: Arc<dyn ArmAccess>,
    runner: Arc<ShadowRunner<C, R>>,
    funnel: Arc<FunnelCounters>,
}

impl<C: ReplayCalls + 'static, R: ShadowEvalRunRepo + 'static> ShadowEvalConsumer<C, R> {
    pub fn new(
        (legs, funnel): (Arc<ActiveLegs>, Arc<FunnelCounters>),
        (staged, principals, names, access): TurnSources,
        runner: Arc<ShadowRunner<C, R>>,
    ) -> ShadowEvalConsumer<C, R> {
        ShadowEvalConsumer {
            legs,
            staged,
            principals,
            names,
            access,
            runner,
            funnel,
        }
    }

    fn count_all(&self, legs: &[ActiveLeg], stage: Stage) {
        for leg in legs {
            self.funnel.add(leg.id, stage);
        }
    }

    async fn consider(&self, usage: &UsageEvent) {
        let matching = self.legs.of_request(usage.key, usage.team, usage.user);
        if matching.is_empty() {
            return;
        }
        let (picked, skipped): (Vec<_>, Vec<_>) = matching
            .into_iter()
            .partition(|leg| sampled(leg, usage.request_id));
        self.count_all(&skipped, Stage::NotSampled);
        if picked.is_empty() {
            return;
        }
        let turn = match self
            .staged
            .read(usage.org, usage.team, usage.request_id)
            .await
        {
            Ok(Some(Staged::Turn(turn))) => *turn,
            Ok(Some(Staged::Unjudgeable)) => {
                self.count_all(&picked, Stage::Unjudgeable);
                return;
            }
            Ok(None) | Err(_) => {
                self.count_all(&picked, Stage::Withheld);
                return;
            }
        };
        let Some(billee) = self.principals.principal(usage).await else {
            self.count_all(&picked, Stage::Withheld);
            return;
        };
        let UsageDetail::Llm { cache_hit, .. } = &usage.detail else {
            return;
        };
        for leg in picked {
            let Some(arms) = arms_of(&leg, &turn, (self.names.as_ref(), usage.org)) else {
                self.funnel.add(leg.id, Stage::NotSampled);
                continue;
            };
            if arms.is_empty() {
                tracing::warn!(leg = %leg.id, "no candidate router of the leg is visible to the sampled request");
                self.funnel.add(leg.id, Stage::Withheld);
                continue;
            }
            let models: Vec<String> = arms.iter().map(|arm| arm.model.clone()).collect();
            let permitted = self.access.allowed(&billee.principal, &models).await;
            let (arms, refused): (Vec<_>, Vec<_>) = arms
                .into_iter()
                .zip(permitted)
                .partition(|(_, allowed)| *allowed);
            for _ in &refused {
                self.funnel.add(leg.id, Stage::Withheld);
            }
            let arms: Vec<Arm> = arms.into_iter().map(|(arm, _)| arm).collect();
            if arms.is_empty() {
                continue;
            }
            self.runner.submit(ReplayWork {
                leg,
                request: usage.request_id,
                principal: Arc::clone(&billee.principal),
                staged: turn.clone(),
                real_cost: usage.cost.amount(),
                real_cache_hit: *cache_hit,
                arms,
            });
        }
    }
}

impl<C: ReplayCalls + 'static, R: ShadowEvalRunRepo + 'static> InternalConsumer
    for ShadowEvalConsumer<C, R>
{
    fn name(&self) -> &'static str {
        SHADOW_EVAL_CONSUMER_NAME
    }

    fn consumes(&self) -> &'static [EventKind] {
        CONSUMED
    }

    fn handle<'a>(
        &'a self,
        batch: &'a [IntegrationEvent],
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(async move {
            for event in batch {
                if let Some(usage) = turn_of(event) {
                    self.consider(&usage).await;
                }
            }
            Ok(())
        })
    }
}
