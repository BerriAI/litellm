//! Contracts of the shadow evaluation jobs (design §8.24.7): what the management API reads and
//! writes. A job is a set of legs sharing a `group_id`, one leg per target; each leg has its own
//! budget, funnel and stop state.

use std::future::Future;

use jiff::Timestamp;
use litellm_domain::ids::{ApiKeyId, ModelGroupId, OrgId, ShadowEvalJobId, UserId};
use rust_decimal::Decimal;
use ulid::Ulid;

use crate::jobs::{LeaderEpoch, LeaderLease};
use crate::tenancy::AuditEntry;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ShadowEvalStoreError {
    #[error("shadow evaluation storage failed: {0}")]
    Db(String),
    #[error("stored shadow evaluation data is unreadable: {0}")]
    Corrupt(String),
    /// A target already has an active leg of this direction.
    #[error("a target already has an active leg of this direction")]
    ActiveLeg,
    /// A newer leader was elected; nothing was closed.
    #[error("leader epoch {mine} is stale, the current epoch is {current}")]
    Fenced {
        mine: LeaderEpoch,
        current: LeaderEpoch,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetKind {
    Key,
    Team,
    User,
}

impl TargetKind {
    pub fn name(self) -> &'static str {
        match self {
            TargetKind::Key => "key",
            TargetKind::Team => "team",
            TargetKind::User => "user",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Target {
    pub kind: TargetKind,
    pub id: Ulid,
}

/// A router group as the start rules see it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouterFacts {
    pub id: ModelGroupId,
    pub name: String,
    /// `None`: a gateway-wide router.
    pub owner: Option<OrgId>,
    /// The model groups its profile sends requests to.
    pub tier_targets: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewLeg {
    pub id: ShadowEvalJobId,
    pub target: Target,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewJob {
    pub group_id: Ulid,
    pub owner: Option<OrgId>,
    pub routers: Vec<ModelGroupId>,
    pub models: Vec<String>,
    pub reverse: bool,
    pub baseline_model: Option<String>,
    pub judge_model: String,
    pub shadow_percentage: Decimal,
    pub max_budget: Decimal,
    pub ends_at: Timestamp,
    pub created_by: Option<UserId>,
    pub legs: Vec<NewLeg>,
}

/// What attempts recorded for one leg.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LegOutcomes {
    pub real: u64,
    pub shadow: u64,
    pub tie: u64,
    pub error: u64,
    pub judge_cost: Decimal,
    pub shadow_cost: Decimal,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LegFunnel {
    pub not_sampled: u64,
    pub unjudgeable: u64,
    pub shed: u64,
    pub withheld: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LegRow {
    pub id: ShadowEvalJobId,
    pub group_id: Ulid,
    pub owner: Option<OrgId>,
    pub target: Target,
    pub routers: Vec<ModelGroupId>,
    pub models: Vec<String>,
    pub reverse: bool,
    pub baseline_model: Option<String>,
    pub judge_model: String,
    pub shadow_percentage: Decimal,
    pub max_budget: Option<Decimal>,
    pub created_at: Timestamp,
    pub ends_at: Timestamp,
    pub stopped_at: Option<Timestamp>,
    pub funnel: LegFunnel,
    pub outcomes: LegOutcomes,
}

/// The judged attempts (error attempts left out) of one leg that share a tier, the model that
/// served the real arm and a router arm: the cell every summary of a job is folded from.
#[derive(Debug, Clone, PartialEq)]
pub struct AttemptCell {
    pub leg: ShadowEvalJobId,
    /// `None`: the real turn was not classified.
    pub tier: Option<String>,
    pub real_model: Option<String>,
    pub router: Option<ModelGroupId>,
    pub turns: u64,
    pub real_wins: u64,
    pub shadow_wins: u64,
    pub ties: u64,
    /// The sum and the number of the judge confidences that were recorded.
    pub confidence_sum: f64,
    pub confidences: u64,
    /// What the real arm cost on the turns the response cache did not serve: the call plus the
    /// classifier cost that was reported.
    pub real_spend: Decimal,
    /// What the shadow arm cost on the same turns, the judge left out.
    pub shadow_spend: Decimal,
    pub cache_hit_turns: u64,
    /// Judged turns whose real-arm classifier cost was not recorded: the real spend counts it as
    /// nothing, so a reader can see how many turns that applies to.
    pub unpriced_turns: u64,
}

/// Which jobs a read may return: every one, or only those owned by these organizations (a job of
/// a gateway-wide router is then out of reach).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobVisibility {
    All,
    Orgs(Vec<OrgId>),
}

pub trait ShadowEvalAdminRepo: Send + Sync {
    /// The live router groups `names` resolve to in the scope of `scope` (an organization's own
    /// group shadows a gateway-wide one of the same name). A name that is not a router group is
    /// left out.
    fn routers(
        &self,
        scope: Option<OrgId>,
        names: &[String],
    ) -> impl Future<Output = Result<Vec<RouterFacts>, ShadowEvalStoreError>> + Send;

    /// The organizations a target belongs to: its own for a key or a team, the memberships for a
    /// user. Empty when the target does not exist.
    fn target_orgs(
        &self,
        target: Target,
    ) -> impl Future<Output = Result<Vec<OrgId>, ShadowEvalStoreError>> + Send;

    /// Stops the legs that are past their end or have no budget left, then writes the job: its
    /// legs, their funnel rows and their budget accounts, in one transaction. `ActiveLeg` when a
    /// target still has an active leg of the direction.
    fn start(
        &self,
        audit: &AuditEntry,
        job: &NewJob,
    ) -> impl Future<Output = Result<(), ShadowEvalStoreError>> + Send;

    /// The legs of the jobs `visible` allows, grouped by job and ordered by job id after
    /// `after`; at most `limit` jobs.
    fn list(
        &self,
        visible: &JobVisibility,
        after: Option<Ulid>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<LegRow>, ShadowEvalStoreError>> + Send;

    /// The legs of job `group_id`; empty when there is none.
    fn get(
        &self,
        group_id: Ulid,
    ) -> impl Future<Output = Result<Vec<LegRow>, ShadowEvalStoreError>> + Send;

    /// The judged attempts of job `group_id`, one cell per leg, tier, real-arm model and router
    /// arm; empty when nothing was judged yet.
    fn judged_cells(
        &self,
        group_id: Ulid,
    ) -> impl Future<Output = Result<Vec<AttemptCell>, ShadowEvalStoreError>> + Send;

    /// The text of the most recent error attempt of job `group_id` (latest `created_at`, then
    /// highest id): an error code or message the gateway wrote itself, never an upstream body.
    /// `None` when no attempt failed or the failed one recorded no text.
    fn last_error(
        &self,
        group_id: Ulid,
    ) -> impl Future<Output = Result<Option<String>, ShadowEvalStoreError>> + Send;

    /// The display name of each leg's target that is not deleted and has one: a key's name, a
    /// team's name, a user's email. A leg whose target has none is left out.
    fn target_names(
        &self,
        group_id: Ulid,
    ) -> impl Future<Output = Result<Vec<(ShadowEvalJobId, String)>, ShadowEvalStoreError>> + Send;

    /// Stops every active leg of the job; returns how many were stopped.
    fn stop(
        &self,
        audit: &AuditEntry,
        group_id: Ulid,
        by: Option<UserId>,
    ) -> impl Future<Output = Result<u64, ShadowEvalStoreError>> + Send;
}

/// A leg that may sample requests now: not stopped, not past its end, under its attempt valve,
/// with a hard budget. A leg without a budget is never served.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveLeg {
    pub id: ShadowEvalJobId,
    pub target: Target,
    pub routers: Vec<ModelGroupId>,
    /// The request model groups a forward leg is limited to; empty means every group.
    pub models: Vec<String>,
    pub reverse: bool,
    pub baseline_model: Option<String>,
    pub judge_model: String,
    pub shadow_percentage: Decimal,
    pub max_budget: Decimal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttemptOutcome {
    Real,
    Shadow,
    Tie,
    Error,
}

impl AttemptOutcome {
    pub fn name(self) -> &'static str {
        match self {
            AttemptOutcome::Real => "real",
            AttemptOutcome::Shadow => "shadow",
            AttemptOutcome::Tie => "tie",
            AttemptOutcome::Error => "error",
        }
    }
}

/// One arm of one sampled request: a verdict, or why there is none.
#[derive(Debug, Clone, PartialEq)]
pub struct NewAttempt {
    pub leg: ShadowEvalJobId,
    pub request: Ulid,
    pub router: ModelGroupId,
    pub outcome: AttemptOutcome,
    pub tier: Option<String>,
    pub real_model: Option<String>,
    pub shadow_model: Option<String>,
    pub confidence: Option<f64>,
    pub judge_cost: Decimal,
    pub shadow_cost: Decimal,
    pub real_cost: Option<Decimal>,
    /// `None`: the classifier did not report a cost (never booked as zero).
    pub real_classifier_cost: Option<Decimal>,
    pub shadow_classifier_cost: Option<Decimal>,
    pub real_cache_hit: bool,
    pub error: Option<String>,
}

/// What the runtime of the jobs reads and writes: the legs that may sample, the append-only
/// attempts, the funnel counters and the close of the legs that ended.
pub trait ShadowEvalRunRepo: Send + Sync {
    fn active_legs(
        &self,
    ) -> impl Future<Output = Result<Vec<ActiveLeg>, ShadowEvalStoreError>> + Send;

    /// Whether the arm of `router` already has an attempt for the request.
    fn attempt_recorded(
        &self,
        leg: ShadowEvalJobId,
        request: Ulid,
        router: ModelGroupId,
    ) -> impl Future<Output = Result<bool, ShadowEvalStoreError>> + Send;

    /// Appends the attempt; `false` when the arm already had one (nothing is written).
    fn record_attempt(
        &self,
        attempt: &NewAttempt,
    ) -> impl Future<Output = Result<bool, ShadowEvalStoreError>> + Send;

    /// Adds to the funnel rows; the add is commutative, so every instance flushes its own.
    fn add_funnel(
        &self,
        deltas: &[(ShadowEvalJobId, LegFunnel)],
    ) -> impl Future<Output = Result<(), ShadowEvalStoreError>> + Send;

    /// The model names the key itself allows (an empty list inherits the layers above); `None`
    /// when the key row no longer exists.
    fn key_allowed_models(
        &self,
        key: ApiKeyId,
    ) -> impl Future<Output = Result<Option<Vec<String>>, ShadowEvalStoreError>> + Send;

    /// Stamps `stopped_at` on every leg past its end or without budget left and returns them.
    fn close_due(
        &self,
        lease: &LeaderLease,
    ) -> impl Future<Output = Result<Vec<ShadowEvalJobId>, ShadowEvalStoreError>> + Send;
}
