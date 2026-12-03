//! Contracts of the shadow evaluation jobs (design §8.24.7): what the management API reads and
//! writes. A job is a set of legs sharing a `group_id`, one leg per target; each leg has its own
//! budget, funnel and stop state.

use std::future::Future;

use jiff::Timestamp;
use litellm_domain::ids::{ModelGroupId, OrgId, ShadowEvalJobId, UserId};
use rust_decimal::Decimal;
use ulid::Ulid;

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

    /// Stops every active leg of the job; returns how many were stopped.
    fn stop(
        &self,
        audit: &AuditEntry,
        group_id: Ulid,
        by: Option<UserId>,
    ) -> impl Future<Output = Result<u64, ShadowEvalStoreError>> + Send;
}
