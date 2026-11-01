//! Billing ledger transactions (design §8.2, §8.7, §8.7.1, §8.18.1; plan D3–D6, D32, D33).
//!
//! Each method is one PostgreSQL transaction whose statement count is fixed by adr_007 §1.
//! The admission batch carries resolved budget scopes and attribution, not a `Principal`: the
//! application resolves those from the principal and the configuration snapshot (D32).

use std::future::Future;

use litellm_domain::billing::{
    BillingEvent, BillingOpState, ChargePolicy, OperationRole, SettlementContract, Slot,
    UsageOrigin,
};
use litellm_domain::cost::apply::CostBreakdown;
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::ids::{
    ApiKeyId, DeploymentId, EndUserId, InstanceId, MembershipId, OperationId, OrgId, ProjectId,
    RequestId, TagId, TeamId, UserId,
};
use litellm_domain::limits::{Budget, LimitScope};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::detail::UsageDetail;

/// The idempotency key of one operation: `(request_id, attempt_index, part_index, slot)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OperationKey {
    pub request_id: RequestId,
    pub attempt_index: u16,
    pub part_index: u32,
    pub slot: Slot,
}

/// Where the budget period of an admission comes from (D6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeriodAnchor {
    /// The admission transaction's `transaction_timestamp()`: the root request's first admission.
    Transaction,
    /// The `period_anchor` of the request's first admitted operation (later attempts, parts and
    /// slots); admission fails with `RootMissing` when the request has none.
    Root,
}

/// Who the operations are billed to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attribution {
    pub org: OrgId,
    pub team: TeamId,
    pub project: Option<ProjectId>,
    pub key: Option<ApiKeyId>,
    pub user: Option<UserId>,
    pub membership: Option<MembershipId>,
    pub end_user: Option<EndUserId>,
    /// Effective tags as `(id, name)`.
    pub tags: Vec<(TagId, String)>,
}

/// One effective budget scope of the admission, in scope-expansion order. The account's period
/// is `budget.period`; its start is derived by the repository from the period anchor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetScope {
    pub scope: LimitScope,
    pub budget: Budget,
    /// The owning entity's `version` in the snapshot (D5).
    pub policy_version: u64,
}

/// One operation to admit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperationSpec {
    pub key: OperationKey,
    pub role: OperationRole,
    pub parent: Option<OperationKey>,
    pub origin: UsageOrigin,
    pub resource: ResourceRef,
    pub deployment: Option<DeploymentId>,
    pub provider: Option<String>,
    pub contract: SettlementContract,
    pub charge: ChargePolicy,
    pub bound: UpperBound,
}

/// All operations of one request admitted in one transaction (§8.18.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmissionBatch {
    pub request_id: RequestId,
    pub anchor: PeriodAnchor,
    pub attribution: Attribution,
    pub budgets: Vec<BudgetScope>,
    pub ops: Vec<OperationSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmittedOp {
    pub key: OperationKey,
    pub id: OperationId,
    pub event_at: jiff::Timestamp,
    /// The operation already existed: nothing was reserved again.
    pub replayed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Admitted {
    pub ops: Vec<AdmittedOp>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AdmitError {
    /// The first scope (in expansion order) whose hard budget cannot hold the batch's bound.
    #[error("budget exceeded for {scope}: {available:?} available")]
    BudgetExceeded { scope: LimitScope, available: Money },
    /// The same admission is in flight in another transaction; the caller reads it again.
    #[error("the admission is in flight concurrently")]
    Conflict,
    /// An archived operation of the batch exists (tombstone fence).
    #[error("the operation was archived")]
    Fenced,
    /// `PeriodAnchor::Root` for a request without an admitted operation.
    #[error("the request has no root operation")]
    RootMissing,
    /// The batch itself is malformed (duplicate keys, a parent that was never admitted, an
    /// overflowing bound sum); nothing was written.
    #[error("invalid admission batch: {0}")]
    InvalidBatch(&'static str),
    #[error("persistence error: {0}")]
    Persistence(String),
}

/// The lease a worker holds on dispatched operations; every later write presents `generation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lease {
    pub owner: InstanceId,
    pub generation: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dispatched {
    pub lease: Lease,
    /// PostgreSQL `clock_timestamp()` at dispatch plus the lease TTL (D7).
    pub lease_until: jiff::Timestamp,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BillingError {
    #[error("operation {0} not found")]
    NotFound(OperationId),
    #[error("invalid billing transition: {event} from {from}")]
    InvalidTransition {
        from: &'static str,
        event: &'static str,
    },
    #[error("stale lease generation {presented}, current {current}")]
    StaleGeneration { presented: u64, current: u64 },
    /// The batch is malformed (an operation listed twice, a settlement whose amount contradicts
    /// its basis, a cost priced under another price version); nothing was written.
    #[error("invalid settlement batch: {0}")]
    InvalidBatch(&'static str),
    #[error("persistence error: {0}")]
    Persistence(String),
}

/// One operation's settlement event with the metered usage and its priced cost.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettleItem {
    pub op: OperationId,
    pub event: BillingEvent,
    pub usage_detail: UsageDetail,
    pub cost: CostBreakdown,
    pub evidence: Option<serde_json::Value>,
}

/// Operations settled in one transaction; `lease` is the dispatching worker's lease (`None`
/// presents generation 0).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettlementBatch {
    pub lease: Option<Lease>,
    pub items: Vec<SettleItem>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettleOutcome {
    /// This call made the transition.
    Applied {
        state: BillingOpState,
        amount: Money,
    },
    /// The operation was already final; the existing result stands (M2).
    Existing {
        state: BillingOpState,
        amount: Option<Money>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SettledItem {
    pub op: OperationId,
    pub outcome: SettleOutcome,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settled {
    pub items: Vec<SettledItem>,
}

/// The billing ledger; every method is one transaction.
pub trait BillingRepo: Send + Sync {
    /// Creates (or reads back) every operation of the batch and reserves its bound on every
    /// budget account, or nothing at all.
    fn admit(&self, b: AdmissionBatch)
    -> impl Future<Output = Result<Admitted, AdmitError>> + Send;

    /// Moves reserved operations to dispatched under one new lease of `owner`.
    fn dispatch(
        &self,
        ops: &[OperationId],
        owner: InstanceId,
    ) -> impl Future<Output = Result<Dispatched, BillingError>> + Send;

    /// Applies the settlement events; a final operation reports its existing result.
    fn settle(
        &self,
        b: SettlementBatch,
    ) -> impl Future<Output = Result<Settled, BillingError>> + Send;
}
