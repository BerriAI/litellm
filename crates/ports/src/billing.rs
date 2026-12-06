//! Billing ledger transactions (design §8.2, §8.7, §8.7.1, §8.18.1; plan D3–D6, D32, D33).
//!
//! Each method is one PostgreSQL transaction whose statement count is fixed by adr_007 §1.
//! The admission batch carries resolved budget scopes and attribution, not a `Principal`: the
//! application resolves those from the principal and the configuration snapshot (D32).

use std::collections::BTreeSet;
use std::future::Future;

use litellm_domain::billing::{
    BillingEvent, BillingOpState, ChargePolicy, OperationRole, SettlementBasis, SettlementContract,
    Slot, UsageOrigin,
};
use litellm_domain::cost::apply::CostBreakdown;
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::free_quota::FreeQuotaClaim;
use litellm_domain::cost::meter::Meter;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::{
    ApiKeyId, DeploymentId, EndUserId, EventId, InstanceId, MembershipId, ModelGroupId,
    OperationId, OrgId, ProjectId, RequestId, ResponseId, TagId, TeamId, UserId,
};
use litellm_domain::limits::account::AccountKey;
use litellm_domain::limits::{Budget, LimitPolicy, LimitScope};
use litellm_domain::managed::ManagedId;
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_domain::responses::Viewer;
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::event::{ErrorClass, Timeline, TraceRef};

use crate::async_jobs::{NewAsyncJob, NewDerivedResource, StreamedRun};
use crate::jobs::{JobError, LeaderLease};
use crate::responses::{ConversationRecord, NewResponseRow, ResponseRecord, SealedBytes};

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
    /// The model a wildcard deployment captured for the call, kept for recovery and price backfill.
    pub captured_model: Option<String>,
    /// The resource the operation's own resource belongs to, persisted as
    /// `billing_operations.parent_resource_kind/_id`: a tool call carries `McpServer(id)` of the
    /// server it runs on. A resource budget counts the operations on its own resource and the
    /// operations whose parent is that resource (design §8.2 covers rule, user ruling 35).
    pub parent_resource: Option<ResourceRef>,
    pub contract: SettlementContract,
    pub charge: ChargePolicy,
    pub bound: UpperBound,
    /// The instant the bound was priced at, persisted as `billing_operations.priced_at`: the
    /// settlement, the recovery and the price backfill resolve the cost adjustment at it, so a
    /// window that opens or closes in between never makes the settled cost exceed the bound (§8.8).
    pub priced_at: jiff::Timestamp,
}

/// A write the admission transaction makes together with the operations (design §8.15, §8.18.1).
/// It runs after the operations exist and before any budget account is locked; a refusal rolls
/// the whole admission back, reservations included.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdmitEffect {
    /// Locks the parent response `FOR SHARE` and checks that `viewer` may continue it: the
    /// soft delete takes the same row lock, so a delete that committed first refuses the
    /// continuation and one that comes later waits for this admission to commit (the boundary
    /// of §8.15).
    LockParentResponse { id: ResponseId, viewer: Viewer },
    /// Writes the `queued` row of a background response, idempotent on its id.
    InsertQueuedResponse(Box<NewResponseRow>),
    /// Records on every operation of the batch the response the call generates, so that the
    /// resource is identified while it is still being produced (design §8.15) and recovery finds
    /// the row of an operation whose executor was lost (§8.18.4.1). Idempotent.
    BindResponse { id: ResponseId },
    /// Stores on every operation of the batch what the request asked of the destinations that
    /// receive its events, so that the event of a settled, recovered or repriced operation carries
    /// it whatever path produces the event. Idempotent.
    StoreEventControls {
        controls: litellm_domain::usage::event::EventControls,
    },
    /// Checks that the stored input bounds of the batch file `file` still are the ones the batch
    /// was priced from (`expected`, `bounds_digest`), so that a file replaced between the read
    /// and the admission cannot be run on a bound it does not have (design §8.18.6.4).
    VerifyBatchBounds { file: ManagedId, expected: String },
    /// Reserves `tokens` of the batch operation against each quota in the same transaction: the
    /// open reservations of a scope, with this one, must stay within its cap. A replayed admission
    /// finds its reservation and takes no second one.
    ReserveEnqueued {
        quotas: Vec<EnqueuedQuota>,
        tokens: u64,
    },
}

/// A scope (a key or a team) and the tokens it may have queued in batches at once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnqueuedQuota {
    pub scope: LimitScope,
    pub cap: u64,
}

/// The parent response as the admission transaction found it under its lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParentSnapshot {
    pub depth: u32,
    pub version: u64,
}

/// What one [`AdmitEffect`] did; `Admitted::effects` holds one per effect, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmitEffectResult {
    ParentLocked(ParentSnapshot),
    /// `inserted` is false when the row already existed (a replayed admission).
    QueuedInserted {
        inserted: bool,
    },
    Bound,
    BoundsVerified,
    EnqueuedReserved,
    EventControlsStored,
}

/// Why an [`AdmitEffect`] refused the admission. Every cause of `ParentNotFound` reads the same
/// to the caller (missing, foreign, deleted, expired): the existence of a response never leaks.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EffectError {
    #[error("previous response not found")]
    ParentNotFound,
    /// The viewer may address the parent, but it is not a completed response.
    #[error("previous response is not completed")]
    ParentNotCompleted,
    /// The stored bounds of the batch file are not the ones the batch was priced from.
    #[error("the batch input changed")]
    BatchInputChanged,
    /// The batch would take `scope` over its cap of queued tokens.
    #[error("enqueued token limit exceeded for {scope}")]
    EnqueuedExceeded { scope: LimitScope, cap: u64 },
}

/// A write the settlement transaction makes together with the operations' transitions (design
/// §4.2 step 8, §8.15). It runs in the same transaction, so a rollback discards it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SettleEffect {
    /// Saves the terminal state of the response `op` produced and sets the operation's
    /// `response_saved` flag. An operation whose flag is already set, or that was cancelled,
    /// writes nothing, so a late settlement never revives a response that was deleted, expired
    /// or swept after it was saved.
    SaveResponse {
        op: OperationId,
        record: Box<ResponseRecord>,
    },
    /// Records which credential first served a provider-stored conversation; idempotent, an
    /// existing record is never changed.
    RecordConversation(Box<ConversationRecord>),
    /// Moves the `creating` managed resource `resource` to `active` when `op` settles, for a
    /// creation that has a price. A cancelled or missing operation, or a resource that no longer
    /// is `creating` with enough active bindings, changes nothing, so a creation that was not
    /// paid for never becomes usable.
    ActivateResource {
        op: OperationId,
        resource: ManagedId,
    },
    /// Moves the job `job` from finalizing to finished and registers what it produced, when its
    /// poll generation still is `poll_generation`: the item of `op` settles the operation with
    /// `AsyncJobFinished`. A superseded poller finds another generation and the whole
    /// transaction rolls back (`StaleGeneration`).
    FinishAsyncJob {
        op: OperationId,
        job: ManagedId,
        poll_generation: u64,
        provider_status: String,
        derived: Vec<NewDerivedResource>,
    },
    /// Moves the job to `timed_out` or `lost` with its operation made uncertain; carried by
    /// `BillingRepo::suspend_async_job` only.
    SuspendAsyncJob {
        op: OperationId,
        job: ManagedId,
        poll_generation: u64,
        cause: Suspension,
    },
    /// Records the run a streamed call ended as a `finished` job row, with its managed resource,
    /// in the settlement transaction of `op`. It writes nothing when the operation is missing or
    /// cancelled, or already has a job row, so a repeated settlement writes one row. The row is
    /// never due for a poll.
    RecordStreamedRun {
        op: OperationId,
        run: Box<StreamedRun>,
    },
    /// Releases the tokens `op` reserved against the queued-token quotas. Idempotent: an operation
    /// without a reservation, or one already released, changes nothing.
    ReleaseEnqueued { op: OperationId },
}

/// Why a job that was still being polled stops settling by itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Suspension {
    /// The deadline of its kind passed (`async_job_timeout`).
    DeadlinePassed,
    /// The provider no longer knows the job (`async_job_lost`).
    ProviderLost,
}

impl Suspension {
    /// The text kept as the job's last error, fixed because a client may read it.
    pub fn reason(self) -> &'static str {
        match self {
            Suspension::DeadlinePassed => "the job did not finish within its time limit",
            Suspension::ProviderLost => "the provider no longer has the job",
        }
    }
}

/// All operations of one request admitted in one transaction (§8.18.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmissionBatch {
    pub request_id: RequestId,
    pub anchor: PeriodAnchor,
    pub attribution: Attribution,
    pub budgets: Vec<BudgetScope>,
    pub ops: Vec<OperationSpec>,
    pub effects: Vec<AdmitEffect>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmittedOp {
    pub key: OperationKey,
    pub id: OperationId,
    pub event_at: jiff::Timestamp,
    /// The instant the operation was priced at; `None` for an operation admitted before it was
    /// recorded, which settles at its `event_at`.
    pub priced_at: Option<jiff::Timestamp>,
    /// The operation already existed: nothing was reserved again.
    pub replayed: bool,
}

impl AdmittedOp {
    /// The instant the operation's cost adjustment is resolved at: the one recorded at
    /// admission, else (an operation admitted before it was recorded) its `event_at`.
    pub fn pricing_instant(&self) -> jiff::Timestamp {
        self.priced_at.unwrap_or(self.event_at)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Admitted {
    pub ops: Vec<AdmittedOp>,
    pub effects: Vec<AdmitEffectResult>,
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
    /// The attributed team is deleted (re-checked under its row lock in the first statement, so
    /// an admission that waited on a cascade never attaches an operation to the deleted team);
    /// nothing was written.
    #[error("the attributed team was deleted")]
    TeamDeleted,
    /// The batch itself is malformed (duplicate keys, a parent that was never admitted, an
    /// overflowing bound sum); nothing was written.
    #[error("invalid admission batch: {0}")]
    InvalidBatch(&'static str),
    /// An effect refused the admission; nothing was written.
    #[error(transparent)]
    Effect(EffectError),
    /// `rebound` on an operation that does not exist, cannot be rebound in its state, or
    /// presents a stale lease: only `BillingError::{NotFound, InvalidTransition,
    /// StaleGeneration}` (a persistence failure is `AdmitError::Persistence`).
    #[error(transparent)]
    Billing(BillingError),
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

/// What an adjustment did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdjustOutcome {
    /// The credit was written; `adjustment_id` is the `budget_adjustments` row.
    Applied { adjustment_id: String },
    /// The same request already ran: nothing was written now.
    Replayed { adjustment_id: Option<String> },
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
    /// The actor may not perform the billing action (`billing:resolve`, §8.7.1).
    #[error("forbidden")]
    Forbidden,
    /// The same operation is being created concurrently in another transaction (a racing
    /// accrual of one key); retrying reads its result.
    #[error("the operation is being created concurrently")]
    Conflict,
    /// The idempotency key was used with a different request.
    #[error("the idempotency key was used with a different request")]
    IdempotencyMismatch,
    /// No `budget_accounts` row has this natural key (an adjustment never creates one).
    #[error("budget account {0} not found")]
    AccountNotFound(String),
    /// A renewal found none of its operations still held under the lease, or one of them taken
    /// over by a later generation (D7): the holder stops renewing and settles late results with
    /// `submit_evidence`.
    #[error("the lease was lost")]
    LeaseLost,
    /// A job write (the billing archive) whose leader lease is no longer current; nothing was
    /// written and the run must stop.
    #[error("billing job write fenced: {0}")]
    Fenced(JobError),
    #[error("persistence error: {0}")]
    Persistence(String),
}

/// A reserved or dispatched operation whose lease expired, as claimed by recovery (D8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpiredOp {
    pub id: OperationId,
    pub state: BillingOpState,
    pub contract: SettlementContract,
    /// The lease generation recovery observed; `expire` presents it.
    pub generation: u64,
    /// The instance holding the lease (`None`: a reserved operation never dispatched).
    pub lease_owner: Option<InstanceId>,
    pub org: OrgId,
    pub deployment: Option<DeploymentId>,
    /// The response the operation generates, when it was admitted with one (`BindResponse`).
    pub response: Option<ResponseId>,
}

/// What recovery did with an expired operation (§8.7.1 `LeaseExpired`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpireOutcome {
    /// A reserved operation: cancelled, its reservations released.
    Cancelled,
    /// A dispatched metered operation: uncertain, its reservations kept.
    Uncertain,
    /// A dispatched price-contract operation: settled at the price-table amount as
    /// `Authoritative`.
    SettledByContract,
}

/// The uncertain backlogs over their thresholds (D9).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BacklogSnapshot {
    /// `(org, deployment)` pairs whose uncertain count exceeds the organization threshold.
    pub blocked_pairs: BTreeSet<(OrgId, DeploymentId)>,
    /// Deployments whose uncertain count over all organizations exceeds the platform threshold.
    pub blocked_deployments: BTreeSet<DeploymentId>,
    /// Organizations whose uncertain count of operations without a deployment (the
    /// organization-level backlog, E-FR-1 ⑥) exceeds the organization threshold.
    pub blocked_orgs: BTreeSet<OrgId>,
}

/// The usage-event columns a settlement records beyond its usage (design §8.4.1.4 row 8): a mock
/// response, the `Capability` controls used, where the upstream credential came from and the
/// routing decision. The default is a plain call with none of them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EventMeta {
    pub mock: bool,
    pub controls_used: Vec<serde_json::Value>,
    pub credential_source: Option<String>,
    pub routing_decision: Option<serde_json::Value>,
    /// The request's W3C trace context and the instants of the attempt: carried by the event
    /// metadata only. A recovered or resolved operation has neither.
    pub trace: Option<TraceRef>,
    pub timeline: Option<Timeline>,
    /// Set when the attempt ended without a result: the event is then `usage_failed`.
    pub error: Option<ErrorClass>,
    /// The sealed body of the event, written in the settlement transaction and referenced by
    /// the event's outbox row.
    pub payload: Option<crate::event_payloads::SealedPayload>,
    /// The agents the call is attributed to (design §8.23.7); `None` for a call that is not an
    /// agent call.
    pub agent: Option<litellm_domain::usage::event::AgentAttribution>,
}

/// Why a settlement settles at the operation's admitted reservation instead of its priced cost.
/// A cost with an unpriced meter settles there too without one (user ruling 2026-12-05). An
/// operation reserved at zero never settles at its reservation: admission turns such an item into
/// an uncertain outcome (user ruling 2026-12-06).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReservationReason {
    /// The upstream answered usage that could not all be read (an answered batch row whose usage
    /// is unreadable, ruling 25), or usage whose quantities overflow the price arithmetic (a
    /// realtime window or a vector store search, `app::billing::settle_item_at_reservation`): the
    /// readable part alone would settle below the bound.
    UnreadableUsage,
}

/// One operation's settlement event with the metered usage and its priced cost.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettleItem {
    pub op: OperationId,
    pub event: BillingEvent,
    pub usage_detail: UsageDetail,
    pub cost: CostBreakdown,
    pub evidence: Option<serde_json::Value>,
    pub meta: EventMeta,
    /// The free request quota this settlement takes units from; the ledger counts them and
    /// discounts `cost` in the settlement transaction.
    pub free_quota: Option<FreeQuotaClaim>,
    /// Settle at the admitted reservation (`billing_operations.upper_bound`) whatever `cost` is;
    /// the ledger records the reason (user ruling 2026-12-05).
    pub settle_at_reservation: Option<ReservationReason>,
}

/// Operations settled in one transaction; `lease` is the dispatching worker's lease (`None`
/// presents generation 0). Each operation is fenced on its own: a reserved one is judged at
/// generation 0 whatever `lease` is (`billing::fenced_generation`, E-FR-1 ④).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettlementBatch {
    pub lease: Option<Lease>,
    pub items: Vec<SettleItem>,
    /// Reserved operations of the request that were never dispatched and are not settled
    /// (attachments not run, unused fan-out parts): cancelled with their reservations released
    /// in the same transaction (`AbortBeforeDispatch`; one already final keeps its result).
    pub release: Vec<OperationId>,
    /// Each effect names an operation of `items`; it commits and rolls back with them.
    pub effects: Vec<SettleEffect>,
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

/// The result of one turn boundary of a realtime session: the settlement of the turn that ended
/// (nothing for the first turn), and the next turn admitted and dispatched under one lease.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArmedTurn {
    pub settled: Settled,
    pub admitted: Admitted,
    pub dispatched: Dispatched,
}

/// A charge accrued without admission (storage accrual, §8.7.1 `Accrue`): the operation is
/// created settled as `ContractEstimated`, idempotent on `spec.key`; the budget accounts take
/// the amount without a hard-budget check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Accrual {
    pub attribution: Attribution,
    /// The budget scopes whose accounts of the accrual's period take the amount.
    pub budgets: Vec<BudgetScope>,
    pub spec: OperationSpec,
    pub detail: UsageDetail,
    pub cost: CostBreakdown,
    /// The UTC start of the accrued period (E-T22-1): the budget accounts and the operation's
    /// `period_anchor` follow it; `event_at` stays the transaction time (D36). It must not be
    /// later than the database clock nor earlier than the repository's accrual lookback floor
    /// (`InvalidBatch` otherwise).
    pub period_anchor: jiff::Timestamp,
}

/// An operational alert of admission, written as one `event_outbox` row per subject and UTC hour
/// of the database clock (a repeat within the hour writes nothing).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AdmissionAlert {
    /// D9: admissions to `deployment` are blocked by the uncertain backlog of `org` on it, or by
    /// the deployment's backlog over all organizations (`org = None`); kind `uncertain_backlog`.
    UncertainBacklog {
        org: Option<OrgId>,
        deployment: DeploymentId,
    },
    /// E-FR-1 ⑥: admissions of `org`'s operations without a deployment are blocked by its
    /// organization-level uncertain backlog; kind `uncertain_backlog`.
    UncertainBacklogOrg { org: OrgId },
    /// D34: `instance` judges `fail_open` rate limits with its own counters while Redis is
    /// unavailable; kind `ops`.
    RateLimitDegraded { instance: InstanceId },
}

/// Who an operation is billed to, as stored on its row: the target of an authorization on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OperationScope {
    pub org: OrgId,
    pub team: TeamId,
    pub project: Option<ProjectId>,
}

/// The billing ledger; every method is one transaction.
pub trait BillingRepo: Send + Sync {
    /// The lease length `dispatch` and `take_over` grant (`billing.lease_ttl`, D7): the one
    /// source of the lease renewal period (E-FR-1 ⑦). Not a transaction.
    fn lease_ttl(&self) -> std::time::Duration;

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

    /// Applies the settlement events (`CacheHitSettle`, `SettleNotInvoked`, `Settle` with any
    /// basis); a final operation reports its existing result.
    fn settle(
        &self,
        b: SettlementBatch,
    ) -> impl Future<Output = Result<Settled, BillingError>> + Send;

    /// One transaction: settles `settlement` (turn N; an empty batch for the first turn), admits
    /// `next` and dispatches its operations under one new lease of `owner`. Any step failing rolls
    /// all of them back, so a turn is never settled without its successor armed (§8.18.5.2). A
    /// settlement failure is `AdmitError::Billing` (or `Persistence`), a refused admission its own
    /// `AdmitError`.
    fn settle_and_arm(
        &self,
        settlement: SettlementBatch,
        next: AdmissionBatch,
        owner: InstanceId,
    ) -> impl Future<Output = Result<ArmedTurn, AdmitError>> + Send;

    /// Raises a reserved or dispatched operation's bound to `new_bound` (same price version),
    /// reserving only the increase on the accounts already holding it; when an account cannot
    /// hold the increase nothing changes (`BudgetExceeded`).
    fn rebound(
        &self,
        op: OperationId,
        new_bound: UpperBound,
        lease: Option<Lease>,
    ) -> impl Future<Output = Result<(), AdmitError>> + Send;

    /// Applies `effects` in one transaction without touching any operation's state: the
    /// settlement of a request whose lease was lost settles its operations one by one, and the
    /// effects follow once, here. Each effect carries its own guard (`SettleEffect`), so an effect
    /// already applied is skipped, and a terminal response is saved even while its operation is
    /// still uncertain.
    fn apply_effects(
        &self,
        effects: Vec<SettleEffect>,
    ) -> impl Future<Output = Result<(), BillingError>> + Send;

    /// One transaction: the dispatched operation `op` becomes `async_pending` and the job (with
    /// the managed resource carrying its id) is inserted, so a client is told of the job only
    /// once both are committed (§8.18.6.2). Fenced by the dispatch lease. A repeat for an
    /// operation that already handed off returns the existing job.
    fn accept_async(
        &self,
        op: OperationId,
        job: NewAsyncJob,
        lease: Lease,
    ) -> impl Future<Output = Result<ManagedId, BillingError>> + Send;

    /// Keeps the sealed provider job reference with a dispatched operation whose hand-off could
    /// not be committed, so the reference is on record when recovery makes the operation
    /// uncertain (§8.18.6.2). Fenced by the dispatch lease.
    fn record_provider_job(
        &self,
        op: OperationId,
        lease: Lease,
        sealed: SealedBytes,
    ) -> impl Future<Output = Result<(), BillingError>> + Send;

    /// One transaction: the `async_pending` operation becomes uncertain (`async_job_timeout` or
    /// `async_job_lost`) and its job moves to `timed_out` or `lost`, when the job's poll
    /// generation still is `poll_generation`.
    fn suspend_async_job(
        &self,
        op: OperationId,
        job: ManagedId,
        poll_generation: u64,
        cause: Suspension,
    ) -> impl Future<Output = Result<(), BillingError>> + Send;

    /// One transaction: the dispatched operation `op`, whose streamed call ended at a stop for
    /// input, becomes `async_pending` and the run is inserted as a job in `awaiting_input`, due
    /// at `abandon_at`, with the operation's bound as its `stop_bound` and `observed_usage` in
    /// its metadata. Fenced by the dispatch lease; a repeat for an operation that already
    /// handed off returns the existing job.
    fn accept_stopped_run(
        &self,
        op: OperationId,
        run: StreamedRun,
        abandon_at: jiff::Timestamp,
        observed_usage: Option<serde_json::Value>,
        lease: Lease,
    ) -> impl Future<Output = Result<ManagedId, BillingError>> + Send;

    /// One transaction: the job that waits in `awaiting_input` goes on. The `async_pending`
    /// operation's bound grows by `phase` (`Rebound`, checked against the budget accounts that
    /// hold it, so an account that cannot hold the increase changes nothing), and the job returns
    /// to `running` with `poll_generation + 1`, due in `first_poll_in` and abandoned at
    /// `deadline_at`. Returns the new poll generation.
    fn continue_async_job(
        &self,
        op: OperationId,
        job: ManagedId,
        phase: UpperBound,
        deadline_at: jiff::Timestamp,
        first_poll_in: std::time::Duration,
    ) -> impl Future<Output = Result<u64, AdmitError>> + Send;

    /// Cancels reserved operations that were never dispatched and releases their reservations.
    fn abort_before_dispatch(
        &self,
        ops: &[OperationId],
    ) -> impl Future<Output = Result<Settled, BillingError>> + Send;

    /// Creates the accrual's operation settled and adds its amount to the budget accounts.
    fn accrue(&self, a: Accrual) -> impl Future<Output = Result<Settled, BillingError>> + Send;

    /// Settles an uncertain operation on late evidence (`Authoritative` or `PartialEvidence`);
    /// fenced by the evidence, not by a lease generation.
    fn submit_evidence(
        &self,
        op: OperationId,
        basis: SettlementBasis,
        detail: UsageDetail,
        cost: CostBreakdown,
        evidence: serde_json::Value,
    ) -> impl Future<Output = Result<SettleOutcome, BillingError>> + Send;

    /// Takes over the lease of an operation the domain lets be taken over (`billing::take_over`:
    /// an uncertain one in P2) for `owner` (generation + 1), fencing every later write of the
    /// previous holder (§8.7.1); a refused take-over writes nothing.
    fn take_over(
        &self,
        op: OperationId,
        owner: InstanceId,
    ) -> impl Future<Output = Result<Lease, BillingError>> + Send;

    /// Settles an uncertain operation at the manually verified amount: a `billing_resolutions`
    /// row, no settlement basis, a `resolved` spend event.
    fn resolve(
        &self,
        op: OperationId,
        lease: Lease,
        verified: Money,
        evidence: serde_json::Value,
        actor: UserId,
    ) -> impl Future<Output = Result<SettleOutcome, BillingError>> + Send;

    /// Cancels an uncertain operation verified as never executed and releases its reservation.
    fn resolve_not_executed(
        &self,
        op: OperationId,
        lease: Lease,
        evidence: serde_json::Value,
        actor: UserId,
    ) -> impl Future<Output = Result<SettleOutcome, BillingError>> + Send;

    /// Raises an existing account's `adjustments` by `amount` (> 0) under its lock, with a
    /// `budget_adjustments` row and the audit record; the limit copies and their version stay.
    ///
    /// With `idem` the claim of the caller's idempotency key is taken in the same transaction as
    /// the ledger write: a retry of the same request credits nothing and answers
    /// [`AdjustOutcome::Replayed`], the same key with another request is
    /// `BillingError::IdempotencyMismatch`, and a rolled-back write leaves no record.
    fn adjust_budget(
        &self,
        account: AccountKey,
        amount: Money,
        reason: String,
        actor: UserId,
        idem: Option<&crate::idempotency::IdempotencyKey>,
    ) -> impl Future<Output = Result<AdjustOutcome, BillingError>> + Send;

    /// Deployments whose hard-budget admission is paused by a contract overage (R8).
    fn contract_pauses(
        &self,
    ) -> impl Future<Output = Result<BTreeSet<DeploymentId>, BillingError>> + Send;

    /// Lifts a deployment's contract pause, with the audit record; no pause is a no-op.
    fn clear_contract_pause(
        &self,
        deployment: DeploymentId,
        actor: UserId,
    ) -> impl Future<Output = Result<(), BillingError>> + Send;

    /// Who `op` is billed to.
    fn operation_scope(
        &self,
        op: OperationId,
    ) -> impl Future<Output = Result<OperationScope, BillingError>> + Send;

    /// Extends the lease of the request's operations by the lease TTL from PostgreSQL's clock
    /// (D7): dispatched ones still held by `lease` and reserved ones not yet dispatched (attached
    /// operations of the same request). Returns the new `lease_until`; `LeaseLost` when nothing
    /// was renewed or a later generation took one of them over.
    fn renew(
        &self,
        ops: &[OperationId],
        lease: Lease,
    ) -> impl Future<Output = Result<jiff::Timestamp, BillingError>> + Send;

    /// Up to `limit` reserved (and, unless `skip_dispatched`, dispatched) operations whose
    /// lease expired, earliest due first (a row tried before is due at its next attempt, any other
    /// at its lease expiry), skipping rows locked by other transactions (D8) and rows whose next
    /// attempt is still ahead. Every claimed row's next attempt is set to `retry_after` from
    /// PostgreSQL's clock in the same statement, so a row whose recovery fails is passed over
    /// until then and queues behind the rows due earlier: it never holds back the others
    /// (E-FR-1 ⑥).
    fn claim_expired(
        &self,
        limit: u32,
        skip_dispatched: bool,
        retry_after: std::time::Duration,
    ) -> impl Future<Output = Result<Vec<ExpiredOp>, BillingError>> + Send;

    /// Takes over the expired lease of `op` for `owner` (generation + 1) when its generation is
    /// still `observed_generation` and the domain allows recovery (`billing::take_over`), and
    /// applies `LeaseExpired` in the same transaction through the settlement engine.
    fn expire(
        &self,
        op: OperationId,
        observed_generation: u64,
        owner: InstanceId,
    ) -> impl Future<Output = Result<ExpireOutcome, BillingError>> + Send;

    /// The `(org, deployment)` pairs over `org_threshold`, the deployments over
    /// `platform_threshold` uncertain operations (D9), and the organizations whose
    /// organization-level backlog (operations without a deployment) is over `org_threshold`.
    fn backlog(
        &self,
        org_threshold: u64,
        platform_threshold: u64,
    ) -> impl Future<Output = Result<BacklogSnapshot, BillingError>> + Send;

    /// Records `alert` in `event_outbox` (one statement), at most once per subject and UTC hour.
    fn alert(&self, alert: AdmissionAlert)
    -> impl Future<Output = Result<(), BillingError>> + Send;

    /// Moves up to `limit` final operations that ended more than `older_than` ago and whose
    /// spend-event detail has expired (their `spend_events` month was dropped past retention)
    /// into `billing_operations_archive` with a tombstone each, deleting their rows and
    /// reservations; open operations and rows locked elsewhere are never touched (§8.7.1). One
    /// transaction fenced by `lease` (`Fenced`); returns how many moved.
    fn archive_batch(
        &self,
        lease: &LeaderLease,
        older_than: std::time::Duration,
        limit: u32,
    ) -> impl Future<Output = Result<u64, BillingError>> + Send;
}

/// The close of the budget accounts of agent sessions that went idle (design §8.23.7, D-S1): the
/// account of a session lives for the session, and nothing else removes it.
pub trait SessionBudgetReclaim: Send + Sync {
    /// Deletes up to `limit` `agent_session` accounts that were not touched for `idle` (no
    /// reservation, settlement or adjustment) and hold no reservation, together with their
    /// settled and released reservation rows and their adjustments. An account with a held
    /// reservation, or locked by a concurrent admission or settlement, is left for a later run.
    /// One transaction fenced by `lease` (`Fenced`); returns how many accounts were deleted.
    fn reclaim_idle_session_accounts(
        &self,
        lease: &LeaderLease,
        idle: std::time::Duration,
        limit: u32,
    ) -> impl Future<Output = Result<u64, BillingError>> + Send;
}

/// The organization and team a system charge is attributed to (D30), with the limit policies
/// and versions its budget scopes are built from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemTeam {
    pub org: OrgId,
    pub org_policy: Option<litellm_domain::limits::LimitPolicy>,
    pub org_version: u64,
    pub team: TeamId,
    pub team_policy: Option<litellm_domain::limits::LimitPolicy>,
    pub team_version: u64,
}

/// A live deployment with a fixed PTU cost (D30), as stored now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtuDeployment {
    pub id: DeploymentId,
    pub model_group: litellm_domain::ids::ModelGroupId,
    pub provider: String,
    pub created_at: jiff::Timestamp,
    /// `admin_state = enabled` now (the admin-state history is not replayed, D30).
    pub enabled: bool,
    pub ptu_count: u32,
    pub cost_per_ptu_per_hour: rust_decimal::Decimal,
    /// The owner's live system team: `org-system` of a private deployment's organization,
    /// `platform-system` for a gateway-wide one; `None` when it is missing or deleted.
    pub system_team: Option<SystemTeam>,
}

/// What one PTU accrual run reads: the price version the accruals are recorded under and the
/// fixed-cost deployments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtuInventory {
    /// The active price catalog and the latest override revision; `None` without an active
    /// catalog.
    pub price_version: Option<litellm_domain::cost::version::PriceVersion>,
    pub deployments: Vec<PtuDeployment>,
}

/// A deployment day whose PTU charge could not be accrued, and why (no secrets).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailedPtuAccrual {
    pub deployment: DeploymentId,
    pub provider: String,
    pub day: jiff::civil::Date,
    pub reason: String,
}

/// Reads and alerts of the PTU fixed-cost accrual job (§8.16, A.3.10 #8, D30).
pub trait PtuRepo: Send + Sync {
    /// Live deployments with both `ptu_count` and `cost_per_ptu_per_hour`, created before
    /// `created_before`, in id order.
    fn ptu_inventory(
        &self,
        created_before: jiff::Timestamp,
    ) -> impl Future<Output = Result<PtuInventory, crate::jobs::JobError>> + Send;

    /// One `failed_tracking_spend` outbox event listing the deployment days that were not
    /// accrued, with their providers and the age of the oldest; deduplicated per reason and UTC
    /// hour of the database clock (a rerun in the same hour writes nothing). Fenced by `lease`.
    fn report_failed_ptu(
        &self,
        lease: &crate::jobs::LeaderLease,
        event: litellm_domain::ids::EventId,
        failed: &[FailedPtuAccrual],
    ) -> impl Future<Output = Result<(), crate::jobs::JobError>> + Send;
}

/// Where an operational charge (an active probe, §8.3, D36) of a deployment is attributed.
pub trait SystemTeamRepo: Send + Sync {
    /// The live system team of `owner`: `org-system` of an organization, `platform-system` of the
    /// system organization for a gateway-wide deployment (`None`); `None` when it is missing or
    /// deleted.
    fn system_team(
        &self,
        owner: Option<OrgId>,
    ) -> impl Future<Output = Result<Option<SystemTeam>, crate::jobs::JobError>> + Send;
}

/// The newest price-override version (design §8.4.2.3, D37).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatestOverrides {
    pub revision: u64,
    pub content: serde_json::Value,
    /// A run already covered every event of the version and recorded it with `mark_revision`.
    pub finished: bool,
}

/// A position in the `(event_at, event_id)` order of spend events.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EventCursor {
    pub event_at: jiff::Timestamp,
    pub event_id: EventId,
}

/// A usage event that settled `price_missing` and that no adjustment of the revision covers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackfillCandidate {
    pub at: EventCursor,
    pub detail: UsageDetail,
    /// The meters the event could not be priced for.
    pub missing: BTreeSet<Meter>,
    /// The price version the event settled under.
    pub price_version: PriceVersion,
    pub provider: Option<String>,
    /// The `upstream_model` of the event's deployment (still holding `{capture}` for a wildcard
    /// deployment); `None` without a deployment.
    pub upstream_model: Option<String>,
    /// The model a wildcard deployment captured for the call, when the event records it.
    pub captured_model: Option<String>,
    /// The organization a private deployment belongs to, whose own price overrides price the
    /// event; `None` for a gateway-wide deployment or without one.
    pub owner_org: Option<OrgId>,
    /// The model group of the event's deployment, which selects the cost adjustment.
    pub model_group: Option<ModelGroupId>,
    /// The instant the event's operation was priced at, where settlement resolved the cost
    /// adjustment; `None` once the operation is archived (the event's own time then stands in).
    pub priced_at: Option<jiff::Timestamp>,
    /// What earlier adjustments of the event added.
    pub adjusted: Money,
}

/// The adjustments one `apply_adjustments` transaction takes, each with its outbox row (D29).
pub const ADJUSTMENT_OUTBOX_BATCH: usize = 1000;

/// One `spend_adjustment` event to write for `adjusts`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdjustmentItem {
    /// The `event_at` of the adjusted event; the adjustment takes it, so both live in one
    /// partition and one rollup period.
    pub event_at: jiff::Timestamp,
    pub adjusts: EventId,
    /// The id of the new event.
    pub event_id: EventId,
    /// The amount added to the books (> 0).
    pub amount: Money,
    pub breakdown: CostBreakdown,
}

/// What `apply_adjustments` did with a batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppliedAdjustments {
    pub applied: u32,
    /// Items an adjustment of the same event and revision already covered.
    pub already_applied: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PricingError {
    /// The leader lease is no longer current; nothing was written and the run must stop.
    #[error("price backfill write fenced: {0}")]
    Fenced(JobError),
    /// The batch is malformed or names an event that no longer exists; nothing was written.
    #[error("invalid adjustment batch: {0}")]
    InvalidBatch(&'static str),
    #[error("persistence error: {0}")]
    Persistence(String),
}

/// Backfill of `price_missing` usage (design §8.4.2.3, D37).
pub trait PricingRepo: Send + Sync {
    /// The newest override version; `None` when there is none. A finished version is read again
    /// on every run, so that events settled after its first pass are still backfilled.
    fn latest_overrides(
        &self,
    ) -> impl Future<Output = Result<Option<LatestOverrides>, PricingError>> + Send;

    /// Up to `limit` settled usage events with `price_missing` that are younger than `retention`
    /// and that no adjustment of `revision` covers, after `after` in `(event_at, event_id)` order.
    fn missing_since(
        &self,
        revision: u64,
        retention: std::time::Duration,
        after: Option<EventCursor>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<BackfillCandidate>, PricingError>> + Send;

    /// One transaction fenced by `lease`: records `(adjusts, revision)` once (an item already
    /// recorded is skipped), writes a `spend_adjustment` event for each recorded item, adds its
    /// amount to the rollups of the adjusted event and to the settled amount of the budget accounts
    /// that hold its settled reservations, with the accounts locked in id order. The accounts take
    /// the amount without a hard-budget check, like any settlement.
    fn apply_adjustments(
        &self,
        lease: &LeaderLease,
        revision: u64,
        items: Vec<AdjustmentItem>,
    ) -> impl Future<Output = Result<AppliedAdjustments, PricingError>> + Send;

    /// Records, fenced by `lease`, that every event of `revision` was backfilled; a revision not
    /// newer than the recorded one changes nothing.
    fn mark_revision(
        &self,
        lease: &LeaderLease,
        revision: u64,
    ) -> impl Future<Output = Result<(), PricingError>> + Send;
}

/// The limits of the key a request was billed to: the policy and version of its lineage root, which
/// hold the key's budgets and rate limits (a template's policy when the root has none of its own).
/// No secret and no key hash is part of it.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyLimits {
    pub lineage_root: ApiKeyId,
    pub policy: Option<LimitPolicy>,
    pub version: u64,
}

/// Who a request was billed to, as its main operation recorded it in the ledger. `key` is the
/// key the operation was attributed to, and `key_limits` the limits of its lineage root; a request
/// attributed to a key has both or is not a scope at all.
#[derive(Debug, Clone, PartialEq)]
pub struct BillingScope {
    pub key_limits: Option<KeyLimits>,
    pub org: OrgId,
    pub team: TeamId,
    pub project: Option<ProjectId>,
    pub key: Option<ApiKeyId>,
    pub user: Option<UserId>,
    pub end_user: Option<EndUserId>,
    /// The external id of `end_user`, which is what an admission resolves an end user by. An
    /// attribution to an end user whose row cannot be read is not a scope at all.
    pub end_user_external: Option<String>,
}

/// Reads the billing scope of a request from its main operation. This reads stored billing facts
/// only: it never looks a key up or authenticates anything.
pub trait BillingScopes: Send + Sync {
    /// `None` when the request has no main operation in the ledger (it was archived, or never
    /// admitted).
    fn scope_of<'a>(
        &'a self,
        request: RequestId,
    ) -> futures_util::future::BoxFuture<'a, Result<Option<BillingScope>, BillingError>>;
}
