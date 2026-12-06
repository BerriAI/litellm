//! Admission (design §4.2 steps 1a, 3, 5, 6, 8, 10, §8.2, §8.18.1, §8.18.8; plan D1, D9, D11,
//! D32, D34): rate limits, concurrency permits and their degraded mode, the uncertain-backlog /
//! contract-pause guard (D9, R8), and [`AdmissionService`], which orchestrates one call:
//!
//! 1. [`gate`](AdmissionService::gate) (step 1a): the key's and team's rpm and concurrency,
//!    judged without writing (`precheck_only`), before any expensive step.
//! 2. [`admit`](AdmissionService::admit) (steps 3 + 5) in a fixed order: snapshot freshness →
//!    `authorize(Inference)` → the tag rules (§6.1: allowed and registered tags, default tags
//!    attached) → blocked/expired entities and model permission of every scope that does not
//!    involve the end user → the end user (`EndUserCache::resolve`; a rejected request
//!    never creates one, no Redis permit is held yet) → the end user's blocked flag and scopes →
//!    `BacklogGuard` → the PTU share → Redis (or, when Redis is unavailable, `LocalLimiter` for a
//!    `fail_open` configuration; a permit is always fail-closed) → the PostgreSQL admission of
//!    every operation in one transaction, whose failure, or the admission future being dropped,
//!    compensates the limiter exactly.
//! 3. [`dispatch`](AdmissionService::dispatch) (step 6): operations to dispatched under a lease
//!    renewed by a `LeaseKeeper` (permits are renewed every TTL / 3 from the Redis admission on);
//!    a lost lease never dispatches.
//! 4. [`settle`](AdmissionService::settle) (steps 8 + 10): the ledger first, then the limiter
//!    settlement and permit release asynchronously (failures only logged; TTLs bound them).
//! 5. [`abandon`](AdmissionService::abandon): the exit before dispatch (cancels the reservations,
//!    compensates the limiter). A [`Ticket`] dropped unfinished releases its permits and
//!    compensates its counts in the background and logs `ticket_dropped_without_finish`; it never
//!    changes the ledger (recovery handles what was left reserved or dispatched).

pub mod backlog;
pub mod degrade;
mod gate;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::headers::{
    LimitKind as MessageKind, RateLimitHeaders, ScopeUsage, rate_limit_message, render,
};
use litellm_domain::admission::priority::{
    CapacityDim, DEFAULT_CLASS, DeploymentCapacity, GroupAdmission, PtuShareExceeded, class_limit,
    effective_class, group_capacity, normalize_shares, ptu_capacity, ptu_share_check,
};
use litellm_domain::admission::scopes::{
    AllowedModels, EffectiveScope, EntityFacts, PrincipalFacts, ScopeRejection, admission_scopes,
    owned_resource_scopes, principal_scopes, resource_budget_scopes,
};
use litellm_domain::admission::tags::{TagCheck, check_request_tags};
use litellm_domain::authz::{Action, Decision, Target, authorize};
use litellm_domain::billing::{
    BillingEvent, BillingOpState, ChargePolicy, OperationRole, SettlementBasis, SettlementContract,
    UsageOrigin, evidence_basis,
};
use litellm_domain::cost::bound::{Unboundable, UpperBound, output_cap};
use litellm_domain::error::DomainError;
use litellm_domain::ids::{
    DeploymentId, EndUserId, InstanceId, McpServerId, McpToolId, ModelGroupId, OperationId, OrgId,
    ShadowEvalJobId, TagId,
};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::limits::{Budget, BudgetPeriod, LimitScope, RateLimits, ScopeKind, TpmBasis};
use litellm_domain::managed::ManagedId;
use litellm_domain::mcp::server::ApprovalStatus;
use litellm_domain::money::Money;
use litellm_domain::ratelimit::{InputTokens, RetryAfter, reserved_tokens};
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::detail::UsageDetail;
use litellm_ports::alerting::SettlementObserver;
use litellm_ports::async_jobs::{NewAsyncJob, StreamedRun};
use litellm_ports::billing::{
    AdmissionBatch, AdmitEffect, AdmitEffectResult, AdmitError, Admitted, AdmittedOp, BillingError,
    BillingRepo, Dispatched, EffectError, Lease, OperationKey, OperationSpec, SettleEffect,
    SettleItem, Settled, SettledItem, SettlementBatch,
};
use litellm_ports::budget_window::{DeploymentSpend, SettledSpend};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::config::{DeploymentRow, McpServerRow, OrgConfig, OrgRow, TeamRow};
use litellm_ports::end_users::{EndUserError, EndUserRepo, EndUserRow};
use litellm_ports::limits::{
    ConcurrencyLimiter, LimitKind, PriorityCheck, RateLimiter, ScopeGrant, ScopeRequest,
};
use litellm_ports::telemetry::{ServiceMetrics, ShapeLabel};
use tokio_util::sync::{CancellationToken, DropGuard};

use crate::auth::{KeyAdmission, Principal};
use crate::billing::{LeaseKeeper, LeaseKeeperHandle, lease_renewal, to_port_batch};
use crate::config::{Snapshot, SnapshotHandle};
use crate::end_users::{EndUserCache, EndUserResolution, effective_policy};
use crate::license::{RuntimeDecision, RuntimeGate};
use backlog::{BacklogBlocked, BacklogGuard};
use degrade::{DegradedAlarm, LocalLimiter};

/// Smallest permit renewal period; `tokio::time::interval` rejects a zero period.
const MIN_RENEWAL: Duration = Duration::from_millis(1);
/// The evidence recorded for a late settlement whose item carried none (`submit_evidence`).
const LATE_EVIDENCE: &str = "settlement_after_lease_lost";
/// How often the hand-off of an async job is asked for, and the pause that grows with each ask.
const ACCEPT_ATTEMPTS: u32 = 3;
const ACCEPT_BACKOFF: Duration = Duration::from_millis(100);

/// The tokens of an estimate that overflows `u64` cannot be reserved or bounded.
const TOKEN_OVERFLOW: Unboundable = Unboundable {
    unit: "tokens",
    reason: "overflow",
};

/// Which limits a request shape counts (§8.2, §8.18.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmissionShape {
    /// The shape's name, the `shape` label of a rate-limit refusal (a closed set).
    pub name: ShapeLabel,
    pub counts_rpm: bool,
    pub counts_tpm: bool,
    pub counts_concurrency: bool,
    /// Creates billing operations (and so passes the backlog guard and the PTU share).
    pub billable: bool,
    /// Whether the served model group must be allowed to the caller. A read of a resource the
    /// caller owns is judged by ownership, not by the model it was made with.
    pub checks_model_access: bool,
}

impl AdmissionShape {
    /// `/v1/messages/count_tokens` and its peers (§8.2): rpm only; no tokens, no permit, no
    /// billing operation.
    pub const COUNT_TOKENS: AdmissionShape = AdmissionShape {
        name: ShapeLabel::CountTokens,
        counts_rpm: true,
        counts_tpm: false,
        counts_concurrency: false,
        billable: false,
        checks_model_access: true,
    };
    /// A shard of the lines of a gateway-executed batch (§8.18.3 D): its tokens count against
    /// tpm and tpd and its operations are billable. The batch itself took the request and the
    /// permit when its job was created, and a permit held for the whole run would block the key.
    pub const BATCH_LINES: AdmissionShape = AdmissionShape {
        name: ShapeLabel::BatchLines,
        counts_rpm: false,
        counts_tpm: true,
        counts_concurrency: false,
        billable: true,
        checks_model_access: true,
    };
    /// A model call (§4.2): every limit, a concurrency permit and its billing operations.
    pub const CALL: AdmissionShape = AdmissionShape {
        name: ShapeLabel::Call,
        counts_rpm: true,
        counts_tpm: true,
        counts_concurrency: true,
        billable: true,
        checks_model_access: true,
    };
    /// The session itself (§8.18.5.1): one request and one concurrency permit, no operation.
    pub const SESSION: AdmissionShape = AdmissionShape {
        name: ShapeLabel::Session,
        counts_rpm: true,
        counts_tpm: false,
        counts_concurrency: true,
        billable: false,
        checks_model_access: true,
    };
    /// One turn of a session (§8.18.5.2, OD-14): its tokens count against tpm and tpd, its
    /// operation is billable, and rpm and the permit were taken by the session.
    pub const TURN: AdmissionShape = AdmissionShape {
        name: ShapeLabel::Turn,
        counts_rpm: false,
        counts_tpm: true,
        counts_concurrency: false,
        billable: true,
        checks_model_access: true,
    };
    /// One WebRTC call (§8.18.3): one request and one operation settled on its bound, no tokens
    /// and no permit because the media never passes the gateway.
    pub const WEBRTC_CALL: AdmissionShape = AdmissionShape {
        name: ShapeLabel::WebrtcCall,
        counts_rpm: true,
        counts_tpm: false,
        counts_concurrency: false,
        billable: true,
        checks_model_access: true,
    };
    /// A search of a vector store the caller owns (§8.18.3 A): one request and one operation
    /// settled on its queries, no tokens and no permit, judged by ownership and not by model.
    pub const VECTOR_STORE_SEARCH: AdmissionShape = AdmissionShape {
        name: ShapeLabel::VectorStoreSearch,
        counts_rpm: true,
        counts_tpm: false,
        counts_concurrency: false,
        billable: true,
        checks_model_access: false,
    };
    /// The apply of a guardrail that costs money (§8.20.7): one request and one operation settled
    /// on the units the vendor billed, no tokens and no permit, judged by the guardrail and not by
    /// a model.
    pub const GUARDRAIL_APPLY: AdmissionShape = AdmissionShape {
        name: ShapeLabel::GuardrailApply,
        counts_rpm: true,
        counts_tpm: false,
        counts_concurrency: false,
        billable: true,
        checks_model_access: false,
    };
    /// The check of a `logging_only` guardrail on a request that already ran (§8.20.5): one
    /// operation of that request, billed against its scopes, that is not a request of its own and
    /// takes no tokens and no permit.
    pub const LOGGING_CHECK: AdmissionShape = AdmissionShape {
        name: ShapeLabel::LoggingCheck,
        counts_rpm: false,
        counts_tpm: false,
        counts_concurrency: false,
        billable: true,
        checks_model_access: false,
    };
    /// A free tool call (its price an explicit 0.0, §8.10.8 step 4): the principal's and the
    /// server's rpm and concurrency, no tokens and no operation unless a hard budget applies.
    pub const TOOL_CALL: AdmissionShape = AdmissionShape {
        name: ShapeLabel::ToolCall,
        counts_rpm: true,
        counts_tpm: false,
        counts_concurrency: true,
        billable: false,
        checks_model_access: false,
    };
    /// A tool call that may reserve (§8.10.8 step 5): [`TOOL_CALL`](Self::TOOL_CALL) with its
    /// operation admitted when the call has a non-zero price or a hard budget applies.
    pub const TOOL_CALL_BILLED: AdmissionShape = AdmissionShape {
        name: ShapeLabel::ToolCallBilled,
        billable: true,
        ..AdmissionShape::TOOL_CALL
    };
    /// The read, delete and cancel of a stored resource (§8.15, §4.2 Resource shape): rpm only, no
    /// operation, no model permission check.
    pub const OWNED_READ: AdmissionShape = AdmissionShape {
        name: ShapeLabel::OwnedRead,
        counts_rpm: true,
        counts_tpm: false,
        counts_concurrency: false,
        billable: false,
        checks_model_access: false,
    };
}

/// The limits of an agent session that apply to one call (design §8.23.7): the session budget the
/// operations reserve against and the number of iterations the session may make.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionLimits {
    pub id: String,
    pub max_budget: Option<Money>,
    pub max_iterations: Option<u64>,
}

/// The budget scope of a session: one account for the life of the session, kept per organization so
/// that two organizations using the same session id never share it.
fn session_scope(org: OrgId, session: &SessionLimits) -> Option<EffectiveScope> {
    let hard_limit = session.max_budget?;
    Some(EffectiveScope {
        scope: LimitScope::owner(ScopeKind::AgentSession, format!("{org}:{}", session.id)),
        budget: Some(Budget {
            hard_limit: Some(hard_limit),
            soft_limit: None,
            period: BudgetPeriod::Total,
        }),
        rate: None,
        policy_version: 0,
    })
}

/// The hard budget of one shadow evaluation leg (design §8.24.7): one account for the life of the
/// leg, shared by its replays and its judge calls whoever they are booked to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JobBudget {
    pub leg: ShadowEvalJobId,
    pub hard_limit: Money,
}

fn job_scope(job: &JobBudget) -> EffectiveScope {
    EffectiveScope {
        scope: LimitScope::owner(ScopeKind::ShadowEvalJob, job.leg.to_string()),
        budget: Some(Budget {
            hard_limit: Some(job.hard_limit),
            soft_limit: None,
            period: BudgetPeriod::Total,
        }),
        rate: None,
        policy_version: 0,
    }
}

/// One operation of a call plan (§8.18.8: the main call, its attached operations, fan-out parts).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedOp {
    pub key: OperationKey,
    pub role: OperationRole,
    pub parent: Option<OperationKey>,
    pub origin: UsageOrigin,
    pub resource: ResourceRef,
    pub contract: SettlementContract,
    pub charge: ChargePolicy,
    pub bound: UpperBound,
    /// The instant the bound was priced at, which the settlement resolves the cost adjustment at
    /// too (§8.8).
    pub priced_at: jiff::Timestamp,
}

/// What step 2 froze for one call (§4.2): the served model group and deployment, the request's
/// tags and requested priority class as sent, its end-user identities, the token estimate the
/// limits reserve (input, `max_output` from [`AdmissionService::max_output`], `n`) and the
/// operations to admit together.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallPlan {
    pub served_group: ModelGroupId,
    pub deployment: Option<DeploymentId>,
    pub provider: Option<String>,
    /// The model a wildcard deployment captured for the call; recorded on the operations of the
    /// served group so that recovery and price backfill can resolve the model.
    pub captured_model: Option<String>,
    /// The request's tags as sent (`&tag`, `!tag` forms included); admission applies the tag
    /// rules (§6.1) against the key's and team's `allowed_tags` and adds their default tags.
    pub tags: Vec<String>,
    /// The priority class the request asks for (P3 fills it from the header, E-T21-6); it can
    /// only lower the class (domain `effective_class`).
    pub requested_class: Option<String>,
    /// The request's end-user candidates; admission resolves them after every check that does
    /// not involve the end user (re-review #4).
    pub end_user: RequestIdentities,
    pub input: InputTokens,
    pub max_output: u64,
    /// Set when the call's cost cannot be bounded: `ops` then carry a placeholder bound, and
    /// `admit` refuses the call when any scope that applies has a hard budget.
    pub unboundable: Option<Unboundable>,
    pub n: u32,
    pub ops: Vec<PlannedOp>,
    /// Writes the admission transaction makes with the operations (design §8.15: the parent
    /// response lock of a continuation, the queued row of a background response); a plan with
    /// effects must be billable.
    pub admit_effects: Vec<AdmitEffect>,
}

/// What step 2 froze for one tool call (§8.10.8): the server and tool, the request's tags and
/// end-user candidates, the price of the call (an explicit 0.0 for a free tool, §8.10.16: a tool
/// call is never unpriced, user ruling 2026-12-06) and the operations to admit, each a price
/// contract on the tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallPlan {
    pub server: McpServerId,
    pub tool: McpToolId,
    pub tags: Vec<String>,
    pub end_user: RequestIdentities,
    pub price: Money,
    pub ops: Vec<PlannedOp>,
}

/// A 429: the first rejecting scope, which limit, when to retry (`reset_at` = rejection time +
/// `retry_after`; a limit configured as 0 has neither: `limit_is_zero`, D-Z1), the headers of
/// the rejecting scope (D-H1) and the v3 message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RateLimitRejection {
    pub scope: LimitScope,
    pub kind: LimitKind,
    pub retry_after: Option<RetryAfter>,
    pub reset_at: Option<Timestamp>,
    pub limit_is_zero: bool,
    pub headers: RateLimitHeaders,
    pub message: String,
}

impl RateLimitRejection {
    /// The limit that rejected, as the `rate_limit_type` response header names it.
    pub fn limit_type(&self) -> &'static str {
        match self.kind {
            LimitKind::Requests => "requests",
            LimitKind::Tokens => "tokens",
            LimitKind::Concurrency => "concurrency",
            LimitKind::DailyTokens => "tokens",
            LimitKind::PriorityShare => "priority_share",
            LimitKind::IterationCap => "iteration_cap",
        }
    }
}

/// Why a call was not admitted, dispatched or kept. P2 gives the category and the fields; the
/// HTTP mapping is P3's (`to_domain` for the domain errors, [`unavailable`](Self::unavailable)
/// for the 503 class).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AdmissionFailure {
    /// 429 (D-H1/D-H2, D-Z1); boxed: the rejection is far larger than every other failure.
    #[error("{}", .0.message)]
    RateLimited(Box<RateLimitRejection>),
    /// 402: the first scope (in expansion order) whose hard budget cannot hold the bound.
    #[error("budget exceeded for {scope}")]
    BudgetExceeded { scope: LimitScope },
    #[error("model not allowed")]
    ModelNotAllowed,
    /// A blocked entity of the principal's chain, or a team deleted meanwhile.
    #[error("{0} is blocked")]
    Blocked(LimitScope),
    /// An expired entity of the principal's chain (403 like `Blocked`, its own code).
    #[error("{0} has expired")]
    Expired(LimitScope),
    /// 400 `tag_not_allowed`: a requested or default tag outside the key's and team's
    /// `allowed_tags`, or not a registered tag of the organization (§6.1 tag trust).
    #[error("tag_not_allowed: {tag}")]
    TagNotAllowed { tag: String },
    /// The principal may not call models, or its organization no longer exists.
    #[error("forbidden")]
    Forbidden,
    #[error("end_user_capacity_exceeded")]
    EndUserCapacityExceeded,
    #[error("end-user auto-creation is disabled")]
    EndUserAutoCreateDisabled,
    /// 400 `request_exceeds_ptu_share`.
    #[error(transparent)]
    PtuShareExceeded(PtuShareExceeded),
    /// 503 `billing_backlog_exceeded` / `deployment_contract_paused` (D9, R8).
    #[error(transparent)]
    BacklogBlocked(BacklogBlocked),
    /// 503: a permit is needed and Redis is unavailable (concurrency is always fail-closed).
    #[error("concurrency_unavailable")]
    ConcurrencyUnavailable,
    /// 503: Redis is unavailable and rate limits are `fail_closed`.
    #[error("rate limiter unavailable")]
    RateLimiterUnavailable,
    /// 503: PostgreSQL is unreachable or did not confirm.
    #[error("persistence unavailable")]
    PersistenceUnavailable,
    /// 503: the configuration snapshot is not confirmed current.
    #[error("configuration not ready")]
    NotReady,
    /// 503 `maintenance`: the instance runs in maintenance mode (`billing.maintenance`, the
    /// out-of-band restore window); no new operation is created, work in flight settles as usual.
    #[error("maintenance")]
    Maintenance,
    /// 503: the request's billing lease was lost (taken over, or its reservations cancelled by
    /// recovery): nothing more may be dispatched (E-T11-1).
    #[error("the billing lease was lost")]
    LeaseLost,
    /// The cost or token reservation cannot be bounded (a hard-budget call is refused).
    #[error(transparent)]
    Unboundable(Unboundable),
    /// 404: the parent response of a continuation is missing, foreign, deleted or expired (one
    /// answer for every cause, §8.15).
    #[error("previous response not found")]
    PreviousResponseNotFound,
    /// 400: the viewer may address the parent response, but it is not completed.
    #[error("previous response is not completed")]
    PreviousResponseNotCompleted,
    /// 409: the stored bounds of the batch input file changed between the read that priced the
    /// batch and its admission.
    #[error("the batch input file changed")]
    BatchInputChanged,
    /// The plan contradicts what was admitted (a caller defect).
    #[error("invalid call plan: {0}")]
    InvalidPlan(String),
}

impl AdmissionFailure {
    /// The domain error P3 maps to its HTTP response; `None` for the 503 class and caller defects.
    pub fn to_domain(&self) -> Option<DomainError> {
        match self {
            AdmissionFailure::RateLimited(r) => Some(DomainError::RateLimited {
                scope: r.scope.clone(),
                retry_after: r.retry_after.unwrap_or(RetryAfter { secs: 0 }),
            }),
            AdmissionFailure::BudgetExceeded { scope } => Some(DomainError::BudgetExceeded {
                scope: scope.clone(),
            }),
            AdmissionFailure::ModelNotAllowed => Some(DomainError::ModelNotAllowed),
            AdmissionFailure::Blocked(_)
            | AdmissionFailure::Expired(_)
            | AdmissionFailure::Forbidden
            | AdmissionFailure::EndUserAutoCreateDisabled => Some(DomainError::Forbidden),
            AdmissionFailure::EndUserCapacityExceeded => Some(DomainError::EndUserCapacityExceeded),
            AdmissionFailure::PtuShareExceeded(e) => Some(DomainError::InvalidRequest {
                reason: e.to_string(),
            }),
            AdmissionFailure::TagNotAllowed { .. } => Some(DomainError::InvalidRequest {
                reason: self.to_string(),
            }),
            AdmissionFailure::Unboundable(_) => Some(DomainError::Unboundable),
            AdmissionFailure::PreviousResponseNotFound => Some(DomainError::InvalidRequest {
                reason: self.to_string(),
            }),
            AdmissionFailure::PreviousResponseNotCompleted => {
                Some(DomainError::PreviousResponseNotCompleted)
            }
            AdmissionFailure::BatchInputChanged => Some(DomainError::InvalidRequest {
                reason: self.to_string(),
            }),
            AdmissionFailure::BacklogBlocked(_)
            | AdmissionFailure::ConcurrencyUnavailable
            | AdmissionFailure::RateLimiterUnavailable
            | AdmissionFailure::PersistenceUnavailable
            | AdmissionFailure::NotReady
            | AdmissionFailure::Maintenance
            | AdmissionFailure::LeaseLost
            | AdmissionFailure::InvalidPlan(_) => None,
        }
    }

    /// The 503 class: a dependency (PostgreSQL, Redis, the snapshot, the lease) is unavailable
    /// or a safety valve is closed; retrying later may succeed.
    pub fn unavailable(&self) -> bool {
        matches!(
            self,
            AdmissionFailure::BacklogBlocked(_)
                | AdmissionFailure::ConcurrencyUnavailable
                | AdmissionFailure::RateLimiterUnavailable
                | AdmissionFailure::PersistenceUnavailable
                | AdmissionFailure::NotReady
                | AdmissionFailure::Maintenance
                | AdmissionFailure::LeaseLost
        )
    }

    /// The error code P3 writes.
    pub fn code(&self) -> &'static str {
        match self {
            AdmissionFailure::RateLimited(r) if r.limit_is_zero => "limit_is_zero",
            AdmissionFailure::RateLimited(_) => "rate_limited",
            AdmissionFailure::BudgetExceeded { scope } if scope.kind == ScopeKind::AgentSession => {
                "session_budget_exceeded"
            }
            AdmissionFailure::BudgetExceeded { .. } => "budget_exceeded",
            AdmissionFailure::ModelNotAllowed => "model_not_allowed",
            AdmissionFailure::Blocked(_) => "blocked",
            AdmissionFailure::Expired(_) => "expired",
            AdmissionFailure::TagNotAllowed { .. } => "tag_not_allowed",
            AdmissionFailure::Forbidden => "forbidden",
            AdmissionFailure::EndUserCapacityExceeded => "end_user_capacity_exceeded",
            AdmissionFailure::EndUserAutoCreateDisabled => "end_user_auto_create_disabled",
            AdmissionFailure::PtuShareExceeded(_) => "request_exceeds_ptu_share",
            AdmissionFailure::BacklogBlocked(BacklogBlocked::ContractPaused) => {
                "deployment_contract_paused"
            }
            AdmissionFailure::BacklogBlocked(_) => "billing_backlog_exceeded",
            AdmissionFailure::ConcurrencyUnavailable => "concurrency_unavailable",
            AdmissionFailure::RateLimiterUnavailable => "ratelimit_unavailable",
            AdmissionFailure::PersistenceUnavailable => "persistence_unavailable",
            AdmissionFailure::NotReady => "not_ready",
            AdmissionFailure::Maintenance => "maintenance",
            AdmissionFailure::LeaseLost => "lease_lost",
            AdmissionFailure::Unboundable(_) => "cost_unbounded",
            AdmissionFailure::PreviousResponseNotFound => "previous_response_not_found",
            AdmissionFailure::PreviousResponseNotCompleted => "previous_response_not_completed",
            AdmissionFailure::BatchInputChanged => "batch_input_changed",
            AdmissionFailure::InvalidPlan(_) => "invalid_plan",
        }
    }

    /// The failure of a PostgreSQL admission of `team`'s request (E-T10-1: every variant named).
    pub fn from_admit(e: AdmitError, team: &LimitScope) -> AdmissionFailure {
        match e {
            AdmitError::BudgetExceeded { scope, .. } => AdmissionFailure::BudgetExceeded { scope },
            AdmitError::Conflict | AdmitError::Persistence(_) => {
                AdmissionFailure::PersistenceUnavailable
            }
            AdmitError::TeamDeleted => AdmissionFailure::Blocked(team.clone()),
            AdmitError::Effect(EffectError::ParentNotFound) => {
                AdmissionFailure::PreviousResponseNotFound
            }
            AdmitError::Effect(EffectError::ParentNotCompleted) => {
                AdmissionFailure::PreviousResponseNotCompleted
            }
            AdmitError::Effect(EffectError::BatchInputChanged) => {
                AdmissionFailure::BatchInputChanged
            }
            AdmitError::Effect(EffectError::EnqueuedExceeded { scope, cap }) => {
                AdmissionFailure::enqueued_exceeded(&scope, cap)
            }
            AdmitError::Fenced | AdmitError::RootMissing | AdmitError::InvalidBatch(_) => {
                AdmissionFailure::InvalidPlan(e.to_string())
            }
            AdmitError::Billing(e) => AdmissionFailure::from(e),
        }
    }

    /// The 429 of a batch that would take `scope` over its cap of queued tokens: no window frees
    /// room, only a batch that ends does, so there is no retry time.
    fn enqueued_exceeded(scope: &LimitScope, cap: u64) -> AdmissionFailure {
        let scope = LimitScope::owner(
            ScopeKind::EnqueuedTokens,
            format!("{}:{}", scope.kind, scope.id),
        );
        AdmissionFailure::RateLimited(Box::new(RateLimitRejection {
            message: format!("Batch enqueued token limit exceeded for {scope}. Limit: {cap}"),
            headers: RateLimitHeaders::default(),
            kind: LimitKind::Tokens,
            retry_after: None,
            reset_at: None,
            limit_is_zero: cap == 0,
            scope,
        }))
    }
}

/// A ledger write's failure (E-T10-1, E-T11-1): a lost or taken-over lease, or a reserved
/// operation recovery already cancelled, is `LeaseLost`; storage trouble is 503; anything else
/// is a caller defect.
impl From<BillingError> for AdmissionFailure {
    fn from(e: BillingError) -> AdmissionFailure {
        let defect = AdmissionFailure::InvalidPlan(e.to_string());
        match e {
            BillingError::InvalidTransition { from, .. }
                if from == BillingOpState::Cancelled.name() =>
            {
                AdmissionFailure::LeaseLost
            }
            BillingError::StaleGeneration { .. } | BillingError::LeaseLost => {
                AdmissionFailure::LeaseLost
            }
            BillingError::NotFound(_)
            | BillingError::InvalidTransition { .. }
            | BillingError::InvalidBatch(_)
            | BillingError::AccountNotFound(_)
            | BillingError::IdempotencyMismatch
            | BillingError::Fenced(_) => defect,
            BillingError::Forbidden => AdmissionFailure::Forbidden,
            BillingError::Conflict | BillingError::Persistence(_) => {
                AdmissionFailure::PersistenceUnavailable
            }
        }
    }
}

/// E-T20-1: an organization that no longer exists is `Forbidden`.
impl From<EndUserError> for AdmissionFailure {
    fn from(e: EndUserError) -> AdmissionFailure {
        match e {
            EndUserError::NotFound => AdmissionFailure::Forbidden,
            EndUserError::AutoCreateDisabled => AdmissionFailure::EndUserAutoCreateDisabled,
            EndUserError::CapacityExceeded => AdmissionFailure::EndUserCapacityExceeded,
            EndUserError::Persistence(_) => AdmissionFailure::PersistenceUnavailable,
        }
    }
}

/// Why [`AdmissionService::settle`] did not settle every item (E-FR-1 ⑤).
#[derive(Debug, thiserror::Error)]
pub enum SettleError {
    /// PostgreSQL did not confirm (unreachable, failover, a concurrent creation): the ticket
    /// keeps its lease keeper and permits; settle again with the returned ticket and items.
    #[error("settlement not confirmed: {}", .0.error)]
    Retry(Box<SettleRetry>),
    /// The lease was lost and these operations, now uncertain, carried no authoritative or
    /// partial evidence to settle them (manual resolution, §8.7.1); `settled` has the others.
    #[error("{} operations left uncertain after the lease was lost", .uncertain.len())]
    Uncertain {
        settled: Settled,
        uncertain: Vec<OperationId>,
    },
    /// The ledger refused the settlement (a caller defect such as an invalid transition or
    /// batch); the ticket is finished.
    #[error(transparent)]
    Failed(BillingError),
}

/// The request of a ledger write that was refused: the limiter grants are compensated by
/// dropping `pending`, and the refusal is its client-facing failure.
fn refused(pending: Pending, e: AdmitError) -> AdmissionFailure {
    let failure = AdmissionFailure::from_admit(e, &pending.team_scope);
    drop(pending);
    tracing::info!(event = "admission_refused", code = failure.code());
    failure
}

/// The limits granted and the ledger batch built for a request, before the ledger write.
struct Pending {
    token: String,
    shape: AdmissionShape,
    limited: Limited,
    headers: RateLimitHeaders,
    /// The one compensation path of the granted limits while the ledger write is open.
    armed: Armed,
    batch: Option<AdmissionBatch>,
    team_scope: LimitScope,
}

/// A turn boundary the ledger did not commit: nothing was settled and nothing armed. `prev` is
/// still unfinished, holding its lease and permits.
#[derive(Debug)]
pub struct NotArmed {
    pub prev: Ticket,
    pub failure: AdmissionFailure,
}

/// A settlement to try again: the unfinished ticket, the same items and the failure.
#[derive(Debug)]
pub struct SettleRetry {
    pub ticket: Ticket,
    pub items: Vec<SettleItem>,
    pub error: BillingError,
}

/// The scopes of a request of `shape`: with the model permission check unless the shape is a read of
/// an owned resource.
fn scopes_of(
    shape: AdmissionShape,
    facts: &PrincipalFacts,
    served: ModelGroupId,
) -> Result<Vec<EffectiveScope>, ScopeRejection> {
    if shape.checks_model_access {
        admission_scopes(facts, served)
    } else {
        owned_resource_scopes(facts, served)
    }
}

/// The organization and team of `p` in `snap`. The principal was assembled from a snapshot that
/// had both rows; a newer snapshot without them means they were deleted since (S4).
fn chain<'a>(
    snap: &'a Snapshot,
    p: &Principal,
) -> Result<(&'a OrgConfig, &'a TeamRow), AdmissionFailure> {
    let org = snap.orgs.get(&p.org).ok_or(AdmissionFailure::Forbidden)?;
    let team = org
        .teams
        .iter()
        .find(|t| t.id == p.team)
        .ok_or(AdmissionFailure::Forbidden)?;
    Ok((org, team))
}

fn rejected(r: ScopeRejection) -> AdmissionFailure {
    match r {
        ScopeRejection::Blocked(scope) => AdmissionFailure::Blocked(scope),
        ScopeRejection::Expired(scope) => AdmissionFailure::Expired(scope),
        ScopeRejection::ModelNotAllowed => AdmissionFailure::ModelNotAllowed,
    }
}

/// Settings of the admission service. The permit and lease renewal periods are not settings:
/// they follow the limiter's permit TTL (`ConcurrencyLimiter::permit_ttl`, renewed every third
/// of it) and the ledger's lease TTL (`BillingRepo::lease_ttl`, `billing::lease_renewal`), one
/// source each (E-FR-1 ⑦).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmissionConfig {
    /// How long a snapshot stays admissible after its last confirmation (`config_sync.deadline`).
    pub config_deadline: Duration,
    /// Rate limits keep being judged by this instance's counters while Redis is unavailable
    /// (D34; default `false`, fail-closed). Concurrency is fail-closed regardless.
    pub fail_open: bool,
    /// Also produce the per-scope `x-ratelimit-<scope>-*` headers (D-H1).
    pub per_scope_headers: bool,
    /// Maintenance mode (`billing.maintenance`): `admit`, `admit_session` and `admit_tool` refuse with
    /// [`AdmissionFailure::Maintenance`] after the readiness check, before any limiter or ledger write.
    pub maintenance: bool,
}

/// What an [`AdmissionService`] runs on.
pub struct AdmissionParts<B, L, E: EndUserRepo, C, G> {
    pub repo: B,
    /// This gateway instance: the owner of the leases it takes.
    pub instance: InstanceId,
    pub limiter: Arc<L>,
    pub local: Arc<LocalLimiter>,
    pub end_users: Arc<EndUserCache<E>>,
    pub backlog: BacklogGuard,
    pub snapshot: SnapshotHandle,
    pub clock: C,
    pub ids: G,
    /// The license gate of the request path; an unlicensed `priority_reservation` is skipped.
    pub gate: Arc<dyn RuntimeGate>,
}

/// Where a request's limits were counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Via {
    /// No scope had a limit.
    Nowhere,
    Redis,
    /// `LocalLimiter`, while Redis was unavailable (`fail_open`).
    Local,
}

/// The limiter grants of one request.
#[derive(Debug, Clone)]
struct Limited {
    via: Via,
    grants: Vec<ScopeGrant>,
}

impl Limited {
    fn nowhere() -> Limited {
        Limited {
            via: Via::Nowhere,
            grants: Vec::new(),
        }
    }

    fn permit_scopes(&self) -> Vec<LimitScope> {
        self.grants
            .iter()
            .filter(|g| g.permit)
            .map(|g| g.scope.clone())
            .collect()
    }
}

/// Undoes a ticket's limiter writes: a request that never reached the upstream (`counted =
/// false`) counts nowhere (compensation, which also removes its permits, D-C2); one that did
/// keeps its counts and only gives its permits back. Failures are logged; windows and permit
/// TTLs bound what is left.
async fn release_limits<L: RateLimiter + ConcurrencyLimiter>(
    limiter: &L,
    local: &LocalLimiter,
    limited: &Limited,
    token: &str,
    counted: bool,
) {
    match (limited.via, counted) {
        (Via::Nowhere, _) | (Via::Local, true) => {}
        (Via::Local, false) => local.compensate(&limited.grants),
        (Via::Redis, false) => {
            if let Err(error) = limiter.compensate(&limited.grants, token).await {
                tracing::warn!(event = "ratelimit_compensation_failed", %error);
            }
        }
        (Via::Redis, true) => {
            let scopes = limited.permit_scopes();
            if !scopes.is_empty()
                && let Err(error) = limiter.release(&scopes, token).await
            {
                tracing::warn!(event = "concurrency_release_failed", %error);
            }
        }
    }
}

/// Renews `token`'s permits on `scopes` every `ttl / 3` until dropped. A failed renewal is
/// logged and retried; it never cancels the call (§8.2: a permit outlives a short Redis outage).
fn spawn_renewal<L>(
    limiter: Arc<L>,
    scopes: Vec<LimitScope>,
    token: String,
    ttl: Duration,
) -> DropGuard
where
    L: ConcurrencyLimiter + 'static,
{
    let stop = CancellationToken::new();
    let cancelled = stop.clone();
    tokio::spawn(async move {
        let period = (ttl / 3).max(MIN_RENEWAL);
        let mut ticker = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                () = cancelled.cancelled() => return,
                _ = ticker.tick() => {}
            }
            match limiter.renew(&scopes, &token, ttl).await {
                Ok(renewed) if usize::try_from(renewed).is_ok_and(|n| n >= scopes.len()) => {
                    tracing::debug!(event = "concurrency_renewed", renewed);
                }
                Ok(renewed) => {
                    tracing::warn!(
                        event = "concurrency_permit_expired",
                        renewed,
                        held = scopes.len()
                    );
                }
                Err(error) => tracing::warn!(event = "concurrency_renew_failed", %error),
            }
        }
    });
    stop.drop_guard()
}

type Cleanup = Box<dyn FnOnce(bool) + Send + Sync>;

/// One admitted request: its limiter grants, permits and operations. Finish it with
/// [`AdmissionService::settle`] or [`AdmissionService::abandon`]; dropping it unfinished releases
/// the limiter side in the background (logged as an ERROR) and leaves the ledger to recovery.
pub struct Ticket {
    token: String,
    shape: AdmissionShape,
    limited: Limited,
    ops: Vec<AdmittedOp>,
    /// What each admission effect of the plan did, in plan order.
    admit_effects: Vec<AdmitEffectResult>,
    /// The writes the settlement transaction makes with the items; they stay with the ticket, so
    /// a settlement retried with the returned ticket keeps them.
    effects: Vec<SettleEffect>,
    /// The settlement of each attached operation whose outcome is already known (§8.18.8); the
    /// settlement and the abandonment write them together with the call's own items.
    recorded: BTreeMap<OperationId, SettleItem>,
    dispatched: BTreeSet<OperationId>,
    /// The operations reserved at zero: a placeholder bound admitted for a reason other than a
    /// missing price, with no hard budget (§8.4.2.3). Their settlement never lands at the
    /// reservation (user ruling 2026-12-06, see [`Ticket::fail_closed`]).
    zero_reserved: BTreeSet<OperationId>,
    lease: Option<Lease>,
    keeper: Option<LeaseKeeperHandle>,
    renewal: Option<DropGuard>,
    headers: RateLimitHeaders,
    /// `Some` until the ticket is finished.
    cleanup: Option<Cleanup>,
}

impl std::fmt::Debug for Ticket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ticket")
            .field("token", &self.token)
            .field("operations", &self.ops.len())
            .field("dispatched", &self.dispatched.len())
            .field("lease", &self.lease)
            .finish_non_exhaustive()
    }
}

impl Ticket {
    /// Every admitted operation, in plan order.
    pub fn operations(&self) -> &[AdmittedOp] {
        &self.ops
    }

    /// The id of the operation admitted for `key`.
    pub fn operation(&self, key: &OperationKey) -> Option<OperationId> {
        self.ops.iter().find(|op| op.key == *key).map(|op| op.id)
    }

    /// Whether the operation admitted for `key` is dispatched.
    pub fn is_dispatched(&self, key: &OperationKey) -> bool {
        self.operation(key)
            .is_some_and(|op| self.dispatched.contains(&op))
    }

    /// What each effect of the plan's `admit_effects` did, in plan order.
    pub fn admit_effects(&self) -> &[AdmitEffectResult] {
        &self.admit_effects
    }

    /// Adds a write to the settlement transaction (§4.2 step 8): it commits with the items,
    /// and is rolled back with them.
    pub fn attach(&mut self, effect: SettleEffect) {
        self.effects.push(effect);
    }

    /// Records how the dispatched attached operation of `item` ends (§8.18.8); a later record for
    /// the same operation replaces the earlier one.
    pub fn record(&mut self, item: SettleItem) {
        let item = self.fail_closed(item);
        self.recorded.insert(item.op, item);
    }

    /// User ruling 2026-12-06: an operation reserved at zero whose settlement would be at its
    /// reservation (a reported meter with no price, or usage that could not all be read) would be
    /// billed 0. It is settled on the `Unknown` basis instead: a metered operation becomes
    /// uncertain and waits for a manual resolution at a verified amount, never settled at 0.
    fn fail_closed(&self, mut item: SettleItem) -> SettleItem {
        let at_reservation = !item.cost.is_complete() || item.settle_at_reservation.is_some();
        let priced = matches!(
            item.event,
            BillingEvent::Settle { basis } if basis != SettlementBasis::ProvenZero
                && basis != SettlementBasis::Unknown
        );
        if at_reservation && priced && self.zero_reserved.contains(&item.op) {
            tracing::error!(
                event = "settlement_unpriced_on_zero_reservation",
                operation = %item.op,
                price_missing = item.cost.price_missing.len(),
            );
            item.event = BillingEvent::Settle {
                basis: SettlementBasis::Unknown,
            };
            item.settle_at_reservation = None;
        }
        item
    }

    /// The priced cost of the attached operation of `key` whose settlement is already recorded.
    pub fn recorded_cost(&self, key: &OperationKey) -> Option<Money> {
        let op = self.operation(key)?;
        self.recorded.get(&op).map(|item| item.cost.total)
    }

    /// The rate-limit headers of the success response (D-H1).
    pub fn headers(&self) -> &RateLimitHeaders {
        &self.headers
    }

    /// The lease of the dispatched operations.
    pub fn lease(&self) -> Option<Lease> {
        self.lease
    }

    /// Whether the lease keeper found the lease lost (E-T11-1).
    pub fn lease_lost(&self) -> bool {
        self.keeper.as_ref().is_some_and(|k| *k.lost().borrow())
    }

    /// `items` and the recorded settlements of the attached operations they do not name.
    fn with_recorded(&self, items: &[SettleItem]) -> Vec<SettleItem> {
        let named: BTreeSet<OperationId> = items.iter().map(|item| item.op).collect();
        items
            .iter()
            .cloned()
            .map(|item| self.fail_closed(item))
            .chain(
                self.recorded
                    .values()
                    .filter(|item| !named.contains(&item.op))
                    .cloned(),
            )
            .collect()
    }

    /// The admitted operations neither dispatched nor settled by `items`: their reservations are
    /// released when the request settles (E-FR-1 ④).
    fn unsettled_reserved(&self, items: &[SettleItem]) -> Vec<OperationId> {
        let settled: BTreeSet<OperationId> = items.iter().map(|item| item.op).collect();
        self.ops
            .iter()
            .map(|op| op.id)
            .filter(|id| !self.dispatched.contains(id) && !settled.contains(id))
            .collect()
    }

    /// Disarms the drop cleanup and stops the background work; the finishing call takes over.
    async fn finish(&mut self) {
        self.cleanup = None;
        drop(self.renewal.take());
        if let Some(keeper) = self.keeper.take() {
            keeper.stop().await;
        }
    }
}

/// The limiter side of an admission between its Redis grants and its ticket (review M3, S-F1):
/// the only compensation path of a failed admission. Dropped there — the PostgreSQL admission
/// failed, or the admission future was dropped (a client gone) — it runs the same cleanup a
/// ticket would (compensation in the background, no ledger write) and stops the renewal.
struct Armed {
    cleanup: Option<Cleanup>,
    renewal: Option<DropGuard>,
}

impl Armed {
    /// The cleanup and the renewal, for the ticket.
    fn hand_over(mut self) -> (Option<Cleanup>, Option<DropGuard>) {
        (self.cleanup.take(), self.renewal.take())
    }
}

impl Drop for Armed {
    fn drop(&mut self) {
        if let Some(cleanup) = self.cleanup.take() {
            tracing::warn!(
                event = "admission_cancelled",
                "admission dropped before its ticket"
            );
            cleanup(false);
        }
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        if let Some(cleanup) = self.cleanup.take() {
            tracing::error!(
                event = "ticket_dropped_without_finish",
                token = %self.token,
                operations = self.ops.len(),
                dispatched = self.dispatched.len()
            );
            cleanup(!self.dispatched.is_empty());
        }
    }
}

/// The model group a call is served by, as the snapshot holds it.
struct Group<'a> {
    admission: Option<&'a GroupAdmission>,
    deployments: Vec<DeploymentCapacity>,
}

impl<'a> Group<'a> {
    fn of(snap: &'a Snapshot, org: &'a OrgConfig, id: ModelGroupId) -> Group<'a> {
        let admission = snap
            .global
            .model_groups
            .iter()
            .chain(&org.model_groups)
            .find(|g| g.id == id)
            .and_then(|g| g.settings.as_ref())
            .map(|s| &s.admission);
        let deployments = snap
            .global
            .deployments
            .iter()
            .chain(&org.deployments)
            .filter(|d| d.model_group_id == id)
            .map(DeploymentRow::capacity)
            .collect();
        Group {
            admission,
            deployments,
        }
    }
}

/// The facts of the end user `row` of `org` (D15-a: the effective policy and its version).
fn end_user_facts(row: &EndUserRow, org: &OrgRow) -> EntityFacts {
    let effective = effective_policy(row, org);
    EntityFacts {
        scope: LimitScope::owner(ScopeKind::EndUser, row.id.to_string()),
        policy: effective.policy.cloned(),
        policy_version: effective.version,
        blocked: row.blocked || org.blocked_end_users.contains(row.external_id.as_str()),
        expired: false,
        allowed_models: AllowedModels::Inherit,
    }
}

/// The principal's facts with the request's effective tags (design §6.1 tag trust, domain
/// `check_request_tags`): every requested tag (`&tag` included, `!tag` exempt and never charged)
/// must be in the key's or the team's `allowed_tags`, and the key's and team's default tags are
/// always attached, so leaving a tag out never escapes its budget. Every effective tag must be a
/// registered tag of the organization; its scope joins the facts and the attribution.
fn with_tags(
    facts: &PrincipalFacts,
    org: &OrgConfig,
    team: &TeamRow,
    key: &KeyAdmission,
    requested: &[String],
) -> Result<(PrincipalFacts, Vec<(TagId, String)>), AdmissionFailure> {
    let allowed: BTreeSet<String> = key
        .allowed_tags
        .iter()
        .chain(&team.allowed_tags)
        .cloned()
        .collect();
    let defaults: Vec<String> = key
        .default_tags
        .iter()
        .chain(&team.default_tags)
        .cloned()
        .collect();
    let effective = match check_request_tags(requested, &allowed, &defaults) {
        TagCheck::Accept(effective) => effective,
        TagCheck::Reject { tag } => return Err(AdmissionFailure::TagNotAllowed { tag }),
    };
    let mut facts = facts.clone();
    let mut tags = Vec::with_capacity(effective.len());
    for name in effective {
        let Some(tag) = org.tags.iter().find(|t| t.name == name) else {
            return Err(AdmissionFailure::TagNotAllowed { tag: name });
        };
        facts.tags.push(EntityFacts {
            scope: LimitScope::owner(ScopeKind::Tag, tag.id.to_string()),
            policy: tag.limit_policy.clone(),
            policy_version: tag.version,
            blocked: false,
            expired: false,
            allowed_models: AllowedModels::Inherit,
        });
        tags.push((tag.id, name));
    }
    Ok((facts, tags))
}

/// Tells the request log whom the call is attributed to: the resolved end user and the effective
/// tags `with_tags` accepted. Both are checked values; the request's raw ones never reach the log.
fn note_attribution(end_user: Option<EndUserId>, tags: &[(TagId, String)]) {
    crate::request_log::RequestLogContext::with_current(|log| {
        log.set_attribution(
            end_user,
            tags.iter().map(|(_, name)| name.clone()).collect(),
        );
    });
}

/// Orchestrates admission, dispatch, settlement and cleanup of calls (module docs).
pub struct AdmissionService<
    B: BillingRepo,
    L: RateLimiter + ConcurrencyLimiter,
    E: EndUserRepo,
    C: Clock,
    G: IdGen,
> {
    repo: B,
    instance: InstanceId,
    limiter: Arc<L>,
    local: Arc<LocalLimiter>,
    end_users: Arc<EndUserCache<E>>,
    backlog: BacklogGuard,
    snapshot: SnapshotHandle,
    clock: C,
    ids: G,
    gate: Arc<dyn RuntimeGate>,
    cfg: AdmissionConfig,
    alarm: DegradedAlarm,
    settlements: Option<Arc<dyn SettlementObserver>>,
    settled_spend: Option<Arc<dyn SettledSpend>>,
    refusals: Option<Arc<dyn ServiceMetrics>>,
}

impl<B, L, E, C, G> AdmissionService<B, L, E, C, G>
where
    B: BillingRepo + Clone + 'static,
    L: RateLimiter + ConcurrencyLimiter + 'static,
    E: EndUserRepo,
    C: Clock,
    G: IdGen,
{
    pub fn new(parts: AdmissionParts<B, L, E, C, G>, cfg: AdmissionConfig) -> Self {
        AdmissionService {
            repo: parts.repo,
            instance: parts.instance,
            limiter: parts.limiter,
            local: parts.local,
            end_users: parts.end_users,
            backlog: parts.backlog,
            snapshot: parts.snapshot,
            clock: parts.clock,
            ids: parts.ids,
            gate: parts.gate,
            cfg,
            alarm: DegradedAlarm::default(),
            settlements: None,
            settled_spend: None,
            refusals: None,
        }
    }

    /// Tells `sink` what the model calls of every committed settlement cost (§8.24.8).
    pub fn with_settled_spend(mut self, sink: Arc<dyn SettledSpend>) -> Self {
        self.settled_spend = Some(sink);
        self
    }

    /// Reports every settlement transaction's outcome to `observer`.
    pub fn with_settlement_observer(mut self, observer: Arc<dyn SettlementObserver>) -> Self {
        self.settlements = Some(observer);
        self
    }

    /// Counts every rate-limit refusal in `litellm_ratelimit_rejections_total{scope_type, shape}`.
    pub fn with_refusal_metrics(mut self, metrics: Arc<dyn ServiceMetrics>) -> Self {
        self.refusals = Some(metrics);
        self
    }

    /// Counts a rate-limit refusal of a request of `shape`; any other failure is not counted here.
    fn count_refusal(&self, shape: AdmissionShape, failure: &AdmissionFailure) {
        if let (Some(metrics), AdmissionFailure::RateLimited(rejection)) = (&self.refusals, failure)
        {
            metrics.ratelimit_rejected(rejection.scope.kind.as_str(), shape.name);
        }
    }

    /// The output cap of a call to `served` (appendix A.3.3.1 D-T3, domain `output_cap`): the
    /// request's `max_tokens`, else the group's `default_max_output_tokens`, else the model's
    /// context capacity, each capped by a known context capacity (N2); `Unboundable` with none.
    /// Its result is the plan's `max_output` and the cap sent upstream.
    pub fn max_output(
        &self,
        p: &Principal,
        served: ModelGroupId,
        max_tokens: Option<u64>,
        context_capacity: Option<u64>,
    ) -> Result<u64, AdmissionFailure> {
        let snap = self.snapshot.load();
        let default = snap.orgs.get(&p.org).and_then(|org| {
            Group::of(&snap, org, served)
                .admission
                .and_then(|a| a.default_max_output_tokens)
        });
        output_cap(max_tokens, default, context_capacity).map_err(AdmissionFailure::Unboundable)
    }

    /// Step 3 + 5: every limit of the plan's scopes, then every billing operation in one
    /// transaction (module docs for the order).
    pub async fn admit(
        &self,
        p: &Principal,
        shape: AdmissionShape,
        plan: CallPlan,
    ) -> Result<Ticket, AdmissionFailure> {
        let pending = self.pending(p, shape, plan, (None, None)).await?;
        self.write(pending).await
    }

    /// [`admit`](Self::admit) for a call of an agent session: its iteration is counted first (a call
    /// that is refused later counts too), and its budget is one more scope the operations reserve
    /// against.
    pub async fn admit_session(
        &self,
        p: &Principal,
        shape: AdmissionShape,
        plan: CallPlan,
        session: &SessionLimits,
    ) -> Result<Ticket, AdmissionFailure> {
        let pending = self.pending(p, shape, plan, (Some(session), None)).await?;
        self.write(pending).await
    }

    /// [`admit`](Self::admit) for a call made for a shadow evaluation: the hard budget of its leg is
    /// one more scope the operations reserve against, so the leg can never be taken past its limit.
    pub async fn admit_job(
        &self,
        p: &Principal,
        shape: AdmissionShape,
        plan: CallPlan,
        job: &JobBudget,
    ) -> Result<Ticket, AdmissionFailure> {
        let pending = self.pending(p, shape, plan, (None, Some(job))).await?;
        self.write(pending).await
    }

    /// Steps 4 and 5 of a tool call (§8.10.8): the principal's rpm and concurrency and the
    /// server's own `rpm` and `max_concurrent_requests` on the limiter, then, when the call has a
    /// non-zero price or a hard budget applies, its operations in one ledger transaction across the
    /// principal's budgets. A free call (its price an explicit 0.0) with no hard budget skips
    /// PostgreSQL and the ticket has no operations. No token is counted and no model group or
    /// PTU share applies.
    pub async fn admit_tool(
        &self,
        p: &Principal,
        shape: AdmissionShape,
        plan: ToolCallPlan,
    ) -> Result<Ticket, AdmissionFailure> {
        let pending = self.pending_tool(p, shape, plan).await?;
        self.write(pending).await
    }

    /// A held upstream listen of an MCP server (design §8.10.10): one request against the server's
    /// `rpm` and one of its concurrency permits, with no operation and no price. The listen belongs
    /// to no tool, so the plan names a nil tool id that no operation refers to. The holder gives the
    /// ticket back with `abandon` when the listen ends.
    pub async fn admit_listen(
        &self,
        p: &Principal,
        server: McpServerId,
    ) -> Result<Ticket, AdmissionFailure> {
        let plan = ToolCallPlan {
            server,
            tool: McpToolId::new(ulid::Ulid::nil()),
            tags: Vec::new(),
            end_user: litellm_domain::admission::end_user::RequestIdentities {
                header: None,
                body_user: None,
                anthropic_user_id: None,
                safety_identifier: None,
            },
            price: Money::ZERO,
            ops: Vec::new(),
        };
        self.admit_tool(p, AdmissionShape::SESSION, plan).await
    }

    async fn pending_tool(
        &self,
        p: &Principal,
        shape: AdmissionShape,
        plan: ToolCallPlan,
    ) -> Result<Pending, AdmissionFailure> {
        let snap = self.ready(p, &Action::Mcp)?;
        self.refuse_in_maintenance()?;
        let (org, team) = chain(&snap, p)?;
        let server = tool_server(&snap, org, plan.server)?;
        check_tool_plan(shape, &plan)?;
        let team_scope = p.facts.team.scope.clone();
        let (mut facts, tags) = with_tags(&p.facts, org, team, &p.key_admission, &plan.tags)?;
        principal_scopes(&facts).map_err(rejected)?;
        let end_user = self
            .bind_end_user(p, org, team, &plan.end_user, &mut facts)
            .await?;
        note_attribution(end_user, &tags);
        let scopes = [
            principal_scopes(&facts).map_err(rejected)?,
            server_limits(server).into_iter().collect(),
            resource_budget_scopes(&facts, ResourceRef::McpServer(plan.server)),
        ]
        .concat();
        let hard_budget = scopes
            .iter()
            .any(|s| s.budget.is_some_and(|b| b.hard_limit.is_some()));
        let charged = !plan.price.amount().is_zero() || hard_budget;
        let ops: Vec<OperationSpec> = if shape.billable && charged {
            plan.ops
                .iter()
                .map(|op| spec_for_tool(op, plan.server))
                .collect()
        } else {
            Vec::new()
        };
        if !ops.is_empty() {
            self.backlog
                .check(p.org, None, hard_budget)
                .map_err(AdmissionFailure::BacklogBlocked)?;
        }
        let token = self.ids.ulid().to_string();
        let requests = scope_requests(&scopes, shape, |_| Ok(0))?;
        let upstream_pressure = self.upstream_pressure(&requests, None).await;
        let request = litellm_ports::limits::AdmitRequest {
            request_token: token.clone(),
            scopes: requests,
            precheck_only: false,
            upstream_pressure,
        };
        let (limited, armed, headers) = self
            .grant(&request, &token)
            .await
            .inspect_err(|failure| self.count_refusal(shape, failure))?;
        Ok(Pending {
            token,
            shape,
            headers,
            limited,
            armed,
            batch: to_port_batch(p, end_user, tags, &scopes, ops, Vec::new()),
            team_scope,
        })
    }

    /// Steps 3 and the checks before 5, up to the ledger write: every limit of the plan's scopes
    /// granted, the batch the ledger will write built. Dropping the result compensates the
    /// limiter.
    async fn pending(
        &self,
        p: &Principal,
        shape: AdmissionShape,
        plan: CallPlan,
        (session, job): (Option<&SessionLimits>, Option<&JobBudget>),
    ) -> Result<Pending, AdmissionFailure> {
        let snap = self.ready(p, &Action::Inference)?;
        self.refuse_in_maintenance()?;
        let (org, team) = chain(&snap, p)?;
        if let Some(session) = session {
            self.count_iteration(p, session)
                .await
                .inspect_err(|failure| self.count_refusal(shape, failure))?;
        }
        let team_scope = p.facts.team.scope.clone();
        let (mut facts, tags) = with_tags(&p.facts, org, team, &p.key_admission, &plan.tags)?;
        scopes_of(shape, &facts, plan.served_group).map_err(rejected)?;
        let end_user = self
            .bind_end_user(p, org, team, &plan.end_user, &mut facts)
            .await?;
        note_attribution(end_user, &tags);
        let scopes = [
            scopes_of(shape, &facts, plan.served_group).map_err(rejected)?,
            session
                .and_then(|session| session_scope(p.org, session))
                .into_iter()
                .collect(),
            job.map(job_scope).into_iter().collect(),
        ]
        .concat();
        if let Some(reason) = &plan.unboundable
            && (reason.refused_under_every_scope()
                || scopes
                    .iter()
                    .any(|s| s.budget.is_some_and(|b| b.hard_limit.is_some())))
        {
            return Err(AdmissionFailure::Unboundable(*reason));
        }
        let group = Group::of(&snap, org, plan.served_group);
        let ops: Vec<OperationSpec> = if shape.billable {
            plan.ops.iter().map(|op| spec(op, &plan)).collect()
        } else {
            Vec::new()
        };
        if ops.is_empty() && !plan.admit_effects.is_empty() {
            return Err(AdmissionFailure::InvalidPlan(
                "admit effects need billable operations".to_owned(),
            ));
        }
        if shape.billable {
            let hard_budget = scopes
                .iter()
                .any(|s| s.budget.is_some_and(|b| b.hard_limit.is_some()));
            // The served deployment's backlog, and the organization-level backlog when an
            // operation has no deployment (E-FR-1 ⑥).
            let deployments: BTreeSet<Option<DeploymentId>> =
                ops.iter().map(|op| op.deployment).collect();
            for deployment in deployments {
                self.backlog
                    .check(p.org, deployment, hard_budget)
                    .map_err(AdmissionFailure::BacklogBlocked)?;
            }
            check_ptu(team, &group.deployments, &plan)?;
        }
        let token = self.ids.ulid().to_string();
        let priority = if shape.billable {
            priority_scope(&plan, team, &p.key_admission, &group, self.gate.as_ref())?
        } else {
            None
        };
        let request = self
            .limit_request(&scopes, shape, &plan, priority, token.clone())
            .await?;
        let (limited, armed, headers) = self
            .grant(&request, &token)
            .await
            .inspect_err(|failure| self.count_refusal(shape, failure))?;
        let budgets = [scopes, attached_budget_scopes(&facts, &plan)].concat();
        Ok(Pending {
            token,
            shape,
            headers,
            limited,
            armed,
            batch: to_port_batch(p, end_user, tags, &budgets, ops, plan.admit_effects),
            team_scope,
        })
    }

    /// Counts one iteration of the session (a call that fails later counts too); the call after the
    /// last allowed one is refused. A limiter that cannot answer refuses the call.
    async fn count_iteration(
        &self,
        p: &Principal,
        session: &SessionLimits,
    ) -> Result<(), AdmissionFailure> {
        let Some(max) = session.max_iterations else {
            return Ok(());
        };
        let rejected = || {
            let scope =
                LimitScope::owner(ScopeKind::AgentSession, format!("{}:{}", p.org, session.id));
            AdmissionFailure::RateLimited(Box::new(RateLimitRejection {
                message: format!("Max iterations limit exceeded for {scope}. Limit: {max}"),
                headers: RateLimitHeaders::default(),
                kind: LimitKind::IterationCap,
                retry_after: None,
                reset_at: None,
                limit_is_zero: max == 0,
                scope,
            }))
        };
        match self.limiter.incr_iterations(p.org, &session.id, max).await {
            Ok(litellm_domain::ratelimit::LimitCheck::Admit) => Ok(()),
            Ok(_) => Err(rejected()),
            Err(error) => {
                tracing::warn!(event = "iteration_counter_unavailable", %error);
                Err(AdmissionFailure::RateLimiterUnavailable)
            }
        }
    }

    /// The end user the request's identities resolve to; its scopes join `facts`.
    async fn bind_end_user(
        &self,
        p: &Principal,
        org: &OrgConfig,
        team: &TeamRow,
        identities: &RequestIdentities,
        facts: &mut PrincipalFacts,
    ) -> Result<Option<EndUserId>, AdmissionFailure> {
        let key_sources = Some(p.key_admission.end_user_sources.as_slice());
        match self
            .end_users
            .resolve(org, team, key_sources, identities)
            .await?
        {
            EndUserResolution::Known(row) => {
                facts.end_user = Some(end_user_facts(&row, &org.org));
                Ok(Some(row.id))
            }
            EndUserResolution::None => Ok(None),
        }
    }

    /// Step 3: `request` granted on the limiter. From here on the limiter holds counts and
    /// permits: the permits are renewed at once (E-T21-8) and everything is undone if the
    /// returned [`Armed`] is dropped before a ticket exists (M3).
    async fn grant(
        &self,
        request: &litellm_ports::limits::AdmitRequest,
        token: &str,
    ) -> Result<(Limited, Armed, RateLimitHeaders), AdmissionFailure> {
        let limited = self.limit(request).await?;
        let armed = Armed {
            cleanup: Some(self.cleanup(&limited, token)),
            renewal: self.renewal(&limited, token),
        };
        let usages: Vec<ScopeUsage> = limited.grants.iter().map(|g| g.usage.clone()).collect();
        let headers = render(&usages, self.cfg.per_scope_headers);
        Ok((limited, armed, headers))
    }

    /// The ledger write of a request whose limits were granted: its ticket.
    async fn write(&self, pending: Pending) -> Result<Ticket, AdmissionFailure> {
        let (admitted, admit_effects) = match pending.batch.clone() {
            None => (Vec::new(), Vec::new()),
            Some(batch) => match self.repo.admit(batch).await {
                Ok(admitted) => (admitted.ops, admitted.effects),
                Err(e) => return Err(refused(pending, e)),
            },
        };
        Ok(self.ticket_from(pending, admitted, admit_effects))
    }

    /// The ticket of a request whose ledger write succeeded.
    fn ticket_from(
        &self,
        pending: Pending,
        ops: Vec<AdmittedOp>,
        admit_effects: Vec<AdmitEffectResult>,
    ) -> Ticket {
        let zero_keys: BTreeSet<OperationKey> = pending
            .batch
            .iter()
            .flat_map(|batch| &batch.ops)
            .filter(|spec| spec.bound.amount == Money::ZERO)
            .map(|spec| spec.key)
            .collect();
        let zero_reserved = ops
            .iter()
            .filter(|op| zero_keys.contains(&op.key))
            .map(|op| op.id)
            .collect();
        let (cleanup, renewal) = pending.armed.hand_over();
        Ticket {
            zero_reserved,
            token: pending.token,
            shape: pending.shape,
            headers: pending.headers,
            limited: pending.limited,
            ops,
            admit_effects,
            effects: Vec::new(),
            recorded: BTreeMap::new(),
            dispatched: BTreeSet::new(),
            lease: None,
            keeper: None,
            renewal,
            cleanup,
        }
    }

    /// The first turn of a realtime session (§8.18.5.2): admits `plan` and dispatches its
    /// operations in one ledger transaction, so the upstream has a committed intent before it can
    /// bill anything. A failure leaves nothing reserved and the limiter compensated.
    pub async fn arm(
        &self,
        p: &Principal,
        shape: AdmissionShape,
        plan: CallPlan,
    ) -> Result<Ticket, AdmissionFailure> {
        let pending = self.pending(p, shape, plan, (None, None)).await?;
        let Some(batch) = pending.batch.clone() else {
            return Err(AdmissionFailure::InvalidPlan(
                "a turn to arm has billable operations".to_owned(),
            ));
        };
        let nothing = SettlementBatch {
            lease: None,
            items: Vec::new(),
            release: Vec::new(),
            effects: Vec::new(),
        };
        match self
            .repo
            .settle_and_arm(nothing, batch, self.instance)
            .await
        {
            Ok(armed) => Ok(self.armed_ticket(pending, armed.admitted, armed.dispatched)),
            Err(e) => Err(refused(pending, e)),
        }
    }

    /// The boundary of two turns (§8.18.5.2): settles the ended turn `prev` on `items` and
    /// admits and dispatches `next` in one ledger transaction. The limits of `next` are granted
    /// first and compensated when the transaction does not commit; `prev` stays unfinished then,
    /// holding its lease and permits, so the caller can settle it on its own
    /// ([`SettleAndArmError::Admit`]) or retry.
    pub async fn settle_and_arm(
        &self,
        p: &Principal,
        prev: Ticket,
        items: Vec<SettleItem>,
        shape: AdmissionShape,
        next: CallPlan,
        actual_tokens: u64,
    ) -> Result<Ticket, Box<NotArmed>> {
        let pending = match self.pending(p, shape, next, (None, None)).await {
            Ok(pending) => pending,
            Err(failure) => return Err(Box::new(NotArmed { prev, failure })),
        };
        let Some(batch) = pending.batch.clone() else {
            return Err(Box::new(NotArmed {
                prev,
                failure: AdmissionFailure::InvalidPlan(
                    "a turn to arm has billable operations".to_owned(),
                ),
            }));
        };
        let items: Vec<SettleItem> = items
            .into_iter()
            .map(|item| prev.fail_closed(item))
            .collect();
        let release = prev.unsettled_reserved(&items);
        let settlement = SettlementBatch {
            lease: prev.lease,
            items,
            release,
            effects: prev.effects.clone(),
        };
        match self
            .repo
            .settle_and_arm(settlement, batch, self.instance)
            .await
        {
            Ok(armed) => {
                self.finish_settled(prev, actual_tokens).await;
                Ok(self.armed_ticket(pending, armed.admitted, armed.dispatched))
            }
            Err(e) => Err(Box::new(NotArmed {
                prev,
                failure: refused(pending, e),
            })),
        }
    }

    /// The ticket of a turn armed by the ledger: dispatched under its lease, which a keeper
    /// renews.
    fn armed_ticket(&self, pending: Pending, admitted: Admitted, dispatched: Dispatched) -> Ticket {
        let mut ticket = self.ticket_from(pending, admitted.ops, admitted.effects);
        ticket.dispatched = ticket.ops.iter().map(|op| op.id).collect();
        ticket.lease = Some(dispatched.lease);
        ticket.keeper = Some(LeaseKeeper::spawn(
            self.repo.clone(),
            ticket.ops.iter().map(|op| op.id).collect(),
            dispatched.lease,
            lease_renewal(self.repo.lease_ttl()),
        ));
        ticket
    }

    /// Step 6: moves the operations of `keys` to dispatched; the upstream call may start only
    /// after `Ok`. The lease of the request's operations is renewed from now on (attached ones
    /// still reserved included; the permits are renewed since admission). Once the lease is lost nothing
    /// more is dispatched (`LeaseLost`, E-T11-1).
    pub async fn dispatch(
        &self,
        t: &mut Ticket,
        keys: &[OperationKey],
    ) -> Result<(), AdmissionFailure> {
        if t.lease_lost() {
            tracing::warn!(event = "dispatch_refused_lease_lost", token = %t.token);
            return Err(AdmissionFailure::LeaseLost);
        }
        let ids = keys
            .iter()
            .map(|key| {
                t.operation(key).ok_or_else(|| {
                    AdmissionFailure::InvalidPlan(format!("operation {key:?} was not admitted"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if ids.is_empty() {
            return Ok(());
        }
        let dispatched = self.repo.dispatch(&ids, self.instance).await?;
        t.dispatched.extend(ids);
        t.lease = Some(dispatched.lease);
        if let Some(previous) = t.keeper.take() {
            previous.stop().await;
        }
        t.keeper = Some(LeaseKeeper::spawn(
            self.repo.clone(),
            t.ops.iter().map(|op| op.id).collect(),
            dispatched.lease,
            lease_renewal(self.repo.lease_ttl()),
        ));
        Ok(())
    }

    /// Raises the bound of the operation of `key` to `new_bound` after a `pre_call` step changed
    /// the request (§8.18.8): only the increase is reserved, and a budget that cannot hold it
    /// refuses the call with nothing changed.
    pub async fn rebound(
        &self,
        p: &Principal,
        t: &Ticket,
        key: &OperationKey,
        new_bound: UpperBound,
    ) -> Result<(), AdmissionFailure> {
        let op = t.operation(key).ok_or_else(|| {
            AdmissionFailure::InvalidPlan(format!("operation {key:?} was not admitted"))
        })?;
        let lease = t.lease.filter(|_| t.dispatched.contains(&op));
        self.repo
            .rebound(op, new_bound, lease)
            .await
            .map_err(|error| AdmissionFailure::from_admit(error, &p.facts.team.scope))
    }

    /// The continuation of an asynchronous job that waits for input (§8.18.6.8): the bound of the
    /// next phase is added to the job's operation and the job goes back to `running` in one
    /// ledger transaction. A budget that cannot hold the increase refuses with nothing changed.
    /// Returns the poll generation the job has now.
    pub async fn continue_async_job(
        &self,
        p: &Principal,
        op: OperationId,
        job: &ManagedId,
        phase: UpperBound,
        deadline_at: jiff::Timestamp,
        first_poll_in: std::time::Duration,
    ) -> Result<u64, AdmissionFailure> {
        self.repo
            .continue_async_job(op, job.clone(), phase, deadline_at, first_poll_in)
            .await
            .map_err(|error| AdmissionFailure::from_admit(error, &p.facts.team.scope))
    }

    /// The hand-off of an asynchronous job (§8.18.6.2), step 8 of the AsyncJob shape: the
    /// dispatched operation of `key` becomes `async_pending` together with the job, in one ledger
    /// transaction, and only then are the token reservation settled to `actual_tokens` and the
    /// permits released. A confirmation PostgreSQL did not give is asked for again (the hand-off
    /// is idempotent), and when it never comes the sealed provider reference is kept with the
    /// operation, the ticket is given up and recovery makes the operation uncertain.
    pub async fn accept_async(
        &self,
        t: Ticket,
        key: &OperationKey,
        job: NewAsyncJob,
        actual_tokens: u64,
    ) -> Result<ManagedId, AdmissionFailure> {
        let (Some(op), Some(lease)) = (t.operation(key), t.lease()) else {
            self.abandon(t).await;
            return Err(AdmissionFailure::InvalidPlan(
                "an async job is accepted for a dispatched operation".to_owned(),
            ));
        };
        let sealed = job.provider_job_ref.clone();
        let mut last = None;
        for attempt in 0..ACCEPT_ATTEMPTS {
            match self.repo.accept_async(op, job.clone(), lease).await {
                Ok(id) => {
                    self.finish_settled(t, actual_tokens).await;
                    return Ok(id);
                }
                Err(error @ (BillingError::Persistence(_) | BillingError::Conflict)) => {
                    tracing::warn!(event = "async_accept_retryable", attempt, %error);
                    last = Some(error);
                    tokio::time::sleep(ACCEPT_BACKOFF * (attempt + 1)).await;
                }
                Err(error) => {
                    last = Some(error);
                    break;
                }
            }
        }
        let error = last.unwrap_or(BillingError::Conflict);
        if let Err(note) = self.repo.record_provider_job(op, lease, sealed).await {
            tracing::error!(event = "async_job_reference_not_recorded", operation = %op, error = %note);
        }
        self.abandon(t).await;
        Err(AdmissionFailure::from(error))
    }

    /// The hand-off of a streamed run that stopped for the client's input (§8.18.6.8 item 6): the
    /// dispatched operation of `key` becomes `async_pending` with the run as a job in `awaiting_input`,
    /// in one ledger transaction, and only then are the token reservation settled to `actual_tokens`
    /// and the permits released. Like [`AdmissionService::accept_async`], a confirmation PostgreSQL
    /// did not give is asked for again (the hand-off is idempotent); when it never comes the ticket
    /// is given up and recovery makes the operation uncertain.
    pub async fn accept_stopped_run(
        &self,
        t: Ticket,
        key: &OperationKey,
        run: StreamedRun,
        abandon_at: jiff::Timestamp,
        observed_usage: Option<serde_json::Value>,
        actual_tokens: u64,
    ) -> Result<ManagedId, AdmissionFailure> {
        let (Some(op), Some(lease)) = (t.operation(key), t.lease()) else {
            self.abandon(t).await;
            return Err(AdmissionFailure::InvalidPlan(
                "a stopped run is handed over for a dispatched operation".to_owned(),
            ));
        };
        let mut last = None;
        for attempt in 0..ACCEPT_ATTEMPTS {
            match self
                .repo
                .accept_stopped_run(op, run.clone(), abandon_at, observed_usage.clone(), lease)
                .await
            {
                Ok(id) => {
                    self.finish_settled(t, actual_tokens).await;
                    return Ok(id);
                }
                Err(error @ (BillingError::Persistence(_) | BillingError::Conflict)) => {
                    tracing::warn!(event = "stopped_run_accept_retryable", attempt, %error);
                    last = Some(error);
                    tokio::time::sleep(ACCEPT_BACKOFF * (attempt + 1)).await;
                }
                Err(error) => {
                    last = Some(error);
                    break;
                }
            }
        }
        self.abandon(t).await;
        Err(AdmissionFailure::from(
            last.unwrap_or(BillingError::Conflict),
        ))
    }

    /// Steps 8 + 10: settles `items`, and cancels every admitted operation neither dispatched
    /// nor in `items` (attachments not run, unused fan-out parts) with its reservations released,
    /// in one ledger transaction whose commit is what lets P3 send the final success (step 9);
    /// then settles the token reservation to `actual_tokens` and releases the permits in the
    /// background (failures logged; windows and TTLs bound them).
    ///
    /// The lease keeper and the permits stay with the ticket until the ledger has the outcome
    /// (E-FR-1 ⑤): when PostgreSQL does not confirm, [`SettleError::Retry`] hands the ticket and
    /// the items back to settle again (a settled operation reads back its result). When the lease
    /// was lost (recovery took dispatched operations over), each item is settled on its own: an
    /// operation still held settles under the lease, an uncertain one with authoritative or
    /// partial evidence through `submit_evidence`; one without such evidence stays uncertain for
    /// manual resolution ([`SettleError::Uncertain`]).
    pub async fn settle(
        &self,
        t: Ticket,
        items: Vec<SettleItem>,
        actual_tokens: u64,
    ) -> Result<Settled, SettleError> {
        let written = t.with_recorded(&items);
        let release = t.unsettled_reserved(&written);
        let outcome = if written.is_empty() && release.is_empty() && t.effects.is_empty() {
            Ok(Settled { items: Vec::new() })
        } else {
            self.repo
                .settle(SettlementBatch {
                    lease: t.lease,
                    items: written.clone(),
                    release: release.clone(),
                    effects: t.effects.clone(),
                })
                .await
        };
        let outcome = match outcome {
            Ok(settled) => Ok((settled, Vec::new())),
            Err(BillingError::StaleGeneration { .. } | BillingError::LeaseLost) => {
                tracing::warn!(event = "settlement_after_lease_lost", token = %t.token);
                self.settle_after_lease_lost(t.lease, &written, &release, &t.effects)
                    .await
            }
            Err(error) => Err(error),
        };
        if let Some(observer) = &self.settlements {
            match &outcome {
                Err(BillingError::Persistence(_)) => observer.failed(),
                Ok(_) => observer.succeeded(),
                Err(_) => {}
            }
        }
        match outcome {
            Err(error @ (BillingError::Persistence(_) | BillingError::Conflict)) => {
                tracing::warn!(event = "settlement_retryable", token = %t.token, %error);
                Err(SettleError::Retry(Box::new(SettleRetry {
                    ticket: t,
                    items,
                    error,
                })))
            }
            Err(error) => {
                self.finish_settled(t, actual_tokens).await;
                Err(SettleError::Failed(error))
            }
            Ok((settled, uncertain)) => {
                if let Some(sink) = &self.settled_spend {
                    sink.settled(model_spend(&written));
                }
                self.finish_settled(t, actual_tokens).await;
                if uncertain.is_empty() {
                    Ok(settled)
                } else {
                    Err(SettleError::Uncertain { settled, uncertain })
                }
            }
        }
    }

    /// The settlement of a request whose lease was lost, one operation per transaction: an
    /// operation still held by the lease (or already final) settles as usual; one recovery made
    /// uncertain settles through `submit_evidence` when its item carries authoritative or partial
    /// evidence, else it is returned as uncertain. The undispatched operations are cancelled. The
    /// `effects` follow in one transaction after all of them, each guarded by its own
    /// idempotence (`BillingRepo::apply_effects`): a response is saved even for an operation that
    /// stayed uncertain.
    async fn settle_after_lease_lost(
        &self,
        lease: Option<Lease>,
        items: &[SettleItem],
        release: &[OperationId],
        effects: &[SettleEffect],
    ) -> Result<(Settled, Vec<OperationId>), BillingError> {
        let mut settled = Vec::with_capacity(items.len() + release.len());
        let mut uncertain = Vec::new();
        for item in items {
            let single = SettlementBatch {
                lease,
                items: vec![item.clone()],
                release: Vec::new(),
                effects: Vec::new(),
            };
            match self.repo.settle(single).await {
                Ok(s) => settled.extend(s.items),
                Err(BillingError::StaleGeneration { .. }) => match evidence_basis(&item.event) {
                    Some(basis) => {
                        let evidence = item
                            .evidence
                            .clone()
                            .unwrap_or_else(|| serde_json::json!({ "source": LATE_EVIDENCE }));
                        let outcome = self
                            .repo
                            .submit_evidence(
                                item.op,
                                basis,
                                item.usage_detail.clone(),
                                item.cost.clone(),
                                evidence,
                            )
                            .await?;
                        settled.push(SettledItem {
                            op: item.op,
                            outcome,
                        });
                    }
                    None => {
                        tracing::warn!(event = "settlement_left_uncertain", operation = %item.op);
                        uncertain.push(item.op);
                    }
                },
                Err(error) => return Err(error),
            }
        }
        if !release.is_empty() {
            settled.extend(self.repo.abort_before_dispatch(release).await?.items);
        }
        if !effects.is_empty() {
            self.repo.apply_effects(effects.to_vec()).await?;
        }
        Ok((Settled { items: settled }, uncertain))
    }

    /// Ends `t` after the ledger has its outcome: stops the lease keeper and the permit renewal,
    /// then settles the token reservation and releases the permits in the background.
    async fn finish_settled(&self, mut t: Ticket, actual_tokens: u64) {
        t.finish().await;
        let limiter = Arc::clone(&self.limiter);
        let limited = t.limited.clone();
        let token = t.token.clone();
        let settle_tokens = t.shape.counts_tpm && limited.via == Via::Redis;
        tokio::spawn(async move {
            let settle = async {
                if settle_tokens
                    && !limited.grants.is_empty()
                    && let Err(error) = limiter.settle(&limited.grants, actual_tokens).await
                {
                    tracing::warn!(event = "ratelimit_settle_failed", %error);
                }
            };
            let release = async {
                let scopes = limited.permit_scopes();
                if limited.via == Via::Redis
                    && !scopes.is_empty()
                    && let Err(error) = limiter.release(&scopes, &token).await
                {
                    tracing::warn!(event = "concurrency_release_failed", %error);
                }
            };
            tokio::join!(settle, release);
        });
    }

    /// The exit of a request that will not be (further) dispatched: its reserved operations are
    /// cancelled and their reservations released; a request that never dispatched counts nowhere
    /// (compensation), one that did keeps its counts and gives back its permits.
    pub async fn abandon(&self, mut t: Ticket) {
        let lease_lost = t.lease_lost();
        t.finish().await;
        let reserved: Vec<OperationId> = t
            .ops
            .iter()
            .map(|op| op.id)
            .filter(|id| !t.dispatched.contains(id))
            .collect();
        let recorded: Vec<SettleItem> = t.recorded.values().cloned().collect();
        if !recorded.is_empty() {
            let batch = SettlementBatch {
                lease: t.lease,
                items: recorded,
                release: reserved.clone(),
                effects: Vec::new(),
            };
            if let Err(error) = self.repo.settle(batch).await {
                tracing::warn!(event = "attached_settlement_failed", %error, operations = t.recorded.len());
            }
        } else if !reserved.is_empty()
            && let Err(error) = self.repo.abort_before_dispatch(&reserved).await
        {
            tracing::warn!(event = "admission_abort_failed", %error, operations = reserved.len());
        }
        let counted = !t.dispatched.is_empty();
        if counted && lease_lost {
            // E-T11-1: recovery owns the dispatched operations; giving up is the expected path.
            tracing::warn!(event = "ticket_abandoned_after_lease_lost", token = %t.token);
        } else if counted {
            tracing::error!(
                event = "ticket_abandoned_after_dispatch",
                token = %t.token,
                dispatched = t.dispatched.len()
            );
        }
        release_limits(&*self.limiter, &self.local, &t.limited, &t.token, counted).await;
    }

    /// Maintenance mode refuses every admission that would create an operation; the lightweight
    /// gate and the settlement of work in flight are not admissions and stay open.
    fn refuse_in_maintenance(&self) -> Result<(), AdmissionFailure> {
        if self.cfg.maintenance {
            return Err(AdmissionFailure::Maintenance);
        }
        Ok(())
    }

    /// The snapshot, once it is admissible and `p` may take `action` (`authorize`, the second
    /// layer behind authentication's scope check, E-T19-2).
    fn ready(&self, p: &Principal, action: &Action) -> Result<Arc<Snapshot>, AdmissionFailure> {
        if !self
            .snapshot
            .is_admissible(self.clock.now(), self.cfg.config_deadline)
        {
            return Err(AdmissionFailure::NotReady);
        }
        let target = Target {
            org: Some(p.org),
            team: Some(p.team),
            project: p.project,
            ..Target::default()
        };
        if let Decision::Deny(reason) = authorize(&p.subject, action, &target) {
            tracing::info!(event = "admission_forbidden", key = p.key.as_ref().map(tracing::field::display), reason = ?reason);
            return Err(AdmissionFailure::Forbidden);
        }
        Ok(self.snapshot.load())
    }

    /// The limiter request of `scopes` (those with rates) and, for a model call to a group with a
    /// known capacity, the group's priority-share scope (D14, D-P1/D-P2).
    async fn limit_request(
        &self,
        scopes: &[EffectiveScope],
        shape: AdmissionShape,
        plan: &CallPlan,
        priority: Option<ScopeRequest>,
        token: String,
    ) -> Result<litellm_ports::limits::AdmitRequest, AdmissionFailure> {
        let mut requests = scope_requests(scopes, shape, |limits| {
            reserved_tokens(
                limits.tpm_basis,
                limits.count_cache_read,
                plan.input,
                plan.max_output,
                plan.n,
            )
            .ok_or(AdmissionFailure::Unboundable(TOKEN_OVERFLOW))
        })?;
        requests.extend(priority);
        let upstream_pressure = self.upstream_pressure(&requests, plan.deployment).await;
        Ok(litellm_ports::limits::AdmitRequest {
            request_token: token,
            scopes: requests,
            precheck_only: false,
            upstream_pressure,
        })
    }

    /// The deployment's upstream pressure (D39), asked only when a scope enforces on it; an
    /// unanswered question enforces (fail closed).
    async fn upstream_pressure(
        &self,
        requests: &[ScopeRequest],
        deployment: Option<DeploymentId>,
    ) -> bool {
        let wanted = requests.iter().any(|s| !s.limits.enforce.applies(false));
        match (wanted, deployment) {
            (true, Some(deployment)) => match self.limiter.upstream_pressure(deployment).await {
                Ok(pressure) => pressure,
                Err(error) => {
                    tracing::warn!(event = "upstream_pressure_unknown", %error);
                    true
                }
            },
            (true, None) => true,
            (false, _) => false,
        }
    }

    /// The renewal of `limited`'s permits from the Redis admission on (E-T21-8): every TTL / 3,
    /// so a permit never expires during the steps before dispatch.
    fn renewal(&self, limited: &Limited, token: &str) -> Option<DropGuard> {
        let permits = limited.permit_scopes();
        (limited.via == Via::Redis && !permits.is_empty()).then(|| {
            spawn_renewal(
                Arc::clone(&self.limiter),
                permits,
                token.to_owned(),
                self.limiter.permit_ttl(),
            )
        })
    }

    /// The drop cleanup of a ticket over `limited` (module docs).
    fn cleanup(&self, limited: &Limited, token: &str) -> Cleanup {
        let limiter = Arc::clone(&self.limiter);
        let local = Arc::clone(&self.local);
        let limited = limited.clone();
        let token = token.to_owned();
        Box::new(move |counted| match tokio::runtime::Handle::try_current() {
            Ok(runtime) => {
                runtime.spawn(async move {
                    release_limits(&*limiter, &local, &limited, &token, counted).await;
                });
            }
            Err(_) => tracing::error!(event = "ticket_cleanup_without_runtime", token = %token),
        })
    }

    /// The 429 of `scope`'s rejection (D-H1/D-H2, D-Z1): `reset_at` = now + `retry_after`, the
    /// headers of the rejecting scope and the v3 message.
    fn rate_limited(
        &self,
        req: &litellm_ports::limits::AdmitRequest,
        scope: LimitScope,
        kind: LimitKind,
        retry_after: Option<RetryAfter>,
        limit_is_zero: bool,
    ) -> AdmissionFailure {
        let now = self.clock.now();
        let reset_at = retry_after.and_then(|r| {
            let secs = i64::try_from(r.secs).ok()?;
            now.checked_add(SignedDuration::from_secs(secs)).ok()
        });
        let request = req.scopes.iter().find(|s| s.scope == scope);
        let limits = request.map(|s| s.limits).unwrap_or_default();
        let limit = match kind {
            LimitKind::Requests | LimitKind::IterationCap => limits.rpm,
            LimitKind::Tokens => limits.tpm,
            LimitKind::DailyTokens => limits.tpd,
            LimitKind::Concurrency => limits.max_concurrency.map(u64::from),
            LimitKind::PriorityShare => request
                .and_then(|s| s.priority.as_ref())
                .and_then(|p| Some(class_limit(p.capacity_tpm.or(p.capacity_rpm)?, p.share))),
        };
        let message_kind = match kind {
            LimitKind::Requests | LimitKind::IterationCap => MessageKind::Requests,
            LimitKind::Tokens | LimitKind::DailyTokens | LimitKind::PriorityShare => {
                MessageKind::Tokens
            }
            LimitKind::Concurrency => MessageKind::Concurrency,
        };
        let usage = ScopeUsage {
            scope: scope.clone(),
            limit_requests: limits.rpm,
            remaining_requests: (message_kind == MessageKind::Requests).then_some(0),
            limit_tokens: limits.tpm,
            remaining_tokens: (message_kind == MessageKind::Tokens).then_some(0),
            reset_ms: retry_after.map(|r| r.secs.saturating_mul(1_000)),
        };
        let message = rate_limit_message(
            &scope,
            message_kind,
            limit.unwrap_or(0),
            0,
            reset_at.unwrap_or(now),
        );
        AdmissionFailure::RateLimited(Box::new(RateLimitRejection {
            headers: render(std::slice::from_ref(&usage), self.cfg.per_scope_headers),
            scope,
            kind,
            retry_after,
            reset_at,
            limit_is_zero,
            message,
        }))
    }
}

/// The limiter requests of the scopes that have rates: what `shape` counts, with the tokens a
/// scope reserves from `tokens` (asked only when the shape counts tokens).
fn scope_requests(
    scopes: &[EffectiveScope],
    shape: AdmissionShape,
    tokens: impl Fn(&RateLimits) -> Result<u64, AdmissionFailure>,
) -> Result<Vec<ScopeRequest>, AdmissionFailure> {
    scopes
        .iter()
        .filter_map(|s| s.rate.map(|limits| (s, limits)))
        .map(|(s, limits)| {
            let tpm_cost = if shape.counts_tpm {
                tokens(&limits)?
            } else {
                0
            };
            Ok(ScopeRequest {
                scope: s.scope.clone(),
                limits,
                rpm_cost: u64::from(shape.counts_rpm),
                tpm_cost,
                take_permit: shape.counts_concurrency && limits.max_concurrency.is_some(),
                priority: None,
            })
        })
        .collect()
}

/// The ports operation of `op` in `plan`: the plan's deployment and provider apply to the
/// operations on the served group.
fn spec(op: &PlannedOp, plan: &CallPlan) -> OperationSpec {
    let served = op.resource == ResourceRef::ModelGroup(plan.served_group);
    OperationSpec {
        key: op.key,
        role: op.role,
        parent: op.parent,
        origin: op.origin,
        resource: op.resource,
        deployment: plan.deployment.filter(|_| served),
        provider: plan.provider.clone().filter(|_| served),
        captured_model: plan.captured_model.clone().filter(|_| served),
        parent_resource: None,
        contract: op.contract,
        charge: op.charge,
        bound: op.bound.clone(),
        priced_at: op.priced_at,
    }
}

/// The ports operation of a tool call's `op`: a tool has no deployment, provider or model, and its
/// parent resource is the server it runs on, so a budget on that server counts it.
fn spec_for_tool(op: &PlannedOp, server: McpServerId) -> OperationSpec {
    OperationSpec {
        key: op.key,
        role: op.role,
        parent: op.parent,
        origin: op.origin,
        resource: op.resource,
        deployment: None,
        provider: None,
        captured_model: None,
        parent_resource: Some(ResourceRef::McpServer(server)),
        contract: op.contract,
        charge: op.charge,
        bound: op.bound.clone(),
        priced_at: op.priced_at,
    }
}

/// The live, approved server `id` that `org` may run a tool on: its own or a global one. Any other
/// server, including another organization's private one, is `Forbidden`.
fn tool_server<'a>(
    snap: &'a Snapshot,
    org: &'a OrgConfig,
    id: McpServerId,
) -> Result<&'a McpServerRow, AdmissionFailure> {
    org.mcp
        .servers
        .iter()
        .chain(&snap.global.mcp.servers)
        .find(|row| row.id == id && row.def.approval_status == ApprovalStatus::Active)
        .ok_or(AdmissionFailure::Forbidden)
}

/// The server's own `rpm` and `max_concurrent_requests` as one scope; `None` when it sets neither.
fn server_limits(server: &McpServerRow) -> Option<EffectiveScope> {
    (server.rpm.is_some() || server.max_concurrent_requests.is_some()).then(|| EffectiveScope {
        scope: LimitScope::owner(ScopeKind::McpServer, server.id.to_string()),
        budget: None,
        rate: Some(RateLimits {
            rpm: server.rpm,
            max_concurrency: server.max_concurrent_requests,
            ..RateLimits::default()
        }),
        policy_version: server.version,
    })
}

/// A tool call with a non-zero price is admitted on a billable shape with its operation, and every
/// operation of a tool call is a price contract on the tool itself.
fn check_tool_plan(shape: AdmissionShape, plan: &ToolCallPlan) -> Result<(), AdmissionFailure> {
    if !plan.price.amount().is_zero() && !(shape.billable && !plan.ops.is_empty()) {
        return Err(AdmissionFailure::InvalidPlan(
            "a priced tool call is admitted on a billable shape with its operation".to_owned(),
        ));
    }
    let tool = ResourceRef::McpTool(plan.tool);
    if plan
        .ops
        .iter()
        .any(|op| op.contract != SettlementContract::PriceContract || op.resource != tool)
    {
        return Err(AdmissionFailure::InvalidPlan(
            "a tool call operation is a price contract on the tool".to_owned(),
        ));
    }
    Ok(())
}

/// The budgets that apply to the resources of the plan's attached operations (§8.18.8): an
/// embedding or a guardrail call counts against its own resource, never against the served
/// group's. Rates stay with the served group, so only budgets are taken.
fn attached_budget_scopes(facts: &PrincipalFacts, plan: &CallPlan) -> Vec<EffectiveScope> {
    let served = ResourceRef::ModelGroup(plan.served_group);
    let resources: BTreeSet<ResourceRef> = plan
        .ops
        .iter()
        .filter(|op| matches!(op.role, OperationRole::Attached(_)) && op.resource != served)
        .map(|op| op.resource)
        .collect();
    resources
        .into_iter()
        .flat_map(|resource| resource_budget_scopes(facts, resource))
        .collect()
}

/// 400 `request_exceeds_ptu_share`: the call's token estimate against the team's share of the
/// group's PTU capacity (appendix A.3.3.1 PTU row); no share or no PTU capacity checks nothing.
fn check_ptu(
    team: &TeamRow,
    deployments: &[DeploymentCapacity],
    plan: &CallPlan,
) -> Result<(), AdmissionFailure> {
    let (Some(share), Some(capacity)) = (team.ptu_share, ptu_capacity(deployments)) else {
        return Ok(());
    };
    let estimate = reserved_tokens(TpmBasis::Total, true, plan.input, plan.max_output, plan.n)
        .ok_or(AdmissionFailure::Unboundable(TOKEN_OVERFLOW))?;
    ptu_share_check(estimate, capacity, share).map_err(AdmissionFailure::PtuShareExceeded)
}

/// The group's priority-share scope (D14): counted under the effective class — the team's class,
/// else the key's, lowered (never raised) by the requested class among the group's classes; a
/// class without a share is the default class — and enforced once the group is saturated;
/// `None` when the group's capacity is unknown in both dimensions, and while `priority_reservation`
/// is not licensed (D-P4): the group then runs on the fair share, with one counted alert per hour.
fn priority_scope(
    plan: &CallPlan,
    team: &TeamRow,
    key: &KeyAdmission,
    group: &Group<'_>,
    gate: &dyn RuntimeGate,
) -> Result<Option<ScopeRequest>, AdmissionFailure> {
    let capacity_rpm = group_capacity(&group.deployments, CapacityDim::Rpm);
    let capacity_tpm = group_capacity(&group.deployments, CapacityDim::Tpm);
    if capacity_rpm.is_none() && capacity_tpm.is_none() {
        return Ok(None);
    }
    let scope_key = format!("model_group:{}", plan.served_group);
    if gate.runtime(FeatureId::PriorityReservation, &scope_key) != RuntimeDecision::Allowed {
        return Ok(None);
    }
    let admission = group.admission.cloned().unwrap_or_default();
    let shares = normalize_shares(&admission.priority_reservation, admission.default_priority);
    // The classes a request may ask for: the group's own (the domain only ever lowers to one).
    let requestable: BTreeSet<String> = shares.keys().cloned().collect();
    let class = effective_class(
        team.priority_class.as_deref(),
        key.priority_class.as_deref(),
        plan.requested_class.as_deref(),
        &requestable,
        &shares,
    )
    .filter(|class| shares.contains_key(class))
    .unwrap_or_else(|| DEFAULT_CLASS.to_owned());
    let share = shares
        .get(&class)
        .copied()
        .unwrap_or(admission.default_priority);
    let tokens = reserved_tokens(TpmBasis::Total, false, plan.input, plan.max_output, plan.n)
        .ok_or(AdmissionFailure::Unboundable(TOKEN_OVERFLOW))?;
    Ok(Some(ScopeRequest {
        scope: LimitScope::owner(ScopeKind::ModelGroup, plan.served_group.to_string()),
        limits: RateLimits::default(),
        rpm_cost: 1,
        tpm_cost: tokens,
        take_permit: false,
        priority: Some(PriorityCheck {
            class,
            share,
            saturation_threshold: admission.saturation_threshold,
            capacity_rpm,
            capacity_tpm,
        }),
    }))
}

/// What the model calls among settled `items` cost, per deployment, for the budget windows.
/// Only a settlement that charged counts; a free or refunded one adds nothing.
fn model_spend(items: &[SettleItem]) -> Vec<DeploymentSpend> {
    items
        .iter()
        .filter(|item| matches!(item.event, BillingEvent::Settle { .. }))
        .filter_map(|item| match &item.usage_detail {
            UsageDetail::Llm { deployment, .. } => Some(DeploymentSpend {
                deployment: *deployment,
                amount: item.cost.total.amount(),
            }),
            _ => None,
        })
        .filter(|spend| spend.amount > rust_decimal::Decimal::ZERO)
        .collect()
}
