//! Reading billing operations and the capture-rate checks for the management API (design §8.7.1,
//! §8.11.8; plan P10 Task 26). Resolution itself is [`crate::billing::BillingRepo::resolve`].

use std::future::Future;

use litellm_domain::ids::{OperationId, OrgId, UserId};
use litellm_domain::money::Money;

use crate::billing::{BillingError, Lease, SettleOutcome};
use crate::idempotency::IdempotencyKey;
use crate::tenancy::{AuditEntry, TenancyError};

/// One `billing_operations` row, as much as a reviewer needs.
#[derive(Debug, Clone, PartialEq)]
pub struct OperationView {
    pub id: OperationId,
    pub request_id: String,
    pub org: OrgId,
    pub team: String,
    pub role: String,
    pub origin: String,
    pub state: String,
    pub charge_policy: String,
    pub settlement_contract: String,
    pub upper_bound: Money,
    pub settled_amount: Option<Money>,
    pub event_at: String,
    pub resolution: Option<ResolutionView>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolutionView {
    pub decision: String,
    pub verified_amount: Option<Money>,
    pub evidence: serde_json::Value,
    pub actor_user_id: String,
    pub created_at: String,
}

/// A list filter; the window is `[from, to)` on `event_at`, `YYYY-MM-DD` UTC.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperationFilter {
    pub state: Option<String>,
    pub org: Option<OrgId>,
    pub request_id: Option<String>,
    pub from: String,
    pub to: String,
    /// Operation id (uuid text) the page starts after.
    pub after: Option<String>,
    pub limit: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CaptureCheck {
    pub day: String,
    pub provider: String,
    pub captured: Money,
    pub billed: Money,
    pub ratio: Option<Money>,
}

/// Who held the lease of an operation before its first take-over, and when that was: the inputs of
/// the "worker is gone" check that precedes a manual resolution (design §8.7). `owner` is the
/// lease owner as it stood before the take-over, or the current one when the lease was never
/// taken over; `None` when no instance ever held it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerFacts {
    pub owner: Option<litellm_domain::ids::InstanceId>,
    pub taken_over_at: Option<jiff::Timestamp>,
}

pub trait BillingOpsRepo: Send + Sync {
    fn list(
        &self,
        filter: &OperationFilter,
    ) -> impl Future<Output = Result<Vec<OperationView>, TenancyError>> + Send;

    fn get(
        &self,
        id: OperationId,
    ) -> impl Future<Output = Result<Option<OperationView>, TenancyError>> + Send;

    /// The worker facts of operation `id`; `None` when there is no such operation.
    fn worker_facts(
        &self,
        id: OperationId,
    ) -> impl Future<Output = Result<Option<WorkerFacts>, TenancyError>> + Send;

    /// The checks of the UTC days `[from, to)`, newest day first.
    fn capture_checks(
        &self,
        from: &str,
        to: &str,
    ) -> impl Future<Output = Result<Vec<CaptureCheck>, TenancyError>> + Send;
}

/// What a manual resolution writes beside the settlement, all in the settlement's transaction:
/// the idempotency record and the audit row `billing.resolve`. A failed write of either rolls
/// the settlement back.
#[derive(Debug, Clone)]
pub struct ResolveRecord<'a> {
    pub idem: &'a IdempotencyKey,
    pub audit: &'a AuditEntry,
    pub org: OrgId,
    /// `settled` or `not_executed`.
    pub decision: &'static str,
    /// An object without secrets: the evidence is already redacted.
    pub details: &'a serde_json::Value,
}

/// How a transactional resolution ended.
#[derive(Debug, Clone, PartialEq)]
pub enum ResolveOutcome {
    /// Settled, audited and the idempotency record finished; `body` is what the request answers
    /// and what a retry will answer.
    Done {
        outcome: SettleOutcome,
        body: serde_json::Value,
    },
    /// The same request already finished: nothing was settled again.
    Replay { body: serde_json::Value },
    /// The key was used with a different request.
    Mismatch,
    /// A request with this key has not finished.
    InProgress,
}

/// The answer of a resolution: stored in the idempotency record and replayed.
pub fn resolution_body(
    op: OperationId,
    decision: &str,
    state: litellm_domain::billing::BillingOpState,
    amount: Option<Money>,
) -> serde_json::Value {
    serde_json::json!({
        "id": op.to_string(),
        "decision": decision,
        "state": state.name(),
        "amount": amount.map(|m| m.amount().to_string()),
    })
}

/// The manual resolution of an uncertain operation that commits its audit row and idempotency
/// record with the settlement.
pub trait AuditedResolver: Send + Sync {
    fn resolve_audited(
        &self,
        op: OperationId,
        lease: Lease,
        verified: Option<Money>,
        evidence: serde_json::Value,
        actor: UserId,
        record: &ResolveRecord<'_>,
    ) -> impl Future<Output = Result<ResolveOutcome, BillingError>> + Send;
}
