//! Reading billing operations and the capture-rate checks for the management API (design §8.7.1,
//! §8.11.8; plan P10 Task 26). Resolution itself is [`crate::billing::BillingRepo::resolve`].

use std::future::Future;

use litellm_domain::ids::{OperationId, OrgId};
use litellm_domain::money::Money;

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

pub trait BillingOpsRepo: Send + Sync {
    fn list(
        &self,
        filter: &OperationFilter,
    ) -> impl Future<Output = Result<Vec<OperationView>, TenancyError>> + Send;

    fn get(
        &self,
        id: OperationId,
    ) -> impl Future<Output = Result<Option<OperationView>, TenancyError>> + Send;

    /// The audit row of a manual resolution (`billing.resolve`), stored with the evidence that was
    /// already redacted.
    fn record_resolution_audit(
        &self,
        audit: &AuditEntry,
        id: OperationId,
        org: OrgId,
        details: &serde_json::Value,
    ) -> impl Future<Output = Result<(), TenancyError>> + Send;

    /// The checks of the UTC days `[from, to)`, newest day first.
    fn capture_checks(
        &self,
        from: &str,
        to: &str,
    ) -> impl Future<Output = Result<Vec<CaptureCheck>, TenancyError>> + Send;
}
