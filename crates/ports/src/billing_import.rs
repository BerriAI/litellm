//! Ledger import for a point-in-time restore (design §8.7, §13.1): the portable record of one
//! settled operation with its spend event, and the repository that writes it idempotently.
//!
//! The record is what an export of `billing_operations` joined with `spend_events` carries. The
//! import never replays a settlement: it writes the rows that exist after one, so the budget
//! accounts and rollups receive exactly what the settlement path adds for the same operation.

use std::future::Future;

use litellm_domain::cost::apply::CostBreakdown;
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::{
    ApiKeyId, DeploymentId, EndUserId, EventId, MembershipId, OperationId, OrgId, ProjectId,
    RequestId, TagId, TeamId, UserId,
};
use litellm_domain::money::Money;
use litellm_domain::usage::detail::UsageDetail;
use serde::{Deserialize, Serialize};

use crate::tenancy::AuditEntry;

/// One effective tag of the operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportedTag {
    pub id: TagId,
    pub name: String,
}

/// A budget scope besides the owner chain that the settlement path charges: `model_group`,
/// `mcp_server`, `agent_session` or `shadow_eval_job`, with the id its account carries (an agent
/// session is `<org>:<session>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportedScope {
    pub kind: String,
    pub id: String,
}

/// The scope kinds an import may name besides the owner chain.
pub const EXTRA_SCOPE_KINDS: [&str; 4] = [
    "model_group",
    "mcp_server",
    "agent_session",
    "shadow_eval_job",
];

/// One settled operation and its spend event. The enum-like columns keep the names the ledger
/// stores; the use case validates them against the domain before the repository sees the record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportedOperation {
    pub operation_id: OperationId,
    pub event_id: EventId,
    pub request_id: RequestId,
    pub attempt_index: u16,
    pub part_index: u32,
    pub slot: u16,
    pub role: String,
    #[serde(default)]
    pub attached_role: Option<String>,
    #[serde(default)]
    pub parent_operation_id: Option<OperationId>,
    pub origin: String,
    pub charge_policy: String,
    pub settlement_contract: String,
    /// `None` only for a manually resolved operation (`status = "resolved"`).
    #[serde(default)]
    pub settlement_basis: Option<String>,
    /// The spend event's status: `settled` or `resolved`.
    pub status: String,
    pub org: OrgId,
    pub team: TeamId,
    #[serde(default)]
    pub project: Option<ProjectId>,
    #[serde(default)]
    pub key: Option<ApiKeyId>,
    #[serde(default)]
    pub user: Option<UserId>,
    #[serde(default)]
    pub end_user: Option<EndUserId>,
    #[serde(default)]
    pub membership: Option<MembershipId>,
    #[serde(default)]
    pub tags: Vec<ImportedTag>,
    /// The other budget scopes the operation was charged to; each must exist.
    #[serde(default)]
    pub extra_scopes: Vec<ImportedScope>,
    pub resource_kind: String,
    pub resource_id: ulid::Ulid,
    #[serde(default)]
    pub deployment: Option<DeploymentId>,
    #[serde(default)]
    pub provider: Option<String>,
    /// The price version the operation was admitted and settled under.
    pub price_version: PriceVersion,
    pub upper_bound: Money,
    pub bound_units: UpperBound,
    pub period_anchor: jiff::Timestamp,
    pub event_at: jiff::Timestamp,
    pub terminal_at: jiff::Timestamp,
    /// The settled amount; equals `cost.total`.
    pub amount: Money,
    pub detail: UsageDetail,
    pub cost: CostBreakdown,
    #[serde(default)]
    pub evidence: Option<serde_json::Value>,
}

impl ImportedOperation {
    /// The sha256 of the canonical record: its JSON with the extra scopes sorted. A repeat of an
    /// import is the same record only when this digest is equal, `extra_scopes` included.
    pub fn digest(&self) -> Result<[u8; 32], serde_json::Error> {
        use sha2::Digest;
        let mut canonical = self.clone();
        canonical
            .extra_scopes
            .sort_by(|a, b| (&a.kind, &a.id).cmp(&(&b.kind, &b.id)));
        Ok(sha2::Sha256::digest(serde_json::to_vec(&canonical)?).into())
    }
}

/// What importing one record did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportOutcome {
    /// The rows were written and the accounts and rollups updated.
    Imported,
    /// The same operation with the same content exists: nothing changed.
    AlreadyImported,
    /// A row of another content owns one of the record's keys; nothing was overwritten.
    Conflict(ImportConflict),
}

/// Which key of the record is taken by different content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportConflict {
    /// The operation id exists with other content.
    OperationContent,
    /// The event id belongs to another operation.
    EventId,
    /// The `(request, attempt, part, slot)` key belongs to another operation.
    RequestKey,
}

impl ImportConflict {
    pub fn code(self) -> &'static str {
        match self {
            ImportConflict::OperationContent => "operation_content_differs",
            ImportConflict::EventId => "event_id_taken",
            ImportConflict::RequestKey => "request_key_taken",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ImportError {
    /// The record refers to a row this database does not have (team, price version): nothing was
    /// written.
    #[error("the record refers to a row this database does not have: {0}")]
    UnknownReference(&'static str),
    /// A value of the record is outside what the ledger stores (a range or `CHECK` of the schema).
    #[error("the ledger refused the record: {0}")]
    Rejected(&'static str),
    #[error("persistence error: {0}")]
    Persistence(String),
}

/// The ledger import, one transaction per record.
pub trait BillingImportRepo: Send + Sync {
    /// Writes `item` (operation, spend event, rollups, budget account settled amounts and the
    /// `billing.import` audit row) in one transaction, or reports why it did not. The record is
    /// validated by the caller.
    fn import_operation(
        &self,
        audit: &AuditEntry,
        item: &ImportedOperation,
    ) -> impl Future<Output = Result<ImportOutcome, ImportError>> + Send;

    /// The user with this email when it is active, undeleted and holds the `platform_admin`
    /// platform role.
    fn active_platform_admin(
        &self,
        email: &str,
    ) -> impl Future<Output = Result<Option<UserId>, ImportError>> + Send;
}
