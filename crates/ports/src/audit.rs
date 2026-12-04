//! Audit records of events that are not administrative writes (design §6.1 `audit_log`): the
//! row stands alone, with no outbox event.

use futures_util::future::BoxFuture;
use litellm_domain::ids::{EventId, OrgId};

use crate::tenancy::AuditActorKind;

/// One `audit_log` row. `details` is an object without secrets or content.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditEntry {
    pub id: EventId,
    pub actor_kind: AuditActorKind,
    pub actor_id: String,
    pub action: &'static str,
    pub target_kind: &'static str,
    pub target_id: String,
    pub org: Option<OrgId>,
    pub details: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AuditError {
    #[error("the audit record could not be persisted")]
    Persistence,
}

pub trait AuditSink: Send + Sync {
    fn record(&self, entry: AuditEntry) -> BoxFuture<'_, Result<(), AuditError>>;
}

/// One `audit_log` row as the management API reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditRow {
    pub id: EventId,
    pub at: jiff::Timestamp,
    pub actor_kind: String,
    pub actor_id: String,
    pub action: String,
    pub target_kind: String,
    pub target_id: String,
    pub org: Option<OrgId>,
    pub details: serde_json::Value,
}

/// The filters of `GET /audit-logs`; `from` and `to` are always set and bound the partition scan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditFilter {
    pub org: Option<OrgId>,
    pub actor_id: Option<String>,
    pub target_kind: Option<String>,
    pub target_id: Option<String>,
    pub action: Option<String>,
    pub from: jiff::Timestamp,
    pub to: jiff::Timestamp,
}

/// Reads of `audit_log`. The visibility predicate is part of every query.
pub trait AuditReadRepo: Send + Sync {
    /// The rows of `scope` matching `filter`, ordered `(at DESC, id DESC)`, the page after `after`.
    fn list(
        &self,
        scope: &litellm_domain::admin::VisibleScope,
        filter: &AuditFilter,
        after: Option<(jiff::Timestamp, EventId)>,
        limit: u32,
    ) -> impl std::future::Future<Output = Result<Vec<AuditRow>, AuditError>> + Send;

    /// One row; a row outside `scope` is `None`, like a missing one.
    fn get(
        &self,
        scope: &litellm_domain::admin::VisibleScope,
        id: EventId,
    ) -> impl std::future::Future<Output = Result<Option<AuditRow>, AuditError>> + Send;
}
