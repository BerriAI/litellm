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
