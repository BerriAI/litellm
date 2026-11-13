//! The stable event shape handed to every destination (§8.19.4).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ids::{ApiKeyId, EventId, OrgId, TeamId};
use crate::usage::event::UsageEvent;

/// Names match the `event_outbox.kind` CHECK one for one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    Usage,
    UsageFailed,
    BudgetAlert,
    KeyLifecycle,
    AdminAudit,
    GuardrailVerdict,
    Alert,
    UncertainBacklog,
    FailedTrackingSpend,
    ContractOverage,
    EndUserCapacity,
    Ops,
    License,
    Identity,
    Mcp,
}

persisted_names!(EventKind, as_str, {
    Usage => "usage",
    UsageFailed => "usage_failed",
    BudgetAlert => "budget_alert",
    KeyLifecycle => "key_lifecycle",
    AdminAudit => "admin_audit",
    GuardrailVerdict => "guardrail_verdict",
    Alert => "alert",
    UncertainBacklog => "uncertain_backlog",
    FailedTrackingSpend => "failed_tracking_spend",
    ContractOverage => "contract_overage",
    EndUserCapacity => "end_user_capacity",
    Ops => "ops",
    License => "license",
    Identity => "identity",
    Mcp => "mcp",
});

impl EventKind {
    pub const ALL: [EventKind; 15] = [
        EventKind::Usage,
        EventKind::UsageFailed,
        EventKind::BudgetAlert,
        EventKind::KeyLifecycle,
        EventKind::AdminAudit,
        EventKind::GuardrailVerdict,
        EventKind::Alert,
        EventKind::UncertainBacklog,
        EventKind::FailedTrackingSpend,
        EventKind::ContractOverage,
        EventKind::EndUserCapacity,
        EventKind::Ops,
        EventKind::License,
        EventKind::Identity,
        EventKind::Mcp,
    ];
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum EventBody {
    Usage(Box<UsageEvent>),
    Other(Value),
}

#[derive(Debug, thiserror::Error)]
#[error("usage event metadata does not match the usage schema: {0}")]
pub struct EventError(#[from] serde_path_to_error::Error<serde_json::Error>);

impl EventBody {
    /// Rebuilds the body from an outbox row's `metadata`; `usage` rows carry a [`UsageEvent`],
    /// every other kind stays opaque JSON.
    pub fn from_metadata(kind: EventKind, metadata: Value) -> Result<EventBody, EventError> {
        match kind {
            EventKind::Usage => serde_path_to_error::deserialize::<_, UsageEvent>(metadata)
                .map(|ev| EventBody::Usage(Box::new(ev)))
                .map_err(EventError),
            _ => Ok(EventBody::Other(metadata)),
        }
    }
}

/// Redacted message and response bodies; present only when the effective logging policy and
/// the destination both allow content.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventContent {
    pub messages: Value,
    pub response: Value,
    pub redaction_version: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct IntegrationEvent {
    pub schema_version: u16,
    pub seq: u64,
    pub event_id: EventId,
    pub kind: EventKind,
    pub org: Option<OrgId>,
    pub team: Option<TeamId>,
    pub key: Option<ApiKeyId>,
    pub body: EventBody,
    pub content: Option<EventContent>,
}
