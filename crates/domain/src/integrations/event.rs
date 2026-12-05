//! The stable event shape handed to every destination (§8.19.4).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ids::{ApiKeyId, EventId, IntegrationId, OrgId, TeamId};
use crate::usage::event::{RequestEnd, UsageEvent};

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
    /// The end of a request whose attempts all failed upstream (design §8.19.4): no usage, only
    /// what a trace needs to close the request's root span.
    RequestEnd,
    /// A record an outside producer replayed through `POST /v1/rust_control_plane/logs` (design
    /// §8.19.5): allowlisted fields only, never billed.
    ExternalLog,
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
    RequestEnd => "request_end",
    ExternalLog => "external_log",
});

impl EventKind {
    pub const ALL: [EventKind; 17] = [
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
        EventKind::RequestEnd,
        EventKind::ExternalLog,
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

/// What replaces the input or the output of a call whose request masks it.
pub const MASKED: &str = "[REDACTED]";

impl IntegrationEvent {
    /// Whether the request this event belongs to leaves the destination `id` out (§8.19.5). Only a
    /// usage event and a request-end event carry the request's controls, so audit, alert and every
    /// other event reach the destination whatever a request asked.
    pub fn left_out_of(&self, id: IntegrationId) -> bool {
        match (&self.body, self.kind) {
            (EventBody::Usage(usage), _) => usage
                .controls
                .as_ref()
                .is_some_and(|controls| controls.disables(id)),
            (EventBody::Other(value), EventKind::RequestEnd) => {
                serde_json::from_value::<RequestEnd>(value.clone())
                    .ok()
                    .and_then(|end| end.controls)
                    .is_some_and(|controls| controls.disables(id))
            }
            (EventBody::Other(_), _) => false,
        }
    }

    /// The event an internal consumer reads: masked like every destination's, and without its
    /// content when no request controls vouch for it (only a usage event carries them).
    pub fn masked_or_withheld(mut self) -> IntegrationEvent {
        if !matches!(self.body, EventBody::Usage(_)) {
            self.content = None;
            return self;
        }
        self.masked()
    }

    /// The event with the content its request masks replaced (§8.19.8: every destination).
    pub fn masked(mut self) -> IntegrationEvent {
        let EventBody::Usage(usage) = &self.body else {
            return self;
        };
        let Some(controls) = &usage.controls else {
            return self;
        };
        if let Some(content) = &mut self.content {
            if controls.mask_input {
                content.messages = Value::String(MASKED.to_owned());
            }
            if controls.mask_output {
                content.response = Value::String(MASKED.to_owned());
            }
        }
        self
    }
}
