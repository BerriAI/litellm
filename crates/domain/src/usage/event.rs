//! The single usage event type (§6.4): the source of both the `spend_events`
//! row and the `event_outbox(kind = usage)` metadata.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::billing::{
    ChargePolicy, CredentialSource, OperationRole, SettlementBasis, Slot, UsageOrigin,
};
use crate::cost::version::PriceVersion;
use crate::ids::{
    AgentId, ApiKeyId, EndUserId, EventId, IntegrationId, OperationId, OrgId, ProjectId, RequestId,
    TeamId, UserId,
};
use crate::money::Money;
use crate::resource::ResourceRef;
use crate::router::UpstreamErrorClass;
use crate::usage::detail::UsageDetail;

/// `Resolved` marks an event written when an uncertain operation is resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageEventStatus {
    Settled,
    Resolved,
}

/// `family`, `job_id` and `controls_used` arrive with P3/P4 as additive fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UsageEvent {
    pub event_id: EventId,
    pub operation_id: OperationId,
    pub request_id: RequestId,
    pub attempt_index: u16,
    pub part_index: u32,
    pub slot: Slot,
    pub role: OperationRole,
    pub origin: UsageOrigin,
    pub parent_operation_id: Option<OperationId>,
    pub parent_request_id: Option<RequestId>,
    pub org: OrgId,
    pub team: TeamId,
    pub project: Option<ProjectId>,
    pub key: Option<ApiKeyId>,
    pub user: Option<UserId>,
    pub end_user: Option<EndUserId>,
    pub tags: Vec<String>,
    pub resource: ResourceRef,
    pub charge: ChargePolicy,
    pub settlement_basis: Option<SettlementBasis>,
    pub price_version: PriceVersion,
    pub cost: Money,
    pub price_missing: bool,
    pub status: UsageEventStatus,
    pub detail: UsageDetail,
    pub session_id: Option<String>,
    pub credential_source: Option<CredentialSource>,
    pub event_at: jiff::Timestamp,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace: Option<TraceRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeline: Option<Timeline>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<ErrorClass>,
    /// The event a `spend_adjustment` adds to; its `price_version.overrides` is the revision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adjusts_event_id: Option<EventId>,
    /// The agent key that acted, the agent called and the agent billed (design §8.23.7).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_actor_id: Option<AgentId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_target_id: Option<AgentId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_billing_id: Option<AgentId>,
    /// What the request asked of the destinations that receive this event; `None` when it asked
    /// nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controls: Option<EventControls>,
    /// The event was written by a ledger import after a point-in-time restore. Its `event_id` is
    /// the original one, so a destination that deduplicates by event id drops the repeat.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub imported: bool,
}

/// The request-level logging controls that survive the policy and licence checks (§8.19.5,
/// §8.19.8): the destinations the request is left out of, and the content it masks.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EventControls {
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub no_log: bool,
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    pub disabled: BTreeSet<IntegrationId>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub mask_input: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub mask_output: bool,
}

impl EventControls {
    /// What an operation row stores (`None` when the request asked nothing). A stored value that
    /// cannot be read is treated as a request not to log: it can only ever tighten.
    pub fn from_stored(stored: Option<serde_json::Value>) -> Option<EventControls> {
        stored.map(|value| {
            serde_json::from_value(value).unwrap_or_else(|_| EventControls {
                no_log: true,
                ..EventControls::default()
            })
        })
    }

    /// Whether the request leaves the destination `id` out.
    pub fn disables(&self, id: IntegrationId) -> bool {
        self.no_log || self.disabled.contains(&id)
    }
}

/// The W3C trace context a request arrived with: its trace id and the span id of the caller's
/// span, kept as lowercase hex on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "TraceRefWire", into = "TraceRefWire")]
pub struct TraceRef {
    pub trace_id: [u8; 16],
    pub span_id: [u8; 8],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TraceRefWire {
    trace_id: String,
    span_id: String,
}

impl From<TraceRef> for TraceRefWire {
    fn from(t: TraceRef) -> TraceRefWire {
        TraceRefWire {
            trace_id: hex::encode(t.trace_id),
            span_id: hex::encode(t.span_id),
        }
    }
}

impl TryFrom<TraceRefWire> for TraceRef {
    type Error = String;

    fn try_from(w: TraceRefWire) -> Result<TraceRef, String> {
        let mut trace_id = [0u8; 16];
        let mut span_id = [0u8; 8];
        hex::decode_to_slice(&w.trace_id, &mut trace_id)
            .map_err(|_| "trace_id is not 32 hex digits".to_owned())?;
        hex::decode_to_slice(&w.span_id, &mut span_id)
            .map_err(|_| "span_id is not 16 hex digits".to_owned())?;
        Ok(TraceRef { trace_id, span_id })
    }
}

impl TraceRef {
    /// The trace and parent span ids of a W3C `traceparent` value
    /// (`00-<32 hex>-<16 hex>-<2 hex>`, lowercase); `None` for anything else, including an
    /// all-zero id.
    pub fn from_traceparent(value: &str) -> Option<TraceRef> {
        let mut parts = value.split('-');
        let (version, trace, span, flags) =
            (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
        let lowercase_hex = |s: &str, len: usize| {
            s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        };
        if !lowercase_hex(version, 2) || version == "ff" || !lowercase_hex(flags, 2) {
            return None;
        }
        if version == "00" && parts.next().is_some() {
            return None;
        }
        if !lowercase_hex(trace, 32) || !lowercase_hex(span, 16) {
            return None;
        }
        let parsed = TraceRef::try_from(TraceRefWire {
            trace_id: trace.to_owned(),
            span_id: span.to_owned(),
        })
        .ok()?;
        (parsed.trace_id != [0; 16] && parsed.span_id != [0; 8]).then_some(parsed)
    }
}

/// The instants of a served attempt (§8.19.4); `first_token` exists only for a stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Timeline {
    pub received: jiff::Timestamp,
    pub admitted: jiff::Timestamp,
    pub dispatched: jiff::Timestamp,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_token: Option<jiff::Timestamp>,
    pub completed: jiff::Timestamp,
}

/// Why an attempt ended without a result (§8.19.4 "错误分类"): a closed set, never error text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "class", rename_all = "snake_case")]
pub enum ErrorClass {
    Upstream(UpstreamErrorClass),
    Cancelled,
}

/// Which agents a call is attributed to: the agent whose key made it, the agent it called, and
/// the agent that is billed (the actor when there is one, else the target).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AgentAttribution {
    pub actor: Option<AgentId>,
    pub target: Option<AgentId>,
}

impl AgentAttribution {
    pub fn billing(&self) -> Option<AgentId> {
        self.actor.or(self.target)
    }
}

/// The end of a request whose attempts all failed upstream (the `request_end` event, design
/// §8.19.4): what a trace needs to close the request's root span, which no attempt's event can
/// do because none is known to be the last when it settles. It carries no usage and no cost.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestEnd {
    pub request_id: RequestId,
    /// The request this one was made for, when it is a sub-call: its root hangs under the parent's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_request_id: Option<RequestId>,
    pub org: OrgId,
    pub team: TeamId,
    /// The key the request came in on, so a key-scoped destination receives the event.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<ApiKeyId>,
    /// What the request asked of the destinations, the same value its usage events carry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controls: Option<EventControls>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace: Option<TraceRef>,
    pub received: jiff::Timestamp,
    pub completed: jiff::Timestamp,
    /// The class of the failure the request ended with.
    pub error: ErrorClass,
}
