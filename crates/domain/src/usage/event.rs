//! The single usage event type (§6.4): the source of both the `spend_events`
//! row and the `event_outbox(kind = usage)` metadata.

use serde::{Deserialize, Serialize};

use crate::billing::{
    ChargePolicy, CredentialSource, OperationRole, SettlementBasis, Slot, UsageOrigin,
};
use crate::cost::version::PriceVersion;
use crate::ids::{
    ApiKeyId, EndUserId, EventId, OperationId, OrgId, ProjectId, RequestId, TeamId, UserId,
};
use crate::money::Money;
use crate::resource::ResourceRef;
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
}
