//! The record of one request (design §8.26.2) and the dimensions its rollup is keyed by.

use std::net::IpAddr;

use jiff::Timestamp;
use jiff::tz::TimeZone;

use super::client_kind::{ClientKind, classify_client};
use super::outcome::Outcome;
use crate::ids::{
    AgentId, ApiKeyId, DeploymentId, EndUserId, GuardrailId, McpServerId, ModelGroupId, OrgId,
    ProjectId, RequestId, ServiceAccountId, TeamId, UserId,
};
use crate::money::Money;
use crate::usage::Usage;

/// The longest `error_message` kept, in bytes.
pub const MAX_ERROR_MESSAGE_BYTES: usize = 2048;
/// The longest `user_agent` kept, in bytes.
pub const MAX_USER_AGENT_BYTES: usize = 256;
/// The longest `requested_model` kept, in bytes.
pub const MAX_REQUESTED_MODEL_BYTES: usize = 256;
/// Length of the key prefix a failed authentication may record (`sk-<prefix8>`).
pub const KEY_PREFIX_CHARS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Surface {
    Inference,
    Mcp,
    Passthrough,
    A2a,
    Realtime,
}

persisted_names!(Surface, name, {
    Inference => "inference",
    Mcp => "mcp",
    Passthrough => "passthrough",
    A2a => "a2a",
    Realtime => "realtime",
});

/// The protocol or endpoint family (`chat`, `messages`, `responses`, `embeddings`,
/// `mcp_tools_call`, ...): lower-case words joined by `_`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RouteFamily(String);

impl RouteFamily {
    /// `None` for a name that is empty, longer than 64 bytes or not `[a-z0-9_]`.
    pub fn new(name: &str) -> Option<RouteFamily> {
        let valid = !name.is_empty()
            && name.len() <= 64
            && name
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
        valid.then(|| RouteFamily(name.to_owned()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// One guardrail's decision on a request.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct GuardrailDecision {
    pub guardrail_id: GuardrailId,
    pub decision: &'static str,
    pub duration_ms: u32,
}

/// Every column of `request_logs` (design §8.26.2), typed.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestLogRecord {
    pub request_id: RequestId,
    pub started_at: Timestamp,
    pub ended_at: Timestamp,
    pub ttft_ms: Option<u32>,
    pub instance_id: Option<uuid::Uuid>,
    pub surface: Surface,
    pub route_family: RouteFamily,
    pub http_status: u16,
    pub outcome: Outcome,
    pub error_code: Option<String>,
    pub error_message: Option<String>,
    pub upstream_status: Option<u16>,
    pub key_id: Option<ApiKeyId>,
    /// Only a failed authentication records it: the caller-supplied `sk-<prefix8>` part.
    pub key_prefix: Option<String>,
    pub org_id: Option<OrgId>,
    pub team_id: Option<TeamId>,
    pub project_id: Option<ProjectId>,
    pub user_id: Option<UserId>,
    pub service_account_id: Option<ServiceAccountId>,
    pub end_user_id: Option<EndUserId>,
    pub agent_id: Option<AgentId>,
    pub client_ip: Option<IpAddr>,
    pub user_agent: Option<String>,
    pub session_id: Option<String>,
    pub tags: Vec<String>,
    pub requested_model: Option<String>,
    pub requested_group_id: Option<ModelGroupId>,
    pub served_group_id: Option<ModelGroupId>,
    pub deployment_id: Option<DeploymentId>,
    pub provider: Option<String>,
    pub attempts: u16,
    pub fallback_used: bool,
    pub cache_hit: bool,
    pub stream: bool,
    /// The disjoint metered fields of the call, for prompt-caching analysis.
    pub usage_summary: Option<Usage>,
    /// For display only; reports, budgets and exports take money from the ledger.
    pub cost_display: Option<Money>,
    pub trace_id: Option<String>,
    pub mcp_server_id: Option<McpServerId>,
    pub tool_name: Option<String>,
    pub guardrails: Vec<GuardrailDecision>,
    pub body_stored: bool,
    pub sample_weight: u32,
}

impl RequestLogRecord {
    /// Duration in whole milliseconds, never negative.
    pub fn duration_ms(&self) -> u32 {
        let ms = self
            .ended_at
            .as_millisecond()
            .saturating_sub(self.started_at.as_millisecond());
        u32::try_from(ms.max(0)).unwrap_or(u32::MAX)
    }

    pub fn guardrail_ids(&self) -> Vec<GuardrailId> {
        self.guardrails.iter().map(|g| g.guardrail_id).collect()
    }
}

/// `text` cut to at most `max_bytes` bytes without splitting a character.
pub fn truncate_text(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_owned()
}

/// The dimensions of `request_rollups` (design §8.26.2): no client IP, and no tenant for a
/// failed authentication.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RollupKey {
    pub day: jiff::civil::Date,
    pub org_id: Option<OrgId>,
    pub team_id: Option<TeamId>,
    pub project_id: Option<ProjectId>,
    pub key_id: Option<ApiKeyId>,
    pub user_id: Option<UserId>,
    pub end_user_id: Option<EndUserId>,
    pub agent_id: Option<AgentId>,
    pub served_group_id: Option<ModelGroupId>,
    pub provider: Option<String>,
    pub deployment_id: Option<DeploymentId>,
    pub route_family: RouteFamily,
    pub http_status: u16,
    pub cache_hit: bool,
    pub client_kind: ClientKind,
}

impl RollupKey {
    pub fn from_record(r: &RequestLogRecord) -> RollupKey {
        let tenant = r.outcome != Outcome::RejectedAuth;
        let keep = |present: bool| tenant && present;
        RollupKey {
            day: r.started_at.to_zoned(TimeZone::UTC).date(),
            org_id: r.org_id.filter(|_| keep(true)),
            team_id: r.team_id.filter(|_| keep(true)),
            project_id: r.project_id.filter(|_| keep(true)),
            key_id: r.key_id.filter(|_| keep(true)),
            user_id: r.user_id.filter(|_| keep(true)),
            end_user_id: r.end_user_id.filter(|_| keep(true)),
            agent_id: r.agent_id.filter(|_| keep(true)),
            served_group_id: r.served_group_id.filter(|_| keep(true)),
            provider: r.provider.clone().filter(|_| keep(true)),
            deployment_id: r.deployment_id.filter(|_| keep(true)),
            route_family: r.route_family.clone(),
            http_status: r.http_status,
            cache_hit: r.cache_hit,
            client_kind: r
                .user_agent
                .as_deref()
                .map_or(ClientKind::Other, classify_client),
        }
    }
}
