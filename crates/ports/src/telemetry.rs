//! Request, routing, bridge, control and cache metrics (design §8.9, plan P-2, D29). The
//! application records through [`Metrics`]; `infra-telemetry` is the only implementation.

use std::time::Duration;

use litellm_domain::ids::OrgId;
use rust_decimal::Decimal;

use crate::provider::Protocol;

/// What a request metric counts: a call on one wire protocol, or a token count (which has no
/// protocol of its own and must not be mixed into the Messages calls it resembles).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Surface {
    Call(Protocol),
    CountTokens,
}

/// The labels every request metric carries. `org` is the owner of an organization-private
/// resource (`None` for a global one); the registry folds such a resource into `org_private`
/// unless the organization is whitelisted (§8.9 cardinality).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestLabels {
    pub org: Option<OrgId>,
    pub model_group: String,
    pub provider: String,
    pub surface: Surface,
}

/// The class of an HTTP status, as the `status_class` label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusClass {
    Success,
    ClientError,
    ServerError,
    /// The client left before the answer was complete: neither served nor a failure of ours.
    Cancelled,
}

impl StatusClass {
    pub fn of(status: u16) -> StatusClass {
        match status {
            ..=399 => StatusClass::Success,
            400..=499 => StatusClass::ClientError,
            500.. => StatusClass::ServerError,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            StatusClass::Success => "2xx",
            StatusClass::ClientError => "4xx",
            StatusClass::ServerError => "5xx",
            StatusClass::Cancelled => "cancelled",
        }
    }
}

/// How one request ended and what it cost.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestOutcome {
    pub status_class: StatusClass,
    pub e2e: Duration,
    pub upstream: Option<Duration>,
    pub ttft: Option<Duration>,
    pub overhead: Duration,
    pub tokens_in: u64,
    pub tokens_out: u64,
    pub cost: Decimal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutingEvent {
    Fallback,
    AffinityHit,
    AffinityMiss,
    ProvenanceInvalid,
}

pub trait Metrics: Send + Sync {
    fn request(&self, l: &RequestLabels, outcome: &RequestOutcome);

    fn routing(&self, l: &RequestLabels, ev: RoutingEvent);

    fn bridge_lossy(&self, bridge: &str, field: &str);

    fn control_rejected(&self, control: &str);

    fn cache(&self, l: &RequestLabels, hit: bool);
}

/// The per-instance background loops that report their last success (design §8.9).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopName {
    ModelInfoRefresh,
}

impl LoopName {
    pub const ALL: [LoopName; 1] = [LoopName::ModelInfoRefresh];

    pub fn label(self) -> &'static str {
        match self {
            LoopName::ModelInfoRefresh => "model_info_refresh",
        }
    }
}

pub trait LoopMetrics: Send + Sync {
    fn success(&self, name: LoopName, at: jiff::Timestamp);

    fn failure(&self, name: LoopName);
}
