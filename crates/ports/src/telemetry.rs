//! Request, routing, bridge, control and cache metrics (design §8.9, plan P-2, D29). The
//! application records through [`Metrics`]; `infra-telemetry` is the only implementation.

use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::alerting::{AlertType, Level};
use litellm_domain::billing::UsageOrigin;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::GuardrailStatus;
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

/// The tenant dimensions of a request. The registry reads only the ones the bootstrap
/// configuration turns on (`telemetry.prometheus.tenant_labels`, default none).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TenantDims {
    /// The organization of the caller (not the owner of the resource): only a whitelisted one has
    /// its tenant values expanded.
    pub org: Option<OrgId>,
    pub team: Option<String>,
    pub key_alias: Option<String>,
    pub user: Option<String>,
    pub end_user: Option<String>,
    pub tag: Option<String>,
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
    pub tenant: TenantDims,
}

/// The request shape an admission counted (app `AdmissionShape`), as the `shape` label of
/// `litellm_ratelimit_rejections_total`: a closed set, so no tenant or client text becomes a label
/// value (user ruling 2026-12-04).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ShapeLabel {
    CountTokens,
    BatchLines,
    Call,
    Session,
    Turn,
    WebrtcCall,
    VectorStoreSearch,
    GuardrailApply,
    LoggingCheck,
    ToolCall,
    ToolCallBilled,
    OwnedRead,
    Agent,
    AgentStream,
    AgentForward,
    Search,
    Passthrough,
    PassthroughSession,
    PassthroughWindow,
}

impl ShapeLabel {
    pub const ALL: [ShapeLabel; 19] = [
        ShapeLabel::CountTokens,
        ShapeLabel::BatchLines,
        ShapeLabel::Call,
        ShapeLabel::Session,
        ShapeLabel::Turn,
        ShapeLabel::WebrtcCall,
        ShapeLabel::VectorStoreSearch,
        ShapeLabel::GuardrailApply,
        ShapeLabel::LoggingCheck,
        ShapeLabel::ToolCall,
        ShapeLabel::ToolCallBilled,
        ShapeLabel::OwnedRead,
        ShapeLabel::Agent,
        ShapeLabel::AgentStream,
        ShapeLabel::AgentForward,
        ShapeLabel::Search,
        ShapeLabel::Passthrough,
        ShapeLabel::PassthroughSession,
        ShapeLabel::PassthroughWindow,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ShapeLabel::CountTokens => "count_tokens",
            ShapeLabel::BatchLines => "batch_lines",
            ShapeLabel::Call => "call",
            ShapeLabel::Session => "session",
            ShapeLabel::Turn => "turn",
            ShapeLabel::WebrtcCall => "webrtc_call",
            ShapeLabel::VectorStoreSearch => "vector_store_search",
            ShapeLabel::GuardrailApply => "guardrail_apply",
            ShapeLabel::LoggingCheck => "logging_check",
            ShapeLabel::ToolCall => "tool_call",
            ShapeLabel::ToolCallBilled => "tool_call_billed",
            ShapeLabel::OwnedRead => "owned_read",
            ShapeLabel::Agent => "agent",
            ShapeLabel::AgentStream => "agent_stream",
            ShapeLabel::AgentForward => "agent_forward",
            ShapeLabel::Search => "search",
            ShapeLabel::Passthrough => "passthrough",
            ShapeLabel::PassthroughSession => "passthrough_session",
            ShapeLabel::PassthroughWindow => "passthrough_window",
        }
    }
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

/// The token directions beyond `input` and `output` (§8.9), each counted from its own usage field
/// and exported under its own `direction` of `litellm_tokens_total`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenDirections {
    pub cache_read: u64,
    pub cache_write: u64,
    pub reasoning: u64,
    pub audio_in: u64,
    pub audio_out: u64,
}

impl TokenDirections {
    pub fn plus(self, other: TokenDirections) -> TokenDirections {
        TokenDirections {
            cache_read: self.cache_read.saturating_add(other.cache_read),
            cache_write: self.cache_write.saturating_add(other.cache_write),
            reasoning: self.reasoning.saturating_add(other.reasoning),
            audio_in: self.audio_in.saturating_add(other.audio_in),
            audio_out: self.audio_out.saturating_add(other.audio_out),
        }
    }

    /// The directions with their `direction` label value.
    pub fn labelled(self) -> [(&'static str, u64); 5] {
        [
            ("cache_read", self.cache_read),
            ("cache_write", self.cache_write),
            ("reasoning", self.reasoning),
            ("audio_in", self.audio_in),
            ("audio_out", self.audio_out),
        ]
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
    pub extra_tokens: TokenDirections,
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

    /// A round after the first of a tool loop: its tokens and spend join the loop's request, which
    /// the first round counted, so no request and no duration is counted.
    fn loop_round(&self, l: &RequestLabels, outcome: &RequestOutcome);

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeliveryOutcome {
    Delivered,
    Retryable,
    PermanentBatch,
    PermanentEvent,
    CircuitOpen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Suppressed {
    Silenced,
    Deduplicated,
    RateLimited,
    BelowMinLevel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttemptOutcome {
    Success,
    Failure,
}

/// The labels of a per-deployment metric. `org` is the owner of an organization-private
/// deployment (`None` for a global one); the registry folds a private one into `org_private`
/// unless the organization is whitelisted, as it does for [`RequestLabels`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeploymentLabel {
    pub org: Option<OrgId>,
    pub model_group: String,
    pub provider: String,
    pub deployment: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GaugeSample {
    pub name: &'static str,
    pub labels: Vec<(&'static str, String)>,
    pub value: f64,
}

/// The `kind` of [`ServiceMetrics::media_units`] for generated images.
pub const MEDIA_IMAGES_GENERATED: &str = "images_generated";
/// The `kind` of [`ServiceMetrics::media_units`] for generated video seconds.
pub const MEDIA_VIDEO_SECONDS: &str = "video_seconds";

/// How a booked subcall ended, as `litellm_subcall_total` labels it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubCallOutcome {
    Ok,
    /// Admission refused it (budget, rate limit, ...).
    Denied,
    Timeout,
    Upstream,
    Cancelled,
    Failed,
}

impl SubCallOutcome {
    pub const ALL: [SubCallOutcome; 6] = [
        SubCallOutcome::Ok,
        SubCallOutcome::Denied,
        SubCallOutcome::Timeout,
        SubCallOutcome::Upstream,
        SubCallOutcome::Cancelled,
        SubCallOutcome::Failed,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Denied => "denied",
            Self::Timeout => "timeout",
            Self::Upstream => "upstream",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
        }
    }
}

/// What collecting the policies of a request came to, as `litellm_policy_resolution_total` labels
/// it: at least one policy applies, none does, or why none could be decided.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyResolutionOutcome {
    Applied,
    NoPolicy,
    Unresolvable,
    UnknownPolicy,
    TestForbidden,
    LicenseRequired,
}

impl PolicyResolutionOutcome {
    pub const ALL: [PolicyResolutionOutcome; 6] = [
        PolicyResolutionOutcome::Applied,
        PolicyResolutionOutcome::NoPolicy,
        PolicyResolutionOutcome::Unresolvable,
        PolicyResolutionOutcome::UnknownPolicy,
        PolicyResolutionOutcome::TestForbidden,
        PolicyResolutionOutcome::LicenseRequired,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Applied => "applied",
            Self::NoPolicy => "no_policy",
            Self::Unresolvable => "unresolvable",
            Self::UnknownPolicy => "unknown_policy",
            Self::TestForbidden => "test_forbidden",
            Self::LicenseRequired => "license_required",
        }
    }
}

/// Integration, guardrail, alert and routing-health metrics (plan D1). Kept apart from
/// [`Metrics`] so the request hot path and its implementers do not change. Every `kind` and
/// `driver` comes from a closed set (a generated enum's `name()`), never free text.
pub trait ServiceMetrics: Send + Sync {
    fn integration_delivery(&self, kind: &'static str, outcome: DeliveryOutcome);

    fn integration_lag(&self, kind: &'static str, lag: Duration);

    fn integration_dlq(&self, kind: &'static str);

    fn license_deferred_events(&self, kind: &'static str, evicted: u64);

    fn guardrail(&self, driver: &'static str, mode: Mode, status: GuardrailStatus, took: Duration);

    fn alert_sent(&self, t: AlertType, level: Level);

    fn alert_suppressed(&self, t: AlertType, why: Suppressed);

    fn outbox_depth(&self, depth: u64);

    fn deployment_cooldown_opened(&self, provider: &str);

    /// The share of the provider's bill the gateway captured on the last checked day; `None`
    /// removes the series (no billing credential, no check).
    fn spend_capture_rate(&self, _provider: &str, _ratio: Option<f64>) {}

    fn deployment_attempt(&self, deployment: &DeploymentLabel, outcome: AttemptOutcome);

    fn fallback_outcome(&self, ok: bool);

    fn k8s_pods(&self, deployment: &str, pods: u32);

    fn k8s_dns_error(&self);

    fn upstream_failure(&self, l: &RequestLabels, status_class: StatusClass);

    fn latency_per_output_token(&self, deployment: &DeploymentLabel, per_token: Duration);

    fn zero_cost_request(&self, deployment: &DeploymentLabel);

    fn ratelimit_rejected(&self, scope_type: &'static str, shape: ShapeLabel);

    fn dependency_latency(&self, dependency: &'static str, took: Duration);

    fn overhead_with_guardrails(&self, l: &RequestLabels, took: Duration);

    fn media_units(&self, kind: &'static str, deployment: &DeploymentLabel, units: u64);

    fn oversize_input(&self, driver: &'static str);

    fn metric_series_folded(&self, metric: &'static str);

    /// A session summary write that failed or was dropped (§8.26.3); the call it followed is not affected.
    fn session_summary_write_failed(&self);

    /// Request log records that were dropped (`litellm_request_log_dropped_total{reason}`, §8.26.3).
    fn request_log_dropped(&self, _reason: &'static str, _records: u64) {}

    /// Records dropped since start, over every reason, read back from the same counter; `0` for a
    /// sink that keeps none (the system warning of §8.26.6 reads it).
    fn request_log_dropped_total(&self) -> u64 {
        0
    }

    /// Request log rows the writer stored.
    fn request_log_written(&self, _rows: u64) {}

    /// A streamed response whose body was not kept because it outgrew the policy's bound
    /// (`litellm_request_log_stream_body_over_bound_total`).
    fn request_log_stream_body_over_bound(&self) {}

    /// A booked subcall finished (`litellm_subcall_total{origin,outcome}`); both labels come from
    /// closed sets, never from tenant text.
    fn subcall(&self, _origin: UsageOrigin, _outcome: SubCallOutcome) {}

    /// The policies of a request were collected (`litellm_policy_resolution_total{outcome}`).
    fn policy_resolution(&self, _outcome: PolicyResolutionOutcome) {}

    /// A smart router decided (`litellm_smart_route_total{router_type,cause}`); both labels come
    /// from closed sets (`RouterKind::name`, `Cause::name`), never from tenant text.
    fn smart_route(&self, _router_type: &'static str, _cause: &'static str) {}
}

/// Discards every sample: the [`ServiceMetrics`] of a process whose registry does not yet
/// implement the family.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopServiceMetrics;

impl ServiceMetrics for NoopServiceMetrics {
    fn integration_delivery(&self, _kind: &'static str, _outcome: DeliveryOutcome) {}

    fn integration_lag(&self, _kind: &'static str, _lag: Duration) {}

    fn integration_dlq(&self, _kind: &'static str) {}

    fn license_deferred_events(&self, _kind: &'static str, _evicted: u64) {}

    fn guardrail(
        &self,
        _driver: &'static str,
        _mode: Mode,
        _status: GuardrailStatus,
        _took: Duration,
    ) {
    }

    fn alert_sent(&self, _t: AlertType, _level: Level) {}

    fn alert_suppressed(&self, _t: AlertType, _why: Suppressed) {}

    fn outbox_depth(&self, _depth: u64) {}

    fn deployment_cooldown_opened(&self, _provider: &str) {}

    fn deployment_attempt(&self, _deployment: &DeploymentLabel, _outcome: AttemptOutcome) {}

    fn fallback_outcome(&self, _ok: bool) {}

    fn k8s_pods(&self, _deployment: &str, _pods: u32) {}

    fn k8s_dns_error(&self) {}

    fn upstream_failure(&self, _l: &RequestLabels, _status_class: StatusClass) {}

    fn latency_per_output_token(&self, _deployment: &DeploymentLabel, _per_token: Duration) {}

    fn zero_cost_request(&self, _deployment: &DeploymentLabel) {}

    fn ratelimit_rejected(&self, _scope_type: &'static str, _shape: ShapeLabel) {}

    fn dependency_latency(&self, _dependency: &'static str, _took: Duration) {}

    fn overhead_with_guardrails(&self, _l: &RequestLabels, _took: Duration) {}

    fn media_units(&self, _kind: &'static str, _deployment: &DeploymentLabel, _units: u64) {}

    fn oversize_input(&self, _driver: &'static str) {}

    fn metric_series_folded(&self, _metric: &'static str) {}

    fn session_summary_write_failed(&self) {}
}

/// The platform-wide counts behind `litellm_active_users`, `litellm_total_users`,
/// `litellm_teams_count` and `litellm_team_members_metric`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlatformCounts {
    pub active_users: u64,
    pub total_users: u64,
    pub teams: u64,
    pub team_members: u64,
}

/// The tightest budget of one organization in its current period: `remaining` is
/// `hard_limit + adjustments - settled - reserved`, `max` the hard limit, and `remaining_hours`
/// the time left in the period (`None` for a budget that never resets).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrgBudgetBalance {
    pub org: OrgId,
    pub remaining: Decimal,
    pub max: Decimal,
    pub remaining_hours: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("platform statistics unavailable: {0}")]
pub struct StatsError(pub String);

/// Reads of the ledger and the tenancy tables for the scrape-time gauges.
pub trait PlatformStats: Send + Sync {
    fn counts(&self) -> BoxFuture<'_, Result<PlatformCounts, StatsError>>;

    /// The tightest hard budget of each of `orgs` that has one; an organization without a hard
    /// budget is absent.
    fn org_budgets<'a>(
        &'a self,
        orgs: &'a [OrgId],
    ) -> BoxFuture<'a, Result<Vec<OrgBudgetBalance>, StatsError>>;
}

/// A gauge family read at scrape time (e.g. deployment state from routing health), so it
/// reflects now rather than the last write. The registry calls it with a 2 s timeout.
pub trait ScrapeSource: Send + Sync {
    fn collect(&self) -> BoxFuture<'_, Vec<GaugeSample>>;
}

/// One open ledger state of the billing operations: how many operations are in it and the age of
/// the oldest, measured by the database clock (`None` when there are none).
#[derive(Debug, Clone, PartialEq)]
pub struct OperationGauge {
    pub state: String,
    pub count: u64,
    pub oldest_age_seconds: Option<f64>,
}

/// The oldest undelivered event of the most lagging active cursor of one destination kind.
#[derive(Debug, Clone, PartialEq)]
pub struct CursorLag {
    pub kind: String,
    pub seconds: f64,
}

/// What the ledger and the event pipeline hold right now, read in one pass: no value carries an
/// instance, tenant or destination identifier.
#[derive(Debug, Clone, PartialEq)]
pub struct LedgerSnapshot {
    pub operations: Vec<OperationGauge>,
    /// How long the longest-expired lease of a reserved or dispatched operation has waited for
    /// recovery, `0` when no lease is expired.
    pub recovery_lag_seconds: f64,
    /// Sequenced events the most lagging active cursor has not consumed yet.
    pub event_log_backlog: u64,
    pub cursor_lag: Vec<CursorLag>,
}

/// Reads of the ledger and the event pipeline for the scrape-time gauges. Every age is computed
/// by the database clock, never by the process clock.
pub trait LedgerStats: Send + Sync {
    fn snapshot(&self) -> BoxFuture<'_, Result<LedgerSnapshot, StatsError>>;
}

/// The `job_runs` row of one background job.
#[derive(Debug, Clone, PartialEq)]
pub struct JobRunStat {
    pub job: String,
    /// Unix seconds of the last successful run, `None` before the first success.
    pub last_success_epoch_seconds: Option<f64>,
    pub total_failures: u64,
}

/// Reads of `job_runs` for the scrape-time job gauges.
pub trait JobRunStats: Send + Sync {
    fn runs(&self) -> BoxFuture<'_, Result<Vec<JobRunStat>, StatsError>>;
}

/// Ledger transaction and configuration propagation measurements (design §8.9). Kept apart from
/// [`ServiceMetrics`] so that its implementers do not change.
pub trait PlatformMetrics: Send + Sync {
    /// `count` operations settled for the first time with a meter that had no price; each settled at
    /// its reservation (user ruling 2026-12-05).
    fn price_missing(&self, count: u64);

    fn admission_took(&self, took: Duration);

    fn settlement_took(&self, took: Duration);

    /// How long a ledger transaction waited for the row locks of its budget accounts.
    fn lock_wait(&self, took: Duration);

    /// From the database time a configuration revision was written to the instance receiving its
    /// notification, both ends read from the database clock.
    fn config_notify_latency(&self, took: Duration);

    /// The configuration `LISTEN` session was established again after a loss.
    fn config_listen_reconnect(&self);
}

/// Discards every measurement.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopPlatformMetrics;

impl PlatformMetrics for NoopPlatformMetrics {
    fn price_missing(&self, _count: u64) {}

    fn admission_took(&self, _took: Duration) {}

    fn settlement_took(&self, _took: Duration) {}

    fn lock_wait(&self, _took: Duration) {}

    fn config_notify_latency(&self, _took: Duration) {}

    fn config_listen_reconnect(&self) {}
}

/// The `server` label value of every MCP series of an organization's private server: the name of
/// a private server is tenant text and never becomes a label (design §8.9, §8.10.18).
pub const MCP_ORG_PRIVATE: &str = "org_private";

/// MCP gateway and sandbox metrics (design §8.10.18). `server` is a global server's name or
/// [`MCP_ORG_PRIVATE`]; `outcome`, `result` and `state` come from closed sets.
pub trait McpMetrics: Send + Sync {
    /// One finished tool call, by the outcome the model sees.
    fn tool_call(&self, server: &str, outcome: &'static str);

    /// The time one tool call spent with its upstream, connect included.
    fn upstream_latency(&self, server: &str, took: Duration);

    /// A downstream session was opened.
    fn session_opened(&self);

    /// A downstream session ended, for whatever reason.
    fn session_closed(&self);

    /// The server-to-client stream of a session moved to another instance.
    fn stream_handoff(&self);

    /// A replay could not return events the client missed.
    fn replay_gap(&self);

    /// An upstream OAuth token refresh finished with `result` (`ok`, `failed`, `rejected`).
    fn oauth_refresh(&self, result: &'static str);
}

/// Discards every measurement.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopMcpMetrics;

impl McpMetrics for NoopMcpMetrics {
    fn tool_call(&self, _server: &str, _outcome: &'static str) {}

    fn upstream_latency(&self, _server: &str, _took: Duration) {}

    fn session_opened(&self) {}

    fn session_closed(&self) {}

    fn stream_handoff(&self) {}

    fn replay_gap(&self) {}

    fn oauth_refresh(&self, _result: &'static str) {}
}
