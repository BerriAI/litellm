//! Per-type dedup rules (§8.22.2 dedup column): the key an alert is deduplicated on and how
//! long the key suppresses repeats.

use std::time::Duration;

use jiff::Timestamp;
use jiff::civil::Date;
use serde_json::Value;

use crate::alerting::types::AlertType;
use crate::ids::{EventId, McpServerId, OperationId, OrgId, TeamId, UserId};
use crate::integrations::EventKind;
use crate::router::error_class::UpstreamErrorClass;

const MINUTE: Duration = Duration::from_secs(60);
const HOUR: Duration = Duration::from_secs(3600);
const DAY: Duration = Duration::from_secs(86_400);
const PERIOD_RETENTION: Duration = Duration::from_secs(32 * 86_400);
const WEEK_RETENTION: Duration = Duration::from_secs(8 * 86_400);
const ONCE_RETENTION: Duration = Duration::from_secs(7 * 86_400);
const MCP_DRIFT_WINDOW: Duration = ONCE_RETENTION;

/// How long a dedup key suppresses a repeat of the same alert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DedupWindow {
    /// The key identifies one occurrence (an event id, an open epoch, a catalog signature).
    Once,
    Window(Duration),
    PerDay,
    PerHour,
    PerOperation,
    /// Calendar-aligned budget, spend or report period carried in the key.
    PerPeriod,
}

impl DedupWindow {
    /// How long a persisted key must be remembered so a replay is still recognised.
    pub fn duration(self) -> Duration {
        match self {
            DedupWindow::Once => ONCE_RETENTION,
            DedupWindow::Window(d) => d,
            DedupWindow::PerDay => DAY,
            DedupWindow::PerHour => HOUR,
            DedupWindow::PerOperation | DedupWindow::PerPeriod => PERIOD_RETENTION,
        }
    }
}

pub fn dedup_window(t: AlertType) -> DedupWindow {
    match t {
        AlertType::LlmExceptions
        | AlertType::LlmTooSlow
        | AlertType::DbExceptions
        | AlertType::OutageAlerts
        | AlertType::RegionOutageAlerts => DedupWindow::Window(MINUTE),
        AlertType::LlmRequestsHanging => DedupWindow::PerOperation,
        AlertType::BudgetAlerts
        | AlertType::SpendReports
        | AlertType::UserSpendThresholds
        | AlertType::UserSpendAnomalies
        | AlertType::DailyReports => DedupWindow::PerPeriod,
        AlertType::ModelDeprecationWarnings
        | AlertType::FallbackReports
        | AlertType::LicenseExpiring
        | AlertType::LicenseGrace
        | AlertType::LicenseOverLimit
        | AlertType::LicenseLapsed
        | AlertType::LicenseFeatureBlocked
        | AlertType::LicenseUsageDrift => DedupWindow::PerDay,
        AlertType::FailedTrackingSpend
        | AlertType::IntegrationMisconfigured
        | AlertType::IntegrationStalled
        | AlertType::GuardrailUnavailable
        | AlertType::LicenseFeatureSkipped
        | AlertType::LicenseClockRollback
        | AlertType::ScimChangeGuardTripped
        | AlertType::RequestLogWriteFailing
        | AlertType::JobFailed
        | AlertType::KekRotationBlocked
        | AlertType::UncertainBacklog
        | AlertType::OpsAlertChannelDown
        | AlertType::AppendedSpecAttestationBreached => DedupWindow::PerHour,
        AlertType::CooldownDeployment
        | AlertType::NewModelAdded
        | AlertType::NewVirtualKeyCreated
        | AlertType::VirtualKeyUpdated
        | AlertType::VirtualKeyDeleted
        | AlertType::KeyRotated
        | AlertType::NewTeamCreated
        | AlertType::TeamUpdated
        | AlertType::TeamDeleted
        | AlertType::NewInternalUserCreated
        | AlertType::InternalUserUpdated
        | AlertType::InternalUserDeleted
        | AlertType::McpToolDescriptionBlocked
        | AlertType::McpPinnedToolsChanged
        | AlertType::BreakGlassUsed => DedupWindow::Once,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UserSpendPeriod {
    Day(Date),
    /// First day of the month.
    Month(Date),
}

/// The facts a dedup key is built from, one shape per rule of §8.22.2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AlertFacts {
    LlmException {
        org: OrgId,
        team: TeamId,
        deployment: String,
        error_class: String,
        at: Timestamp,
    },
    /// The key carries `limit_fingerprint`, so a moved limit can alert again (plan OD-5).
    Budget {
        scope: String,
        period: String,
        threshold: String,
        limit_fingerprint: String,
    },
    UserSpend {
        alert_type: AlertType,
        user: UserId,
        period: UserSpendPeriod,
    },
    Report {
        alert_type: AlertType,
        report: String,
        window_start: Timestamp,
    },
    Mcp {
        alert_type: AlertType,
        server: McpServerId,
        kind: String,
        signature: String,
    },
    Operation {
        operation: OperationId,
    },
    Event {
        alert_type: AlertType,
        event_id: EventId,
    },
    /// Alerts keyed by a subject string and the time bucket of the type's dedup window.
    Keyed {
        alert_type: AlertType,
        subject: String,
        at: Timestamp,
    },
}

fn bucket(t: AlertType, at: Timestamp) -> i64 {
    let width = match dedup_window(t) {
        DedupWindow::Window(d) => d.as_secs(),
        DedupWindow::PerHour => HOUR.as_secs(),
        DedupWindow::PerDay => DAY.as_secs(),
        DedupWindow::Once | DedupWindow::PerOperation | DedupWindow::PerPeriod => return 0,
    };
    i64::try_from(width)
        .ok()
        .filter(|w| *w > 0)
        .map_or(0, |w| at.as_second().div_euclid(w))
}

/// Length-prefixed so free text containing `:` cannot forge another alert's key.
fn component(s: &str) -> String {
    format!("{}#{s}", s.len())
}

pub fn dedup_key(a: &AlertFacts) -> String {
    match a {
        AlertFacts::LlmException {
            org,
            team,
            deployment,
            error_class,
            at,
        } => {
            let t = AlertType::LlmExceptions;
            format!(
                "{}:{org}:{team}:{}:{}:{}",
                t.name(),
                component(deployment),
                component(error_class),
                bucket(t, *at)
            )
        }
        AlertFacts::Budget {
            scope,
            period,
            threshold,
            limit_fingerprint,
        } => format!(
            "{}:{}:{}:{}:{}",
            AlertType::BudgetAlerts.name(),
            component(scope),
            component(period),
            component(threshold),
            component(limit_fingerprint)
        ),
        AlertFacts::UserSpend {
            alert_type,
            user,
            period,
        } => match period {
            UserSpendPeriod::Day(d) => format!("{}:{user}:day:{d}", alert_type.name()),
            UserSpendPeriod::Month(d) => format!("{}:{user}:month:{d}", alert_type.name()),
        },
        AlertFacts::Report {
            alert_type,
            report,
            window_start,
        } => format!(
            "{}:{}:{}",
            alert_type.name(),
            component(report),
            window_start.as_second()
        ),
        AlertFacts::Mcp {
            alert_type,
            server,
            kind,
            signature,
        } => format!(
            "{}:{server}:{}:{}",
            alert_type.name(),
            component(kind),
            component(signature)
        ),
        AlertFacts::Operation { operation } => {
            format!("{}:{operation}", AlertType::LlmRequestsHanging.name())
        }
        AlertFacts::Event {
            alert_type,
            event_id,
        } => format!("{}:{event_id}", alert_type.name()),
        AlertFacts::Keyed {
            alert_type,
            subject,
            at,
        } => format!(
            "{}:{}:{}",
            alert_type.name(),
            component(subject),
            bucket(*alert_type, *at)
        ),
    }
}

fn budget_period_window(metadata: &Value) -> Duration {
    match metadata.get("period_type").and_then(Value::as_str) {
        Some("week") => WEEK_RETENTION,
        Some("month" | "total") => PERIOD_RETENTION,
        _ => DAY,
    }
}

fn alert_type_window(metadata: &Value) -> Duration {
    metadata
        .get("alert_type")
        .and_then(Value::as_str)
        .and_then(|name| name.parse::<AlertType>().ok())
        .map_or(Duration::ZERO, |t| dedup_window(t).duration())
}

/// How long the sequencer remembers an outbox row's `dedup_key` (`event_dedup.expires_at`
/// adds this to the sequencing time, D12). Kinds whose rows carry no `dedup_key` get zero.
pub fn outbox_dedup_window(kind: EventKind, metadata: &Value) -> Duration {
    match kind {
        EventKind::BudgetAlert => budget_period_window(metadata),
        EventKind::Mcp => MCP_DRIFT_WINDOW,
        EventKind::Alert | EventKind::Ops | EventKind::License | EventKind::Identity => {
            alert_type_window(metadata)
        }
        EventKind::EndUserCapacity | EventKind::FailedTrackingSpend => HOUR,
        EventKind::Usage
        | EventKind::UsageFailed
        | EventKind::KeyLifecycle
        | EventKind::AdminAudit
        | EventKind::GuardrailVerdict
        | EventKind::UncertainBacklog
        | EventKind::RequestEnd
        | EventKind::ExternalLog
        | EventKind::ContractOverage => Duration::ZERO,
    }
}

/// The class name an `llm_exceptions` alert is raised under: upstream failures only, never a
/// client error (bad request, context window, content policy) or an authentication failure.
pub fn exception_class(class: UpstreamErrorClass) -> Option<&'static str> {
    match class {
        UpstreamErrorClass::Auth
        | UpstreamErrorClass::ContextWindow
        | UpstreamErrorClass::ContentPolicy
        | UpstreamErrorClass::BadRequest => None,
        UpstreamErrorClass::RateLimited
        | UpstreamErrorClass::PaymentRequired
        | UpstreamErrorClass::NotFound
        | UpstreamErrorClass::Timeout
        | UpstreamErrorClass::Server
        | UpstreamErrorClass::Overloaded
        | UpstreamErrorClass::Connection => Some(class.name()),
    }
}
