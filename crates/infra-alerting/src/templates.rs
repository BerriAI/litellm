//! What a channel says about an alert: the level and group names every channel uses and the
//! default budget mail.

use litellm_domain::alerting::{AlertType, Level};
use litellm_ports::alerting::RenderedAlert;

pub const BUDGET_TEMPLATE: &str = "budget_alert";

pub fn level_name(level: Level) -> &'static str {
    match level {
        Level::Low => "low",
        Level::Medium => "medium",
        Level::High => "high",
    }
}

/// The `event_group` of the legacy `WebhookEvent` the alert's subject falls under.
pub fn event_group(alert_type: AlertType) -> &'static str {
    match alert_type {
        AlertType::NewVirtualKeyCreated
        | AlertType::VirtualKeyUpdated
        | AlertType::VirtualKeyDeleted => "key",
        AlertType::NewTeamCreated | AlertType::TeamUpdated | AlertType::TeamDeleted => "team",
        AlertType::NewInternalUserCreated
        | AlertType::InternalUserUpdated
        | AlertType::InternalUserDeleted
        | AlertType::UserSpendThresholds
        | AlertType::UserSpendAnomalies => "user",
        _ => "proxy",
    }
}

pub fn count_suffix(msg: &RenderedAlert) -> String {
    if msg.count > 1 {
        format!(" x{}", msg.count)
    } else {
        String::new()
    }
}

pub fn budget_mail(msg: &RenderedAlert) -> (String, String) {
    let subject = format!(
        "[{}] {}{}",
        level_name(msg.level),
        msg.title,
        count_suffix(msg)
    );
    let scope = msg.budget_scope.as_ref().map_or_else(String::new, |scope| {
        format!("Budget scope: {} {}\n", scope.kind, scope.id)
    });
    (subject, format!("{}\n\n{scope}", msg.body))
}
