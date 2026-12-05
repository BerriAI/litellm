//! What a channel says about an alert: the level and group names every channel uses and the
//! default budget and key mails.

use litellm_domain::alerting::{AlertType, Level};
use litellm_domain::ids::ApiKeyId;
use litellm_ports::alerting::RenderedAlert;

pub const BUDGET_TEMPLATE: &str = "budget_alert";
pub const KEY_CREATED_TEMPLATE: &str = "key_created";
pub const KEY_ROTATED_TEMPLATE: &str = "key_rotated";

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
        | AlertType::VirtualKeyDeleted
        | AlertType::KeyRotated => "key",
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

pub fn alert_mail(msg: &RenderedAlert) -> (String, String) {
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

/// The mail to the owner of a new key. It names the key by its id only: the key itself is shown
/// once when it is issued and never travels by mail.
pub fn key_created_mail(key: ApiKeyId) -> (String, String) {
    (
        "LiteLLM: Virtual Key Created".to_owned(),
        format!(
            "A new virtual key was created for you.\n\nKey id: {key}\n\nThe key itself was shown \
             once when it was issued and is never sent by mail.\n"
        ),
    )
}

/// The mail to the owner of a key whose rotation took effect: the successor was claimed. It names
/// the new key by its id only; the key itself is never sent by mail.
pub fn key_rotated_mail(key: ApiKeyId) -> (String, String) {
    (
        "LiteLLM: Virtual Key Rotated".to_owned(),
        format!(
            "Your virtual key was rotated and the new key is now in effect.\n\nNew key id: {key}\n\n\
             The key itself was shown once when it was claimed and is never sent by mail.\n"
        ),
    )
}
