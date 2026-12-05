//! The event mails an administrator can switch off (`email_event_settings`, design §8.22.3) and
//! which channels and alerts they govern.

use litellm_domain::alerting::AlertType;
use litellm_domain::license::feature::FeatureId;
use litellm_ports::alerting::ChannelKind;

pub const USER_INVITED: &str = "user_invited";
pub const KEY_CREATED: &str = "key_created";
pub const BUDGET_ALERTS: &str = "budget_alerts";
/// Off until switched on (user ruling 61); the default lives with the settings port.
pub const KEY_ROTATED: &str = litellm_ports::alerting::KEY_ROTATED_EVENT;

/// The setting that switches an alert's mail off; alerts without one are not governed.
pub fn event_of(alert_type: AlertType) -> Option<&'static str> {
    match alert_type {
        AlertType::NewVirtualKeyCreated => Some(KEY_CREATED),
        AlertType::BudgetAlerts => Some(BUDGET_ALERTS),
        AlertType::KeyRotated => Some(KEY_ROTATED),
        _ => None,
    }
}

pub fn is_email(kind: ChannelKind) -> bool {
    matches!(
        kind,
        ChannelKind::Smtp | ChannelKind::SendGrid | ChannelKind::Resend
    )
}

/// The license feature a channel kind needs, `None` for the kinds that need none.
pub fn channel_feature(kind: ChannelKind) -> Option<FeatureId> {
    match kind {
        ChannelKind::PagerDuty => Some(FeatureId::AlertPagerduty),
        ChannelKind::SendGrid => Some(FeatureId::AlertEmailSendgrid),
        ChannelKind::Resend => Some(FeatureId::AlertEmailResend),
        ChannelKind::Slack | ChannelKind::Teams | ChannelKind::Webhook | ChannelKind::Smtp => None,
    }
}
