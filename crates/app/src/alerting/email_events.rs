//! The event mails an administrator can switch off (`email_event_settings`, design §8.22.3) and
//! which channels and alerts they govern.

use litellm_domain::alerting::AlertType;
use litellm_domain::license::feature::FeatureId;
use litellm_ports::alerting::ChannelKind;

pub const USER_INVITED: &str = "user_invited";
pub const KEY_CREATED: &str = "key_created";
pub const BUDGET_ALERTS: &str = "budget_alerts";
pub const KEY_ROTATED: &str = "key_rotated";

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

/// The license feature an event mail needs on top of its channel's own (ruling 74): the SMTP event
/// mails (key created, key rotated) need `email_events`. The SMTP budget alert mail stays core, so
/// an unlicensed deployment keeps one uncontrolled mail path (§8.17.4, §8.22.3).
pub fn event_mail_feature(kind: ChannelKind, alert_type: AlertType) -> Option<FeatureId> {
    match (kind, alert_type) {
        (ChannelKind::Smtp, AlertType::NewVirtualKeyCreated | AlertType::KeyRotated) => {
            Some(FeatureId::EmailEvents)
        }
        _ => None,
    }
}
