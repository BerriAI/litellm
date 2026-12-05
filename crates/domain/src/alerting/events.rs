//! The alert an event log row stands for (§8.22.1, plan "事件到告警类型的映射"): which alert type,
//! level, owner and dedup key a row of the event log carries, read from the row alone.

use std::str::FromStr;

use serde_json::Value;

use crate::alerting::route::Alert;
use crate::alerting::types::{AlertType, Level};
use crate::ids::ApiKeyId;
use crate::integrations::{EventBody, EventKind, IntegrationEvent};

/// The budget account an alert is about, as the settlement event names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetScope {
    pub kind: String,
    pub id: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlertEvent {
    pub alert: Alert,
    pub budget_scope: Option<BudgetScope>,
    /// The key a key lifecycle alert is about, as the event names it; it picks the owner a key mail
    /// goes to.
    pub key: Option<ApiKeyId>,
    pub dedup_key: String,
    /// The one pointer to the request that raised the alert; an alert never carries its content.
    pub request_id: Option<String>,
    /// The alert says its condition ended, as a cooldown recovery notice does.
    pub resolved: bool,
}

fn text<'a>(metadata: &'a Value, key: &str) -> Option<&'a str> {
    metadata.get(key).and_then(Value::as_str)
}

fn key_lifecycle_type(event: &str) -> AlertType {
    match event {
        "create" => AlertType::NewVirtualKeyCreated,
        "revoke" => AlertType::VirtualKeyDeleted,
        "claim" => AlertType::KeyRotated,
        _ => AlertType::VirtualKeyUpdated,
    }
}

fn admin_audit_type(action: &str) -> Option<AlertType> {
    match action {
        "team.create" => Some(AlertType::NewTeamCreated),
        "team.delete" => Some(AlertType::TeamDeleted),
        "team.update" => Some(AlertType::TeamUpdated),
        "user.create" => Some(AlertType::NewInternalUserCreated),
        "user.disable" | "user.update" => Some(AlertType::InternalUserUpdated),
        "user.delete" => Some(AlertType::InternalUserDeleted),
        "deployment.create" | "model_group.create" => Some(AlertType::NewModelAdded),
        "master_key.break_glass" => Some(AlertType::BreakGlassUsed),
        _ => None,
    }
}

fn named_type(kind: EventKind, metadata: &Value) -> Option<AlertType> {
    let named = text(metadata, "alert_type").and_then(|name| AlertType::from_str(name).ok());
    match (named, kind) {
        (Some(found), _) => Some(found),
        (None, EventKind::UncertainBacklog) => Some(AlertType::UncertainBacklog),
        (None, EventKind::FailedTrackingSpend) => Some(AlertType::FailedTrackingSpend),
        (None, _) => None,
    }
}

fn level_of(metadata: &Value, alert_type: AlertType) -> Level {
    match text(metadata, "level") {
        Some("low") => Level::Low,
        Some("medium") => Level::Medium,
        Some("high") => Level::High,
        _ => alert_type.default_level(),
    }
}

/// `None` for a row that is not an alert (usage and the like) or whose type is unknown.
pub fn alert_of(event: &IntegrationEvent) -> Option<AlertEvent> {
    let EventBody::Other(metadata) = &event.body else {
        return None;
    };
    let alert_type = match event.kind {
        EventKind::BudgetAlert => AlertType::BudgetAlerts,
        EventKind::KeyLifecycle => key_lifecycle_type(text(metadata, "event").unwrap_or_default()),
        EventKind::AdminAudit => admin_audit_type(text(metadata, "action").unwrap_or_default())?,
        EventKind::Usage
        | EventKind::UsageFailed
        | EventKind::RequestEnd
        | EventKind::ExternalLog => return None,
        EventKind::Alert
        | EventKind::GuardrailVerdict
        | EventKind::ContractOverage
        | EventKind::EndUserCapacity
        | EventKind::Ops
        | EventKind::License
        | EventKind::Identity
        | EventKind::Mcp
        | EventKind::UncertainBacklog
        | EventKind::FailedTrackingSpend => named_type(event.kind, metadata)?,
    };
    let budget_scope = match event.kind {
        EventKind::BudgetAlert => text(metadata, "scope_kind")
            .zip(text(metadata, "scope_id"))
            .map(|(kind, id)| BudgetScope {
                kind: kind.to_owned(),
                id: id.to_owned(),
            }),
        _ => None,
    };
    let key = match event.kind {
        EventKind::KeyLifecycle => {
            text(metadata, "key_id").and_then(|id| ApiKeyId::from_str(id).ok())
        }
        _ => None,
    };
    Some(AlertEvent {
        budget_scope,
        key,
        alert: Alert {
            alert_type,
            level: level_of(metadata, alert_type),
            org: event.org,
            team: event.team,
        },
        dedup_key: text(metadata, "dedup_key").map_or_else(
            || format!("{}:{}", alert_type.name(), event.event_id),
            str::to_owned,
        ),
        request_id: text(metadata, "request_id").map(str::to_owned),
        resolved: metadata
            .get("detail")
            .and_then(|detail| detail.get("resolved"))
            .and_then(Value::as_bool)
            .unwrap_or(false),
    })
}
