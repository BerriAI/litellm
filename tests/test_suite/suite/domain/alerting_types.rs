//! The 47 alert types of appendix A.3.8 against the design tables of §8.22.2 and the P8 write-back
//! under it: category, default level, dedup window, who may route each type, and which event log
//! row stands for each type (`alert_of`).

use std::time::Duration;

use litellm_domain::alerting::{
    AlertPattern, AlertRoute, AlertType, Category, DedupWindow, Level, RouteActor, RouteForbidden,
    RouteScope, alert_of, dedup_window, may_route, outbox_dedup_window,
};
use litellm_domain::ids::{ApiKeyId, ChannelId, EventId, OrgId, TeamId};
use litellm_domain::integrations::{EventBody, EventKind, IntegrationEvent};
use serde_json::{Value, json};
use ulid::Ulid;

use AlertType as T;
use Category::{Detector as D, Sidecar as S, Transactional as X};
use DedupWindow::{Once, PerDay, PerHour, PerOperation, PerPeriod};
use Level::{High as H, Low as L, Medium as M};

const MINUTE: DedupWindow = DedupWindow::Window(Duration::from_secs(60));

/// type, category, default level, dedup window, whether an org admin may route it
/// (§8.22.2 table, the P8 Task 7 table and the org-routable list under it).
const DESIGN: [(AlertType, Category, Level, DedupWindow, bool); 47] = [
    (T::LlmExceptions, X, H, MINUTE, true),
    (T::LlmTooSlow, D, L, MINUTE, true),
    (T::LlmRequestsHanging, D, M, PerOperation, true),
    (T::BudgetAlerts, X, H, PerPeriod, true),
    (T::SpendReports, D, L, PerPeriod, false),
    (T::FailedTrackingSpend, D, H, PerHour, false),
    (T::UserSpendThresholds, D, M, PerPeriod, true),
    (T::UserSpendAnomalies, D, M, PerPeriod, true),
    (T::DbExceptions, S, H, MINUTE, false),
    (T::DailyReports, D, L, PerPeriod, false),
    (T::CooldownDeployment, X, M, Once, true),
    (T::NewModelAdded, X, L, Once, false),
    (T::ModelDeprecationWarnings, D, M, PerDay, false),
    (T::OutageAlerts, D, M, MINUTE, true),
    (T::RegionOutageAlerts, D, M, MINUTE, true),
    (T::FallbackReports, D, L, PerDay, false),
    (T::NewVirtualKeyCreated, X, H, Once, true),
    (T::VirtualKeyUpdated, X, H, Once, true),
    (T::VirtualKeyDeleted, X, H, Once, true),
    (T::NewTeamCreated, X, H, Once, true),
    (T::TeamUpdated, X, H, Once, true),
    (T::TeamDeleted, X, H, Once, true),
    (T::NewInternalUserCreated, X, H, Once, true),
    (T::InternalUserUpdated, X, H, Once, true),
    (T::InternalUserDeleted, X, H, Once, true),
    (T::McpToolDescriptionBlocked, X, M, Once, false),
    (T::McpPinnedToolsChanged, X, M, Once, false),
    (T::IntegrationMisconfigured, X, M, PerHour, false),
    (T::IntegrationStalled, D, M, PerHour, false),
    (T::GuardrailUnavailable, X, H, PerHour, false),
    (T::LicenseExpiring, D, M, PerDay, false),
    (T::LicenseGrace, D, H, PerDay, false),
    (T::LicenseOverLimit, D, H, PerDay, false),
    (T::LicenseLapsed, D, H, PerDay, false),
    (T::LicenseClockRollback, X, H, PerHour, false),
    (T::LicenseFeatureBlocked, X, M, PerDay, false),
    (T::ScimChangeGuardTripped, X, H, PerHour, false),
    (T::RequestLogWriteFailing, S, H, PerHour, false),
    (T::BreakGlassUsed, X, H, Once, false),
    (T::JobFailed, X, M, PerHour, false),
    (T::KekRotationBlocked, X, H, PerHour, false),
    (T::UncertainBacklog, D, H, PerHour, false),
    (T::OpsAlertChannelDown, X, M, PerHour, false),
    (T::LicenseFeatureSkipped, X, M, PerHour, false),
    (T::LicenseUsageDrift, X, M, PerDay, false),
    (T::KeyRotated, X, H, Once, true),
    (T::AppendedSpecAttestationBreached, X, H, PerHour, false),
];

fn org() -> OrgId {
    OrgId::new(Ulid::from_parts(1, 1))
}

fn route_for(t: AlertType, scope: RouteScope) -> AlertRoute {
    AlertRoute {
        pattern: AlertPattern::Type(t),
        scope,
        min_level: Level::Low,
        channel: ChannelId::new(Ulid::from_parts(9, 9)),
        filter: None,
        enabled: true,
        digest_interval: None,
    }
}

fn event_id() -> EventId {
    EventId::new(Ulid::from_parts(5, 5))
}

fn row(kind: EventKind, metadata: Value) -> IntegrationEvent {
    IntegrationEvent {
        schema_version: 1,
        seq: 1,
        event_id: event_id(),
        kind,
        org: Some(org()),
        team: Some(TeamId::new(Ulid::from_parts(2, 2))),
        key: None,
        body: EventBody::Other(metadata),
        content: None,
    }
}

fn type_of(kind: EventKind, metadata: Value) -> Option<AlertType> {
    alert_of(&row(kind, metadata)).map(|a| a.alert.alert_type)
}

#[test]
fn the_design_table_covers_each_of_the_47_types_once() {
    let listed: Vec<AlertType> = DESIGN.iter().map(|row| row.0).collect();
    let unique: std::collections::BTreeSet<_> = listed.iter().collect();
    assert_eq!(unique.len(), 47);
    for t in AlertType::ALL {
        assert!(
            listed.contains(&t),
            "{} is not in the design table",
            t.name()
        );
    }
}

#[test]
fn every_type_has_the_category_default_level_and_dedup_window_the_design_table_gives() {
    for (t, category, level, window, _) in DESIGN {
        assert_eq!(t.category(), category, "{} category", t.name());
        assert_eq!(t.default_level(), level, "{} default level", t.name());
        assert_eq!(dedup_window(t), window, "{} dedup window", t.name());
    }
}

#[test]
fn nineteen_types_are_in_the_ops_group_and_failed_tracking_spend_is_not_one_of_them() {
    let ops: Vec<&str> = AlertType::ALL
        .iter()
        .filter(|t| t.is_ops())
        .map(|t| t.name())
        .collect();
    assert_eq!(ops.len(), 19);
    for named in [
        "ops_alert_channel_down",
        "license_feature_skipped",
        "license_usage_drift",
        "appended_spec_attestation_breached",
    ] {
        assert!(ops.contains(&named), "{named}");
    }
    assert!(!ops.contains(&"failed_tracking_spend"));
    assert!(!ops.contains(&"db_exceptions"));
}

#[test]
fn an_org_admin_may_route_exactly_the_nineteen_org_owned_types_inside_their_own_org() {
    let own = org();
    for (t, _, _, _, org_routable) in DESIGN {
        let verdict = may_route(
            RouteActor::OrgAdmin(own),
            &route_for(t, RouteScope::Org(own)),
        );
        if org_routable {
            assert_eq!(verdict, Ok(()), "{}", t.name());
        } else {
            assert_eq!(
                verdict,
                Err(RouteForbidden::PlatformAlert(t)),
                "{}",
                t.name()
            );
        }
        assert_eq!(
            may_route(RouteActor::PlatformAdmin, &route_for(t, RouteScope::Global)),
            Ok(()),
            "{}",
            t.name()
        );
    }
    assert_eq!(DESIGN.iter().filter(|row| row.4).count(), 19);
}

#[test]
fn an_org_admin_route_for_an_org_owned_type_is_refused_globally_and_in_a_foreign_org() {
    let own = org();
    let foreign = OrgId::new(Ulid::from_parts(77, 77));
    for (t, _, _, _, _) in DESIGN.iter().filter(|row| row.4) {
        for scope in [RouteScope::Global, RouteScope::Org(foreign)] {
            assert_eq!(
                may_route(RouteActor::OrgAdmin(own), &route_for(*t, scope)),
                Err(RouteForbidden::ForeignScope),
                "{}",
                t.name()
            );
        }
    }
}

#[test]
fn a_named_event_row_stands_for_each_of_the_47_types() {
    for t in AlertType::ALL {
        for kind in [
            EventKind::Alert,
            EventKind::Ops,
            EventKind::License,
            EventKind::Identity,
            EventKind::Mcp,
        ] {
            assert_eq!(
                type_of(kind, json!({ "alert_type": t.name() })),
                Some(t),
                "{} through {kind:?}",
                t.name()
            );
        }
    }
    assert_eq!(
        type_of(EventKind::Alert, json!({ "alert_type": "slack" })),
        None
    );
    assert_eq!(type_of(EventKind::Ops, json!({})), None);
}

#[test]
fn key_lifecycle_rows_stand_for_the_four_key_alerts() {
    let of = |event: &str| type_of(EventKind::KeyLifecycle, json!({ "event": event }));
    assert_eq!(of("create"), Some(AlertType::NewVirtualKeyCreated));
    assert_eq!(of("revoke"), Some(AlertType::VirtualKeyDeleted));
    assert_eq!(of("claim"), Some(AlertType::KeyRotated));
    assert_eq!(of("rotation_pending"), Some(AlertType::VirtualKeyUpdated));
    for other in ["update", "rotate", "block", ""] {
        assert_eq!(of(other), Some(AlertType::VirtualKeyUpdated), "{other:?}");
    }
}

#[test]
fn a_key_lifecycle_alert_names_its_key_and_no_other_alert_names_one() {
    let key = ApiKeyId::new(Ulid::new());
    let named = json!({"event": "create", "key_id": key.to_string()});
    let alert = alert_of(&row(EventKind::KeyLifecycle, named.clone())).unwrap();
    assert_eq!(alert.key, Some(key));
    let unreadable = alert_of(&row(
        EventKind::KeyLifecycle,
        json!({"event": "create", "key_id": "x"}),
    ));
    assert_eq!(
        unreadable.unwrap().key,
        None,
        "an id that does not parse names no key"
    );
    let budget = alert_of(&row(EventKind::BudgetAlert, named)).unwrap();
    assert_eq!(budget.key, None, "only a key lifecycle row names a key");
}

#[test]
fn admin_audit_rows_stand_for_team_user_model_and_break_glass_alerts_and_nothing_else() {
    let of = |action: &str| type_of(EventKind::AdminAudit, json!({ "action": action }));
    assert_eq!(of("team.create"), Some(AlertType::NewTeamCreated));
    assert_eq!(of("team.update"), Some(AlertType::TeamUpdated));
    assert_eq!(of("team.delete"), Some(AlertType::TeamDeleted));
    assert_eq!(of("user.create"), Some(AlertType::NewInternalUserCreated));
    assert_eq!(of("user.update"), Some(AlertType::InternalUserUpdated));
    assert_eq!(of("user.disable"), Some(AlertType::InternalUserUpdated));
    assert_eq!(of("user.delete"), Some(AlertType::InternalUserDeleted));
    assert_eq!(of("deployment.create"), Some(AlertType::NewModelAdded));
    assert_eq!(of("model_group.create"), Some(AlertType::NewModelAdded));
    assert_eq!(
        of("master_key.break_glass"),
        Some(AlertType::BreakGlassUsed)
    );
    for ignored in [
        "team.member_add",
        "key.create",
        "deployment.delete",
        "user.",
        "",
    ] {
        assert_eq!(of(ignored), None, "{ignored:?}");
    }
    assert_eq!(type_of(EventKind::AdminAudit, json!({})), None);
}

#[test]
fn backlog_failed_tracking_and_budget_rows_stand_for_their_types_without_naming_them() {
    assert_eq!(
        type_of(EventKind::UncertainBacklog, json!({})),
        Some(AlertType::UncertainBacklog)
    );
    assert_eq!(
        type_of(EventKind::FailedTrackingSpend, json!({})),
        Some(AlertType::FailedTrackingSpend)
    );
    assert_eq!(
        type_of(EventKind::BudgetAlert, json!({})),
        Some(AlertType::BudgetAlerts)
    );
}

#[test]
fn usage_rows_are_never_alerts_even_when_their_metadata_names_a_type() {
    for kind in [EventKind::Usage, EventKind::UsageFailed] {
        assert_eq!(
            type_of(kind, json!({ "alert_type": "llm_exceptions" })),
            None,
            "{kind:?}"
        );
    }
}

#[test]
fn an_alert_row_carries_default_level_owner_request_id_and_a_unique_default_dedup_key() {
    let ev = alert_of(&row(
        EventKind::Alert,
        json!({ "alert_type": "llm_exceptions", "request_id": "req-1", "secret": "sk-leak" }),
    ))
    .unwrap();
    assert_eq!(ev.alert.level, Level::High);
    assert_eq!(ev.alert.org, Some(org()));
    assert!(ev.alert.team.is_some());
    assert_eq!(ev.request_id.as_deref(), Some("req-1"));
    assert_eq!(ev.dedup_key, format!("llm_exceptions:{}", event_id()));
    assert!(!ev.resolved);
    assert!(ev.budget_scope.is_none());
}

#[test]
fn an_explicit_level_and_dedup_key_win_and_an_unknown_level_falls_back_to_the_default() {
    let of = |level: &str| {
        alert_of(&row(
            EventKind::Alert,
            json!({ "alert_type": "outage_alerts", "level": level, "dedup_key": "k1" }),
        ))
        .unwrap()
    };
    assert_eq!(of("high").alert.level, Level::High, "major outage tier");
    assert_eq!(of("low").alert.level, Level::Low);
    assert_eq!(of("medium").alert.level, Level::Medium);
    assert_eq!(of("critical").alert.level, Level::Medium);
    assert_eq!(of("high").dedup_key, "k1");
}

#[test]
fn a_resolved_detail_marks_the_alert_resolved_and_a_budget_row_names_its_account() {
    let resolved = alert_of(&row(
        EventKind::Ops,
        json!({ "alert_type": "cooldown_deployment", "detail": { "resolved": true } }),
    ))
    .unwrap();
    assert!(resolved.resolved);
    let budget = alert_of(&row(
        EventKind::BudgetAlert,
        json!({ "scope_kind": "team", "scope_id": "t-1" }),
    ))
    .unwrap();
    let scope = budget.budget_scope.unwrap();
    assert_eq!((scope.kind.as_str(), scope.id.as_str()), ("team", "t-1"));
    let half = alert_of(&row(
        EventKind::BudgetAlert,
        json!({ "scope_kind": "team" }),
    ))
    .unwrap();
    assert!(half.budget_scope.is_none(), "a scope needs both parts");
}

#[test]
fn the_outbox_remembers_a_named_alert_for_the_window_of_its_type() {
    for kind in [
        EventKind::Alert,
        EventKind::Ops,
        EventKind::License,
        EventKind::Identity,
    ] {
        for t in AlertType::ALL {
            assert_eq!(
                outbox_dedup_window(kind, &json!({ "alert_type": t.name() })),
                dedup_window(t).duration(),
                "{} through {kind:?}",
                t.name()
            );
        }
        assert_eq!(outbox_dedup_window(kind, &json!({})), Duration::ZERO);
        assert_eq!(
            outbox_dedup_window(kind, &json!({ "alert_type": "nope" })),
            Duration::ZERO
        );
    }
}
