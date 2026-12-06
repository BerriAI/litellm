use std::str::FromStr;
use std::time::Duration;

use jiff::Timestamp;
use jiff::civil::date;
use litellm_domain::alerting::{
    Alert, AlertFacts, AlertPattern, AlertRoute, AlertType, BucketState, Category, DedupWindow,
    DigestKey, DigestWindow, Level, RouteActor, RouteForbidden, RouteScope, Silence, Tier,
    TokenBucket, UserSpendPeriod, dedup_key, dedup_window, deprecation_tier, hanging_cutoff,
    matches, may_route, outage_tier, outbox_dedup_window, projected_limit_exceeded, select,
    silenced, slow_request, spend_anomaly, take,
};
use litellm_domain::ids::{ChannelId, EventId, McpServerId, OperationId, OrgId, TeamId, UserId};
use litellm_domain::integrations::EventKind;
use rust_decimal::Decimal;
use serde_json::json;
use ulid::Ulid;

const A38_DESIGNED: [&str; 27] = [
    "llm_exceptions",
    "llm_too_slow",
    "llm_requests_hanging",
    "budget_alerts",
    "spend_reports",
    "failed_tracking_spend",
    "user_spend_thresholds",
    "user_spend_anomalies",
    "db_exceptions",
    "daily_reports",
    "cooldown_deployment",
    "new_model_added",
    "model_deprecation_warnings",
    "outage_alerts",
    "region_outage_alerts",
    "fallback_reports",
    "new_virtual_key_created",
    "virtual_key_updated",
    "virtual_key_deleted",
    "new_team_created",
    "team_updated",
    "team_deleted",
    "new_internal_user_created",
    "internal_user_updated",
    "internal_user_deleted",
    "mcp_tool_description_blocked",
    "mcp_pinned_tools_changed",
];

const DAY_START: i64 = 57_600;

const A38_OPS: [&str; 15] = [
    "integration_misconfigured",
    "integration_stalled",
    "guardrail_unavailable",
    "license_expiring",
    "license_grace",
    "license_over_limit",
    "license_lapsed",
    "license_clock_rollback",
    "license_feature_blocked",
    "scim_change_guard_tripped",
    "request_log_write_failing",
    "break_glass_used",
    "job_failed",
    "kek_rotation_blocked",
    "uncertain_backlog",
];

fn u(n: u64) -> Ulid {
    Ulid::from_parts(n, u128::from(n))
}

fn org(n: u64) -> OrgId {
    OrgId::new(u(n))
}

fn team(n: u64) -> TeamId {
    TeamId::new(u(n))
}

fn channel(n: u64) -> ChannelId {
    ChannelId::new(u(n))
}

fn t(secs: i64) -> Timestamp {
    Timestamp::from_second(1_800_000_000 + secs).unwrap()
}

fn dec(s: &str) -> Decimal {
    Decimal::from_str(s).unwrap()
}

fn alert(alert_type: AlertType, level: Level, org: Option<OrgId>, team: Option<TeamId>) -> Alert {
    Alert {
        alert_type,
        level,
        org,
        team,
    }
}

fn route(pattern: AlertPattern, scope: RouteScope, min_level: Level, ch: u64) -> AlertRoute {
    AlertRoute {
        pattern,
        scope,
        min_level,
        channel: channel(ch),
        filter: None,
        enabled: true,
        digest_interval: None,
    }
}

fn accept_all(_: &str, _: &Alert) -> bool {
    true
}

fn reject_all(_: &str, _: &Alert) -> bool {
    false
}

#[test]
fn alert_type_names_match_appendix_a38() {
    let names: Vec<&str> = AlertType::ALL.iter().map(|a| a.name()).collect();
    assert_eq!(names.len(), 47);
    assert_eq!(names[..27], A38_DESIGNED);
    assert_eq!(names[27..42], A38_OPS);
    assert_eq!(names[42], "ops_alert_channel_down");
    assert_eq!(
        names[43..45],
        ["license_feature_skipped", "license_usage_drift"]
    );
    assert_eq!(names[45], "key_rotated");
    assert_eq!(names[46], "appended_spec_attestation_breached");
    let unique: std::collections::BTreeSet<_> = names.iter().collect();
    assert_eq!(unique.len(), 47);
    for a in AlertType::ALL {
        assert_eq!(AlertType::from_str(a.name()), Ok(a));
    }
    assert!(AlertType::from_str("slack").is_err());
    let ops: Vec<bool> = AlertType::ALL.iter().map(|a| a.is_ops()).collect();
    assert!(ops[..27].iter().all(|o| !o));
    assert!(ops[27..45].iter().all(|o| *o));
    assert!(!ops[45], "key_rotated is a key alert, not an ops alert");
    assert!(
        ops[46],
        "a breached appended spec attestation is an ops alert (ruling 88)"
    );
}

#[test]
fn p6_license_alert_types_mirror_license_feature_blocked_and_differ_only_in_the_dedup_window() {
    let blocked = AlertType::LicenseFeatureBlocked;
    for alert_type in [
        AlertType::LicenseFeatureSkipped,
        AlertType::LicenseUsageDrift,
    ] {
        assert!(alert_type.is_ops(), "{alert_type:?}");
        assert_eq!(alert_type.category(), blocked.category(), "{alert_type:?}");
        assert_eq!(
            alert_type.default_level(),
            blocked.default_level(),
            "{alert_type:?}"
        );
    }
    assert_eq!(
        dedup_window(AlertType::LicenseFeatureSkipped),
        DedupWindow::PerHour
    );
    assert_eq!(
        dedup_window(AlertType::LicenseUsageDrift),
        DedupWindow::PerDay
    );
    assert_eq!(
        AlertType::from_str("license_feature_skipped"),
        Ok(AlertType::LicenseFeatureSkipped)
    );
    assert_eq!(
        AlertType::from_str("license_usage_drift"),
        Ok(AlertType::LicenseUsageDrift)
    );
}

#[test]
fn every_type_has_a_dedup_rule_and_default_level() {
    for a in AlertType::ALL {
        assert!(dedup_window(a).duration() > Duration::ZERO, "{a:?}");
    }
    assert_eq!(AlertType::DbExceptions.category(), Category::Sidecar);
    assert_eq!(AlertType::OutageAlerts.category(), Category::Detector);
    assert_eq!(AlertType::BudgetAlerts.category(), Category::Transactional);
    assert_eq!(AlertType::LlmExceptions.default_level(), Level::High);
    assert_eq!(AlertType::LlmTooSlow.default_level(), Level::Low);
    assert_eq!(AlertType::OutageAlerts.default_level(), Level::Medium);
    assert_eq!(AlertType::RegionOutageAlerts.default_level(), Level::Medium);
    assert_eq!(
        AlertType::ModelDeprecationWarnings.default_level(),
        Level::Medium
    );
    assert_eq!(
        dedup_window(AlertType::LlmRequestsHanging),
        DedupWindow::PerOperation
    );
    assert!(Level::Low < Level::Medium && Level::Medium < Level::High);
}

#[test]
fn llm_exceptions_dedup_is_60s_per_deployment_and_class() {
    let key = |dep: &str, class: &str, at| {
        dedup_key(&AlertFacts::LlmException {
            org: org(1),
            team: team(2),
            deployment: dep.to_owned(),
            error_class: class.to_owned(),
            at,
        })
    };
    assert_eq!(
        dedup_window(AlertType::LlmExceptions),
        DedupWindow::Window(Duration::from_secs(60))
    );
    let base = key("dep-a", "rate_limited", t(0));
    assert_eq!(base, key("dep-a", "rate_limited", t(59)));
    assert_ne!(base, key("dep-a", "rate_limited", t(60)));
    assert_ne!(base, key("dep-b", "rate_limited", t(0)));
    assert_ne!(base, key("dep-a", "timeout", t(0)));
    let other_org = dedup_key(&AlertFacts::LlmException {
        org: org(3),
        team: team(2),
        deployment: "dep-a".to_owned(),
        error_class: "rate_limited".to_owned(),
        at: t(0),
    });
    assert_ne!(base, other_org);
    let other_team = dedup_key(&AlertFacts::LlmException {
        org: org(1),
        team: team(4),
        deployment: "dep-a".to_owned(),
        error_class: "rate_limited".to_owned(),
        at: t(0),
    });
    assert_ne!(base, other_team);
}

#[test]
fn budget_dedup_key_includes_the_limit_fingerprint_and_changes_when_limits_move() {
    let key = |threshold: &str, fp: &str| {
        dedup_key(&AlertFacts::Budget {
            scope: "team:1".to_owned(),
            period: "2026-11".to_owned(),
            threshold: threshold.to_owned(),
            limit_fingerprint: fp.to_owned(),
        })
    };
    assert_eq!(key("95", "abc"), key("95", "abc"));
    assert_ne!(key("95", "abc"), key("95", "abd"));
    assert_ne!(key("95", "abc"), key("100", "abc"));
}

#[test]
fn other_dedup_keys_are_scoped_by_their_rule() {
    let user = UserId::new(u(1));
    let spend = |period| {
        dedup_key(&AlertFacts::UserSpend {
            alert_type: AlertType::UserSpendThresholds,
            user,
            period,
        })
    };
    let day = UserSpendPeriod::Day(date(2026, 11, 6));
    assert_eq!(spend(day), spend(day));
    assert_ne!(spend(day), spend(UserSpendPeriod::Day(date(2026, 11, 7))));
    assert_ne!(spend(day), spend(UserSpendPeriod::Month(date(2026, 11, 1))));
    assert_ne!(
        spend(day),
        dedup_key(&AlertFacts::UserSpend {
            alert_type: AlertType::UserSpendThresholds,
            user: UserId::new(u(2)),
            period: day,
        })
    );

    let report = |name: &str, start| {
        dedup_key(&AlertFacts::Report {
            alert_type: AlertType::DailyReports,
            report: name.to_owned(),
            window_start: start,
        })
    };
    assert_eq!(report("failures", t(0)), report("failures", t(0)));
    assert_ne!(report("failures", t(0)), report("failures", t(43_200)));
    assert_ne!(report("failures", t(0)), report("latency", t(0)));

    let mcp = |sig: &str, kind: &str| {
        dedup_key(&AlertFacts::Mcp {
            alert_type: AlertType::McpPinnedToolsChanged,
            server: McpServerId::new(u(3)),
            kind: kind.to_owned(),
            signature: sig.to_owned(),
        })
    };
    assert_eq!(mcp("s1", "drift"), mcp("s1", "drift"));
    assert_ne!(mcp("s1", "drift"), mcp("s2", "drift"));
    assert_ne!(mcp("s1", "drift"), mcp("s1", "blocked"));

    let hang = |n| {
        dedup_key(&AlertFacts::Operation {
            operation: OperationId::new(u(n)),
        })
    };
    assert_eq!(hang(1), hang(1));
    assert_ne!(hang(1), hang(2));

    let event = |ty, n| {
        dedup_key(&AlertFacts::Event {
            alert_type: ty,
            event_id: EventId::new(u(n)),
        })
    };
    assert_ne!(
        event(AlertType::TeamUpdated, 1),
        event(AlertType::TeamDeleted, 1)
    );
    assert_ne!(
        event(AlertType::TeamUpdated, 1),
        event(AlertType::TeamUpdated, 2)
    );
}

#[test]
fn keyed_dedup_buckets_follow_the_type_window() {
    let key = |ty, secs| {
        dedup_key(&AlertFacts::Keyed {
            alert_type: ty,
            subject: "x".to_owned(),
            at: t(secs),
        })
    };
    assert_eq!(
        key(AlertType::OutageAlerts, 0),
        key(AlertType::OutageAlerts, 59)
    );
    assert_ne!(
        key(AlertType::OutageAlerts, 0),
        key(AlertType::OutageAlerts, 60)
    );
    assert_eq!(
        key(AlertType::JobFailed, 0),
        key(AlertType::JobFailed, 3599)
    );
    assert_ne!(
        key(AlertType::JobFailed, 0),
        key(AlertType::JobFailed, 3600)
    );
    assert_eq!(
        key(AlertType::FallbackReports, DAY_START),
        key(AlertType::FallbackReports, DAY_START + 86_399)
    );
    assert_ne!(
        key(AlertType::FallbackReports, DAY_START),
        key(AlertType::FallbackReports, DAY_START + 86_400)
    );
    assert_eq!(
        key(AlertType::BreakGlassUsed, 0),
        key(AlertType::BreakGlassUsed, 1_000_000)
    );
    assert_ne!(
        key(AlertType::JobFailed, 0),
        key(AlertType::BreakGlassUsed, 0)
    );
}

#[test]
fn outbox_dedup_window_follows_kind_and_metadata() {
    let days = |n: u64| Duration::from_secs(n * 86_400);
    let w = |kind, md| outbox_dedup_window(kind, &md);
    assert_eq!(
        w(EventKind::BudgetAlert, json!({"period_type": "day"})),
        days(1)
    );
    assert_eq!(
        w(EventKind::BudgetAlert, json!({"period_type": "month"})),
        days(32)
    );
    assert_eq!(
        w(EventKind::BudgetAlert, json!({"period_type": "week"})),
        days(8)
    );
    assert_eq!(w(EventKind::Mcp, json!({})), days(7));
    assert_eq!(
        w(EventKind::Ops, json!({"alert_type": "job_failed"})),
        Duration::from_secs(3600)
    );
    assert_eq!(
        w(EventKind::License, json!({"alert_type": "license_grace"})),
        days(1)
    );
    assert_eq!(
        w(
            EventKind::Identity,
            json!({"alert_type": "scim_change_guard_tripped"})
        ),
        Duration::from_secs(3600)
    );
    assert_eq!(
        w(EventKind::Alert, json!({"alert_type": "llm_exceptions"})),
        Duration::from_secs(60)
    );
    assert_eq!(
        w(EventKind::Ops, json!({"alert_type": "nonsense"})),
        Duration::ZERO
    );
    assert_eq!(
        w(EventKind::EndUserCapacity, json!({})),
        Duration::from_secs(3600)
    );
    assert_eq!(
        w(EventKind::FailedTrackingSpend, json!({})),
        Duration::from_secs(3600)
    );
    assert_eq!(w(EventKind::Usage, json!({})), Duration::ZERO);
}

#[test]
fn outage_tiers_at_5_and_10() {
    assert_eq!(outage_tier(0), None);
    assert_eq!(outage_tier(4), None);
    assert_eq!(outage_tier(5), Some(Tier::Minor));
    assert_eq!(outage_tier(9), Some(Tier::Minor));
    assert_eq!(outage_tier(10), Some(Tier::Major));
    assert_eq!(outage_tier(500), Some(Tier::Major));
}

#[test]
fn spend_anomaly_baseline_zero_and_multiplier_cases() {
    let (mult, min) = (dec("3.0"), dec("10"));
    assert!(spend_anomaly(dec("10"), Decimal::ZERO, mult, min));
    assert!(!spend_anomaly(dec("9.99"), Decimal::ZERO, mult, min));
    assert!(!spend_anomaly(dec("15"), dec("5"), mult, min));
    assert!(spend_anomaly(dec("15.01"), dec("5"), mult, min));
    assert!(!spend_anomaly(dec("8"), dec("1"), mult, min));
    assert!(spend_anomaly(dec("100"), dec("30"), mult, dec("10")));
    assert!(!spend_anomaly(dec("90"), dec("30"), mult, dec("10")));
}

#[test]
fn projected_limit_extrapolates_daily_average() {
    let start = date(2026, 11, 1);
    let at = |spend: &str, elapsed, period, limit: &str| {
        projected_limit_exceeded(start, dec(spend), elapsed, period, dec(limit))
    };
    assert_eq!(at("50", 5, 30, "100"), Some(date(2026, 11, 10)));
    assert_eq!(at("30", 4, 30, "100"), Some(date(2026, 11, 14)));
    assert_eq!(at("10", 5, 30, "100"), None);
    assert_eq!(at("30", 3, 30, "300"), None);
    assert_eq!(at("0", 5, 30, "100"), None);
    assert_eq!(at("100", 5, 30, "100"), None);
    assert_eq!(at("150", 5, 30, "100"), None);
    assert_eq!(at("50", 0, 30, "100"), None);
}

#[test]
fn hanging_and_slow_thresholds_are_strict() {
    let threshold = Duration::from_secs(300);
    assert!(!slow_request(threshold, threshold));
    assert!(slow_request(
        threshold + Duration::from_millis(1),
        threshold
    ));
    assert_eq!(hanging_cutoff(t(1000), threshold), t(700));
}

#[test]
fn deprecation_tiers_by_distance() {
    let today = date(2026, 11, 6);
    assert_eq!(
        deprecation_tier(today, date(2026, 11, 5)),
        Some(Level::High)
    );
    assert_eq!(deprecation_tier(today, today), Some(Level::High));
    assert_eq!(
        deprecation_tier(today, date(2026, 12, 6)),
        Some(Level::Medium)
    );
    assert_eq!(deprecation_tier(today, date(2026, 12, 7)), None);
}

#[test]
fn org_admin_cannot_route_platform_alerts() {
    let own = org(1);
    let typed = |ty, scope| route(AlertPattern::Type(ty), scope, Level::Low, 1);
    let admin = RouteActor::OrgAdmin(own);
    let own_scope = RouteScope::Org(own);
    for ty in [
        AlertType::BudgetAlerts,
        AlertType::TeamUpdated,
        AlertType::OutageAlerts,
    ] {
        assert_eq!(may_route(admin, &typed(ty, own_scope)), Ok(()), "{ty:?}");
    }
    for ty in [
        AlertType::DbExceptions,
        AlertType::JobFailed,
        AlertType::SpendReports,
    ] {
        assert_eq!(
            may_route(admin, &typed(ty, own_scope)),
            Err(RouteForbidden::PlatformAlert(ty))
        );
    }

    let wildcard = route(AlertPattern::Any, own_scope, Level::Low, 1);
    assert_eq!(
        may_route(admin, &wildcard),
        Err(RouteForbidden::WildcardNotAllowed)
    );

    let in_team = RouteScope::Team {
        org: own,
        team: team(5),
    };
    assert_eq!(
        may_route(admin, &typed(AlertType::BudgetAlerts, in_team)),
        Ok(())
    );
    let budget = |scope| typed(AlertType::BudgetAlerts, scope);
    for foreign in [
        RouteScope::Global,
        RouteScope::Org(org(2)),
        RouteScope::Team {
            org: org(2),
            team: team(5),
        },
    ] {
        assert_eq!(
            may_route(admin, &budget(foreign)),
            Err(RouteForbidden::ForeignScope)
        );
    }

    let platform = RouteActor::PlatformAdmin;
    let global = RouteScope::Global;
    assert_eq!(
        may_route(platform, &typed(AlertType::DbExceptions, global)),
        Ok(())
    );
    assert_eq!(
        may_route(platform, &route(AlertPattern::Any, global, Level::Low, 1)),
        Ok(())
    );
}

#[test]
fn dedup_key_parts_cannot_be_forged_with_separators() {
    let keyed = |subject: &str, at| {
        dedup_key(&AlertFacts::Keyed {
            alert_type: AlertType::JobFailed,
            subject: subject.to_owned(),
            at: t(at),
        })
    };
    assert_ne!(keyed("a:1", 0), keyed("a", 0));
    assert_eq!(keyed("a:1", 0), keyed("a:1", 0));

    let exception = |dep: &str, class: &str| {
        dedup_key(&AlertFacts::LlmException {
            org: org(1),
            team: team(2),
            deployment: dep.to_owned(),
            error_class: class.to_owned(),
            at: t(0),
        })
    };
    assert_ne!(exception("a:b", "c"), exception("a", "b:c"));
    assert_eq!(exception("a:b", "c"), exception("a:b", "c"));

    let budget = |scope: &str, period: &str| {
        dedup_key(&AlertFacts::Budget {
            scope: scope.to_owned(),
            period: period.to_owned(),
            threshold: "95".to_owned(),
            limit_fingerprint: "f".to_owned(),
        })
    };
    assert_ne!(budget("x:y", "z"), budget("x", "y:z"));

    let mcp = |kind: &str, sig: &str| {
        dedup_key(&AlertFacts::Mcp {
            alert_type: AlertType::McpPinnedToolsChanged,
            server: McpServerId::new(u(3)),
            kind: kind.to_owned(),
            signature: sig.to_owned(),
        })
    };
    assert_ne!(mcp("a:b", "c"), mcp("a", "b:c"));

    let report = |name: &str| {
        dedup_key(&AlertFacts::Report {
            alert_type: AlertType::DailyReports,
            report: name.to_owned(),
            window_start: t(0),
        })
    };
    assert_ne!(report("a:1"), report("a"));
}

#[test]
fn route_matching_honours_type_scope_level_and_filter() {
    let a = alert(
        AlertType::BudgetAlerts,
        Level::High,
        Some(org(1)),
        Some(team(7)),
    );
    let base = route(
        AlertPattern::Type(AlertType::BudgetAlerts),
        RouteScope::Global,
        Level::Low,
        1,
    );
    assert!(matches(&base, &a, &accept_all));
    let wildcard = route(AlertPattern::Any, RouteScope::Global, Level::Low, 1);
    assert!(matches(&wildcard, &a, &accept_all));
    let other_type = route(
        AlertPattern::Type(AlertType::JobFailed),
        RouteScope::Global,
        Level::Low,
        1,
    );
    assert!(!matches(&other_type, &a, &accept_all));

    let org_scope = |o| route(AlertPattern::Any, RouteScope::Org(o), Level::Low, 1);
    assert!(matches(&org_scope(org(1)), &a, &accept_all));
    assert!(!matches(&org_scope(org(2)), &a, &accept_all));
    let platform_alert = alert(AlertType::DbExceptions, Level::High, None, None);
    assert!(!matches(&org_scope(org(1)), &platform_alert, &accept_all));
    assert!(matches(&wildcard, &platform_alert, &accept_all));

    let team_scope = |o, tm| {
        route(
            AlertPattern::Any,
            RouteScope::Team { org: o, team: tm },
            Level::Low,
            1,
        )
    };
    assert!(matches(&team_scope(org(1), team(7)), &a, &accept_all));
    assert!(!matches(&team_scope(org(1), team(8)), &a, &accept_all));
    assert!(!matches(&team_scope(org(2), team(7)), &a, &accept_all));

    let min_high = route(AlertPattern::Any, RouteScope::Global, Level::High, 1);
    assert!(matches(&min_high, &a, &accept_all));
    let medium_alert = alert(AlertType::BudgetAlerts, Level::Medium, Some(org(1)), None);
    assert!(!matches(&min_high, &medium_alert, &accept_all));

    let disabled = AlertRoute {
        enabled: false,
        ..wildcard.clone()
    };
    assert!(!matches(&disabled, &a, &accept_all));

    let filtered = AlertRoute {
        filter: Some("alert.level == 'high'".to_owned()),
        ..wildcard.clone()
    };
    assert!(matches(&filtered, &a, &accept_all));
    assert!(!matches(&filtered, &a, &reject_all));
    assert!(matches(&wildcard, &a, &reject_all));
}

#[test]
fn two_routes_to_one_channel_deliver_once() {
    let a = alert(AlertType::BudgetAlerts, Level::High, Some(org(1)), None);
    let routes = [
        route(AlertPattern::Any, RouteScope::Global, Level::Low, 1),
        route(
            AlertPattern::Type(AlertType::BudgetAlerts),
            RouteScope::Org(org(1)),
            Level::Low,
            2,
        ),
        route(
            AlertPattern::Type(AlertType::BudgetAlerts),
            RouteScope::Org(org(1)),
            Level::High,
            1,
        ),
        route(
            AlertPattern::Type(AlertType::JobFailed),
            RouteScope::Global,
            Level::Low,
            3,
        ),
    ];
    assert_eq!(
        select(&routes, &a, &accept_all),
        vec![channel(1), channel(2)]
    );
    assert!(select(&[], &a, &accept_all).is_empty());
}

#[test]
fn digest_counts_and_spans_the_window() {
    let key = DigestKey {
        alert_type: AlertType::OutageAlerts,
        group_key: "dep-a".to_owned(),
    };
    let w = DigestWindow::open(key.clone(), "first".to_owned(), t(0));
    assert_eq!((w.count, w.started_at, w.last_at), (1, t(0), t(0)));
    let w = w.absorb(t(30)).absorb(t(10));
    assert_eq!(w.count, 3);
    assert_eq!(w.started_at, t(0));
    assert_eq!(w.last_at, t(30));
    assert_eq!(w.first_message, "first");
    assert_eq!(w.key, key);
    assert!(!w.due(Duration::from_secs(60), t(59)));
    assert!(w.due(Duration::from_secs(60), t(60)));
}

#[test]
fn token_bucket_refills_and_denies_bursts() {
    let cfg = TokenBucket {
        capacity: 3,
        refill_per_s: 1.0,
    };
    let mut s = BucketState::full(&cfg, t(0));
    for _ in 0..3 {
        let (next, ok) = take(&cfg, s, t(0));
        assert!(ok);
        s = next;
    }
    let (s, ok) = take(&cfg, s, t(0));
    assert!(!ok);
    let (s, ok) = take(&cfg, s, t(1));
    assert!(ok);
    let (s, ok) = take(&cfg, s, t(1));
    assert!(!ok);
    let (s, ok) = take(&cfg, s, t(0));
    assert!(!ok, "a clock that went backwards must not refill");
    let mut s = s;
    let mut granted = 0;
    for _ in 0..5 {
        let (next, ok) = take(&cfg, s, t(100));
        granted += u32::from(ok);
        s = next;
    }
    assert_eq!(granted, 3, "refill is capped at capacity");
}

#[test]
fn silence_matches_type_scope_and_expiry() {
    let a = alert(
        AlertType::BudgetAlerts,
        Level::High,
        Some(org(1)),
        Some(team(7)),
    );
    let silence = Silence {
        pattern: AlertPattern::Type(AlertType::BudgetAlerts),
        scope: RouteScope::Org(org(1)),
        filter: None,
        starts_at: t(100),
        ends_at: t(200),
    };
    let check = |s: &Silence, alert: &Alert, now, f: &dyn Fn(&str, &Alert) -> bool| {
        silenced(std::slice::from_ref(s), alert, t(now), f)
    };
    assert!(check(&silence, &a, 100, &accept_all));
    assert!(check(&silence, &a, 199, &accept_all));
    assert!(!check(&silence, &a, 99, &accept_all));
    assert!(!check(&silence, &a, 200, &accept_all));
    let other_org = alert(AlertType::BudgetAlerts, Level::High, Some(org(2)), None);
    assert!(!check(&silence, &other_org, 150, &accept_all));
    let other_type = alert(AlertType::JobFailed, Level::High, Some(org(1)), None);
    assert!(!check(&silence, &other_type, 150, &accept_all));
    let global_any = Silence {
        pattern: AlertPattern::Any,
        scope: RouteScope::Global,
        ..silence.clone()
    };
    assert!(check(&global_any, &other_type, 150, &accept_all));
    let filtered = Silence {
        filter: Some("x".to_owned()),
        ..silence.clone()
    };
    assert!(check(&filtered, &a, 150, &accept_all));
    assert!(!check(&filtered, &a, 150, &reject_all));
    assert!(!silenced(&[], &a, t(150), &accept_all));
}
