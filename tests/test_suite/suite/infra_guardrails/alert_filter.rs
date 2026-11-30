use litellm_domain::alerting::{Alert, AlertType, Level};
use litellm_domain::ids::{OrgId, TeamId};
use litellm_infra_guardrails_local::cel::CelAlertFilter;
use litellm_ports::alerting::{AlertFilter, FilterRejection};
use ulid::Ulid;

fn alert(alert_type: AlertType, level: Level, org: Option<OrgId>, team: Option<TeamId>) -> Alert {
    Alert {
        alert_type,
        level,
        org,
        team,
    }
}

fn budget_high() -> Alert {
    alert(AlertType::BudgetAlerts, Level::High, None, None)
}

#[test]
fn a_filter_decides_on_the_type_level_organization_and_team_of_the_alert() {
    let f = CelAlertFilter::new();
    let org = OrgId::new(Ulid::new());
    let team = TeamId::new(Ulid::new());
    let a = alert(AlertType::BudgetAlerts, Level::High, Some(org), Some(team));
    for (source, expected) in [
        (r#"alert_type == "budget_alerts""#, true),
        (r#"alert_type != "budget_alerts""#, false),
        (
            r#"level == "high" && alert_type.startsWith("budget")"#,
            true,
        ),
        (r#"level == "low" || alert_type.endsWith("alerts")"#, true),
        (r#"!(level == "high")"#, false),
        (r#"level in ["medium", "high"]"#, true),
        (r#"level in ["low", "medium"]"#, false),
        (r#"alert_type.contains("get_al")"#, true),
        (&format!(r#"org == "{org}""#), true),
        (&format!(r#"team == "{team}" && org != "other""#), true),
        (r#"org == "someone else""#, false),
        ("true", true),
        ("false", false),
    ] {
        assert_eq!(f.check(source), Ok(()), "{source}");
        assert_eq!(f.passes(source, &a), expected, "{source}");
    }
    let platform = alert(AlertType::JobFailed, Level::Low, None, None);
    assert!(f.passes(r#"org == "" && level == "low""#, &platform));
    assert!(!f.passes(r#"alert_type == "budget_alerts""#, &platform));
}

#[test]
fn a_source_outside_the_filter_language_is_refused_when_saved_and_never_passes() {
    let f = CelAlertFilter::new();
    let long = format!(r#"alert_type == "{}""#, "a".repeat(600));
    let wide = (0..22)
        .map(|_| r#"level == "a""#.to_owned())
        .collect::<Vec<_>>()
        .join(" || ");
    for (source, rejection) in [
        ("alert_type ==", FilterRejection::Parse),
        ("1 + 1 == 2", FilterRejection::Unsupported),
        ("size(alert_type) > 3", FilterRejection::Unsupported),
        (r#"alert_type.matches("a.*")"#, FilterRejection::Unsupported),
        (r#"re.match("a", alert_type)"#, FilterRejection::Unsupported),
        (
            r#"alert_type.startsWith(level)"#,
            FilterRejection::Unsupported,
        ),
        ("[1, 2].exists(x, x > 1)", FilterRejection::Unsupported),
        ("{'a': 1}.a == 1", FilterRejection::Unsupported),
        (r#"input == "x""#, FilterRejection::UnknownVariable),
        (r#"alert_type in [level]"#, FilterRejection::Unsupported),
        (long.as_str(), FilterRejection::TooLong(512)),
        (wide.as_str(), FilterRejection::TooLarge(64)),
    ] {
        assert_eq!(f.check(source), Err(rejection), "{source}");
        assert!(!f.passes(source, &budget_high()), "{source}");
    }
}

#[test]
fn a_filter_that_does_not_give_a_boolean_never_passes() {
    let f = CelAlertFilter::new();
    assert_eq!(f.check("alert_type"), Ok(()));
    assert!(!f.passes("alert_type", &budget_high()));
}
