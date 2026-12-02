//! Budget windows of provider budget routing (design §8.24.8).

use std::str::FromStr;

use jiff::Timestamp;
use litellm_domain::router::budget_window::{
    BudgetPeriod, PeriodError, RoutingBudget, exceeded, window_start,
};
use rust_decimal::Decimal;

fn at(text: &str) -> Timestamp {
    text.parse().unwrap()
}

fn start(period: &str, now: &str) -> Timestamp {
    window_start(&BudgetPeriod::from_str(period).unwrap(), at(now)).unwrap()
}

#[test]
fn rolling_window_is_calendar_aware_and_resets_at_expiry() {
    // A day window starts at midnight UTC and the next window starts at the next midnight.
    assert_eq!(
        start("1d", "2026-03-10T15:30:00Z"),
        at("2026-03-10T00:00:00Z")
    );
    assert_eq!(
        start("1d", "2026-03-10T23:59:59Z"),
        at("2026-03-10T00:00:00Z")
    );
    assert_eq!(
        start("1d", "2026-03-11T00:00:00Z"),
        at("2026-03-11T00:00:00Z")
    );
    // An hour, a minute and a second window align to their own unit.
    assert_eq!(
        start("1h", "2026-03-10T15:30:00Z"),
        at("2026-03-10T15:00:00Z")
    );
    assert_eq!(
        start("5m", "2026-03-10T15:33:10Z"),
        at("2026-03-10T15:30:00Z")
    );
    assert_eq!(
        start("30s", "2026-03-10T15:33:10Z"),
        at("2026-03-10T15:33:00Z")
    );
    // A month window follows the calendar, whatever the month's length.
    assert_eq!(
        start("1mo", "2026-02-28T23:59:59Z"),
        at("2026-02-01T00:00:00Z")
    );
    assert_eq!(
        start("1mo", "2026-03-01T00:00:00Z"),
        at("2026-03-01T00:00:00Z")
    );
    assert_eq!(
        start("1mo", "2026-12-31T12:00:00Z"),
        at("2026-12-01T00:00:00Z")
    );
    // `3mo` windows begin in January, April, July and October counted from 1970.
    assert_eq!(
        start("3mo", "2026-05-20T00:00:00Z"),
        at("2026-04-01T00:00:00Z")
    );
}

#[test]
fn none_limit_means_unlimited_not_dropped() {
    assert!(!exceeded(Decimal::new(1_000_000, 0), None));
    assert!(!exceeded(Decimal::ZERO, None));
}

#[test]
fn a_limit_is_reached_at_the_limit_and_not_below() {
    let limit = Some(Decimal::new(10, 0));
    assert!(!exceeded(Decimal::new(999, 2), limit));
    assert!(exceeded(Decimal::new(10, 0), limit));
    assert!(exceeded(Decimal::new(11, 0), limit));
}

#[test]
fn periods_parse_and_print_in_the_stored_form() {
    for text in ["1s", "15m", "2h", "30d", "1mo", "12mo"] {
        assert_eq!(BudgetPeriod::from_str(text).unwrap().to_string(), text);
    }
    for text in [
        "",
        "0d",
        "d",
        "1w",
        "-1d",
        "1.5h",
        "1 d",
        "mo",
        "99999999999d",
    ] {
        assert_eq!(
            BudgetPeriod::from_str(text),
            Err(PeriodError::Invalid),
            "{text:?}"
        );
    }
}

#[test]
fn a_deployment_budget_must_be_positive() {
    let budget = |amount: i64| RoutingBudget {
        max_budget: Decimal::new(amount, 0),
        period: BudgetPeriod::from_str("1d").unwrap(),
    };
    assert!(budget(1).is_valid());
    assert!(!budget(0).is_valid());
    assert!(!budget(-5).is_valid());
}

#[test]
fn only_a_tag_policy_may_carry_a_routing_budget_and_it_must_be_positive() {
    use litellm_domain::limits::{LimitPolicy, LimitPolicyError};
    let policy = |amount: i64| LimitPolicy {
        routing_budget: Some(RoutingBudget {
            max_budget: Decimal::new(amount, 0),
            period: BudgetPeriod::from_str("1mo").unwrap(),
        }),
        ..LimitPolicy::default()
    };
    assert_eq!(policy(5).validate_for_tag(), Ok(()));
    assert_eq!(
        policy(0).validate_for_tag(),
        Err(LimitPolicyError::RoutingBudget)
    );
    assert_eq!(
        policy(5).validate(),
        Err(LimitPolicyError::RoutingBudgetNotForThisScope)
    );
    // Unset, nothing changes: the policy serializes as before.
    let plain = serde_json::to_value(LimitPolicy::default()).unwrap();
    assert!(plain.get("routing_budget").is_none());
}
