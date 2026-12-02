//! Subscription accounts (design §8.23.20): the billing periods of a date range, the fixed cost
//! computed from them, and the rules an account's fields must satisfy.

use jiff::civil::{Date, date};
use litellm_domain::platform::subscription::{
    AccountFields, BillingPeriod, billing_periods, fixed_cost, validate,
};
use rust_decimal::Decimal;

fn starts(anchor: Date, from: Date, to: Date) -> Vec<Date> {
    billing_periods(anchor, from, to)
        .into_iter()
        .map(|period| period.start)
        .collect()
}

fn fields() -> AccountFields {
    AccountFields {
        name: "team plan".to_owned(),
        provider: "chatgpt".to_owned(),
        account_id: "acct-1".to_owned(),
        label: Some("Pro".to_owned()),
        monthly_fee: Decimal::new(2000, 2),
        currency: "USD".to_owned(),
        billing_period_start: date(2026, 1, 15),
    }
}

#[test]
fn a_period_counts_when_it_starts_inside_the_range_whatever_day_the_range_begins() {
    let anchor = date(2026, 1, 15);
    assert_eq!(
        starts(anchor, date(2026, 2, 10), date(2026, 3, 20)),
        vec![date(2026, 2, 15), date(2026, 3, 15)]
    );
    assert_eq!(
        starts(anchor, date(2026, 2, 15), date(2026, 2, 15)),
        vec![date(2026, 2, 15)]
    );
    assert!(starts(anchor, date(2026, 2, 16), date(2026, 3, 14)).is_empty());
}

#[test]
fn a_thirty_first_anchor_falls_back_to_the_last_day_of_a_shorter_month() {
    let anchor = date(2026, 1, 31);
    assert_eq!(
        starts(anchor, date(2026, 2, 1), date(2026, 4, 30)),
        vec![date(2026, 2, 28), date(2026, 3, 31), date(2026, 4, 30)]
    );
    let periods = billing_periods(anchor, date(2026, 2, 1), date(2026, 2, 28));
    assert_eq!(
        periods,
        vec![BillingPeriod {
            start: date(2026, 2, 28),
            end: date(2026, 3, 30),
        }]
    );
}

#[test]
fn nothing_is_charged_before_the_anchor_or_for_a_reversed_range() {
    let anchor = date(2026, 6, 10);
    assert!(starts(anchor, date(2026, 1, 1), date(2026, 6, 9)).is_empty());
    assert_eq!(
        starts(anchor, date(2026, 1, 1), date(2026, 6, 10)),
        vec![date(2026, 6, 10)]
    );
    assert!(starts(anchor, date(2026, 8, 1), date(2026, 7, 1)).is_empty());
}

#[test]
fn the_fixed_cost_is_the_fee_once_per_period() {
    let fee = Decimal::new(2000, 2);
    assert_eq!(fixed_cost(fee, 0), Decimal::ZERO);
    assert_eq!(fixed_cost(fee, 2), Decimal::new(4000, 2));
    assert_eq!(fixed_cost(Decimal::MAX, 2), Decimal::MAX);
}

#[test]
fn every_broken_rule_is_reported_with_its_field() {
    assert!(validate(&fields()).is_ok());
    let mut broken = fields();
    broken.name = " ".to_owned();
    broken.provider = "openai".to_owned();
    broken.account_id = String::new();
    broken.label = Some(String::new());
    broken.monthly_fee = Decimal::new(-1, 0);
    broken.currency = "usd".to_owned();
    let issues = validate(&broken).unwrap_err();
    let paths: Vec<&str> = issues.iter().map(|issue| issue.path).collect();
    assert_eq!(
        paths,
        [
            "name",
            "provider",
            "account_id",
            "label",
            "monthly_fee",
            "currency"
        ]
    );
}

#[test]
fn a_fee_beyond_any_real_fee_is_refused() {
    let mut huge = fields();
    huge.monthly_fee = Decimal::new(1_000_000_000_001, 0);
    let issues = validate(&huge).unwrap_err();
    assert_eq!(issues.len(), 1);
    assert_eq!(issues[0].path, "monthly_fee");
    let mut free = fields();
    free.monthly_fee = Decimal::ZERO;
    assert!(validate(&free).is_ok());
}
