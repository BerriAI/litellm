use std::collections::BTreeMap;

use jiff::Timestamp;
use litellm_domain::cost::apply::{CostBreakdown, CostLine, apply};
use litellm_domain::cost::bound::price_upper_bound;
use litellm_domain::cost::free_quota::{discount, freed_units, group_key, period_start};
use litellm_domain::cost::meter::Meter;
use litellm_domain::cost::price::{FreePeriod, FreeRequests};
use litellm_domain::money::{Money, Quantity, UnitPrice};
use litellm_domain::usage::{SearchTier, ServerToolKind, Usage};
use serde_json::Value;

use super::cost_apply::{AT_PEAK, ctx, dec, entry, entry_with};

const QUOTA_MODEL: &str = "gemini-3-pro-image";
const SEARCH: Meter = Meter::WebSearch(SearchTier::Medium);

fn at(text: &str) -> Timestamp {
    text.parse().unwrap()
}

#[test]
fn freed_units_matches_the_documented_formula() {
    // (allowance, units, total_after, freed): max(0, min(units, allowance - (total_after - units)))
    let table = [
        (10, 3, 3, 3),
        (10, 3, 10, 3),
        (10, 3, 11, 2),
        (10, 3, 13, 0),
        (10, 3, 40, 0),
        (0, 3, 3, 0),
        (10, 0, 5, 0),
        (10, 4, 4, 4),
        (u64::MAX, 5, 5, 5),
    ];
    for (allowance, units, total_after, freed) in table {
        assert_eq!(
            freed_units(allowance, units, total_after),
            freed,
            "allowance {allowance}, units {units}, total after {total_after}"
        );
    }
}

#[test]
fn period_start_is_utc_day_and_month_start() {
    let moment = at("2026-11-09T23:59:59.5Z");
    assert_eq!(
        period_start(FreePeriod::Day, moment).unwrap(),
        at("2026-11-09T00:00:00Z")
    );
    assert_eq!(
        period_start(FreePeriod::Month, moment).unwrap(),
        at("2026-11-01T00:00:00Z")
    );
    assert_eq!(
        period_start(FreePeriod::Month, at("2026-12-01T00:00:00Z")).unwrap(),
        at("2026-12-01T00:00:00Z")
    );
}

#[test]
fn group_key_falls_back_to_the_model_id_when_shared_group_is_absent() {
    let shared = FreeRequests {
        count: 1,
        period: FreePeriod::Day,
        shared_group: Some("grounding".to_owned()),
    };
    let own = FreeRequests {
        shared_group: None,
        ..shared.clone()
    };
    assert_eq!(group_key(&shared, "model-a"), "grounding");
    assert_eq!(group_key(&own, "model-a"), "model-a");
}

fn priced(calls: u64) -> CostBreakdown {
    let unit_price = UnitPrice::new(dec("0.035")).unwrap();
    let quantity = Quantity::from_u64(calls);
    let amount = unit_price.times(quantity).unwrap();
    let other = Money::new(dec("0.5"));
    CostBreakdown {
        total: amount.checked_add(other).unwrap(),
        lines: vec![
            CostLine {
                meter: SEARCH,
                quantity,
                unit_price,
                amount,
            },
            CostLine {
                meter: Meter::TEXT_INPUT,
                quantity: Quantity::from_u64(1),
                unit_price: UnitPrice::new(dec("0.5")).unwrap(),
                amount: other,
            },
        ],
        ..cost_shell()
    }
}

fn cost_shell() -> CostBreakdown {
    let priced = apply(
        &entry(QUOTA_MODEL).prices,
        &entry(QUOTA_MODEL).adjustments,
        &Usage::default(),
        &ctx(AT_PEAK),
    )
    .unwrap();
    CostBreakdown {
        lines: Vec::new(),
        ..priced
    }
}

#[test]
fn discount_reduces_quantity_amount_and_total_consistently() {
    let discounted = discount(priced(10), 4, &SEARCH).unwrap();
    let search = &discounted.lines[0];
    assert_eq!(search.quantity.value(), dec("6"));
    assert_eq!(search.amount.amount(), dec("0.21"));
    assert_eq!(discounted.lines[1].amount.amount(), dec("0.5"));
    assert_eq!(discounted.total.amount(), dec("0.71"));
    let all_free = discount(priced(3), 9, &SEARCH).unwrap();
    assert_eq!(all_free.lines[0].quantity.value(), dec("0"));
    assert_eq!(all_free.total.amount(), dec("0.5"));
    let untouched = discount(priced(3), 0, &SEARCH).unwrap();
    assert_eq!(untouched, priced(3));
}

#[test]
fn free_quota_does_not_change_the_upper_bound() {
    let usage = Usage {
        input_uncached: 1000,
        server_tool_calls: BTreeMap::from([(
            ServerToolKind::WebSearch {
                tier: SearchTier::Medium,
            },
            5,
        )]),
        ..Usage::estimated()
    };
    let with_quota = entry(QUOTA_MODEL);
    assert!(with_quota.prices.free_requests().is_some());
    let without_quota = entry_with(QUOTA_MODEL, "search_free_requests", Value::Null);
    assert!(without_quota.prices.free_requests().is_none());
    let bound = |lowered: &litellm_domain::cost::lower::LoweredEntry| {
        price_upper_bound(&lowered.prices, &lowered.adjustments, &usage, &ctx(AT_PEAK))
            .unwrap()
            .amount
    };
    assert_eq!(bound(&with_quota), bound(&without_quota));
}
