use std::collections::BTreeSet;

use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::apply::apply;
use litellm_domain::cost::backfill::{
    CostAdjustments, OverrideError, ParsedOverrides, adjustment, explicit_cache,
    parse_model_prices, parse_org_prices,
};
use litellm_domain::cost::lower::{PriceError, lower_entry};
use litellm_domain::cost::meter::{CacheReadMode, Meter, OutputUnit, TokenKind};
use litellm_domain::cost::price::Markup;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    CatalogVersionId, DeploymentId, McpServerId, McpToolId, ModelGroupId, OrgId,
};
use litellm_domain::money::Money;
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use ulid::Ulid;

const TEXT_IN: Meter = Meter::TEXT_INPUT;
const TEXT_OUT: Meter = Meter::Output(OutputUnit::Token(TokenKind::Text));

fn money(text: &str) -> Money {
    Money::new(Decimal::from_str_exact(text).unwrap())
}

fn both_priced() -> Value {
    json!({"mode": "chat", "input_cost_per_token": 0.000002, "output_cost_per_token": 0.000004})
}

fn input_priced() -> Value {
    json!({"mode": "chat", "input_cost_per_token": 0.000002})
}

fn parsed(models: Value) -> ParsedOverrides {
    parse_model_prices(&json!({ "model_price_overrides": models })).unwrap()
}

fn entry(fields: Value) -> litellm_domain::cost::lower::LoweredEntry {
    lower_entry(fields.as_object().unwrap()).unwrap()
}

fn ctx() -> PricingContext {
    PricingContext {
        at: "2026-11-02T02:00:00Z".parse().unwrap(),
        explicit_cache: false,
        price_version: PriceVersion {
            catalog: CatalogVersionId::new(Ulid::from_parts(1, 9)),
            overrides: OverridesRevision(3),
        },
    }
}

fn llm_call() -> UsageDetail {
    UsageDetail::Llm {
        requested_group: ModelGroupId::new(Ulid::from_parts(1, 1)),
        served_group: ModelGroupId::new(Ulid::from_parts(1, 1)),
        deployment: DeploymentId::new(Ulid::from_parts(1, 2)),
        provider: "openai".to_owned(),
        captured_model: None,
        usage: Usage {
            input_uncached: 1_000,
            output_text: 100,
            requests: 1,
            ..Usage::default()
        },
        cache_hit: false,
    }
}

fn meters(of: &[Meter]) -> BTreeSet<Meter> {
    of.iter().cloned().collect()
}

#[test]
fn content_without_overrides_prices_no_model() {
    for content in [json!({}), json!({"unrelated": 1})] {
        let parsed = parse_model_prices(&content).unwrap();
        assert!(parsed.prices.is_empty());
        assert_eq!(parsed.prices.len(), 0);
        assert!(parsed.rejected.is_empty());
    }
}

#[test]
fn content_of_the_wrong_shape_is_refused() {
    for content in [
        json!([]),
        json!("overrides"),
        json!(null),
        json!({"model_price_overrides": []}),
        json!({"model_price_overrides": null}),
        json!({"model_price_overrides": 3}),
    ] {
        assert_eq!(
            parse_model_prices(&content),
            Err(OverrideError::Shape),
            "{content}"
        );
    }
}

#[test]
fn unusable_entries_are_rejected_by_model_and_the_rest_still_price() {
    let parsed = parsed(json!({
        "good": both_priced(),
        "negative": {"mode": "chat", "input_cost_per_token": -0.1},
        "scalar": 5,
        "text": {"mode": "chat", "input_cost_per_token": "abc"},
    }));
    assert_eq!(parsed.prices.len(), 1);
    assert!(!parsed.prices.is_empty());
    assert!(parsed.prices.lookup("openai", "good").is_some());
    let rejected: Vec<&str> = parsed.rejected.keys().map(String::as_str).collect();
    assert_eq!(rejected, ["negative", "scalar", "text"]);
    assert_eq!(
        parsed.rejected["scalar"],
        PriceError::InvalidShape {
            field: "scalar".to_owned()
        }
    );
    assert!(matches!(
        parsed.rejected["negative"],
        PriceError::NegativePrice { .. }
    ));
    for model in ["negative", "scalar", "text"] {
        assert!(parsed.prices.lookup("openai", model).is_none(), "{model}");
    }
}

#[test]
fn lookup_prefers_the_model_name_then_the_provider_prefixed_name() {
    let parsed = parsed(json!({
        "shared": input_priced(),
        "openai/shared": both_priced(),
        "openai/scoped": both_priced(),
    }));
    let prices = &parsed.prices;
    let own = prices.lookup("azure", "shared").unwrap();
    assert_eq!(prices.lookup("openai", "shared"), Some(own));
    assert_ne!(Some(own), prices.lookup("openai", "scoped"));

    assert!(prices.lookup("openai", "scoped").is_some());
    assert!(prices.lookup("azure", "scoped").is_none());
    assert!(prices.lookup("openai", "unlisted").is_none());
}

#[test]
fn explicit_cache_is_restored_from_the_unpriced_meters() {
    let explicit = Meter::CacheRead {
        kind: TokenKind::Text,
        mode: CacheReadMode::Explicit,
    };
    let implicit = Meter::CacheRead {
        kind: TokenKind::Text,
        mode: CacheReadMode::Implicit,
    };
    let image_explicit = Meter::CacheRead {
        kind: TokenKind::Image,
        mode: CacheReadMode::Explicit,
    };
    assert!(explicit_cache(&meters(&[TEXT_IN, explicit])));
    assert!(!explicit_cache(&meters(&[
        implicit,
        TEXT_IN,
        image_explicit
    ])));
    assert!(!explicit_cache(&BTreeSet::new()));
}

#[test]
fn adjustment_prices_only_the_meters_the_call_could_not_price() {
    let both = entry(both_priced());
    let only_output = adjustment(&llm_call(), &meters(&[TEXT_OUT]), &both, &ctx()).unwrap();
    assert_eq!(only_output.total, money("0.0004"));
    assert_eq!(only_output.lines.len(), 1);
    assert_eq!(only_output.lines[0].meter, TEXT_OUT);
    assert!(only_output.price_missing.is_empty());
    assert_eq!(only_output.price_version, ctx().price_version);

    let everything = adjustment(&llm_call(), &meters(&[TEXT_IN, TEXT_OUT]), &both, &ctx()).unwrap();
    assert_eq!(everything.total, money("0.0024"));
    assert_eq!(everything.lines.len(), 2);

    let nothing_missing = adjustment(&llm_call(), &BTreeSet::new(), &both, &ctx()).unwrap();
    assert_eq!(nothing_missing.total, Money::ZERO);
    assert!(nothing_missing.lines.is_empty());
}

#[test]
fn adjustment_keeps_a_meter_the_override_still_does_not_price_as_missing() {
    let input_only = entry(input_priced());
    let result = adjustment(
        &llm_call(),
        &meters(&[TEXT_IN, TEXT_OUT]),
        &input_only,
        &ctx(),
    )
    .unwrap();
    assert_eq!(result.total, money("0.002"));
    assert_eq!(result.price_missing, meters(&[TEXT_OUT]));
}

#[test]
fn adjustment_of_a_detail_without_metered_usage_adds_nothing() {
    let tool = UsageDetail::Tool {
        mcp_server: McpServerId::new(Ulid::from_parts(1, 3)),
        tool: McpToolId::new(Ulid::from_parts(1, 4)),
        calls: 2,
    };
    let result = adjustment(&tool, &meters(&[TEXT_IN]), &entry(both_priced()), &ctx()).unwrap();
    assert_eq!(result.total, Money::ZERO);
    assert!(result.lines.is_empty());
    assert!(result.price_missing.is_empty());
    assert_eq!(result.price_version, ctx().price_version);
}

fn adjustment_row(
    id: &str,
    target: Value,
    margin: &str,
    discount: &str,
    from: &str,
    to: Option<&str>,
) -> Value {
    let mut row = json!({
        "id": id,
        "margin": margin,
        "discount": discount,
        "effective_from": from,
        "effective_to": to,
    });
    for (key, value) in target.as_object().unwrap() {
        row[key] = value.clone();
    }
    row
}

fn adjustments_of(rows: Vec<Value>) -> CostAdjustments {
    CostAdjustments::parse(&json!({ "cost_adjustments": rows })).unwrap()
}

fn group() -> ModelGroupId {
    ModelGroupId::new(Ulid::from_parts(1, 1))
}

#[test]
fn a_margin_and_a_discount_scale_every_billed_rate() {
    let lowered = entry(both_priced());
    let usage = match llm_call() {
        UsageDetail::Llm { usage, .. } => usage,
        _ => panic!(),
    };
    let base = apply(&lowered.prices, &lowered.adjustments, &usage, &ctx()).unwrap();
    assert_eq!(base.total, money("0.0024"));
    for (margin, discount, expected) in [
        ("0.25", "0", "0.003"),
        ("0", "0.5", "0.0012"),
        ("0.5", "0.2", "0.00288"),
        ("0", "0", "0.0024"),
    ] {
        let adjusted = lowered.adjustments.clone().with_markup(Markup {
            id: "a".to_owned(),
            margin: margin.parse().unwrap(),
            discount: discount.parse().unwrap(),
        });
        let priced = apply(&lowered.prices, &adjusted, &usage, &ctx()).unwrap();
        assert_eq!(
            priced.total,
            money(expected),
            "margin {margin} discount {discount}"
        );
        assert!(priced.is_complete());
        for (line, plain) in priced.lines.iter().zip(&base.lines) {
            assert_eq!(line.quantity, plain.quantity);
            assert_eq!(line.amount, line.unit_price.times(line.quantity).unwrap());
        }
    }
}

#[test]
fn an_adjustment_applies_inside_its_interval_to_its_target_and_the_group_wins() {
    let provider = json!({"provider": "openai"});
    let by_group = json!({"model_group_id": group().to_string()});
    let rows = adjustments_of(vec![
        adjustment_row(
            "p",
            provider,
            "0.1",
            "0",
            "2026-01-01T00:00:00Z",
            Some("2026-06-01T00:00:00Z"),
        ),
        adjustment_row("g", by_group, "1", "0", "2026-03-01T00:00:00Z", None),
    ]);
    let at = |text: &str| -> jiff::Timestamp { text.parse().unwrap() };
    let id = |found: Option<Markup>| found.map(|markup| markup.id);
    // Before either starts, and for a provider the rows do not name.
    assert_eq!(
        id(rows.resolve("openai", Some(group()), at("2025-12-31T23:59:59Z"))),
        None
    );
    assert_eq!(
        id(rows.resolve("anthropic", None, at("2026-02-01T00:00:00Z"))),
        None
    );
    // The provider's row alone, from its start.
    assert_eq!(
        id(rows.resolve("openai", Some(group()), at("2026-01-01T00:00:00Z"))).as_deref(),
        Some("p")
    );
    assert_eq!(
        id(rows.resolve("openai", None, at("2026-04-01T00:00:00Z"))).as_deref(),
        Some("p")
    );
    // The group's row wins over the provider's while both are in force; rows never stack.
    let both = rows
        .resolve("openai", Some(group()), at("2026-04-01T00:00:00Z"))
        .unwrap();
    assert_eq!((both.id.as_str(), both.margin), ("g", Decimal::ONE));
    // The end is exclusive: at the provider row's end only the group's row is left.
    assert_eq!(
        id(rows.resolve("openai", None, at("2026-06-01T00:00:00Z"))),
        None
    );
    assert_eq!(
        id(rows.resolve("anthropic", Some(group()), at("2026-06-01T00:00:00Z"))).as_deref(),
        Some("g")
    );
}

#[test]
fn an_unreadable_adjustment_row_adjusts_nothing_and_is_reported() {
    let provider = json!({"provider": "openai"});
    let good = adjustment_row(
        "ok",
        provider.clone(),
        "0.1",
        "0",
        "2026-01-01T00:00:00Z",
        None,
    );
    let rows = adjustments_of(vec![
        good,
        adjustment_row(
            "negative",
            provider.clone(),
            "-0.1",
            "0",
            "2026-01-01T00:00:00Z",
            None,
        ),
        adjustment_row(
            "full-discount",
            provider.clone(),
            "0",
            "1",
            "2026-01-01T00:00:00Z",
            None,
        ),
        adjustment_row(
            "no-target",
            json!({}),
            "0",
            "0",
            "2026-01-01T00:00:00Z",
            None,
        ),
        adjustment_row("bad-time", provider, "0", "0", "yesterday", None),
    ]);
    let rejected: Vec<&str> = rows.rejected.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(
        rejected,
        ["negative", "full-discount", "no-target", "bad-time"]
    );
    assert!(!rows.is_empty());
    assert!(CostAdjustments::parse(&json!({})).unwrap().is_empty());
    assert_eq!(
        CostAdjustments::parse(&json!({"cost_adjustments": {}})).unwrap_err(),
        OverrideError::Shape
    );
}

#[test]
fn organization_prices_are_read_per_organization_and_malformed_ones_refused_whole() {
    let org_a = OrgId::new(Ulid::from_parts(5, 1));
    let org_b = OrgId::new(Ulid::from_parts(5, 2));
    let content = json!({
        "model_price_overrides": {"gpt-4o": both_priced()},
        "org_price_overrides": {
            org_a.to_string(): {"gpt-4o": input_priced()},
            org_b.to_string(): {"private-model": both_priced(), "broken": {"input_cost_per_token": "x"}},
        },
    });
    let held = parse_org_prices(&content).unwrap();
    assert_eq!(held.len(), 2);
    assert!(held[&org_a].prices.lookup("openai", "gpt-4o").is_some());
    assert!(
        held[&org_a]
            .prices
            .lookup("openai", "private-model")
            .is_none()
    );
    assert!(
        held[&org_b]
            .prices
            .lookup("openai", "private-model")
            .is_some()
    );
    assert!(held[&org_b].rejected.contains_key("broken"));
    // The gateway-wide entries are not an organization's.
    assert!(
        parse_model_prices(&content)
            .unwrap()
            .prices
            .lookup("openai", "private-model")
            .is_none()
    );
    assert!(parse_org_prices(&json!({})).unwrap().is_empty());
    for malformed in [
        json!({"org_price_overrides": []}),
        json!({"org_price_overrides": {"not-an-org": {}}}),
        json!({"org_price_overrides": {org_a.to_string(): []}}),
    ] {
        assert_eq!(
            parse_org_prices(&malformed).unwrap_err(),
            OverrideError::Shape
        );
    }
}

#[test]
fn adjustment_and_organization_content_that_is_not_an_object_is_refused() {
    for content in [json!([]), json!("adjustments"), json!(null), json!(3)] {
        assert_eq!(
            CostAdjustments::parse(&content).unwrap_err(),
            OverrideError::Shape,
            "{content}"
        );
        assert_eq!(
            parse_org_prices(&content).unwrap_err(),
            OverrideError::Shape,
            "{content}"
        );
    }
}

#[test]
fn each_unreadable_part_of_an_adjustment_row_is_named_in_its_rejection() {
    let valid = || {
        json!({
            "id": "row",
            "provider": "openai",
            "margin": "0.1",
            "discount": "0",
            "effective_from": "2026-01-01T00:00:00Z",
        })
    };
    let with = |key: &str, value: Value| {
        let mut row = valid();
        row[key] = value;
        row
    };
    let without = |key: &str| {
        let mut row = valid();
        row.as_object_mut().unwrap().remove(key);
        row
    };
    let mut both_targets = valid();
    both_targets["model_group_id"] = json!(group().to_string());
    let cases = [
        (without("margin"), "row", "`margin` is missing"),
        (
            with("discount", json!("half")),
            "row",
            "`discount` is not a decimal",
        ),
        (
            without("effective_from"),
            "row",
            "`effective_from` is missing",
        ),
        (
            with("effective_to", json!("tomorrow")),
            "row",
            "`effective_to` is not a timestamp",
        ),
        (
            without("provider"),
            "row",
            "exactly one of `provider` and `model_group_id` is required",
        ),
        (
            both_targets,
            "row",
            "exactly one of `provider` and `model_group_id` is required",
        ),
        (
            {
                let mut row = valid();
                row.as_object_mut().unwrap().remove("provider");
                row["model_group_id"] = json!("not-a-group");
                row
            },
            "row",
            "`model_group_id` is not a model group id",
        ),
        (without("id"), "?", "`id` is missing"),
        (
            json!("not an object"),
            "?",
            "exactly one of `provider` and `model_group_id` is required",
        ),
    ];
    for (row, id, reason) in cases {
        let parsed = adjustments_of(vec![row.clone()]);
        assert!(parsed.is_empty(), "{row}");
        assert_eq!(
            parsed.rejected,
            vec![(id.to_owned(), reason.to_owned())],
            "{row}"
        );
    }
    assert!(adjustments_of(vec![valid()]).rejected.is_empty());
}

#[test]
fn a_discount_just_below_one_and_a_zero_margin_are_accepted() {
    let rows = adjustments_of(vec![
        adjustment_row(
            "edge",
            json!({"provider": "openai"}),
            "0",
            "0.9999",
            "2026-01-01T00:00:00Z",
            None,
        ),
        adjustment_row(
            "over",
            json!({"provider": "azure"}),
            "0",
            "1.0001",
            "2026-01-01T00:00:00Z",
            None,
        ),
    ]);
    assert!(rows.rejected.iter().any(|(id, _)| id == "over"));
    let found = rows
        .resolve("openai", None, "2026-02-01T00:00:00Z".parse().unwrap())
        .unwrap();
    assert_eq!(found.discount, Decimal::new(9999, 4));
    assert_eq!(found.margin, Decimal::ZERO);
}
