use std::collections::BTreeSet;

use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::backfill::{
    OverrideError, ParsedOverrides, adjustment, explicit_cache, parse_model_prices,
};
use litellm_domain::cost::lower::{PriceError, lower_entry};
use litellm_domain::cost::meter::{CacheReadMode, Meter, OutputUnit, TokenKind};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{CatalogVersionId, DeploymentId, McpServerId, McpToolId, ModelGroupId};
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
