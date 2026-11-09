use std::collections::BTreeMap;

use litellm_domain::cost::apply::apply;
use litellm_domain::cost::backfill::parse_model_prices;
use litellm_domain::cost::catalog::parse_document;
use litellm_domain::cost::meter::{Meter, TokenKind};
use litellm_domain::money::Quantity;
use litellm_domain::usage::{ServiceUnit, Usage};
use serde_json::json;

use super::cost_apply::{AT_PEAK, ctx, dec};

const MODEL: &str = "ft-base";
const TRAINING: Meter = Meter::Feature(litellm_domain::cost::meter::Feature::TrainingToken);

fn catalog() -> litellm_domain::cost::catalog::CatalogDocument {
    let raw = json!({
        MODEL: {
            "mode": "chat", "litellm_provider": "openai", "max_input_tokens": 4096,
            "input_cost_per_token": 0.000001, "output_cost_per_token": 0.000002,
            "supports_vision": true
        }
    });
    parse_document(raw.to_string().as_bytes()).unwrap()
}

fn overrides(content: serde_json::Value) -> litellm_domain::cost::backfill::ModelPrices {
    let parsed = parse_model_prices(&json!({ "model_price_overrides": content })).unwrap();
    assert!(parsed.rejected.is_empty(), "{:?}", parsed.rejected);
    parsed.prices
}

fn usage(input: u64, training: u64) -> Usage {
    Usage {
        input_uncached: input,
        service: BTreeMap::from([(ServiceUnit::TrainingTokens, Quantity::from_u64(training))]),
        ..Usage::default()
    }
}

#[test]
fn an_override_rate_replaces_the_catalog_rate_and_every_other_rate_stays() {
    let base = catalog();
    let over = overrides(json!({ MODEL: { "input_cost_per_token": 0.000005 } }));
    let merged = base.with_price_overrides(&over);
    let entry = merged.entry(MODEL).unwrap();
    let priced = apply(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        &Usage {
            input_uncached: 1000,
            output_text: 1000,
            ..Usage::default()
        },
        &ctx(AT_PEAK),
    )
    .unwrap();
    assert!(priced.is_complete(), "{:?}", priced.price_missing);
    let rate = |meter: &Meter| {
        priced
            .lines
            .iter()
            .find(|line| line.meter == *meter)
            .map(|line| line.unit_price.per_unit())
    };
    assert_eq!(rate(&Meter::TEXT_INPUT), Some(dec("0.000005")));
    assert_eq!(
        rate(&Meter::Output(
            litellm_domain::cost::meter::OutputUnit::Token(TokenKind::Text)
        )),
        Some(dec("0.000002"))
    );
    assert!(entry.capabilities.supports.contains("vision"));
    assert_eq!(entry.capabilities.max_input_tokens, Some(4096));
    let untouched = base.entry(MODEL).unwrap();
    assert!(
        untouched
            .lowered
            .prices
            .get(&litellm_domain::cost::price::Price::online(
                Meter::TEXT_INPUT,
                litellm_domain::cost::price::When::default()
            ))
            .is_some_and(|rate| rate.per_unit() == dec("0.000001")),
        "the source document is not changed"
    );
}

#[test]
fn a_model_only_the_override_prices_becomes_an_entry_without_capabilities() {
    let merged = catalog().with_price_overrides(&overrides(json!({
        "custom-model": { "input_cost_per_token": 0.000003 }
    })));
    let entry = merged.entry("custom-model").unwrap();
    assert_eq!(entry.capabilities.max_input_tokens, None);
    assert!(entry.capabilities.supports.is_empty());
    let priced = apply(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        &Usage {
            input_uncached: 10,
            ..Usage::default()
        },
        &ctx(AT_PEAK),
    )
    .unwrap();
    assert_eq!(priced.total.amount(), dec("0.00003"));
    assert!(merged.entry(MODEL).is_some());
}

#[test]
fn the_training_price_comes_only_from_an_override() {
    let base = catalog();
    let priced_without = |doc: &litellm_domain::cost::catalog::CatalogDocument| {
        let entry = doc.entry(MODEL).unwrap();
        apply(
            &entry.lowered.prices,
            &entry.lowered.adjustments,
            &usage(0, 1000),
            &ctx(AT_PEAK),
        )
        .unwrap()
    };
    assert!(priced_without(&base).price_missing.contains(&TRAINING));
    let merged = base.with_price_overrides(&overrides(json!({
        MODEL: { "training_cost_per_token": 0.000008 }
    })));
    let priced = priced_without(&merged);
    assert!(priced.is_complete(), "{:?}", priced.price_missing);
    assert_eq!(priced.total.amount(), dec("0.008"));
}
