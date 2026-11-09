use std::collections::BTreeMap;

use litellm_domain::cost::apply::apply;
use litellm_domain::cost::backfill::parse_model_prices;
use litellm_domain::cost::meter::{Feature, Meter};
use litellm_domain::money::Quantity;
use litellm_domain::usage::{ServiceUnit, Usage};
use serde_json::json;

use super::cost_apply::{AT_PEAK, ctx, dec, entry};

const FIELD: &str = "training_cost_per_token";
const TRAINING: Meter = Meter::Feature(Feature::TrainingToken);
const CATALOG_MODEL: &str = "azure/tts-1";

fn training_usage(tokens: u64) -> Usage {
    Usage {
        service: BTreeMap::from([(ServiceUnit::TrainingTokens, Quantity::from_u64(tokens))]),
        ..Usage::default()
    }
}

#[test]
fn override_content_with_training_cost_per_token_prices_training_tokens() {
    let content = json!({"model_price_overrides": {"ft-model": {FIELD: 0.000008}}});
    let parsed = parse_model_prices(&content).unwrap();
    assert!(parsed.rejected.is_empty(), "{:?}", parsed.rejected);
    let lowered = parsed.prices.lookup("openai", "ft-model").unwrap();
    let breakdown = apply(
        &lowered.prices,
        &lowered.adjustments,
        &training_usage(1000),
        &ctx(AT_PEAK),
    )
    .unwrap();
    assert!(breakdown.is_complete(), "{:?}", breakdown.price_missing);
    assert_eq!(breakdown.total.amount(), dec("0.008"));
}

#[test]
fn training_tokens_without_override_land_in_price_missing() {
    let lowered = entry(CATALOG_MODEL);
    let breakdown = apply(
        &lowered.prices,
        &lowered.adjustments,
        &training_usage(1000),
        &ctx(AT_PEAK),
    )
    .unwrap();
    assert!(!breakdown.is_complete());
    assert!(breakdown.price_missing.contains(&TRAINING));
    assert!(breakdown.lines.is_empty());
}
