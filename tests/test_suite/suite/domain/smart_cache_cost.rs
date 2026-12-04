//! The cost rules of cache-aware routing (design §8.24.3): how the input of a request is split into
//! uncached, cache-read and cache-write tokens for a cold, warm or partly warm cache, what that costs
//! at a real catalog row, which causes and profiles take part, and when a model replaces another.
//! A model without a price for a meter the request uses has no cost at all, never a zero one.

use litellm_domain::smart_routing::complexity::cache_cost::{
    Bucket, InputSplit, classifier_cause, output_assumed, priced_cost, profile_takes_part,
    replaces, split_input,
};
use litellm_domain::smart_routing::decision::Cause;
use litellm_domain::smart_routing::profile::ComplexityCfg;
use serde_json::{Value, json};

use super::cost_apply::{AT_PEAK, ctx, dec, entry, money};

fn cfg(extra: Value) -> ComplexityCfg {
    let mut value = json!({
        "tiers": {"SIMPLE": "s", "MEDIUM": "m", "COMPLEX": "c", "REASONING": "r"},
        "cache_aware_routing": true,
    });
    value
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(value).unwrap()
}

#[test]
fn a_prefix_without_a_live_observation_is_written() {
    assert_eq!(
        split_input(1100, 1000, None),
        InputSplit {
            bucket: Bucket::Cold,
            uncached: 100,
            read: 0,
            write: 1000
        }
    );
    // An observation that cached nothing proves nothing.
    assert_eq!(split_input(1100, 1000, Some(0)).bucket, Bucket::Cold);
}

#[test]
fn an_observation_that_covers_the_prefix_makes_it_a_read() {
    let split = split_input(1100, 1000, Some(1000));
    assert_eq!(split.bucket, Bucket::Warm);
    assert_eq!((split.uncached, split.read, split.write), (100, 1000, 0));
    // More than the prefix was cached before (the prefix since shrank): only the prefix is read.
    let wider = split_input(1100, 1000, Some(4000));
    assert_eq!((wider.read, wider.write), (1000, 0));
}

#[test]
fn an_observation_that_covers_part_of_the_prefix_reads_that_part_and_writes_the_rest() {
    let split = split_input(1100, 1000, Some(600));
    assert_eq!(split.bucket, Bucket::Partial);
    assert_eq!((split.uncached, split.read, split.write), (100, 600, 400));
}

#[test]
fn a_prefix_longer_than_the_request_is_the_whole_request() {
    let split = split_input(500, 900, Some(900));
    assert_eq!((split.uncached, split.read, split.write), (0, 500, 0));
}

#[test]
fn the_buckets_are_priced_at_the_cache_rates_of_the_catalog() {
    let lowered = entry("claude-sonnet-4-6");
    let at = ctx(AT_PEAK);
    let cost = |observed: Option<u64>, ttl: u32| {
        priced_cost(
            &lowered.prices,
            &lowered.adjustments,
            split_input(1100, 1000, observed),
            ttl,
            10,
            &at,
        )
        .unwrap()
        .amount()
    };
    // 100 * 3e-6 + 1000 * 3e-7 + 10 * 1.5e-5
    assert_eq!(cost(Some(1000), 300), dec("0.00075"));
    // 100 * 3e-6 + 1000 * 3.75e-6 + 10 * 1.5e-5
    assert_eq!(cost(None, 300), dec("0.0042"));
    // The write of a 1-hour breakpoint is billed at the 1-hour rate: 1000 * 6e-6.
    assert_eq!(cost(None, 3600), dec("0.00645"));
    // 600 read, 400 written: 100 * 3e-6 + 600 * 3e-7 + 400 * 3.75e-6 + 10 * 1.5e-5
    assert_eq!(cost(Some(600), 300), dec("0.00213"));
}

#[test]
fn a_model_without_a_price_for_a_meter_the_request_uses_has_no_cost() {
    // azure/gpt-image-1 prices text input and cache reads, and no text output token. A text cache
    // write borrows the input price (`Meter::fallback`), so only the output is unpriced.
    let lowered = entry("azure/gpt-image-1");
    let at = ctx(AT_PEAK);
    let cost = |output_tokens: u64| {
        priced_cost(
            &lowered.prices,
            &lowered.adjustments,
            split_input(1100, 1000, None),
            300,
            output_tokens,
            &at,
        )
    };
    assert!(cost(10).is_none(), "the text output cannot be priced");
    assert!(
        cost(0).is_some(),
        "without output, the input, read and write are priced"
    );
}

#[test]
fn the_output_assumed_is_bounded_by_the_models_own_cap_which_must_be_positive() {
    assert_eq!(output_assumed(500, Some(64)), Some(64));
    assert_eq!(output_assumed(500, Some(4096)), Some(500));
    assert_eq!(output_assumed(500, Some(0)), None);
    assert_eq!(output_assumed(500, None), None);
}

#[test]
fn only_a_classifiers_answer_may_be_replaced() {
    for cause in [
        Cause::HeuristicScorer,
        Cause::HeuristicV2,
        Cause::ReasoningOverride,
        Cause::LlmClassifier,
        Cause::LlmV2Classifier,
        Cause::JevClassifier,
        Cause::CapabilityClassifier,
        Cause::HeuristicFirstShortCircuit,
        Cause::HybridShortCircuit,
    ] {
        assert!(classifier_cause(cause), "{cause:?}");
    }
    for cause in [
        Cause::PlanMode,
        Cause::Housekeeping,
        Cause::LiteralKeywordMatch,
        Cause::ModalityEscalation,
        Cause::HealthFailover,
        Cause::ClassifierFallback,
        Cause::DefaultModelFallback,
        Cause::UserTurnContinuation,
        Cause::PromptCacheCost,
    ] {
        assert!(!classifier_cause(cause), "{cause:?}");
    }
}

#[test]
fn a_model_replaces_another_only_when_strictly_cheaper_and_not_cold() {
    let dear = money("0.0042");
    let cheap = money("0.00075");
    assert!(replaces(dear, cheap, Bucket::Warm));
    assert!(replaces(dear, cheap, Bucket::Partial));
    assert!(!replaces(dear, cheap, Bucket::Cold));
    assert!(!replaces(cheap, dear, Bucket::Warm));
    assert!(
        !replaces(cheap, cheap, Bucket::Warm),
        "equal is not cheaper"
    );
}

#[test]
fn a_profile_takes_part_only_when_nothing_else_owns_the_choice_of_model() {
    assert!(profile_takes_part(&cfg(json!({}))));
    assert!(!profile_takes_part(&cfg(
        json!({"cache_aware_routing": false})
    )));
    assert!(!profile_takes_part(&cfg(json!({"adaptive": true}))));
    assert!(!profile_takes_part(&cfg(json!({"session_affinity": true}))));
    assert!(!profile_takes_part(&cfg(
        json!({"classification_mode": "user_turn"})
    )));
}

#[test]
fn a_tier_entry_that_overrides_request_parameters_keeps_the_profile_out() {
    let overriding = cfg(json!({"tiers": {
        "SIMPLE": {"model_name": "s", "litellm_params": {"max_tokens": 100}},
        "MEDIUM": "m", "COMPLEX": "c", "REASONING": "r"
    }}));
    assert!(!profile_takes_part(&overriding));
    let pooled = cfg(json!({"tiers": {
        "SIMPLE": ["s", {"model_name": "s2", "litellm_params": {"max_tokens": 100}}],
        "MEDIUM": "m", "COMPLEX": "c", "REASONING": "r"
    }}));
    assert!(!profile_takes_part(&pooled));
}
