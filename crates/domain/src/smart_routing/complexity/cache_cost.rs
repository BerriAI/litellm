//! The cost rules of cache-aware routing (design §8.24.3): what the input of a request costs on a
//! model whose prompt cache is cold, warm or partly warm, and which profiles and classifier causes
//! take part at all. Pure: the observation, the token counts and the prices come from the caller.
//!
//! A cache write is billed at the write rate and a cache read at the read rate, so the same
//! request is cheaper where its prefix is already cached. A meter the model has no price for makes
//! the cost unknown, never zero: a model that cannot be priced is not a candidate.

use crate::cost::apply::{PricingContext, apply};
use crate::cost::price::{Adjustments, Prices};
use crate::money::Money;
use crate::smart_routing::decision::Cause;
use crate::smart_routing::profile::{ClassificationMode, ComplexityCfg};
use crate::smart_routing::tiers::TierTarget;
use crate::usage::{Usage, UsageSource};

/// The cache lifetime of a breakpoint that is billed as a 1-hour write.
const TTL_1H: u32 = 3600;

/// How warm the cache of a model's deployment is for the prefix of the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bucket {
    /// No live observation (or one that cached nothing): the prefix is written.
    Cold,
    /// The observation covers the whole prefix: it is read.
    Warm,
    /// The observation covers part of the prefix: that part is read, the rest written.
    Partial,
}

/// The input of a request split into the three billed kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InputSplit {
    pub bucket: Bucket,
    pub uncached: u64,
    pub read: u64,
    pub write: u64,
}

/// The input split of a request of `total` tokens whose breakpoint ends a prefix of `prefix`
/// tokens, when the live observation cached `observed` tokens of it (`None`: no live
/// observation). A prefix longer than the request is the whole request.
pub fn split_input(total: u64, prefix: u64, observed: Option<u64>) -> InputSplit {
    let prefix = prefix.min(total);
    let cached = observed.unwrap_or(0).min(prefix);
    let bucket = if cached == 0 {
        Bucket::Cold
    } else if cached == prefix {
        Bucket::Warm
    } else {
        Bucket::Partial
    };
    InputSplit {
        bucket,
        uncached: total - prefix,
        read: cached,
        write: prefix - cached,
    }
}

/// What the request costs on a model priced by `prices`: the split input at the cache rates, the
/// write at the 1-hour rate when `ttl_seconds` says so, and `output_tokens` of text output. `None`
/// when the price of any meter the request uses is missing or the cost cannot be computed.
pub fn priced_cost(
    prices: &Prices,
    adjustments: &Adjustments,
    split: InputSplit,
    ttl_seconds: u32,
    output_tokens: u64,
    ctx: &PricingContext,
) -> Option<Money> {
    let (write_5m, write_1h) = if ttl_seconds == TTL_1H {
        (0, split.write)
    } else {
        (split.write, 0)
    };
    let usage = Usage {
        input_uncached: split.uncached,
        cache_read: split.read,
        cache_write_5m: write_5m,
        cache_write_1h: write_1h,
        output_text: output_tokens,
        usage_source: UsageSource::Estimated,
        ..Usage::default()
    };
    let cost = apply(prices, adjustments, &usage, ctx).ok()?;
    cost.price_missing.is_empty().then_some(cost.total)
}

/// The output tokens a candidate is priced for: the configured assumption bounded by the model's
/// own `max_tokens`. `None` when the cap is not a positive number.
pub fn output_assumed(configured: u32, max_tokens: Option<u64>) -> Option<u64> {
    let cap = max_tokens.filter(|cap| *cap > 0)?;
    Some(u64::from(configured).min(cap))
}

/// Whether a complexity profile takes part in cache-aware routing, whatever the request: the
/// feature is on and no other mechanism owns the choice of model (custom tiers, the adaptive
/// soft floor, session affinity, tier entries that carry request overrides, a classification that is not made on every request).
pub fn profile_takes_part(cfg: &ComplexityCfg) -> bool {
    cfg.cache_aware_routing
        && cfg.tier_definitions.is_none()
        && !cfg.adaptive
        && !cfg.session_affinity
        && cfg.classification_mode == ClassificationMode::EveryRequest
        && !cfg.tiers.values().any(overrides_params)
}

fn overrides_params(target: &TierTarget) -> bool {
    match target {
        TierTarget::Model(_) => false,
        TierTarget::Object { params, .. } => !params.is_empty(),
        TierTarget::Pool(entries) => entries.iter().any(overrides_params),
    }
}

/// Whether the cause of a placement is the answer of a classifier (and not a rule that decided by
/// itself, an escalation or a fallback): only a classifier's tier is a preference a cheaper model
/// of an equal or higher tier may serve as well.
pub fn classifier_cause(cause: Cause) -> bool {
    matches!(
        cause,
        Cause::HeuristicScorer
            | Cause::HeuristicV2
            | Cause::ReasoningOverride
            | Cause::LlmClassifier
            | Cause::LlmV2Classifier
            | Cause::JevClassifier
            | Cause::CapabilityClassifier
            | Cause::HeuristicFirstShortCircuit
            | Cause::HybridShortCircuit
    )
}

/// Whether `candidate` may replace `original`: it is strictly cheaper, and its cache is already
/// (partly) warm, which is what makes the saving real rather than a price list difference.
pub fn replaces(original: Money, candidate: Money, bucket: Bucket) -> bool {
    bucket != Bucket::Cold && candidate.amount() < original.amount()
}
