//! Beta posteriors, cold-start priors and Thompson sampling of the adaptive router (§8.24.4).
//! Each (request type, model) cell is a Beta(alpha, beta). Randomness enters only through
//! [`Draws`], so a pick with a fixed source is repeatable.

use serde_json::Value;

use super::request_type::RequestType;
use crate::smart_routing::profile::AdaptiveWeights;

/// The total pseudo-count of a cold-start prior: about ten real observations move it noticeably.
pub const COLD_START_MASS: f64 = 10.0;
/// A hard cap on alpha + beta: an update that would pass it is dropped, not rescaled.
pub const SAMPLE_CAP: f64 = 200.0;
const STRENGTH_BONUS: f64 = 0.3;
const MAX_PRIOR_MEAN: f64 = 0.95;
const NEUTRAL_COST: f64 = 0.5;
/// Tier assumed for a model that declares no preferences.
pub const DEFAULT_QUALITY_TIER: u8 = 2;

/// A source of random 64-bit words.
pub trait Draws {
    fn next_u64(&mut self) -> u64;
}

/// A small deterministic generator (SplitMix64) for seeded picks.
#[derive(Debug, Clone)]
pub struct SplitMix64(pub u64);

impl Draws for SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// A uniform number strictly inside (0, 1).
fn open_unit(draws: &mut impl Draws) -> f64 {
    ((draws.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn standard_normal(draws: &mut impl Draws) -> f64 {
    let u1 = open_unit(draws);
    let u2 = open_unit(draws);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

const GAMMA_ATTEMPTS: usize = 1000;

/// Marsaglia and Tsang; a shape below one is raised by one and scaled back. `None` when no
/// candidate was accepted within the attempt bound.
fn gamma(shape: f64, draws: &mut impl Draws) -> Option<f64> {
    if shape < 1.0 {
        let boosted = gamma(shape + 1.0, draws)?;
        return Some(boosted * open_unit(draws).powf(1.0 / shape));
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    for _ in 0..GAMMA_ATTEMPTS {
        let x = standard_normal(draws);
        let v = (1.0 + c * x).powi(3);
        if v <= 0.0 {
            continue;
        }
        let u = open_unit(draws);
        if u < 1.0 - 0.0331 * x.powi(4) || u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
            return Some(d * v);
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beta {
    pub alpha: f64,
    pub beta: f64,
}

impl Beta {
    pub fn mean(&self) -> f64 {
        let total = self.alpha + self.beta;
        if total > 0.0 { self.alpha / total } else { 0.5 }
    }

    /// Observations beyond the prior mass.
    pub fn total_samples(&self) -> u64 {
        let observed = self.alpha + self.beta - COLD_START_MASS;
        if observed <= 0.0 { 0 } else { observed as u64 }
    }

    /// One draw from the posterior, in [0, 1]; the mean when the draw cannot be made.
    pub fn sample(&self, draws: &mut impl Draws) -> f64 {
        let (Some(x), Some(y)) = (gamma(self.alpha, draws), gamma(self.beta, draws)) else {
            return self.mean();
        };
        if x + y > 0.0 {
            x / (x + y)
        } else {
            self.mean()
        }
    }
}

/// What a model declares about itself: its quality tier (1 to 3) and the request types it is
/// known to be good at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prefs {
    pub quality_tier: u8,
    pub strengths: Vec<RequestType>,
}

impl Default for Prefs {
    fn default() -> Prefs {
        Prefs {
            quality_tier: DEFAULT_QUALITY_TIER,
            strengths: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BanditError {
    #[error("quality tier {0} is not supported; valid tiers are 1, 2 and 3")]
    UnsupportedTier(u8),
}

/// The cold-start prior of a model for a request type: mean 0.3, 0.5 or 0.7 by tier, plus 0.3
/// when the type is among its strengths, at most 0.95, with a total mass of 10.
pub fn prior(prefs: &Prefs, request_type: RequestType) -> Result<Beta, BanditError> {
    let base = match prefs.quality_tier {
        1 => 0.3,
        2 => 0.5,
        3 => 0.7,
        other => return Err(BanditError::UnsupportedTier(other)),
    };
    let bonus = if prefs.strengths.contains(&request_type) {
        STRENGTH_BONUS
    } else {
        0.0
    };
    let mean = (base + bonus).min(MAX_PRIOR_MEAN);
    Ok(Beta {
        alpha: mean * COLD_START_MASS,
        beta: (1.0 - mean) * COLD_START_MASS,
    })
}

/// The cell after an update; an update that would take alpha + beta over the cap is dropped.
pub fn apply(cell: Beta, delta_alpha: f64, delta_beta: f64) -> Beta {
    let alpha = cell.alpha + delta_alpha;
    let beta = cell.beta + delta_beta;
    if alpha + beta > SAMPLE_CAP {
        cell
    } else {
        Beta { alpha, beta }
    }
}

/// A raw cost mapped to [0, 1], 0 for the dearest and 1 for the cheapest; 0.5 without spread.
pub fn normalized_cost(cost: f64, all: &[f64]) -> f64 {
    let low = all.iter().copied().fold(f64::INFINITY, f64::min);
    let high = all.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if all.is_empty() || high == low {
        return NEUTRAL_COST;
    }
    1.0 - (cost - low) / (high - low)
}

/// The multi-objective score: a weighted sum of the quality draw and the normalised cost.
pub fn score(quality: f64, cost: f64, all_costs: &[f64], weights: &AdaptiveWeights) -> f64 {
    weights.quality * quality + weights.cost * normalized_cost(cost, all_costs)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate<'a> {
    pub model: &'a str,
    pub cell: Beta,
    pub cost: f64,
}

/// Draws once per candidate, scores each and returns the best; the first of equal scores wins.
/// `None` for no candidates.
pub fn sample_pick<'a>(
    candidates: &[Candidate<'a>],
    weights: &AdaptiveWeights,
    draws: &mut impl Draws,
) -> Option<&'a str> {
    let costs: Vec<f64> = candidates.iter().map(|c| c.cost).collect();
    let mut best: Option<(&'a str, f64)> = None;
    for candidate in candidates {
        let quality = candidate.cell.sample(draws);
        let total = score(quality, candidate.cost, &costs, weights);
        if best.is_none_or(|(_, top)| total > top) {
            best = Some((candidate.model, total));
        }
    }
    best.map(|(model, _)| model)
}

/// The models that may be picked: all of them, or those whose tier reaches `min_quality_tier`.
pub fn eligible<'a, M>(
    models: &'a [M],
    tier_of: impl Fn(&M) -> u8,
    min: Option<i64>,
) -> Vec<&'a M> {
    models
        .iter()
        .filter(|model| min.is_none_or(|floor| i64::from(tier_of(model)) >= floor))
        .collect()
}

fn integer_of(value: &Value) -> Option<i64> {
    match value {
        Value::Number(number) => number.as_i64().or_else(|| {
            number
                .as_f64()
                .filter(|f| f.is_finite())
                .map(|f| f.trunc() as i64)
        }),
        Value::String(text) => text.trim().parse().ok(),
        Value::Bool(flag) => Some(i64::from(*flag)),
        _ => None,
    }
}

/// The caller's floor on the quality tier: the header `x-litellm-min-quality-tier` when present,
/// otherwise the metadata key `min_quality_tier`. A value that is not an integer means no floor,
/// and a bad header does not fall through to the metadata.
pub fn min_quality_tier(header: Option<&str>, metadata: Option<&Value>) -> Option<i64> {
    if let Some(header) = header {
        return header.trim().parse().ok();
    }
    metadata
        .and_then(|metadata| metadata.get("min_quality_tier"))
        .filter(|raw| !raw.is_null())
        .and_then(integer_of)
}

/// The costs a ranking uses when some candidates are unpriced: an unpriced candidate takes the
/// dearest priced cost, so it gets no advantage over any priced one and is never ranked as free.
/// With no priced candidate every cost is equal, which the normalisation maps to the neutral term.
pub fn without_cost_advantage(costs: &[Option<f64>]) -> Vec<f64> {
    let dearest = costs.iter().flatten().copied().fold(0.0, f64::max);
    costs.iter().map(|cost| cost.unwrap_or(dearest)).collect()
}
