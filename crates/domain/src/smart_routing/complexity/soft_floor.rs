//! The adaptive soft floor of the complexity router (§8.24.3): once a tier is decided, a bandit
//! picks among the models that may serve it. A model of another tier pays `tier_distance_penalty`
//! per tier of distance, so a cheap model that scores well can outweigh the penalty (a soft floor),
//! except where a hard floor or ceiling excludes it. The cost term is neutral: no group-level price
//! view exists, so every candidate has the same cost.

use super::post::Ladder;
use crate::smart_routing::adaptive::bandit::{Beta, Draws, normalized_cost};
use crate::smart_routing::profile::{AdaptiveEligible, AdaptiveWeights};

/// One model the bandit may pick: its posterior cell for the request type, whether anything was
/// observed for it, and the tiers whose pools hold it.
#[derive(Debug, Clone, PartialEq)]
pub struct SoftCandidate {
    pub model: String,
    pub cell: Beta,
    pub observed: bool,
    pub tiers: Vec<String>,
}

#[derive(Debug, Clone, Copy)]
pub struct SoftInput<'a> {
    pub ladder: &'a Ladder,
    pub classified_tier: &'a str,
    pub eligible: AdaptiveEligible,
    pub weights: &'a AdaptiveWeights,
    pub tier_distance_penalty: f64,
    pub hard_floor: Option<&'a str>,
    pub hard_ceiling: Option<&'a str>,
}

fn distance(input: &SoftInput<'_>, tiers: &[String]) -> Option<usize> {
    let classified = input.ladder.severity(input.classified_tier)?;
    tiers
        .iter()
        .filter_map(|tier| input.ladder.severity(tier))
        .map(|at| at.abs_diff(classified))
        .min()
}

fn within_bounds(input: &SoftInput<'_>, tiers: &[String]) -> bool {
    let severities = || tiers.iter().filter_map(|tier| input.ladder.severity(tier));
    let floor = input
        .hard_floor
        .and_then(|tier| input.ladder.severity(tier));
    let ceiling = input
        .hard_ceiling
        .and_then(|tier| input.ladder.severity(tier));
    floor.is_none_or(|floor| severities().any(|at| at >= floor))
        && ceiling.is_none_or(|ceiling| severities().any(|at| at <= ceiling))
}

/// The model the bandit picks, or `None` when no candidate qualifies (the caller then keeps the
/// placement it had). `candidates` are the models of the pools the eligibility mode admits that
/// the context-window gate did not exclude.
///
/// While any model of the classified tier has no observation, one of those is drawn at random: the
/// bandit has nothing to compare them by. Afterwards every qualifying candidate gets one Thompson
/// draw and scores `quality * draw + cost * cost_term - penalty * distance`; the first best wins.
pub fn pick<'a>(
    candidates: &'a [SoftCandidate],
    input: &SoftInput<'_>,
    draws: &mut impl Draws,
) -> Option<&'a SoftCandidate> {
    let in_classified = |candidate: &&SoftCandidate| {
        candidate
            .tiers
            .iter()
            .any(|tier| tier == input.classified_tier)
    };
    let cold: Vec<&SoftCandidate> = candidates
        .iter()
        .filter(in_classified)
        .filter(|candidate| !candidate.observed)
        .collect();
    if !cold.is_empty() {
        let at = usize::try_from(draws.next_u64() % cold.len() as u64).unwrap_or(0);
        return cold.get(at).copied();
    }
    let pool: Vec<&SoftCandidate> = candidates
        .iter()
        .filter(|candidate| match input.eligible {
            AdaptiveEligible::ClassifiedTier => in_classified(candidate),
            AdaptiveEligible::All => true,
        })
        .collect();
    let costs = vec![0.0; pool.len()];
    let mut best: Option<(&SoftCandidate, f64)> = None;
    for candidate in pool
        .into_iter()
        .filter(|candidate| within_bounds(input, &candidate.tiers))
    {
        let quality = candidate.cell.sample(draws);
        let steps = match input.eligible {
            AdaptiveEligible::ClassifiedTier => 0,
            AdaptiveEligible::All => distance(input, &candidate.tiers).unwrap_or(0),
        };
        let total = input.weights.quality * quality
            + input.weights.cost * normalized_cost(0.0, &costs)
            - input.tier_distance_penalty * steps as f64;
        if best.is_none_or(|(_, top)| total > top) {
            best = Some((candidate, total));
        }
    }
    best.map(|(candidate, _)| candidate)
}
