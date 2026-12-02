//! Which cases the local heuristic settles without a model call, and how a classifier's answer
//! becomes a tier (§8.24.3). `heuristic_first` accepts a local verdict at or below a maximum tier;
//! `hybrid` accepts any verdict that is clearly decided. Neither accepts one for a request with
//! images the classifier would see, because the local scorers read text only.

use super::heuristic_v1::near_boundary;
use crate::smart_routing::profile::TierBoundaries;

/// What the local scorer concluded.
#[derive(Debug, Clone, PartialEq)]
pub enum LocalOutcome {
    /// The v1 scorer: its score and whether any dimension fired (a score of 0 with no signal is
    /// SIMPLE by default, not by evidence).
    Scored { score: f64, signals: bool },
    /// The v2 predictor: the four tier probabilities, the threshold and the predicted tier (1..=4).
    Predicted {
        probabilities: [f64; 4],
        threshold: f64,
        predicted_tier: u8,
    },
}

/// Whether the local verdict is decided. v1: some dimension fired and, when a `margin` is given,
/// the score is not within it of a boundary. v2: the predicted tier reaches the threshold and,
/// when a `margin` is given, no tier up to it is within the margin of the threshold.
pub fn local_is_decided(
    outcome: &LocalOutcome,
    margin: Option<f64>,
    boundaries: &TierBoundaries,
) -> bool {
    match outcome {
        LocalOutcome::Scored { score, signals } => {
            *signals && margin.is_none_or(|m| !near_boundary(*score, boundaries, m))
        }
        LocalOutcome::Predicted {
            probabilities,
            threshold,
            predicted_tier,
        } => {
            let upto = usize::from(*predicted_tier);
            let reached = upto
                .checked_sub(1)
                .and_then(|index| probabilities.get(index))
                .is_some_and(|p| p >= threshold);
            reached
                && margin.is_none_or(|m| {
                    probabilities
                        .iter()
                        .take(upto)
                        .all(|p| (p - threshold).abs() > m)
                })
        }
    }
}

/// `heuristic_first`: decided, no images for the classifier, and the tier (by rank, 0 lowest) is
/// not above the configured maximum. No maximum configured means never.
pub fn heuristic_first_decides(
    outcome: &LocalOutcome,
    boundaries: &TierBoundaries,
    tier_rank: usize,
    max_rank: Option<usize>,
    has_images: bool,
) -> bool {
    max_rank.is_some_and(|max| tier_rank <= max)
        && local_is_decided(outcome, None, boundaries)
        && !has_images
}

/// `hybrid`: decided with the boundary margin and no images for the classifier. No margin
/// configured means never.
pub fn hybrid_decides(
    outcome: &LocalOutcome,
    boundaries: &TierBoundaries,
    margin: Option<f64>,
    has_images: bool,
) -> bool {
    margin.is_some() && local_is_decided(outcome, margin, boundaries) && !has_images
}

/// The tier a classifier named: exactly one of the configured labels (compared without case and
/// surrounding space). Anything else is a failure of the classifier, never a guess.
pub fn tier_from_label<'a>(answer: &str, labels: &[&'a str]) -> Option<&'a str> {
    let wanted = answer.trim();
    labels
        .iter()
        .copied()
        .find(|label| label.eq_ignore_ascii_case(wanted))
}
