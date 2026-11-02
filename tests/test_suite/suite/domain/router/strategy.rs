use litellm_domain::router::select::{CandidateFacts, FilterReason, Selection, select};
use litellm_domain::router::strategy::Strategy;
use rust_decimal::Decimal;

use super::select::{cand, chosen, dep, input};

fn picks(
    candidates: &[CandidateFacts],
    strategy: Strategy,
    draws: std::ops::Range<u64>,
) -> Vec<u128> {
    let request = input(candidates.to_vec(), strategy);
    draws
        .map(|draw| chosen(&select(&request, draw)).map_or(0, |d| d.ulid().0))
        .collect()
}

fn weighted(n: u128, weight: u32) -> CandidateFacts {
    CandidateFacts { weight, ..cand(n) }
}

#[test]
fn weighted_random_respects_weights() {
    let three_to_one = [weighted(1, 3), weighted(2, 1)];
    assert_eq!(
        picks(&three_to_one, Strategy::WeightedRandom, 0..4),
        vec![1, 1, 1, 2]
    );
    assert_eq!(
        picks(&three_to_one, Strategy::WeightedRandom, 4..8),
        vec![1, 1, 1, 2]
    );

    let with_zero = [weighted(1, 0), weighted(2, 2), weighted(3, 1)];
    assert_eq!(
        picks(&with_zero, Strategy::WeightedRandom, 0..3),
        vec![2, 2, 3]
    );

    let all_zero = [weighted(1, 0), weighted(2, 0)];
    assert_eq!(picks(&all_zero, Strategy::WeightedRandom, 0..2), vec![1, 2]);

    let huge = [weighted(1, u32::MAX), weighted(2, u32::MAX)];
    assert_eq!(
        picks(
            &huge,
            Strategy::WeightedRandom,
            u64::from(u32::MAX) - 1..u64::from(u32::MAX) + 1
        ),
        vec![1, 2]
    );
}

#[test]
fn least_busy_picks_min_in_flight() {
    let busy = |n: u128, in_flight: u64| CandidateFacts {
        in_flight,
        ..cand(n)
    };
    assert_eq!(
        picks(
            &[busy(1, 5), busy(2, 2), busy(3, 9)],
            Strategy::LeastBusy,
            0..3
        ),
        vec![2, 2, 2]
    );
    assert_eq!(
        picks(
            &[busy(1, 2), busy(2, 7), busy(3, 2)],
            Strategy::LeastBusy,
            0..2
        ),
        vec![1, 3]
    );
}

#[test]
fn lowest_latency_uses_ewma() {
    let latency = |n: u128, ms: Option<u64>| CandidateFacts {
        ewma_latency_ms: ms,
        ..cand(n)
    };
    assert_eq!(
        picks(
            &[
                latency(1, Some(300)),
                latency(2, Some(120)),
                latency(3, Some(121))
            ],
            Strategy::LowestLatency,
            0..3
        ),
        vec![2, 2, 2]
    );
    assert_eq!(
        picks(
            &[latency(1, Some(1)), latency(2, None)],
            Strategy::LowestLatency,
            0..2
        ),
        vec![2, 2]
    );
}

fn usage(n: u128, rpm: Option<u64>, tpm: Option<u64>) -> CandidateFacts {
    CandidateFacts {
        remaining_rpm: rpm,
        remaining_tpm: tpm,
        ..cand(n)
    }
}

#[rstest::rstest]
#[case::v1(Strategy::UsageBased)]
#[case::v2(Strategy::UsageBasedV2)]
fn usage_based_v2_skips_exhausted(#[case] strategy: Strategy) {
    let request = litellm_domain::router::select::SelectionInput {
        estimated_tokens: 100,
        ..input(
            vec![
                usage(1, Some(0), Some(50_000)),
                usage(2, Some(10), Some(99)),
                usage(3, Some(10), Some(1_000)),
                usage(4, Some(10), Some(100)),
            ],
            strategy,
        )
    };
    assert_eq!(
        select(&request, 0),
        Selection::Chosen {
            deployment: dep(3),
            affinity_hit: false,
            filtered: vec![
                (dep(1), FilterReason::UsageExhausted),
                (dep(2), FilterReason::UsageExhausted),
            ],
        }
    );

    let unlimited_wins = input(
        vec![usage(1, None, Some(1_000_000)), usage(2, Some(1), None)],
        strategy,
    );
    assert_eq!(chosen(&select(&unlimited_wins, 0)), Some(dep(2)));
}

#[test]
fn usage_based_v1_ties_pick_first_v2_ties_draw() {
    let tied = [usage(1, None, Some(500)), usage(2, None, Some(500))];
    assert_eq!(picks(&tied, Strategy::UsageBased, 0..2), vec![1, 1]);
    assert_eq!(picks(&tied, Strategy::UsageBasedV2, 0..2), vec![1, 2]);
}

#[test]
fn lowest_cost_ties_by_weight() {
    let priced = |n: u128, cost: Option<&str>, weight: u32| CandidateFacts {
        unit_cost: cost.and_then(|c| c.parse::<Decimal>().ok()),
        weight,
        ..cand(n)
    };
    assert_eq!(
        picks(
            &[
                priced(1, Some("0.002"), 9),
                priced(2, Some("0.001"), 1),
                priced(3, Some("0.001"), 5),
                priced(4, None, 100),
            ],
            Strategy::LowestCost,
            0..3
        ),
        vec![3, 3, 3]
    );
    assert_eq!(
        picks(
            &[priced(1, None, 1), priced(2, Some("9"), 1)],
            Strategy::LowestCost,
            0..2
        ),
        vec![2, 2]
    );
    assert_eq!(
        picks(
            &[
                priced(1, None, 1),
                priced(2, None, 3),
                priced(3, Some("0.001"), 3),
                priced(4, Some("0.001"), 3)
            ],
            Strategy::LowestCost,
            0..2
        ),
        vec![3, 4]
    );
}
