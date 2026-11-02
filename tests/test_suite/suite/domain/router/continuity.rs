use litellm_domain::router::continuity::*;
use litellm_domain::router::health::Admission;
use litellm_domain::router::select::{CandidateFacts, SelectionInput};
use litellm_domain::router::strategy::Strategy;

use super::select::{cand, cred, input};

const NOW: u64 = 10_000;

fn cooling(n: u128, retry_at_ms: u64) -> CandidateFacts {
    CandidateFacts {
        health: Admission::Reject { retry_at_ms },
        ..cand(n)
    }
}

fn foreign(n: u128) -> CandidateFacts {
    CandidateFacts {
        credential: Some(cred(99)),
        ..cand(n)
    }
}

fn pinned(candidates: Vec<CandidateFacts>) -> SelectionInput {
    SelectionInput {
        continuity: Some(ContinuityDomain::Credential(cred(1))),
        ..input(candidates, Strategy::LeastBusy)
    }
}

fn in_domain(f: CandidateFacts) -> CandidateFacts {
    CandidateFacts {
        credential: Some(cred(1)),
        ..f
    }
}

#[rstest::rstest]
#[case::healthy_in_domain(vec![in_domain(cand(1)), foreign(2)], 0, ContinuityPolicy::Fail, ContinuityOutcome::Proceed)]
#[case::wait_within_ttft(
    vec![in_domain(cooling(1, NOW + 500)), foreign(2)], 1_000, ContinuityPolicy::Fail,
    ContinuityOutcome::WaitUntil(NOW + 500)
)]
#[case::wait_at_budget_edge(
    vec![in_domain(cooling(1, NOW + 1_000))], 1_000, ContinuityPolicy::Fail,
    ContinuityOutcome::WaitUntil(NOW + 1_000)
)]
#[case::earliest_of_two(
    vec![in_domain(cooling(1, NOW + 800)), in_domain(cooling(2, NOW + 300))], 1_000, ContinuityPolicy::Fail,
    ContinuityOutcome::WaitUntil(NOW + 300)
)]
#[case::beyond_ttft_strip(
    vec![in_domain(cooling(1, NOW + 500)), foreign(2)], 400, ContinuityPolicy::Strip, ContinuityOutcome::Strip
)]
#[case::beyond_ttft_fail(
    vec![in_domain(cooling(1, NOW + 500)), foreign(2)], 400, ContinuityPolicy::Fail,
    ContinuityOutcome::PinnedUnavailable
)]
#[case::no_domain_member(vec![foreign(2)], 60_000, ContinuityPolicy::Fail, ContinuityOutcome::PinnedUnavailable)]
#[case::disabled_never_recovers(
    vec![in_domain(CandidateFacts { enabled: false, ..cooling(1, NOW + 1) })], 60_000, ContinuityPolicy::Strip,
    ContinuityOutcome::Strip
)]
#[case::unauthorized_cooling_ignored(
    vec![in_domain(CandidateFacts { authorized: false, ..cooling(1, NOW + 1) })], 60_000, ContinuityPolicy::Fail,
    ContinuityOutcome::PinnedUnavailable
)]
#[case::cooling_but_unreachable_ignored(
    vec![in_domain(CandidateFacts { protocols_reachable: false, ..cooling(1, NOW + 1) })], 60_000,
    ContinuityPolicy::Fail, ContinuityOutcome::PinnedUnavailable
)]
#[case::cooling_and_full_ignored(
    vec![in_domain(CandidateFacts { capacity_ok: false, ..cooling(1, NOW + 1) })], 60_000,
    ContinuityPolicy::Fail, ContinuityOutcome::PinnedUnavailable
)]
#[case::healthy_but_unreachable(
    vec![in_domain(CandidateFacts { protocols_reachable: false, ..cand(1) })], 60_000, ContinuityPolicy::Strip,
    ContinuityOutcome::Strip
)]
fn wait_then_strip_or_fail(
    #[case] candidates: Vec<CandidateFacts>,
    #[case] ttft_remaining_ms: u64,
    #[case] policy: ContinuityPolicy,
    #[case] want: ContinuityOutcome,
) {
    assert_eq!(
        continuity_outcome(&pinned(candidates), NOW, ttft_remaining_ms, policy),
        want
    );
}

#[test]
fn unconstrained_request_proceeds() {
    let request = input(vec![cooling(1, NOW + 1)], Strategy::LeastBusy);
    assert_eq!(
        continuity_outcome(&request, NOW, 0, ContinuityPolicy::Fail),
        ContinuityOutcome::Proceed
    );
}

#[test]
fn provider_family_domain_spans_credentials() {
    let claude = |n: u128, f: CandidateFacts| CandidateFacts {
        provider_family: "anthropic".to_owned(),
        credential: Some(cred(n)),
        ..f
    };
    let request = SelectionInput {
        continuity: Some(ContinuityDomain::ProviderFamily("anthropic".to_owned())),
        ..input(
            vec![
                claude(1, cooling(1, NOW + 900)),
                cand(2),
                claude(3, cooling(3, NOW + 200)),
            ],
            Strategy::LeastBusy,
        )
    };
    assert_eq!(
        continuity_outcome(&request, NOW, 1_000, ContinuityPolicy::Fail),
        ContinuityOutcome::WaitUntil(NOW + 200)
    );
}
