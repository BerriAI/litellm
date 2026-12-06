use litellm_domain::ids::{CredentialId, DeploymentId};
use litellm_domain::router::ContinuityDomain;
use litellm_domain::router::health::Admission;
use litellm_domain::router::select::*;
use litellm_domain::router::strategy::Strategy;
use ulid::Ulid;

pub(super) fn dep(n: u128) -> DeploymentId {
    DeploymentId::new(Ulid(n))
}

pub(super) fn cred(n: u128) -> CredentialId {
    CredentialId::new(Ulid(n))
}

pub(super) fn cand(n: u128) -> CandidateFacts {
    CandidateFacts {
        deployment: dep(n),
        credential: Some(cred(n)),
        provider_family: "openai".to_owned(),
        authorized: true,
        enabled: true,
        health: Admission::Admit,
        capacity_ok: true,
        protocols_reachable: true,
        tags: Vec::new(),
        region: None,
        context_window: None,
        weight: 1,
        in_flight: 0,
        ewma_latency_ms: None,
        remaining_rpm: None,
        remaining_tpm: None,
        unit_cost: None,
        lar1_type: None,
    }
}

pub(super) fn input(candidates: Vec<CandidateFacts>, strategy: Strategy) -> SelectionInput {
    SelectionInput {
        candidates,
        continuity: None,
        region: None,
        estimated_tokens: 0,
        origin_target: None,
        affinity_target: None,
        strategy,
        lar1_target: None,
    }
}

pub(super) fn chosen(selection: &Selection) -> Option<DeploymentId> {
    match selection {
        Selection::Chosen { deployment, .. } => Some(*deployment),
        Selection::Empty { .. } => None,
    }
}

pub(super) fn cooling(n: u128, retry_at_ms: u64) -> CandidateFacts {
    CandidateFacts {
        health: Admission::Reject { retry_at_ms },
        ..cand(n)
    }
}

#[test]
fn order_is_fixed() {
    let unauthorized_affinity = SelectionInput {
        affinity_target: Some(dep(1)),
        ..input(
            vec![
                CandidateFacts {
                    authorized: false,
                    ..cand(1)
                },
                cand(2),
            ],
            Strategy::LeastBusy,
        )
    };
    assert_eq!(
        select(&unauthorized_affinity, 0),
        Selection::Chosen {
            deployment: dep(2),
            affinity_hit: false,
            filtered: vec![(dep(1), FilterReason::Unauthorized)],
        }
    );

    let cooling_affinity = SelectionInput {
        affinity_target: Some(dep(1)),
        ..input(vec![cooling(1, 9_000), cand(2)], Strategy::LeastBusy)
    };
    assert_eq!(
        select(&cooling_affinity, 0),
        Selection::Chosen {
            deployment: dep(2),
            affinity_hit: false,
            filtered: vec![(dep(1), FilterReason::CoolingDown { retry_at_ms: 9_000 })],
        }
    );

    let busy_target = CandidateFacts {
        in_flight: 50,
        ..cand(1)
    };
    let affinity_beats_strategy = SelectionInput {
        affinity_target: Some(dep(1)),
        ..input(vec![busy_target, cand(2)], Strategy::LeastBusy)
    };
    assert_eq!(
        select(&affinity_beats_strategy, 0),
        Selection::Chosen {
            deployment: dep(1),
            affinity_hit: true,
            filtered: Vec::new(),
        }
    );
}

/// Appendix A.3.6 `responses_api_deployment`: the parent Response's deployment comes before
/// affinity and the strategy when it passes ①–④, and is ignored (affinity then applies) when it
/// is cooling, outside the continuity domain or not a candidate at all.
#[test]
fn origin_target_comes_before_affinity_only_when_it_passes_every_filter() {
    let busy_origin = CandidateFacts {
        in_flight: 50,
        ..cand(1)
    };
    let origin_first = SelectionInput {
        origin_target: Some(dep(1)),
        affinity_target: Some(dep(2)),
        ..input(vec![busy_origin, cand(2), cand(3)], Strategy::LeastBusy)
    };
    assert_eq!(
        select(&origin_first, 0),
        Selection::Chosen {
            deployment: dep(1),
            affinity_hit: false,
            filtered: Vec::new(),
        }
    );

    let cooling_origin = SelectionInput {
        origin_target: Some(dep(1)),
        affinity_target: Some(dep(2)),
        ..input(
            vec![cooling(1, 9_000), cand(2), cand(3)],
            Strategy::LeastBusy,
        )
    };
    assert_eq!(
        select(&cooling_origin, 0),
        Selection::Chosen {
            deployment: dep(2),
            affinity_hit: true,
            filtered: vec![(dep(1), FilterReason::CoolingDown { retry_at_ms: 9_000 })],
        }
    );

    let foreign_origin = SelectionInput {
        origin_target: Some(dep(1)),
        continuity: Some(ContinuityDomain::Credential(cred(7))),
        ..input(
            vec![
                cand(1),
                CandidateFacts {
                    credential: Some(cred(7)),
                    ..cand(2)
                },
            ],
            Strategy::LeastBusy,
        )
    };
    assert_eq!(chosen(&select(&foreign_origin, 0)), Some(dep(2)));

    let absent_origin = SelectionInput {
        origin_target: Some(dep(9)),
        ..input(vec![cand(1), cand(2)], Strategy::LeastBusy)
    };
    assert!(matches!(
        select(&absent_origin, 0),
        Selection::Chosen {
            affinity_hit: false,
            ..
        }
    ));
    assert!(chosen(&select(&absent_origin, 0)).is_some_and(|d| d != dep(9)));
}

#[test]
fn continuity_filters_before_health() {
    let foreign = CandidateFacts {
        credential: Some(cred(99)),
        ..cooling(2, 1_000)
    };
    let pinned = SelectionInput {
        continuity: Some(ContinuityDomain::Credential(cred(1))),
        ..input(
            vec![cooling(1, 5_000), foreign.clone()],
            Strategy::LeastBusy,
        )
    };
    assert_eq!(
        select(&pinned, 0),
        Selection::Empty {
            reasons: vec![
                (dep(1), FilterReason::CoolingDown { retry_at_ms: 5_000 }),
                (dep(2), FilterReason::OutsideContinuityDomain),
            ],
            earliest_recovery_ms: Some(5_000),
            all_rate_limited: true,
        }
    );

    let same_credential = CandidateFacts {
        credential: Some(cred(1)),
        in_flight: 9,
        ..cand(3)
    };
    let idle_foreign = CandidateFacts {
        credential: Some(cred(99)),
        ..cand(4)
    };
    let by_credential = SelectionInput {
        continuity: Some(ContinuityDomain::Credential(cred(1))),
        ..input(vec![idle_foreign, same_credential], Strategy::LeastBusy)
    };
    assert_eq!(chosen(&select(&by_credential, 0)), Some(dep(3)));

    let bedrock_claude = CandidateFacts {
        provider_family: "anthropic".to_owned(),
        credential: None,
        in_flight: 9,
        ..cand(5)
    };
    let by_family = SelectionInput {
        continuity: Some(ContinuityDomain::ProviderFamily("anthropic".to_owned())),
        ..input(vec![cand(6), bedrock_claude], Strategy::LeastBusy)
    };
    assert_eq!(
        select(&by_family, 0),
        Selection::Chosen {
            deployment: dep(5),
            affinity_hit: false,
            filtered: vec![(dep(6), FilterReason::OutsideContinuityDomain)],
        }
    );
}

#[test]
fn authorization_precedes_continuity() {
    let unauthorized_foreign = CandidateFacts {
        authorized: false,
        credential: Some(cred(99)),
        ..cand(1)
    };
    let request = SelectionInput {
        continuity: Some(ContinuityDomain::Credential(cred(2))),
        ..input(vec![unauthorized_foreign, cand(2)], Strategy::LeastBusy)
    };
    assert_eq!(
        select(&request, 0),
        Selection::Chosen {
            deployment: dep(2),
            affinity_hit: false,
            filtered: vec![(dep(1), FilterReason::Unauthorized)],
        }
    );
}

#[test]
fn region_filter_requires_exact_region() {
    let in_region = |n: u128, region: Option<&str>| CandidateFacts {
        region: region.map(str::to_owned),
        ..cand(n)
    };
    let request = SelectionInput {
        region: Some("eu".to_owned()),
        ..input(
            vec![
                in_region(1, Some("us")),
                in_region(2, None),
                in_region(3, Some("eu")),
            ],
            Strategy::LeastBusy,
        )
    };
    assert_eq!(
        select(&request, 0),
        Selection::Chosen {
            deployment: dep(3),
            affinity_hit: false,
            filtered: vec![
                (dep(1), FilterReason::RegionMismatch),
                (dep(2), FilterReason::RegionMismatch),
            ],
        }
    );
}

#[test]
fn context_window_filter_drops_small_windows() {
    let window = |n: u128, w: Option<u64>| CandidateFacts {
        context_window: w,
        in_flight: u64::try_from(10 - n).unwrap_or(0),
        ..cand(n)
    };
    let request = SelectionInput {
        estimated_tokens: 1_000,
        ..input(
            vec![
                window(1, Some(999)),
                window(2, Some(1_000)),
                window(3, None),
            ],
            Strategy::LeastBusy,
        )
    };
    assert_eq!(
        select(&request, 0),
        Selection::Chosen {
            deployment: dep(3),
            affinity_hit: false,
            filtered: vec![(dep(1), FilterReason::ContextWindowExceeded)],
        }
    );
}

#[test]
fn protocol_unreachable_dropped() {
    let unreachable = CandidateFacts {
        protocols_reachable: false,
        ..cand(1)
    };
    let request = SelectionInput {
        affinity_target: Some(dep(1)),
        ..input(vec![unreachable, cand(2)], Strategy::LeastBusy)
    };
    assert_eq!(
        select(&request, 0),
        Selection::Chosen {
            deployment: dep(2),
            affinity_hit: false,
            filtered: vec![(dep(1), FilterReason::ProtocolUnreachable)],
        }
    );
}

#[test]
fn stage_three_reasons_and_probe_admission() {
    let disabled_and_cooling = CandidateFacts {
        enabled: false,
        ..cooling(1, 4_000)
    };
    let cooling_and_full = CandidateFacts {
        capacity_ok: false,
        ..cooling(2, 4_000)
    };
    let probe = CandidateFacts {
        health: Admission::Probe,
        ..cand(3)
    };
    let request = input(
        vec![disabled_and_cooling, cooling_and_full, probe],
        Strategy::LeastBusy,
    );
    assert_eq!(
        select(&request, 0),
        Selection::Chosen {
            deployment: dep(3),
            affinity_hit: false,
            filtered: vec![
                (dep(1), FilterReason::Disabled),
                (dep(2), FilterReason::CoolingDown { retry_at_ms: 4_000 }),
            ],
        }
    );
}

fn empty_flags(selection: Selection) -> (Option<u64>, bool) {
    match selection {
        Selection::Empty {
            earliest_recovery_ms,
            all_rate_limited,
            ..
        } => (earliest_recovery_ms, all_rate_limited),
        Selection::Chosen { .. } => (Some(u64::MAX), true),
    }
}

fn full(n: u128) -> CandidateFacts {
    CandidateFacts {
        capacity_ok: false,
        ..cand(n)
    }
}

fn exhausted(n: u128) -> CandidateFacts {
    CandidateFacts {
        remaining_rpm: Some(0),
        ..cand(n)
    }
}

#[rstest::rstest]
#[case::nothing(vec![], Strategy::LeastBusy, None, false)]
#[case::all_capacity(vec![full(1), full(2)], Strategy::LeastBusy, None, true)]
#[case::capacity_and_usage(vec![full(1), exhausted(2)], Strategy::UsageBasedV2, None, true)]
#[case::earliest_of_two(vec![cooling(1, 7_000), cooling(2, 3_000)], Strategy::LeastBusy, Some(3_000), true)]
#[case::capacity_and_cooling(vec![full(1), cooling(2, 3_000)], Strategy::LeastBusy, Some(3_000), true)]
#[case::unauthorized_disabled_ignored(
    vec![CandidateFacts { authorized: false, enabled: false, ..cand(1) }, cooling(2, 8_000)],
    Strategy::LeastBusy,
    Some(8_000),
    true
)]
#[case::disabled_and_cooling(
    vec![CandidateFacts { enabled: false, ..cand(1) }, cooling(2, 8_000)],
    Strategy::LeastBusy,
    Some(8_000),
    false
)]
#[case::only_unauthorized(vec![CandidateFacts { authorized: false, ..full(1) }], Strategy::LeastBusy, None, false)]
#[case::disabled_is_not_rate_limited(vec![CandidateFacts { enabled: false, ..cand(1) }, full(2)], Strategy::LeastBusy, None, false)]
fn empty_reports_earliest_recovery_and_rate_limited_flag(
    #[case] candidates: Vec<CandidateFacts>,
    #[case] strategy: Strategy,
    #[case] earliest: Option<u64>,
    #[case] rate_limited: bool,
) {
    let request = input(candidates, strategy);
    assert_eq!(empty_flags(select(&request, 0)), (earliest, rate_limited));
}
