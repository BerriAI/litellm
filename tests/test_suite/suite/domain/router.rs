use litellm_domain::router::cooldown::*;
use litellm_domain::router::health::*;
use litellm_domain::state::InvalidTransition;

fn inp(status: u16, class: FailureClass, single: bool, req: u64, fail: u64) -> CooldownInput {
    CooldownInput {
        status,
        class,
        single,
        lone: single,
        allowed_fails: None,
        minute: MinuteStats {
            requests: req,
            failures: fail,
        },
    }
}

#[rstest::rstest]
#[case::r1_single_402(inp(402, FailureClass::PaymentRequired, true, 1, 1), false)]
#[case::r1_multi_402_falls_to_r5(inp(402, FailureClass::PaymentRequired, false, 1, 1), true)]
#[case::r2_429_multi(inp(429, FailureClass::RateLimited, false, 1, 1), true)]
#[case::r2_429_single_falls_through(inp(429, FailureClass::RateLimited, true, 3, 1), false)]
#[case::r3_all_fail_1000_single(inp(500, FailureClass::Server, true, 1000, 1000), true)]
#[case::r3_999_not_enough(inp(500, FailureClass::Server, true, 999, 999), false)]
#[case::r3_1000_not_all_failed(inp(500, FailureClass::Server, true, 1000, 999), false)]
#[case::r4_60pct_of_10(inp(500, FailureClass::Server, false, 10, 6), true)]
#[case::r4_exactly_50pct(inp(500, FailureClass::Server, false, 10, 5), false)]
#[case::r4_5_requests_boundary(inp(500, FailureClass::Server, false, 5, 3), true)]
#[case::r4_needs_5_requests(inp(500, FailureClass::Server, false, 4, 3), false)]
#[case::r4_not_single(inp(500, FailureClass::Server, true, 10, 6), false)]
#[case::r4_u64_max_no_overflow(inp(500, FailureClass::Server, false, u64::MAX, u64::MAX), true)]
#[case::zero_samples_retryable(inp(500, FailureClass::Server, false, 0, 0), false)]
#[case::r5_401(inp(401, FailureClass::Auth, true, 1, 1), true)]
#[case::r5_404(inp(404, FailureClass::NotFound, false, 1, 1), true)]
#[case::r0_400_never(inp(400, FailureClass::BadRequest, false, 10, 10), false)]
#[case::r0_403_never(inp(403, FailureClass::Other, false, 10, 10), false)]
#[case::r0_409_never(inp(409, FailureClass::Other, false, 10, 10), false)]
#[case::r0_413_never(inp(413, FailureClass::PayloadTooLarge, false, 10, 10), false)]
#[case::r0_499_never(inp(499, FailureClass::Other, false, 10, 10), false)]
#[case::r0_connection(inp(503, FailureClass::GatewayConnection, false, 10, 10), false)]
#[case::r0_399_passes_filter_not_retryable(inp(399, FailureClass::Other, true, 1, 1), true)]
#[case::r0_500_passes_filter(inp(500, FailureClass::Server, false, 10, 10), true)]
#[case::r6_408_retryable(inp(408, FailureClass::Timeout, true, 1, 1), false)]
#[case::r6_503_single_retryable(inp(503, FailureClass::Server, true, 1, 1), false)]
fn cooldown_rule_table(#[case] i: CooldownInput, #[case] want: bool) {
    assert_eq!(should_cooldown(&i), want);
}

fn with_policy(
    single: bool,
    lone: bool,
    failures: u64,
    policy: AllowedFails,
    status: u16,
    class: FailureClass,
) -> CooldownInput {
    let mut i = inp(status, class, single, 10, failures);
    i.lone = lone;
    i.allowed_fails = Some(policy);
    i
}

#[test]
fn allowed_fails_policy() {
    let p = |limit, configured_for_class| AllowedFails {
        limit,
        configured_for_class,
    };
    let s = FailureClass::Server;
    // lone and class not configured -> never
    assert!(!should_cooldown(&with_policy(
        true,
        true,
        3,
        p(Some(2), false),
        500,
        s
    )));
    // configured: strictly greater than the limit
    assert!(should_cooldown(&with_policy(
        true,
        true,
        3,
        p(Some(2), true),
        500,
        s
    )));
    assert!(!should_cooldown(&with_policy(
        true,
        true,
        2,
        p(Some(2), true),
        500,
        s
    )));
    // not lone: unconfigured class still uses the limit
    assert!(should_cooldown(&with_policy(
        true,
        false,
        3,
        p(Some(2), false),
        500,
        s
    )));
    // no numeric limit -> never
    assert!(!should_cooldown(&with_policy(
        false,
        false,
        9,
        p(None, true),
        500,
        s
    )));
    // rule 0 precedes the policy
    assert!(!should_cooldown(&with_policy(
        false,
        false,
        9,
        p(Some(0), true),
        400,
        FailureClass::BadRequest
    )));
    // policy replaces rules 1-6: 402 single (rule 1) and 401 (rule 5) follow the limit only
    assert!(should_cooldown(&with_policy(
        true,
        false,
        3,
        p(Some(2), true),
        402,
        FailureClass::PaymentRequired
    )));
    assert!(!should_cooldown(&with_policy(
        false,
        false,
        1,
        p(Some(2), true),
        401,
        FailureClass::Auth
    )));
}

#[test]
fn allowed_fails_deployment_wins_over_group() {
    let d = AllowedFails {
        limit: Some(9),
        configured_for_class: true,
    };
    let g = AllowedFails {
        limit: Some(1),
        configured_for_class: false,
    };
    assert_eq!(effective_allowed_fails(Some(d), Some(g)), Some(d));
    assert_eq!(effective_allowed_fails(None, Some(g)), Some(g));
    assert_eq!(effective_allowed_fails(Some(d), None), Some(d));
    assert_eq!(effective_allowed_fails(None, None), None);
}

#[rstest::rstest]
#[case(399, false)]
#[case(400, false)]
#[case(407, false)]
#[case(408, true)]
#[case(409, true)]
#[case(410, false)]
#[case(428, false)]
#[case(429, true)]
#[case(499, false)]
#[case(500, true)]
#[case(599, true)]
fn retryable_status(#[case] status: u16, #[case] want: bool) {
    assert_eq!(is_retryable_status(status), want);
}

#[test]
fn tenant_attribution() {
    use FailureClass::*;
    for c in [BadRequest, ContextWindow, ContentPolicy, PayloadTooLarge] {
        assert!(!counts_toward_failure_rate(c), "{c:?}");
    }
    for c in [
        RateLimited,
        Auth,
        PaymentRequired,
        NotFound,
        Timeout,
        GatewayConnection,
        Server,
        Other,
    ] {
        assert!(counts_toward_failure_rate(c), "{c:?}");
    }
    assert_eq!(cooldown_scope(81, 100), CooldownScope::OrgOnly);
    assert_eq!(cooldown_scope(80, 100), CooldownScope::Global);
    assert_eq!(cooldown_scope(0, 0), CooldownScope::Global);
    assert_eq!(cooldown_scope(1, 1), CooldownScope::OrgOnly);
    assert_eq!(cooldown_scope(u64::MAX, u64::MAX), CooldownScope::OrgOnly);
}

const UNTIL: u64 = 10_000;
const CD: u64 = 5_000;

fn states() -> [HealthState; 3] {
    [
        HealthState::Healthy,
        HealthState::CoolingDown { until_ms: UNTIL },
        HealthState::Probing,
    ]
}

fn events() -> [HealthEvent; 6] {
    [
        // now + CD = 6_000 < UNTIL
        HealthEvent::Trip {
            now_ms: 1_000,
            cooldown_ms: CD,
        },
        // now + CD = 15_000 > UNTIL
        HealthEvent::Trip {
            now_ms: 10_000,
            cooldown_ms: CD,
        },
        HealthEvent::ProbeGranted { now_ms: UNTIL },
        HealthEvent::ProbeGranted { now_ms: UNTIL - 1 },
        HealthEvent::ProbeSucceeded,
        HealthEvent::ProbeFailed {
            now_ms: 20_000,
            cooldown_ms: CD,
        },
    ]
}

fn expected(s: HealthState, e: HealthEvent) -> Option<HealthState> {
    use HealthEvent as E;
    use HealthState as S;
    match (s, e) {
        (
            S::Healthy,
            E::Trip {
                now_ms,
                cooldown_ms,
            },
        ) => Some(S::CoolingDown {
            until_ms: now_ms + cooldown_ms,
        }),
        (
            S::CoolingDown { until_ms },
            E::Trip {
                now_ms,
                cooldown_ms,
            },
        ) => Some(S::CoolingDown {
            until_ms: until_ms.max(now_ms + cooldown_ms),
        }),
        (S::CoolingDown { until_ms }, E::ProbeGranted { now_ms }) if now_ms >= until_ms => {
            Some(S::Probing)
        }
        (S::Probing, E::ProbeSucceeded) => Some(S::Healthy),
        (
            S::Probing,
            E::ProbeFailed {
                now_ms,
                cooldown_ms,
            },
        ) => Some(S::CoolingDown {
            until_ms: now_ms + cooldown_ms,
        }),
        _ => None,
    }
}

#[test]
fn health_table_is_exhaustive() {
    let mut legal = 0;
    for s in states() {
        for e in events() {
            let got = transition(&s, &e);
            match expected(s, e) {
                Some(to) => {
                    legal += 1;
                    assert_eq!(got, Ok(to), "{s:?} + {e:?}");
                }
                None => assert_eq!(
                    got,
                    Err(InvalidTransition {
                        from: s.name(),
                        event: e.name()
                    }),
                    "{s:?} + {e:?} must be invalid"
                ),
            }
        }
    }
    // Healthy-Trip x2, Cooling-Trip x2, Cooling-Granted, Probing-Succeeded, Probing-Failed
    assert_eq!(legal, 7);
}

#[test]
fn health_names_are_distinct_and_stable() {
    let s: Vec<_> = states().iter().map(|s| s.name()).collect();
    assert_eq!(s, ["healthy", "cooling_down", "probing"]);
    let e: Vec<_> = [events()[0], events()[2], events()[4], events()[5]]
        .iter()
        .map(|e| e.name())
        .collect();
    assert_eq!(
        e,
        ["trip", "probe_granted", "probe_succeeded", "probe_failed"]
    );
}

#[test]
fn cooldown_end_overflow_is_an_error_not_a_wrong_value() {
    let trip = HealthEvent::Trip {
        now_ms: u64::MAX,
        cooldown_ms: 1,
    };
    for s in [
        HealthState::Healthy,
        HealthState::CoolingDown { until_ms: UNTIL },
    ] {
        assert_eq!(
            transition(&s, &trip),
            Err(InvalidTransition {
                from: s.name(),
                event: "trip"
            })
        );
    }
    let failed = HealthEvent::ProbeFailed {
        now_ms: u64::MAX,
        cooldown_ms: 1,
    };
    assert_eq!(
        transition(&HealthState::Probing, &failed),
        Err(InvalidTransition {
            from: "probing",
            event: "probe_failed"
        })
    );
    // the exact representable maximum is fine
    assert_eq!(
        transition(
            &HealthState::Healthy,
            &HealthEvent::Trip {
                now_ms: u64::MAX - 1,
                cooldown_ms: 1
            }
        ),
        Ok(HealthState::CoolingDown { until_ms: u64::MAX })
    );
}

#[test]
fn admission_table() {
    let cooling = HealthState::CoolingDown { until_ms: UNTIL };
    for probe in [false, true] {
        assert_eq!(admission(&HealthState::Healthy, 0, probe), Admission::Admit);
        assert_eq!(
            admission(&cooling, UNTIL - 1, probe),
            Admission::Reject { retry_at_ms: UNTIL }
        );
        assert_eq!(
            admission(&HealthState::Probing, 12_345, probe),
            Admission::Reject {
                retry_at_ms: 12_345
            }
        );
    }
    assert_eq!(admission(&cooling, UNTIL, true), Admission::Probe);
    assert_eq!(admission(&cooling, UNTIL + 7, true), Admission::Probe);
    assert_eq!(
        admission(&cooling, UNTIL, false),
        Admission::Reject { retry_at_ms: UNTIL }
    );
    assert_eq!(
        admission(&cooling, UNTIL + 7, false),
        Admission::Reject {
            retry_at_ms: UNTIL + 7
        }
    );
}

#[test]
fn breaker_admits_one_probe_after_cooldown() {
    let s = transition(
        &HealthState::Healthy,
        &HealthEvent::Trip {
            now_ms: 1_000,
            cooldown_ms: DEFAULT_COOLDOWN_MS,
        },
    )
    .unwrap();
    assert_eq!(s, HealthState::CoolingDown { until_ms: 6_000 });
    assert_eq!(
        admission(&s, 5_999, true),
        Admission::Reject { retry_at_ms: 6_000 }
    );
    assert_eq!(
        admission(&s, 6_000, false),
        Admission::Reject { retry_at_ms: 6_000 }
    );
    assert_eq!(admission(&s, 6_000, true), Admission::Probe);
    let p = transition(&s, &HealthEvent::ProbeGranted { now_ms: 6_000 }).unwrap();
    assert_eq!(
        admission(&p, 6_001, true),
        Admission::Reject { retry_at_ms: 6_001 }
    );
    assert_eq!(
        transition(&p, &HealthEvent::ProbeSucceeded).unwrap(),
        HealthState::Healthy
    );
    assert_eq!(
        transition(
            &p,
            &HealthEvent::ProbeFailed {
                now_ms: 7_000,
                cooldown_ms: 5_000
            }
        )
        .unwrap(),
        HealthState::CoolingDown { until_ms: 12_000 }
    );
    assert!(transition(&s, &HealthEvent::ProbeGranted { now_ms: 5_000 }).is_err());
}
