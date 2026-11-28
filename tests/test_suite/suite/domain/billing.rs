use litellm_domain::billing::*;
use litellm_domain::state::InvalidTransition;
use rust_decimal::Decimal;

use BillingEvent as E;
use BillingOpState as S;
use ReservationEffect as R;
use SettlementBasis as B;
use SettlementContract as C;

const STATES: [S; 6] = [
    S::Reserved,
    S::Dispatched,
    S::AsyncPending,
    S::Uncertain,
    S::Settled,
    S::Cancelled,
];

const BASES: [B; 5] = [
    B::Authoritative,
    B::ProvenZero,
    B::ContractEstimated,
    B::PartialEvidence,
    B::Unknown,
];

const CONTRACTS: [C; 2] = [C::Metered, C::PriceContract];

fn froms() -> Vec<Option<S>> {
    std::iter::once(None).chain(STATES.map(Some)).collect()
}

/// Every event; events carrying a basis appear once per basis.
fn events() -> Vec<E> {
    let mut v = vec![
        E::Admit,
        E::Dispatch,
        E::Rebound,
        E::CacheHitSettle,
        E::AbortBeforeDispatch,
        E::LeaseExpired,
        E::SettleNotInvoked,
        E::AsyncJobAccepted,
        E::AsyncCancelRequested,
        E::AsyncJobTimeout,
        E::AsyncJobLost,
        E::Resolve,
        E::ResolveNotExecuted,
    ];
    for b in BASES {
        v.push(E::Accrue { basis: b });
        v.push(E::Settle { basis: b });
        v.push(E::AsyncJobFinished { basis: b });
        v.push(E::SubmitEvidence { basis: b });
    }
    v
}

fn applied(to: S, effect: R, basis: Option<B>) -> Option<BillingOutcome> {
    Some(BillingOutcome::Applied(BillingStep { to, effect, basis }))
}

/// The §8.7.1 transition table, one arm per row. `None` = illegal.
fn expected(from: Option<S>, e: E, c: C) -> Option<BillingOutcome> {
    let priced = c == C::PriceContract;
    match (from, e) {
        (Some(s @ (S::Settled | S::Cancelled)), _) => Some(BillingOutcome::AlreadyFinal(s)),
        (None, E::Admit) => applied(S::Reserved, R::Reserve, None),
        (
            None,
            E::Accrue {
                basis: B::ContractEstimated,
            },
        ) => applied(S::Settled, R::ConvertToSettled, Some(B::ContractEstimated)),
        (Some(S::Reserved), E::Dispatch) => applied(S::Dispatched, R::Keep, None),
        (Some(S::Reserved), E::Rebound) => applied(S::Reserved, R::Increase, None),
        (Some(S::Dispatched), E::Rebound) => applied(S::Dispatched, R::Increase, None),
        (Some(S::Reserved), E::CacheHitSettle) => {
            applied(S::Settled, R::ConvertToSettled, Some(B::ProvenZero))
        }
        (Some(S::Reserved), E::AbortBeforeDispatch) => applied(S::Cancelled, R::Release, None),
        (Some(S::Reserved), E::LeaseExpired) => applied(S::Cancelled, R::Release, None),
        (
            Some(S::Dispatched),
            E::Settle {
                basis: B::Authoritative,
            },
        ) => applied(S::Settled, R::ConvertToSettled, Some(B::Authoritative)),
        // Priced MCP tool: every dispatched outcome is Authoritative at the
        // price-table amount (§8.10.16); other claimed bases are rejected.
        (
            Some(S::Dispatched),
            E::Settle {
                basis: b @ (B::ProvenZero | B::ContractEstimated | B::PartialEvidence),
            },
        ) if !priced => applied(S::Settled, R::ConvertToSettled, Some(b)),
        (Some(S::Dispatched), E::SettleNotInvoked) if !priced => {
            applied(S::Settled, R::ConvertToSettled, Some(B::ProvenZero))
        }
        (Some(S::Dispatched), E::Settle { basis: B::Unknown } | E::LeaseExpired) => {
            if priced {
                applied(S::Settled, R::ConvertToSettled, Some(B::Authoritative))
            } else {
                applied(S::Uncertain, R::Keep, None)
            }
        }
        (Some(S::Dispatched), E::AsyncJobAccepted) if !priced => {
            applied(S::AsyncPending, R::Keep, None)
        }
        (Some(S::AsyncPending), E::AsyncCancelRequested) => applied(S::AsyncPending, R::Keep, None),
        (Some(S::AsyncPending), E::Rebound) => applied(S::AsyncPending, R::Increase, None),
        (
            Some(S::AsyncPending),
            E::AsyncJobFinished {
                basis: b @ (B::Authoritative | B::ProvenZero | B::PartialEvidence),
            },
        ) => applied(S::Settled, R::ConvertToSettled, Some(b)),
        (Some(S::AsyncPending), E::AsyncJobTimeout | E::AsyncJobLost) => {
            applied(S::Uncertain, R::Keep, None)
        }
        (
            Some(S::Uncertain),
            E::SubmitEvidence {
                basis: b @ (B::Authoritative | B::PartialEvidence),
            },
        ) => applied(S::Settled, R::ConvertToSettled, Some(b)),
        (Some(S::Uncertain), E::Resolve) => applied(S::Settled, R::ConvertToSettled, None),
        (Some(S::Uncertain), E::ResolveNotExecuted) => applied(S::Cancelled, R::Release, None),
        _ => None,
    }
}

#[test]
fn billing_transition_table_is_exhaustive() {
    let mut legal = 0;
    for from in froms() {
        for e in events() {
            for c in CONTRACTS {
                let actual = transition(from, &e, c);
                match expected(from, e, c) {
                    Some(outcome) => {
                        legal += 1;
                        assert_eq!(actual, Ok(outcome), "{from:?} + {e:?} under {c:?}");
                    }
                    None => assert_eq!(
                        actual,
                        Err(InvalidTransition {
                            from: from.map_or("none", |s| s.name()),
                            event: e.name(),
                        }),
                        "{from:?} + {e:?} under {c:?} must be invalid"
                    ),
                }
            }
        }
    }
    // 7 froms x 33 events x 2 contracts; guards against an empty table.
    assert_eq!(froms().len() * events().len() * CONTRACTS.len(), 462);
    assert_eq!(legal, 181);
}

#[test]
fn section_11_settlement_matrix_cases() {
    // 429/529 before commit, contract declares no charge -> ProvenZero
    assert_eq!(
        classify(&CallEnd::ErrorBeforeCommit {
            no_charge_declared: true
        }),
        B::ProvenZero
    );
    // Claude Code cancels the stream -> PartialEvidence
    assert_eq!(
        classify(&CallEnd::Partial {
            reason: PartialReason::ClientCancelled
        }),
        B::PartialEvidence
    );
    // estimated upstream completes normally -> ContractEstimated
    assert_eq!(classify(&CallEnd::CompletedEstimated), B::ContractEstimated);
    // kill -9 after dispatch -> Unknown -> uncertain, the only path keeping the reservation
    assert_eq!(classify(&CallEnd::NoEvidence), B::Unknown);
    let step = transition(
        Some(S::Dispatched),
        &E::Settle { basis: B::Unknown },
        C::Metered,
    )
    .unwrap();
    assert_eq!(
        step,
        BillingOutcome::Applied(BillingStep {
            to: S::Uncertain,
            effect: R::Keep,
            basis: None
        })
    );
}

#[test]
fn classify_covers_every_call_end() {
    let cases = [
        (CallEnd::CompletedWithUsage, B::Authoritative),
        (CallEnd::CompletedEstimated, B::ContractEstimated),
        (
            CallEnd::ErrorBeforeCommit {
                no_charge_declared: true,
            },
            B::ProvenZero,
        ),
        // Without a declared no-charge contract, zero cannot be proven.
        (
            CallEnd::ErrorBeforeCommit {
                no_charge_declared: false,
            },
            B::Unknown,
        ),
        (CallEnd::NotInvoked, B::ProvenZero),
        (
            CallEnd::Partial {
                reason: PartialReason::ClientCancelled,
            },
            B::PartialEvidence,
        ),
        (
            CallEnd::Partial {
                reason: PartialReason::StreamInterrupted,
            },
            B::PartialEvidence,
        ),
        (
            CallEnd::Partial {
                reason: PartialReason::PluginAborted,
            },
            B::PartialEvidence,
        ),
        (CallEnd::NoEvidence, B::Unknown),
    ];
    for (end, basis) in cases {
        assert_eq!(classify(&end), basis, "{end:?}");
    }
}

#[test]
fn priced_mcp_tool_never_becomes_uncertain() {
    let s = transition(Some(S::Dispatched), &E::LeaseExpired, C::PriceContract).unwrap();
    assert_eq!(
        s,
        BillingOutcome::Applied(BillingStep {
            to: S::Settled,
            effect: R::ConvertToSettled,
            basis: Some(B::Authoritative)
        })
    );
    // Every state reachable from creation under PriceContract: neither
    // Uncertain nor AsyncPending (whose timeout/loss leads to Uncertain).
    let mut reached = vec![None];
    let mut frontier = vec![None];
    while let Some(from) = frontier.pop() {
        for e in events() {
            if let Ok(BillingOutcome::Applied(step)) = transition(from, &e, C::PriceContract)
                && !reached.contains(&Some(step.to))
            {
                reached.push(Some(step.to));
                frontier.push(Some(step.to));
            }
        }
    }
    reached.sort_by_key(|s| s.map(|s| s.name()));
    assert_eq!(
        reached,
        vec![
            None,
            Some(S::Cancelled),
            Some(S::Dispatched),
            Some(S::Reserved),
            Some(S::Settled),
        ]
    );
}

#[test]
fn terminal_states_return_existing_result() {
    assert_eq!(
        transition(
            Some(S::Settled),
            &E::Settle {
                basis: B::Authoritative
            },
            C::Metered
        )
        .unwrap(),
        BillingOutcome::AlreadyFinal(S::Settled)
    );
    assert_eq!(
        transition(Some(S::Cancelled), &E::Dispatch, C::Metered).unwrap(),
        BillingOutcome::AlreadyFinal(S::Cancelled)
    );
}

#[test]
fn fencing_rules() {
    assert_eq!(
        fencing(
            Some(S::Uncertain),
            &E::SubmitEvidence {
                basis: B::Authoritative
            }
        ),
        Fencing::EvidenceOnly
    );
    assert_eq!(
        fencing(Some(S::AsyncPending), &E::AsyncJobTimeout),
        Fencing::PollGeneration
    );
    assert_eq!(
        fencing(
            Some(S::Dispatched),
            &E::Settle {
                basis: B::Authoritative
            }
        ),
        Fencing::LeaseGeneration
    );
    assert_eq!(fencing(None, &E::Admit), Fencing::None);
}

#[test]
fn fencing_is_exhaustive() {
    for from in froms() {
        for e in events() {
            let want = match (from, e) {
                (None, _) => Fencing::None,
                (_, E::SubmitEvidence { .. }) => Fencing::EvidenceOnly,
                (Some(S::AsyncPending), _) => Fencing::PollGeneration,
                _ => Fencing::LeaseGeneration,
            };
            assert_eq!(fencing(from, &e), want, "{from:?} + {e:?}");
        }
    }
}

#[test]
fn billing_state_names_and_serde_are_snake_case() {
    let names = [
        "reserved",
        "dispatched",
        "async_pending",
        "uncertain",
        "settled",
        "cancelled",
    ];
    for (s, n) in STATES.into_iter().zip(names) {
        assert_eq!(s.name(), n);
        assert_eq!(serde_json::to_string(&s).unwrap(), format!("\"{n}\""));
        assert_eq!(serde_json::from_str::<S>(&format!("\"{n}\"")).unwrap(), s);
    }
    let bases = [
        "authoritative",
        "proven_zero",
        "contract_estimated",
        "partial_evidence",
        "unknown",
    ];
    for (b, n) in BASES.into_iter().zip(bases) {
        assert_eq!(serde_json::to_string(&b).unwrap(), format!("\"{n}\""));
        assert_eq!(serde_json::from_str::<B>(&format!("\"{n}\"")).unwrap(), b);
    }
}

fn d(s: &str) -> Decimal {
    s.parse().unwrap()
}

fn evidence(
    observed_input: Option<u64>,
    forwarded_output: u64,
    f: SafetyFactor,
) -> PartialEvidence {
    PartialEvidence {
        observed_input,
        forwarded_output,
        safety_factor: f,
        reason: PartialReason::ClientCancelled,
    }
}

#[test]
fn partial_evidence_applies_safety_factor_to_forwarded_output() {
    let e = evidence(Some(1_840), 412, SafetyFactor::DEFAULT);
    // ceil(412 x 1.2 = 494.4) = 495; observed input is not scaled
    assert_eq!(
        partial_billable_tokens(&e, 900),
        Ok(PartialTokens {
            input: 1_840,
            output: 495
        })
    );
    assert!(SafetyFactor::new(Decimal::new(99, 2)).is_err());
}

#[test]
fn partial_evidence_edges() {
    // no observed input -> the admitted prompt (one default, review N3); exact product is not
    // rounded up further
    assert_eq!(
        partial_billable_tokens(&evidence(None, 410, SafetyFactor::DEFAULT), 1_234),
        Ok(PartialTokens {
            input: 1_234,
            output: 492
        })
    );
    // factor exactly 1 leaves forwarded output unchanged
    let one = SafetyFactor::new(Decimal::ONE).unwrap();
    assert_eq!(
        partial_billable_tokens(&evidence(Some(7), 9, one), 1_234),
        Ok(PartialTokens {
            input: 7,
            output: 9
        })
    );
    assert_eq!(
        partial_billable_tokens(&evidence(None, 0, SafetyFactor::DEFAULT), 0),
        Ok(PartialTokens {
            input: 0,
            output: 0
        })
    );
    // product fits Decimal but not u64 -> error, never saturated
    let two = SafetyFactor::new(Decimal::TWO).unwrap();
    assert_eq!(
        partial_billable_tokens(&evidence(None, u64::MAX, two), 0),
        Err(BillingRuleError::TokenOverflow)
    );
    // product overflows Decimal -> error
    let huge = SafetyFactor::new(Decimal::MAX).unwrap();
    assert_eq!(
        partial_billable_tokens(&evidence(None, u64::MAX, huge), 0),
        Err(BillingRuleError::TokenOverflow)
    );
}

#[test]
fn safety_factor_invariant_holds_on_construct_and_deserialize() {
    assert_eq!(SafetyFactor::DEFAULT.value(), d("1.2"));
    assert_eq!(SafetyFactor::new(d("1")).unwrap().value(), Decimal::ONE);
    assert_eq!(
        SafetyFactor::new(d("0.99")),
        Err(BillingRuleError::SafetyFactorBelowOne)
    );
    assert_eq!(
        SafetyFactor::new(d("-2")),
        Err(BillingRuleError::SafetyFactorBelowOne)
    );
    let j = serde_json::to_string(&SafetyFactor::DEFAULT).unwrap();
    assert_eq!(j, "\"1.2\"");
    assert_eq!(
        serde_json::from_str::<SafetyFactor>(&j).unwrap(),
        SafetyFactor::DEFAULT
    );
    assert!(serde_json::from_str::<SafetyFactor>("\"0.5\"").is_err());

    let e = evidence(Some(3), 4, SafetyFactor::DEFAULT);
    let ej = serde_json::to_string(&e).unwrap();
    assert_eq!(serde_json::from_str::<PartialEvidence>(&ej).unwrap(), e);
    let bad = ej.replace("\"1.2\"", "\"0.9\"");
    assert_ne!(bad, ej);
    assert!(serde_json::from_str::<PartialEvidence>(&bad).is_err());
}

#[test]
fn billing_rule_error_display() {
    assert_eq!(
        BillingRuleError::SafetyFactorBelowOne.to_string(),
        "safety factor below 1"
    );
    assert_eq!(
        BillingRuleError::TokenOverflow.to_string(),
        "billable token count overflow"
    );
}

#[test]
fn metered_only_and_origin_rules() {
    assert!(ChargePolicy::Billable.counts_toward_budget());
    assert!(!ChargePolicy::MeteredOnly.counts_toward_budget());
    assert!(UsageOrigin::User.counts_as_request());
    assert!(!UsageOrigin::Probe.counts_as_request());
    for o in [
        UsageOrigin::RouterClassifier,
        UsageOrigin::RouterEmbedding,
        UsageOrigin::Compaction,
        UsageOrigin::ShadowEval,
        UsageOrigin::Judge,
        UsageOrigin::Harness,
        UsageOrigin::RagSubcall,
        UsageOrigin::Estimator,
        UsageOrigin::System,
    ] {
        assert!(!o.counts_as_request(), "{o:?}");
    }
}

#[test]
fn roles_slot_and_serde() {
    assert_eq!(Slot::PRIMARY, Slot(0));
    assert_eq!(roles::Slot::PRIMARY, Slot::PRIMARY);
    assert_eq!(serde_json::to_string(&Slot(3)).unwrap(), "3");
    assert_eq!(
        serde_json::to_string(&OperationRole::Attached(AttachedRole::GuardrailPre)).unwrap(),
        "{\"attached\":\"guardrail_pre\"}"
    );
    assert_eq!(
        serde_json::from_str::<OperationRole>("\"storage_accrual\"").unwrap(),
        OperationRole::StorageAccrual
    );
    assert_eq!(
        serde_json::to_string(&OperationRole::Primary).unwrap(),
        "\"primary\""
    );
    assert_eq!(
        serde_json::to_string(&UsageOrigin::RouterClassifier).unwrap(),
        "\"router_classifier\""
    );
    assert_eq!(
        serde_json::to_string(&ChargePolicy::MeteredOnly).unwrap(),
        "\"metered_only\""
    );
    assert_eq!(
        serde_json::to_string(&CredentialSource::Request).unwrap(),
        "\"request\""
    );
    assert_eq!(
        serde_json::from_str::<CredentialSource>("\"deployment\"").unwrap(),
        CredentialSource::Deployment
    );
}

#[test]
fn take_over_rules_by_taker() {
    let refused = |state: S| {
        Err(InvalidTransition {
            from: state.name(),
            event: "take_over",
        })
    };
    for state in STATES {
        // A manual resolution takes over only an uncertain operation (E-T10-2).
        let manual = if state == S::Uncertain {
            Ok(())
        } else {
            refused(state)
        };
        assert_eq!(take_over(state, TakeOver::Resolution), manual, "{state:?}");
        // Recovery takes over a reserved or dispatched operation whose lease expired (D8).
        let expired = if matches!(state, S::Reserved | S::Dispatched) {
            Ok(())
        } else {
            refused(state)
        };
        assert_eq!(
            take_over(
                state,
                TakeOver::Recovery {
                    lease_expired: true
                }
            ),
            expired,
            "{state:?}"
        );
        // A live lease is never taken over by recovery.
        assert_eq!(
            take_over(
                state,
                TakeOver::Recovery {
                    lease_expired: false
                }
            ),
            refused(state),
            "{state:?}"
        );
    }
}

/// E-FR-1 ④: a reserved operation is fenced at generation 0 whatever lease its batch presents.
#[test]
fn reserved_operations_are_fenced_at_generation_zero() {
    assert_eq!(fenced_generation(S::Reserved, 3), 0);
    for from in [
        S::Dispatched,
        S::AsyncPending,
        S::Uncertain,
        S::Settled,
        S::Cancelled,
    ] {
        assert_eq!(fenced_generation(from, 3), 3, "{from:?}");
    }
}

/// E-FR-1 ⑤: only a settlement on authoritative or partial evidence becomes late evidence.
#[test]
fn late_evidence_is_authoritative_or_partial() {
    for basis in BASES {
        let want = matches!(basis, B::Authoritative | B::PartialEvidence).then_some(basis);
        assert_eq!(evidence_basis(&E::Settle { basis }), want, "{basis:?}");
    }
    for event in [E::CacheHitSettle, E::SettleNotInvoked, E::LeaseExpired] {
        assert_eq!(evidence_basis(&event), None, "{event:?}");
    }
}
