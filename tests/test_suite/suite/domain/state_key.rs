use litellm_domain::state::InvalidTransition;
use litellm_domain::state::api_key::{
    ApiKeyEvent as E, ApiKeyState as S, BlockReason as R, BlockReasons, KeyCascade, transition,
};
use litellm_domain::state::deployment::{self, AdminEvent, AdminState};
use litellm_domain::state::plugin::{FailureMode, PluginFault, PluginOutcome, fold};
use litellm_domain::state::request::{self, RequestEvent as RE, RequestState as RS};

fn blocked(rs: &[R]) -> S {
    let mut s = S::Blocked(BlockReasons::single(rs[0]));
    for r in &rs[1..] {
        s = transition(&s, &E::Block(*r)).expect("block on blocked is legal");
    }
    s
}

#[test]
fn api_key_transition_table_is_exhaustive() {
    let states = vec![
        S::PendingClaim,
        S::Active,
        S::Rotating,
        blocked(&[R::Admin]),
        blocked(&[R::OwnerDisabled]),
        blocked(&[R::Admin, R::OwnerDisabled]),
        S::Expired,
        S::Revoked,
    ];
    let events = vec![
        E::Claim,
        E::ClaimExpired,
        E::CancelClaim,
        E::Rotate,
        E::GraceElapsed,
        E::Revoke,
        E::Block(R::Admin),
        E::Block(R::OwnerDisabled),
        E::Unblock(R::Admin),
        E::Unblock(R::OwnerDisabled),
        E::Expire,
    ];
    let expected = |s: &S, e: &E| -> Option<S> {
        match (s, e) {
            (S::PendingClaim, E::Claim) => Some(S::Active),
            (S::PendingClaim, E::ClaimExpired) => Some(S::Expired),
            (S::PendingClaim, E::CancelClaim) => Some(S::Revoked),
            (S::Active, E::Rotate) => Some(S::Rotating),
            (S::Active | S::Rotating | S::Blocked(_), E::Revoke) => Some(S::Revoked),
            (S::Active | S::Blocked(_), E::Expire) => Some(S::Expired),
            (S::Rotating, E::GraceElapsed) => Some(S::Expired),
            (S::Active, E::Block(r)) => Some(blocked(&[*r])),
            (S::Rotating, E::Block(_)) => Some(S::Revoked),
            (S::Blocked(rs), E::Block(r)) => {
                let mut v: Vec<R> = rs.iter().copied().collect();
                if !v.contains(r) {
                    v.push(*r);
                }
                Some(blocked(&v))
            }
            (S::Blocked(rs), E::Unblock(r)) if rs.contains(*r) => {
                let rest: Vec<R> = rs.iter().copied().filter(|x| x != r).collect();
                Some(if rest.is_empty() {
                    S::Active
                } else {
                    blocked(&rest)
                })
            }
            _ => None,
        }
    };
    for s in &states {
        for e in &events {
            match expected(s, e) {
                Some(to) => assert_eq!(transition(s, e).expect("legal"), to, "{s:?} + {e:?}"),
                None => assert_eq!(
                    transition(s, e),
                    Err(InvalidTransition {
                        from: s.name(),
                        event: e.name()
                    }),
                    "{s:?} + {e:?} must be invalid"
                ),
            }
        }
    }
}

#[test]
fn only_active_and_rotating_keys_authenticate() {
    assert!(S::Active.can_authenticate() && S::Rotating.can_authenticate());
    for s in [
        S::PendingClaim,
        blocked(&[R::Admin]),
        S::Expired,
        S::Revoked,
    ] {
        assert!(!s.can_authenticate());
    }
}

#[test]
fn terminal_states_are_expired_and_revoked_only() {
    assert!(S::Expired.is_terminal() && S::Revoked.is_terminal());
    for s in [
        S::PendingClaim,
        S::Active,
        S::Rotating,
        blocked(&[R::Admin]),
    ] {
        assert!(!s.is_terminal());
    }
}

#[test]
fn state_and_event_names_are_stable() {
    let names: Vec<_> = [
        S::PendingClaim,
        S::Active,
        S::Rotating,
        blocked(&[R::Admin]),
        S::Expired,
        S::Revoked,
    ]
    .iter()
    .map(S::name)
    .collect();
    assert_eq!(
        names,
        [
            "pending_claim",
            "active",
            "rotating",
            "blocked",
            "expired",
            "revoked"
        ]
    );
    let events: Vec<_> = [
        E::Claim,
        E::ClaimExpired,
        E::CancelClaim,
        E::Rotate,
        E::GraceElapsed,
        E::Revoke,
        E::Block(R::Admin),
        E::Unblock(R::Admin),
        E::Expire,
    ]
    .iter()
    .map(E::name)
    .collect();
    assert_eq!(
        events,
        [
            "claim",
            "claim_expired",
            "cancel_claim",
            "rotate",
            "grace_elapsed",
            "revoke",
            "block",
            "unblock",
            "expire"
        ]
    );
}

#[test]
fn restoring_user_keeps_admin_block() {
    let s = blocked(&[R::Admin, R::OwnerDisabled]);
    assert_eq!(
        transition(&s, &E::Unblock(R::OwnerDisabled)).expect("legal"),
        blocked(&[R::Admin])
    );
}

#[test]
fn block_reasons_with_and_without() {
    let one = BlockReasons::single(R::Admin);
    assert_eq!(one.with(R::Admin), one);
    assert_eq!(one.without(R::Admin), None);
    assert_eq!(one.without(R::OwnerDisabled), Some(one.clone()));
    assert!(one.contains(R::Admin) && !one.contains(R::OwnerDisabled));
}

#[test]
fn block_reasons_serde_roundtrip_and_rejects_empty() {
    let s = blocked(&[R::Admin, R::OwnerDisabled]);
    let json = serde_json::to_string(&s).expect("serialize");
    assert_eq!(json, r#"{"blocked":["admin","owner_disabled"]}"#);
    assert_eq!(serde_json::from_str::<S>(&json).expect("roundtrip"), s);
    let err = serde_json::from_str::<S>(r#"{"blocked":[]}"#).expect_err("empty must fail");
    assert!(err.to_string().contains("must not be empty"), "{err}");
    assert!(serde_json::from_str::<BlockReasons>("[]").is_err());
    assert_eq!(
        serde_json::from_str::<S>(r#""pending_claim""#).expect("unit"),
        S::PendingClaim
    );
}

#[test]
fn invalid_transition_message_names_state_and_event() {
    let err = transition(&S::Revoked, &E::Claim).expect_err("illegal");
    assert_eq!(
        err.to_string(),
        "invalid transition: event claim in state revoked"
    );
}

#[test]
fn request_state_table_is_exhaustive() {
    let states = [
        RS::Accepted,
        RS::Admitted,
        RS::Dispatched,
        RS::Streaming,
        RS::Completed,
        RS::Rejected,
        RS::Failed,
        RS::ClientCancelled,
        RS::AbortedByPlugin,
    ];
    let events = [
        RE::Admit,
        RE::Dispatch,
        RE::FirstContent,
        RE::Complete,
        RE::Reject,
        RE::Fail,
        RE::ClientCancel,
        RE::PluginAbort,
    ];
    let expected = |s: RS, e: RE| -> Option<RS> {
        match (s, e) {
            (RS::Accepted, RE::Admit) => Some(RS::Admitted),
            (RS::Accepted, RE::Reject) => Some(RS::Rejected),
            (RS::Admitted, RE::Dispatch) => Some(RS::Dispatched),
            (RS::Admitted | RS::Dispatched | RS::Streaming, RE::Complete) => Some(RS::Completed),
            (RS::Dispatched, RE::FirstContent) => Some(RS::Streaming),
            (RS::Accepted | RS::Admitted | RS::Dispatched | RS::Streaming, RE::Fail) => {
                Some(RS::Failed)
            }
            (RS::Accepted | RS::Admitted | RS::Dispatched | RS::Streaming, RE::ClientCancel) => {
                Some(RS::ClientCancelled)
            }
            (RS::Accepted | RS::Admitted | RS::Dispatched | RS::Streaming, RE::PluginAbort) => {
                Some(RS::AbortedByPlugin)
            }
            _ => None,
        }
    };
    for s in states {
        for e in events {
            match expected(s, e) {
                Some(to) => assert_eq!(request::transition(s, e), Ok(to), "{s:?} + {e:?}"),
                None => assert_eq!(
                    request::transition(s, e),
                    Err(InvalidTransition {
                        from: s.name(),
                        event: e.name()
                    }),
                    "{s:?} + {e:?} must be invalid"
                ),
            }
        }
    }
}

#[test]
fn request_names_and_serde() {
    let states: Vec<_> = [
        RS::Accepted,
        RS::Admitted,
        RS::Dispatched,
        RS::Streaming,
        RS::Completed,
        RS::Rejected,
        RS::Failed,
        RS::ClientCancelled,
        RS::AbortedByPlugin,
    ]
    .iter()
    .map(RS::name)
    .collect();
    assert_eq!(
        states,
        [
            "accepted",
            "admitted",
            "dispatched",
            "streaming",
            "completed",
            "rejected",
            "failed",
            "client_cancelled",
            "aborted_by_plugin"
        ]
    );
    let events: Vec<_> = [
        RE::Admit,
        RE::Dispatch,
        RE::FirstContent,
        RE::Complete,
        RE::Reject,
        RE::Fail,
        RE::ClientCancel,
        RE::PluginAbort,
    ]
    .iter()
    .map(RE::name)
    .collect();
    assert_eq!(
        events,
        [
            "admit",
            "dispatch",
            "first_content",
            "complete",
            "reject",
            "fail",
            "client_cancel",
            "plugin_abort"
        ]
    );
    assert_eq!(
        serde_json::to_string(&RS::ClientCancelled).expect("serialize"),
        r#""client_cancelled""#
    );
}

#[test]
fn block_reasons_iterate_in_set_order() {
    let rs = BlockReasons::single(R::OwnerDisabled).with(R::Admin);
    let order: Vec<R> = rs.iter().copied().collect();
    assert_eq!(order, [R::Admin, R::OwnerDisabled]);
}

#[test]
fn deployment_admin_table_is_exhaustive() {
    use deployment::transition as t;
    assert_eq!(
        t(AdminState::Enabled, AdminEvent::Disable),
        Ok(AdminState::Disabled)
    );
    assert_eq!(
        t(AdminState::Disabled, AdminEvent::Enable),
        Ok(AdminState::Enabled)
    );
    assert_eq!(
        t(AdminState::Enabled, AdminEvent::Enable),
        Err(InvalidTransition {
            from: "enabled",
            event: "enable"
        })
    );
    assert_eq!(
        t(AdminState::Disabled, AdminEvent::Disable),
        Err(InvalidTransition {
            from: "disabled",
            event: "disable"
        })
    );
    assert_eq!(
        serde_json::to_string(&AdminState::Disabled).expect("serialize"),
        r#""disabled""#
    );
}

#[test]
fn plugin_faults_fold_by_failure_mode() {
    assert_eq!(
        fold("pii", Err(PluginFault::Timeout), FailureMode::FailOpen),
        PluginOutcome::Continue
    );
    assert_eq!(
        fold(
            "pii",
            Err(PluginFault::Error("boom".into())),
            FailureMode::FailOpen
        ),
        PluginOutcome::Continue
    );
    assert_eq!(
        fold(
            "pii",
            Err(PluginFault::Error("boom".into())),
            FailureMode::FailClosed
        ),
        PluginOutcome::Reject {
            status: 503,
            message: "plugin pii unavailable".into()
        }
    );
    assert_eq!(
        fold("pii", Err(PluginFault::Timeout), FailureMode::FailClosed),
        PluginOutcome::Reject {
            status: 503,
            message: "plugin pii unavailable".into()
        }
    );
    for mode in [FailureMode::FailOpen, FailureMode::FailClosed] {
        assert_eq!(
            fold("pii", Ok(PluginOutcome::Modify), mode),
            PluginOutcome::Modify
        );
        assert_eq!(
            fold("pii", Ok(PluginOutcome::Continue), mode),
            PluginOutcome::Continue
        );
        let rej = PluginOutcome::Reject {
            status: 400,
            message: "no".into(),
        };
        assert_eq!(fold("pii", Ok(rej.clone()), mode), rej);
    }
}

#[test]
fn key_cascades_cancel_pending_claims_and_revoke_or_block_the_rest() {
    let live = [
        S::PendingClaim,
        S::Active,
        S::Rotating,
        blocked(&[R::Admin]),
        blocked(&[R::OwnerDisabled]),
    ];
    for s in &live {
        let pending = matches!(s, S::PendingClaim);
        let revoke = KeyCascade::Revoke.event(s);
        assert_eq!(
            revoke,
            if pending { E::CancelClaim } else { E::Revoke },
            "{s:?}"
        );
        assert_eq!(transition(s, &revoke), Ok(S::Revoked), "{s:?}");
        let disable = KeyCascade::OwnerDisabled.event(s);
        let want = if pending {
            E::CancelClaim
        } else {
            E::Block(R::OwnerDisabled)
        };
        assert_eq!(disable, want, "{s:?}");
    }
    let owner_disabled = |s: &S| transition(s, &KeyCascade::OwnerDisabled.event(s));
    assert_eq!(owner_disabled(&S::Active), Ok(blocked(&[R::OwnerDisabled])));
    assert_eq!(
        owner_disabled(&blocked(&[R::Admin])),
        Ok(blocked(&[R::Admin, R::OwnerDisabled]))
    );
    assert_eq!(
        owner_disabled(&blocked(&[R::OwnerDisabled])),
        Ok(blocked(&[R::OwnerDisabled]))
    );
    assert_eq!(owner_disabled(&S::Rotating), Ok(S::Revoked));
    assert_eq!(owner_disabled(&S::PendingClaim), Ok(S::Revoked));
    // Terminal keys are never selected by a cascade; the transition table refuses them.
    for s in [S::Expired, S::Revoked] {
        assert!(owner_disabled(&s).is_err());
        assert!(transition(&s, &KeyCascade::Revoke.event(&s)).is_err());
    }
}
