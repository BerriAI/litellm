use std::fmt::Debug;

use litellm_domain::state::InvalidTransition;
use litellm_domain::state::async_job::{self, AsyncJobEvent as JE, AsyncJobState as JS};
use litellm_domain::state::license::*;
use litellm_domain::state::managed_resource::{
    self, BindingEvent as BE, BindingState as BS, MinBindings, ResourceEvent as RE,
    ResourceState as RS, binding_retries_exhausted, binding_transition, bindings_satisfied,
};
use litellm_domain::state::mcp_session::{self, McpSessionEvent as ME, McpSessionState as MS};
use litellm_domain::state::response::{self, ResponseEvent as PE, ResponseState as PS};
use litellm_domain::state::session::{
    self, SessionEvent as SE, SessionState as SS, TurnEvent as TE, TurnState as TS, turn_transition,
};

fn ts(s: &str) -> jiff::Timestamp {
    s.parse().expect("valid RFC 3339 timestamp")
}

type Names<S, E> = (fn(&S) -> &'static str, fn(&E) -> &'static str);

/// Every state x event pair: legal pairs reach exactly the expected target,
/// every other pair is exactly the matching `InvalidTransition`.
fn assert_table<S: Copy + Debug + PartialEq, E: Copy + Debug>(
    states: &[S],
    events: &[E],
    names: Names<S, E>,
    expected: impl Fn(S, E) -> Option<S>,
    actual: impl Fn(S, E) -> Result<S, InvalidTransition>,
) {
    for &s in states {
        for &e in events {
            match expected(s, e) {
                Some(to) => assert_eq!(actual(s, e), Ok(to), "{s:?} + {e:?}"),
                None => assert_eq!(
                    actual(s, e),
                    Err(InvalidTransition {
                        from: names.0(&s),
                        event: names.1(&e)
                    }),
                    "{s:?} + {e:?} must be invalid"
                ),
            }
        }
    }
}

#[test]
fn session_table_is_exhaustive() {
    assert_table(
        &[SS::Connecting, SS::Open, SS::Closing, SS::Closed],
        &[
            SE::Established,
            SE::ConnectFailed,
            SE::CloseRequested,
            SE::UpstreamClosedAndSettled,
        ],
        (SS::name, SE::name),
        |s, e| match (s, e) {
            (SS::Connecting, SE::Established) => Some(SS::Open),
            (SS::Connecting, SE::ConnectFailed) => Some(SS::Closed),
            (SS::Open, SE::CloseRequested) => Some(SS::Closing),
            (SS::Closing, SE::UpstreamClosedAndSettled) => Some(SS::Closed),
            _ => None,
        },
        session::transition,
    );
}

#[test]
fn turn_table_is_exhaustive() {
    assert_table(
        &[TS::Armed, TS::Active, TS::Settling, TS::Settled],
        &[
            TE::ResponseCreated,
            TE::TranscriptionStarted,
            TE::ResponseDone,
            TE::TranscriptionDone,
            TE::WindowExpired,
            TE::SessionClosed,
            TE::SettlementCommitted,
        ],
        (TS::name, TE::name),
        |s, e| match (s, e) {
            (TS::Armed, TE::ResponseCreated | TE::TranscriptionStarted) => Some(TS::Active),
            (
                TS::Armed | TS::Active,
                TE::ResponseDone | TE::TranscriptionDone | TE::WindowExpired | TE::SessionClosed,
            ) => Some(TS::Settling),
            (TS::Settling, TE::SettlementCommitted) => Some(TS::Settled),
            _ => None,
        },
        turn_transition,
    );
}

/// Ruling 130: the one list of the states a job is still in flight in (read live, never deleted),
/// with the wait for client input among them.
#[test]
fn a_job_is_in_flight_while_running_awaiting_input_cancelling_or_finalizing_and_only_then() {
    for (state, in_flight) in [
        (JS::Submitting, false),
        (JS::Running, true),
        (JS::AwaitingInput, true),
        (JS::Cancelling, true),
        (JS::Finalizing, true),
        (JS::Finished, false),
        (JS::FailedToSubmit, false),
        (JS::TimedOut, false),
        (JS::Lost, false),
    ] {
        assert_eq!(state.in_flight(), in_flight, "{state:?}");
    }
}

#[test]
fn async_job_table_is_exhaustive() {
    assert_table(
        &[
            JS::Submitting,
            JS::Running,
            JS::AwaitingInput,
            JS::Cancelling,
            JS::Finalizing,
            JS::Finished,
            JS::FailedToSubmit,
            JS::TimedOut,
            JS::Lost,
        ],
        &[
            JE::ProviderAccepted,
            JE::SubmitFailed,
            JE::PollRunning,
            JE::InputRequired,
            JE::InputProvided,
            JE::CancelRequested {
                provider_terminal: false,
            },
            JE::CancelRequested {
                provider_terminal: true,
            },
            JE::PollTerminal,
            JE::FinalizeOk,
            JE::FinalizeFailed,
            JE::DeadlinePassed,
            JE::PollNotFound,
            JE::EvidenceSubmitted,
        ],
        (JS::name, JE::name),
        |s, e| match (s, e) {
            (JS::Submitting, JE::ProviderAccepted) => Some(JS::Running),
            (JS::Submitting, JE::SubmitFailed) => Some(JS::FailedToSubmit),
            (JS::Running, JE::PollRunning) => Some(JS::Running),
            (JS::Running, JE::InputRequired) => Some(JS::AwaitingInput),
            (JS::AwaitingInput, JE::InputProvided) => Some(JS::Running),
            (JS::AwaitingInput, JE::PollTerminal) => Some(JS::Finalizing),
            (JS::AwaitingInput, JE::DeadlinePassed) => Some(JS::TimedOut),
            (
                JS::AwaitingInput,
                JE::CancelRequested {
                    provider_terminal: false,
                },
            ) => Some(JS::Cancelling),
            (
                JS::AwaitingInput,
                JE::CancelRequested {
                    provider_terminal: true,
                },
            ) => Some(JS::Finalizing),
            (
                JS::Running,
                JE::CancelRequested {
                    provider_terminal: false,
                },
            ) => Some(JS::Cancelling),
            (
                JS::Running,
                JE::CancelRequested {
                    provider_terminal: true,
                },
            ) => Some(JS::Finalizing),
            (JS::Cancelling, JE::PollRunning | JE::CancelRequested { .. }) => Some(JS::Cancelling),
            (JS::Running | JS::Cancelling, JE::PollTerminal) => Some(JS::Finalizing),
            (JS::Finalizing, JE::FinalizeOk) => Some(JS::Finished),
            (JS::Finalizing, JE::FinalizeFailed) => Some(JS::Finalizing),
            (JS::Running | JS::Cancelling | JS::Finalizing, JE::DeadlinePassed) => {
                Some(JS::TimedOut)
            }
            (JS::Running | JS::Cancelling, JE::PollNotFound) => Some(JS::Lost),
            (JS::TimedOut | JS::Lost, JE::EvidenceSubmitted) => Some(JS::Finished),
            _ => None,
        },
        async_job::transition,
    );
}

#[test]
fn managed_resource_table_is_exhaustive() {
    assert_table(
        &[
            RS::Creating,
            RS::Active,
            RS::Deleting,
            RS::Deleted,
            RS::Orphaned,
        ],
        &[
            RE::BindingsSatisfied,
            RE::BindingsInsufficient,
            RE::CreatingTimedOut,
            RE::Delete,
            RE::Expired,
            RE::TeamDeleted,
            RE::AllBindingsGone,
            RE::RetriesExhausted,
            RE::ReconcileDeleted,
            RE::AdminAbandon,
        ],
        (RS::name, RE::name),
        |s, e| match (s, e) {
            (RS::Creating, RE::BindingsSatisfied) => Some(RS::Active),
            (RS::Creating, RE::BindingsInsufficient | RE::CreatingTimedOut) => Some(RS::Deleting),
            (RS::Active, RE::Delete | RE::Expired | RE::TeamDeleted) => Some(RS::Deleting),
            (RS::Deleting, RE::AllBindingsGone) => Some(RS::Deleted),
            (RS::Deleting, RE::RetriesExhausted) => Some(RS::Orphaned),
            (RS::Orphaned, RE::ReconcileDeleted | RE::AdminAbandon) => Some(RS::Deleted),
            _ => None,
        },
        managed_resource::transition,
    );
}

#[test]
fn binding_table_is_exhaustive() {
    assert_table(
        &[
            BS::Creating,
            BS::Active,
            BS::Deleting,
            BS::Deleted,
            BS::Failed,
        ],
        &[
            BE::Created,
            BE::CreateFailed,
            BE::Delete,
            BE::DeleteSucceeded,
            BE::DeleteFailed,
        ],
        (BS::name, BE::name),
        |s, e| match (s, e) {
            (BS::Creating, BE::Created) => Some(BS::Active),
            (BS::Creating, BE::CreateFailed) => Some(BS::Failed),
            (BS::Active, BE::Delete) => Some(BS::Deleting),
            (BS::Deleting, BE::DeleteSucceeded) => Some(BS::Deleted),
            (BS::Deleting, BE::DeleteFailed) => Some(BS::Deleting),
            _ => None,
        },
        binding_transition,
    );
}

#[test]
fn response_table_is_exhaustive() {
    assert_table(
        &[
            PS::Queued,
            PS::InProgress,
            PS::Completed,
            PS::Failed,
            PS::Incomplete,
            PS::Cancelled,
            PS::Deleted,
            PS::Expired,
        ],
        &[
            PE::FirstContent,
            PE::Complete,
            PE::Fail,
            PE::MarkIncomplete,
            PE::Cancel,
            PE::ExecutorLost,
            PE::Delete,
            PE::Expire,
        ],
        (PS::name, PE::name),
        |s, e| match (s, e) {
            (PS::Queued, PE::FirstContent) => Some(PS::InProgress),
            (PS::Queued, PE::Cancel) => Some(PS::Cancelled),
            (PS::Queued | PS::InProgress, PE::Fail | PE::ExecutorLost) => Some(PS::Failed),
            (PS::InProgress, PE::Complete) => Some(PS::Completed),
            (PS::InProgress, PE::MarkIncomplete) => Some(PS::Incomplete),
            (PS::InProgress, PE::Cancel) => Some(PS::Cancelled),
            (PS::Completed | PS::Failed | PS::Incomplete | PS::Cancelled, PE::Delete) => {
                Some(PS::Deleted)
            }
            (PS::Completed | PS::Failed | PS::Incomplete | PS::Cancelled, PE::Expire) => {
                Some(PS::Expired)
            }
            _ => None,
        },
        response::transition,
    );
}

#[test]
fn response_continue_and_read_rules() {
    for s in [
        PS::Queued,
        PS::InProgress,
        PS::Completed,
        PS::Failed,
        PS::Incomplete,
        PS::Cancelled,
        PS::Deleted,
        PS::Expired,
    ] {
        assert_eq!(s.can_continue_from(), s == PS::Completed, "{s:?}");
        let readable = matches!(
            s,
            PS::Completed | PS::Failed | PS::Incomplete | PS::Cancelled
        );
        assert_eq!(s.is_readable(), readable, "{s:?}");
    }
}

#[test]
fn mcp_session_table_is_exhaustive() {
    assert_table(
        &[MS::Active, MS::Terminated],
        &[ME::Terminate],
        (MS::name, ME::name),
        |s, _| (s == MS::Active).then_some(MS::Terminated),
        mcp_session::transition,
    );
}

#[test]
fn names_and_serde_are_stable() {
    let ss: Vec<_> = [SS::Connecting, SS::Open, SS::Closing, SS::Closed]
        .iter()
        .map(SS::name)
        .collect();
    assert_eq!(ss, ["connecting", "open", "closing", "closed"]);
    let se: Vec<_> = [
        SE::Established,
        SE::ConnectFailed,
        SE::CloseRequested,
        SE::UpstreamClosedAndSettled,
    ]
    .iter()
    .map(SE::name)
    .collect();
    assert_eq!(
        se,
        [
            "established",
            "connect_failed",
            "close_requested",
            "upstream_closed_and_settled"
        ]
    );
    let tsn: Vec<_> = [TS::Armed, TS::Active, TS::Settling, TS::Settled]
        .iter()
        .map(TS::name)
        .collect();
    assert_eq!(tsn, ["armed", "active", "settling", "settled"]);
    let te: Vec<_> = [
        TE::ResponseCreated,
        TE::TranscriptionStarted,
        TE::ResponseDone,
        TE::TranscriptionDone,
        TE::WindowExpired,
        TE::SessionClosed,
        TE::SettlementCommitted,
    ]
    .iter()
    .map(TE::name)
    .collect();
    assert_eq!(
        te,
        [
            "response_created",
            "transcription_started",
            "response_done",
            "transcription_done",
            "window_expired",
            "session_closed",
            "settlement_committed"
        ]
    );
    let js: Vec<_> = [
        JS::Submitting,
        JS::Running,
        JS::AwaitingInput,
        JS::Cancelling,
        JS::Finalizing,
        JS::Finished,
        JS::FailedToSubmit,
        JS::TimedOut,
        JS::Lost,
    ]
    .iter()
    .map(JS::name)
    .collect();
    assert_eq!(
        js,
        [
            "submitting",
            "running",
            "awaiting_input",
            "cancelling",
            "finalizing",
            "finished",
            "failed_to_submit",
            "timed_out",
            "lost"
        ]
    );
    let je: Vec<_> = [
        JE::ProviderAccepted,
        JE::SubmitFailed,
        JE::PollRunning,
        JE::InputRequired,
        JE::InputProvided,
        JE::CancelRequested {
            provider_terminal: true,
        },
        JE::PollTerminal,
        JE::FinalizeOk,
        JE::FinalizeFailed,
        JE::DeadlinePassed,
        JE::PollNotFound,
        JE::EvidenceSubmitted,
    ]
    .iter()
    .map(JE::name)
    .collect();
    assert_eq!(
        je,
        [
            "provider_accepted",
            "submit_failed",
            "poll_running",
            "input_required",
            "input_provided",
            "cancel_requested",
            "poll_terminal",
            "finalize_ok",
            "finalize_failed",
            "deadline_passed",
            "poll_not_found",
            "evidence_submitted"
        ]
    );
    let rs: Vec<_> = [
        RS::Creating,
        RS::Active,
        RS::Deleting,
        RS::Deleted,
        RS::Orphaned,
    ]
    .iter()
    .map(RS::name)
    .collect();
    assert_eq!(
        rs,
        ["creating", "active", "deleting", "deleted", "orphaned"]
    );
    let re: Vec<_> = [
        RE::BindingsSatisfied,
        RE::BindingsInsufficient,
        RE::CreatingTimedOut,
        RE::Delete,
        RE::Expired,
        RE::TeamDeleted,
        RE::AllBindingsGone,
        RE::RetriesExhausted,
        RE::ReconcileDeleted,
        RE::AdminAbandon,
    ]
    .iter()
    .map(RE::name)
    .collect();
    assert_eq!(
        re,
        [
            "bindings_satisfied",
            "bindings_insufficient",
            "creating_timed_out",
            "delete",
            "expired",
            "team_deleted",
            "all_bindings_gone",
            "retries_exhausted",
            "reconcile_deleted",
            "admin_abandon"
        ]
    );
    let bs: Vec<_> = [
        BS::Creating,
        BS::Active,
        BS::Deleting,
        BS::Deleted,
        BS::Failed,
    ]
    .iter()
    .map(BS::name)
    .collect();
    assert_eq!(bs, ["creating", "active", "deleting", "deleted", "failed"]);
    let be: Vec<_> = [
        BE::Created,
        BE::CreateFailed,
        BE::Delete,
        BE::DeleteSucceeded,
        BE::DeleteFailed,
    ]
    .iter()
    .map(BE::name)
    .collect();
    assert_eq!(
        be,
        [
            "created",
            "create_failed",
            "delete",
            "delete_succeeded",
            "delete_failed"
        ]
    );
    let ps: Vec<_> = [
        PS::Queued,
        PS::InProgress,
        PS::Completed,
        PS::Failed,
        PS::Incomplete,
        PS::Cancelled,
        PS::Deleted,
        PS::Expired,
    ]
    .iter()
    .map(PS::name)
    .collect();
    assert_eq!(
        ps,
        [
            "queued",
            "in_progress",
            "completed",
            "failed",
            "incomplete",
            "cancelled",
            "deleted",
            "expired"
        ]
    );
    let pe: Vec<_> = [
        PE::FirstContent,
        PE::Complete,
        PE::Fail,
        PE::MarkIncomplete,
        PE::Cancel,
        PE::ExecutorLost,
        PE::Delete,
        PE::Expire,
    ]
    .iter()
    .map(PE::name)
    .collect();
    assert_eq!(
        pe,
        [
            "first_content",
            "complete",
            "fail",
            "mark_incomplete",
            "cancel",
            "executor_lost",
            "delete",
            "expire"
        ]
    );
    assert_eq!(
        [MS::Active.name(), MS::Terminated.name()],
        ["active", "terminated"]
    );
    assert_eq!(ME::Terminate.name(), "terminate");
    let ls: Vec<_> = [
        LicenseState::Community,
        LicenseState::Pending,
        LicenseState::Valid,
        LicenseState::Expiring,
        LicenseState::Grace,
        LicenseState::OverLimitGrace,
        LicenseState::Lapsed,
    ]
    .iter()
    .map(LicenseState::name)
    .collect();
    assert_eq!(
        ls,
        [
            "community",
            "pending",
            "valid",
            "expiring",
            "grace",
            "over_limit_grace",
            "lapsed"
        ]
    );
    assert_eq!(
        serde_json::to_string(&LicenseState::OverLimitGrace).expect("serialize"),
        r#""over_limit_grace""#
    );
    assert_eq!(
        serde_json::to_string(&JS::FailedToSubmit).expect("serialize"),
        r#""failed_to_submit""#
    );
    assert_eq!(
        serde_json::from_str::<PS>(r#""in_progress""#).expect("deserialize"),
        PS::InProgress
    );
    assert_eq!(
        serde_json::to_string(&MinBindings::Any).expect("serialize"),
        r#""any""#
    );
}

fn facts() -> LicenseFacts {
    LicenseFacts {
        not_before: ts("2026-11-01T00:00:00Z"),
        expires_at: ts("2027-11-01T00:00:00Z"),
        grace_days: 14,
        over_limit_since: None,
        srl_pending: false,
    }
}

#[rstest::rstest]
#[case("2027-10-01T00:00:00Z", LicenseState::Valid)]
#[case("2027-10-02T00:00:00Z", LicenseState::Expiring)]
#[case("2027-11-01T00:00:00Z", LicenseState::Grace)]
#[case("2027-11-15T00:00:00Z", LicenseState::Lapsed)]
fn license_states_follow_section_8_17_10(#[case] t: &str, #[case] want: LicenseState) {
    assert_eq!(evaluate_state(&LicenseInput::Present(facts()), ts(t)), want);
}

#[test]
fn revocation_goes_straight_to_community_and_over_limit_has_30_days() {
    assert_eq!(
        evaluate_state(
            &LicenseInput::Invalid(LicenseInvalidity::Revoked),
            ts("2027-01-01T00:00:00Z")
        ),
        LicenseState::Community
    );
    let f = LicenseFacts {
        over_limit_since: Some(ts("2027-01-01T00:00:00Z")),
        ..facts()
    };
    assert_eq!(
        evaluate_state(
            &LicenseInput::Present(f.clone()),
            ts("2027-01-30T23:59:59Z")
        ),
        LicenseState::OverLimitGrace
    );
    assert_eq!(
        evaluate_state(&LicenseInput::Present(f), ts("2027-01-31T00:00:00Z")),
        LicenseState::Lapsed
    );
    assert!(!LicenseState::Lapsed.controlled_features_available());
    assert!(LicenseState::Grace.controlled_features_available());
}

#[test]
fn license_absent_invalid_and_pending_inputs() {
    let t = ts("2027-01-01T00:00:00Z");
    assert_eq!(
        evaluate_state(&LicenseInput::Absent, t),
        LicenseState::Community
    );
    for inv in [
        LicenseInvalidity::Revoked,
        LicenseInvalidity::SignatureInvalid,
        LicenseInvalidity::InstallIdMismatch,
    ] {
        assert_eq!(
            evaluate_state(&LicenseInput::Invalid(inv), t),
            LicenseState::Community
        );
    }
    // before not_before, and srl_pending, both win over expiry evaluation
    assert_eq!(
        evaluate_state(&LicenseInput::Present(facts()), ts("2026-10-31T23:59:59Z")),
        LicenseState::Pending
    );
    assert_eq!(
        evaluate_state(&LicenseInput::Present(facts()), ts("2026-11-01T00:00:00Z")),
        LicenseState::Valid
    );
    let pending = LicenseFacts {
        srl_pending: true,
        ..facts()
    };
    assert_eq!(
        evaluate_state(&LicenseInput::Present(pending), t),
        LicenseState::Pending
    );
}

#[test]
fn over_limit_applies_to_valid_and_expiring_only() {
    // Expiring + over limit still within 30 days -> OverLimitGrace
    let f = LicenseFacts {
        over_limit_since: Some(ts("2027-10-05T00:00:00Z")),
        ..facts()
    };
    assert_eq!(
        evaluate_state(
            &LicenseInput::Present(f.clone()),
            ts("2027-10-10T00:00:00Z")
        ),
        LicenseState::OverLimitGrace
    );
    // Grace + over limit: the expiry state wins (grace is already a grace state)
    assert_eq!(
        evaluate_state(
            &LicenseInput::Present(f.clone()),
            ts("2027-11-02T00:00:00Z")
        ),
        LicenseState::Grace
    );
    // Lapsed stays lapsed
    assert_eq!(
        evaluate_state(&LicenseInput::Present(f), ts("2027-12-01T00:00:00Z")),
        LicenseState::Lapsed
    );
}

#[test]
fn controlled_features_available_matrix() {
    for (s, want) in [
        (LicenseState::Community, false),
        (LicenseState::Pending, false),
        (LicenseState::Valid, true),
        (LicenseState::Expiring, true),
        (LicenseState::Grace, true),
        (LicenseState::OverLimitGrace, true),
        (LicenseState::Lapsed, false),
    ] {
        assert_eq!(s.controlled_features_available(), want, "{s:?}");
    }
}

#[test]
fn binding_retry_limit_is_24_attempts_or_7_days() {
    let t0 = ts("2026-11-01T00:00:00Z");
    assert!(!binding_retries_exhausted(
        23,
        t0,
        ts("2026-11-07T23:59:59Z")
    ));
    assert!(binding_retries_exhausted(
        24,
        t0,
        ts("2026-11-02T00:00:00Z")
    ));
    assert!(binding_retries_exhausted(1, t0, ts("2026-11-08T00:00:00Z")));
}

#[test]
fn bindings_satisfied_rules() {
    assert!(bindings_satisfied(1, 3, MinBindings::Any));
    assert!(!bindings_satisfied(2, 3, MinBindings::All));
    assert!(!bindings_satisfied(0, 0, MinBindings::All));
    assert!(!bindings_satisfied(0, 0, MinBindings::Any));
    assert!(bindings_satisfied(3, 3, MinBindings::All));
    assert!(!bindings_satisfied(0, 3, MinBindings::Any));
    assert!(!bindings_satisfied(0, 3, MinBindings::All));
    assert!(bindings_satisfied(3, 3, MinBindings::Any));
}
