use litellm_domain::responses::background::{
    BackgroundRefusal, CancelAction, Loss, admit_background, cancel_action, is_generating, loss_of,
};
use litellm_domain::responses::{StoreMode, StorePolicy};
use litellm_domain::state::response::{ResponseEvent, ResponseState, transition};

const ALL: [ResponseState; 8] = [
    ResponseState::Queued,
    ResponseState::InProgress,
    ResponseState::Completed,
    ResponseState::Failed,
    ResponseState::Incomplete,
    ResponseState::Cancelled,
    ResponseState::Deleted,
    ResponseState::Expired,
];

#[test]
fn background_requires_store_matrix() {
    let honor = StorePolicy::default();
    let force = StorePolicy::new(StoreMode::ForceFalse, None).unwrap();
    let cases = [
        (Some(true), &honor, true, true),
        (None, &honor, true, true),
        (Some(false), &honor, true, false),
        (Some(true), &force, true, false),
        (None, &force, true, false),
        (Some(true), &honor, false, false),
    ];
    for (requested, policy, owner, allowed) in cases {
        let admitted = admit_background(requested, policy, owner);
        assert_eq!(
            admitted.is_ok(),
            allowed,
            "store {requested:?} policy {policy:?} owner {owner}"
        );
        if !allowed {
            assert_eq!(admitted, Err(BackgroundRefusal::RequiresStore));
        }
    }
}

#[test]
fn state_transitions_follow_response_fsm() {
    for state in ALL {
        let generating = matches!(state, ResponseState::Queued | ResponseState::InProgress);
        assert_eq!(is_generating(state), generating, "{state:?}");
        for requested_background in [true, false] {
            let expected = match (generating, requested_background) {
                (false, _) => CancelAction::Final,
                (true, true) => CancelAction::Request,
                (true, false) => CancelAction::NotBackground,
            };
            assert_eq!(cancel_action(requested_background, state), expected);
        }
        for cancelled in [true, false] {
            let loss = loss_of(state, cancelled);
            if !generating {
                assert_eq!(loss, None, "{state:?} already ended");
                continue;
            }
            let expected = if cancelled {
                Loss::CancellationUnconfirmed
            } else {
                Loss::ExecutorLost
            };
            assert_eq!(loss, Some(expected));
            let ended = transition(state, expected.event()).unwrap();
            assert!(ended.is_readable(), "{state:?} via {:?}", expected.event());
        }
    }
    assert_eq!(Loss::ExecutorLost.event(), ResponseEvent::ExecutorLost);
    assert_eq!(
        transition(ResponseState::Queued, Loss::ExecutorLost.event()).unwrap(),
        ResponseState::Failed
    );
    assert_eq!(
        transition(
            ResponseState::InProgress,
            Loss::CancellationUnconfirmed.event()
        )
        .unwrap(),
        ResponseState::Cancelled
    );
}
