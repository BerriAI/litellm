//! Continuation of stored Responses (plan P4 Task 7; design §8.15, Review Focus 1).

use std::sync::atomic::Ordering;

use litellm_app::admission::AdmissionFailure;
use litellm_app::error::AppError;
use litellm_domain::ids::ResponseId;
use litellm_domain::state::response::ResponseState;
use serde_json::json;
use ulid::Ulid;

use super::{
    MODEL, PRICED_MODEL, ask, complete, create, create_as, id_of, items, member_key,
    other_team_key, row, seed, world,
};
use crate::app::inference::rig::{STUB_RESPONSES, closed_base};
use crate::support::bounded;

fn not_found<T: std::fmt::Debug>(result: &Result<T, AppError>) -> bool {
    matches!(
        result,
        Err(AppError::Admission(
            AdmissionFailure::PreviousResponseNotFound
        ))
    )
}

fn follow_up(parent: &str) -> serde_json::Value {
    json!({"model": MODEL, "input": "and then?", "previous_response_id": parent})
}

#[tokio::test]
async fn continuation_requires_same_team_and_owner() {
    bounded(async {
        let mut w = world("resp_visibility").await;
        let first = complete(create(&w.rig, ask("hi")).await.unwrap());
        let colleague = member_key(&w.rig, "colleague@example.test").await;
        let outsider = other_team_key(&mut w.rig, "elsewhere").await;
        let calls = w.rig.stub_responses.calls.load(Ordering::SeqCst);
        let by_colleague = create_as(&w.rig, &colleague, follow_up(&first.id)).await;
        let by_outsider = create_as(&w.rig, &outsider, follow_up(&first.id)).await;
        let unknown = create(
            &w.rig,
            follow_up(&ResponseId::from_ulid(Ulid::new()).to_string()),
        )
        .await;
        let foreign_format = create(&w.rig, follow_up("resp_not-an-id")).await;
        assert!(not_found(&by_colleague), "{by_colleague:?}");
        assert!(not_found(&by_outsider), "{by_outsider:?}");
        assert!(not_found(&unknown), "{unknown:?}");
        assert!(not_found(&foreign_format), "{foreign_format:?}");
        assert_eq!(
            w.rig.stub_responses.calls.load(Ordering::SeqCst),
            calls,
            "no refused continuation reached the upstream"
        );
        let own = complete(create(&w.rig, follow_up(&first.id)).await.unwrap());
        assert_eq!(
            row(&w.rig, &id_of(&own)).await.unwrap().previous_response,
            Some(id_of(&first))
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn only_completed_can_continue_else_400_previous_response_not_completed() {
    bounded(async {
        let mut w = world("resp_only_completed").await;
        let failed = ResponseId::from_ulid(Ulid::new());
        let cut = ResponseId::from_ulid(Ulid::new());
        seed(&w, failed, ResponseState::Failed, 0).await;
        seed(&w, cut, ResponseState::Incomplete, 0).await;
        let colleague = member_key(&w.rig, "colleague@example.test").await;
        let outsider = other_team_key(&mut w.rig, "elsewhere").await;
        for id in [failed, cut] {
            let own = create(&w.rig, follow_up(&id.to_string())).await;
            assert!(
                matches!(
                    own,
                    Err(AppError::Admission(
                        AdmissionFailure::PreviousResponseNotCompleted
                    ))
                ),
                "the creator learns why: {own:?}"
            );
            let other = create_as(&w.rig, &colleague, follow_up(&id.to_string())).await;
            assert!(
                not_found(&other),
                "readability is not eligibility, and a stranger learns nothing: {other:?}"
            );
            let foreign = create_as(&w.rig, &outsider, follow_up(&id.to_string())).await;
            assert!(not_found(&foreign), "{foreign:?}");
        }
        assert_eq!(w.rig.stub_responses.calls.load(Ordering::SeqCst), 0);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn instructions_are_not_inherited_from_parent() {
    bounded(async {
        let w = world("resp_instructions").await;
        let first = complete(
            create(
                &w.rig,
                json!({"model": MODEL, "input": "hi", "instructions": "be the first"}),
            )
            .await
            .unwrap(),
        );
        complete(create(&w.rig, follow_up(&first.id)).await.unwrap());
        complete(
            create(
                &w.rig,
                json!({"model": MODEL, "input": "again", "instructions": "be the third",
                       "previous_response_id": first.id}),
            )
            .await
            .unwrap(),
        );
        let sent = w.rig.stub_responses.requests();
        assert_eq!(
            sent[1].instructions, None,
            "the parent's instructions are not replayed"
        );
        assert_eq!(sent[2].instructions.as_deref(), Some("be the third"));
        for request in &sent[1..] {
            assert_eq!(
                request.previous_response_id, None,
                "the upstream keeps no state"
            );
            assert_eq!(request.store, Some(false));
            let history = serde_json::to_value(request.input.clone().unwrap()).unwrap();
            assert_eq!(
                history.as_array().unwrap().len(),
                3,
                "input, answer, new input: {history}"
            );
            assert_eq!(history[0]["content"], "hi");
            assert_eq!(history[1]["content"][0]["text"], "hello");
        }
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn depth_over_limit_is_rejected_before_admission() {
    bounded(async {
        let w = world("resp_depth").await;
        let limit = w.rig.svc.responses.cfg.max_depth;
        let deepest = ResponseId::from_ulid(Ulid::new());
        seed(&w, deepest, ResponseState::Completed, limit).await;
        let refused = create(&w.rig, follow_up(&deepest.to_string())).await;
        assert!(
            matches!(refused, Err(AppError::InvalidRequest { .. })),
            "{refused:?}"
        );
        assert!(
            w.rig.plans.lock().unwrap().is_empty(),
            "nothing was admitted"
        );
        let shallow = ResponseId::from_ulid(Ulid::new());
        seed(&w, shallow, ResponseState::Completed, limit - 1).await;
        let allowed = complete(
            create(&w.rig, follow_up(&shallow.to_string()))
                .await
                .unwrap(),
        );
        assert_eq!(row(&w.rig, &id_of(&allowed)).await.unwrap().depth, limit);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn snapshot_is_read_once_not_ancestor_walk() {
    bounded(async {
        let w = world("resp_snapshot_once").await;
        let first = complete(create(&w.rig, ask("one")).await.unwrap());
        let second = complete(create(&w.rig, follow_up(&first.id)).await.unwrap());
        let third = complete(create(&w.rig, follow_up(&second.id)).await.unwrap());
        w.rig.store_counts.gets.store(0, Ordering::SeqCst);
        w.rig.store_counts.loads.store(0, Ordering::SeqCst);
        let fourth = complete(create(&w.rig, follow_up(&third.id)).await.unwrap());
        assert_eq!(
            w.rig.store_counts.gets.load(Ordering::SeqCst),
            1,
            "one parent read"
        );
        assert_eq!(
            w.rig.store_counts.loads.load(Ordering::SeqCst),
            1,
            "one batch of items"
        );
        let stored = row(&w.rig, &id_of(&fourth)).await.unwrap();
        assert_eq!(stored.depth, 3);
        assert_eq!(
            items(&w.rig, &stored, false).await.len(),
            7,
            "the snapshot is the whole history: three rounds of input and answer, and the new input"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn continuation_parent_deleted_between_prepare_and_admit_is_404() {
    bounded(async {
        let w = world("resp_delete_race").await;
        let first = complete(create(&w.rig, ask("hi")).await.unwrap());
        let calls = w.rig.stub_responses.calls.load(Ordering::SeqCst);
        let pool = w.rig.stack.fx.h.pool.clone();
        let parent = first.id.clone();
        *w.rig.store_counts.after_get.lock().unwrap() = Some(Box::pin(async move {
            sqlx::query!(
                "UPDATE responses SET deleted_at = now() WHERE id = $1",
                parent
            )
            .execute(&pool)
            .await
            .unwrap();
        }));
        let raced = create(&w.rig, follow_up(&first.id)).await;
        assert!(
            not_found(&raced),
            "the lock in the admission transaction judges the parent again: {raced:?}"
        );
        assert_eq!(w.rig.stub_responses.calls.load(Ordering::SeqCst), calls);
        assert_eq!(
            w.rig.stack.in_state("dispatched").await,
            0,
            "the refused admission left no reservation"
        );
        w.rig.close().await;
    })
    .await;
}

/// Appendix A.3.6 `responses_api_deployment` (ruling 69): a continuation is routed first to the
/// deployment that served its parent, so every link of a chain stays on that deployment while it
/// is healthy, although the group load-balances over two. The parent visibility checks run before
/// routing (`continuation_requires_same_team_and_owner`).
#[tokio::test]
async fn a_continuation_chain_stays_on_the_deployment_that_served_its_parent() {
    bounded(async {
        let mut w = world("resp_origin_pinned").await;
        let second = w
            .rig
            .deployment(w.group, STUB_RESPONSES, closed_base(), PRICED_MODEL)
            .await;
        w.rig.publish().await;
        let mut parent = complete(create(&w.rig, ask("hi")).await.unwrap());
        let origin = row(&w.rig, &id_of(&parent))
            .await
            .unwrap()
            .origin_deployment;
        assert!(
            origin == Some(w.deployment) || origin == Some(second),
            "{origin:?}"
        );
        for _ in 0..6 {
            let next = complete(create(&w.rig, follow_up(&parent.id)).await.unwrap());
            assert_eq!(
                row(&w.rig, &id_of(&next)).await.unwrap().origin_deployment,
                origin
            );
            parent = next;
        }
        w.rig.close().await;
    })
    .await;
}
