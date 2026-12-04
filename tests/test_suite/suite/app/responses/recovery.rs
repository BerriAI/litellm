//! The two recoveries of a background Response (plan P4 Task 9; design §8.18.4.1): the hook of the
//! billing recovery loop for an executor that was lost, and the sweep of cancel requests nobody
//! answered. Both end the resource on the real store, and neither changes a resource that already
//! ended.

use std::sync::Arc;
use std::time::Duration;

use litellm_app::billing::recovery_background::{BackgroundRecovery, CancelSweeper};
use litellm_app::billing::{ExpiredOpHook, RecoveryConfig, RecoveryLoop};
use litellm_app::responses::background::{BackgroundConfig, Close, close_generating};
use litellm_domain::billing::{BillingOpState, SettlementContract};
use litellm_domain::ids::{DeploymentId, InstanceId, OperationId, OrgId, ResponseId};
use litellm_domain::responses::background::Loss;
use litellm_domain::state::response::ResponseState;
use litellm_ports::billing::{ExpireOutcome, ExpiredOp};
use litellm_ports::responses::ResponseRow;
use serde_json::json;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use super::background::{append, queued};
use super::{World, envelope, items, message, row, seed, world};
use crate::app::inference::rig::Scripted;
use crate::support::bounded;

fn op_of(response: Option<ResponseId>) -> ExpiredOp {
    ExpiredOp {
        id: OperationId::new(Ulid::new()),
        state: BillingOpState::Dispatched,
        contract: SettlementContract::Metered,
        generation: 1,
        lease_owner: Some(InstanceId::new(Ulid::new())),
        org: OrgId::new(Ulid::new()),
        deployment: Some(DeploymentId::new(Ulid::new())),
        response,
    }
}

fn hook(w: &World) -> BackgroundRecovery {
    BackgroundRecovery::new(
        Arc::clone(&w.rig.svc.responses.store),
        &BackgroundConfig::default(),
    )
}

async fn current(w: &World, id: &ResponseId) -> ResponseRow {
    row(&w.rig, id).await.unwrap()
}

async fn generating_with_output(w: &World, status: &str) -> ResponseId {
    let id = queued(w, status).await;
    let events = [
        super::background::event(0, "response.created", json!({})),
        super::background::item_done(1, "partial"),
        super::background::delta(2),
    ];
    append(w, &id, &events, true).await;
    id
}

#[tokio::test]
async fn executor_loss_marks_uncertain_and_failed() {
    bounded(async {
        let w = world("bg_recovery_lost").await;
        let id = generating_with_output(&w, "in_progress").await;
        let op = op_of(Some(id));
        for outcome in [
            ExpireOutcome::Uncertain,
            ExpireOutcome::Cancelled,
            ExpireOutcome::SettledByContract,
        ] {
            let target = generating_with_output(&w, "in_progress").await;
            let op = ExpiredOp {
                response: Some(target),
                ..op
            };
            hook(&w).on_expired(&op, outcome).await.unwrap();
            let ended = current(&w, &target).await;
            assert_eq!(ended.status, ResponseState::Failed, "{outcome:?}");
        }
        hook(&w)
            .on_expired(&op, ExpireOutcome::Uncertain)
            .await
            .unwrap();
        let ended = current(&w, &id).await;
        assert_eq!(ended.status, ResponseState::Failed);
        let body = envelope(&w.rig, &ended).await;
        assert_eq!(body["error"]["code"], "gateway_execution_lost");
        assert_eq!(items(&w.rig, &ended, true).await, vec![message("partial")]);
        let read = super::reader(&w.rig)
            .get(
                &*super::principal(&w.rig, &w.rig.stack.key.secret).await,
                &id.to_string(),
            )
            .await
            .unwrap();
        assert_eq!(read.body["status"], "failed");
        assert_eq!(read.body["output"], json!([message("partial")]));
        w.rig.close().await;
    })
    .await;
}

/// User ruling 2026-12-04 (design §8.18.4.1): the item a lost executor left open is kept from its
/// persisted deltas, marked `incomplete`, after the finished ones.
#[tokio::test]
async fn executor_loss_keeps_the_open_item_as_incomplete() {
    bounded(async {
        let w = world("bg_recovery_lost_open").await;
        let id = queued(&w, "in_progress").await;
        let mut events = vec![
            super::background::event(0, "response.created", json!({})),
            super::background::item_done(1, "partial"),
        ];
        events.extend(super::background::open_message(2, 1, &["ke", "pt"]));
        append(&w, &id, &events, true).await;
        hook(&w)
            .on_expired(&op_of(Some(id)), ExpireOutcome::Uncertain)
            .await
            .unwrap();
        let ended = current(&w, &id).await;
        assert_eq!(ended.status, ResponseState::Failed);
        let cut = super::background::folded_message(1, "kept", "incomplete");
        let read = super::reader(&w.rig)
            .get(
                &*super::principal(&w.rig, &w.rig.stack.key.secret).await,
                &id.to_string(),
            )
            .await
            .unwrap();
        assert_eq!(read.body["error"]["code"], "gateway_execution_lost");
        assert_eq!(read.body["output"], json!([message("partial"), cut]));
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_lost_executor_with_a_cancel_request_ends_cancelled_unconfirmed() {
    bounded(async {
        let w = world("bg_recovery_lost_cancel").await;
        let id = generating_with_output(&w, "in_progress").await;
        assert!(w.rig.svc.responses.store.request_cancel(&id).await.unwrap());
        hook(&w)
            .on_expired(&op_of(Some(id)), ExpireOutcome::Uncertain)
            .await
            .unwrap();
        let ended = current(&w, &id).await;
        assert_eq!(ended.status, ResponseState::Cancelled);
        let body = envelope(&w.rig, &ended).await;
        assert_eq!(
            body["incomplete_details"]["reason"],
            "cancellation_unconfirmed"
        );
        assert_eq!(items(&w.rig, &ended, true).await, vec![message("partial")]);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn recovery_hook_leaves_already_terminal_response_untouched() {
    bounded(async {
        let w = world("bg_recovery_terminal").await;
        let id = ResponseId::from_ulid(Ulid::new());
        seed(&w, id, ResponseState::Completed, 0).await;
        let before = current(&w, &id).await;
        hook(&w)
            .on_expired(&op_of(Some(id)), ExpireOutcome::Uncertain)
            .await
            .unwrap();
        assert_eq!(current(&w, &id).await, before);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_hook_ignores_operations_without_a_background_resource() {
    bounded(async {
        let w = world("bg_recovery_foreground").await;
        let missing = ResponseId::from_ulid(Ulid::new());
        for response in [None, Some(missing)] {
            hook(&w)
                .on_expired(&op_of(response), ExpireOutcome::Uncertain)
                .await
                .unwrap();
        }
        let foreground = ResponseId::from_ulid(Ulid::new());
        seed(&w, foreground, ResponseState::Completed, 0).await;
        let before = current(&w, &foreground).await;
        hook(&w)
            .on_expired(&op_of(Some(foreground)), ExpireOutcome::Uncertain)
            .await
            .unwrap();
        assert_eq!(current(&w, &foreground).await, before);
        w.rig.close().await;
    })
    .await;
}

async fn request_cancel_at(w: &World, id: &ResponseId, seconds_ago: i64) {
    assert!(w.rig.svc.responses.store.request_cancel(id).await.unwrap());
    sqlx::query!(
        "UPDATE responses SET cancel_requested_at = now() - $2::bigint * interval '1 second' \
          WHERE id = $1",
        id.to_string(),
        seconds_ago
    )
    .execute(&w.rig.stack.fx.h.pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn cancel_without_executor_response_in_10s_marks_cancelled_unconfirmed() {
    bounded(async {
        let w = world("bg_sweeper").await;
        let sweeper = CancelSweeper::new(
            Arc::clone(&w.rig.svc.responses.store),
            BackgroundConfig::default(),
        );
        let recent = generating_with_output(&w, "in_progress").await;
        request_cancel_at(&w, &recent, 3).await;
        let overdue = generating_with_output(&w, "in_progress").await;
        request_cancel_at(&w, &overdue, 30).await;
        let queued_overdue = queued(&w, "queued").await;
        request_cancel_at(&w, &queued_overdue, 30).await;
        let plain = generating_with_output(&w, "in_progress").await;

        assert_eq!(sweeper.sweep().await, 2);
        for (id, status) in [
            (recent, ResponseState::InProgress),
            (plain, ResponseState::InProgress),
            (overdue, ResponseState::Cancelled),
            (queued_overdue, ResponseState::Cancelled),
        ] {
            assert_eq!(current(&w, &id).await.status, status, "{id}");
        }
        let ended = current(&w, &overdue).await;
        let body = envelope(&w.rig, &ended).await;
        assert_eq!(
            body["incomplete_details"]["reason"],
            "cancellation_unconfirmed"
        );
        assert_eq!(items(&w.rig, &ended, true).await, vec![message("partial")]);
        assert_eq!(
            sweeper.sweep().await,
            0,
            "an ended resource is not swept again"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn the_sweeper_leaves_a_response_the_executor_ended_first() {
    bounded(async {
        let w = world("bg_sweeper_race").await;
        let sweeper = CancelSweeper::new(
            Arc::clone(&w.rig.svc.responses.store),
            BackgroundConfig::default(),
        );
        let id = generating_with_output(&w, "in_progress").await;
        request_cancel_at(&w, &id, 30).await;
        let stale = current(&w, &id).await;
        let ended = close_generating(
            &*w.rig.svc.responses.store,
            &stale,
            Close::Lost(Loss::CancellationUnconfirmed),
            256,
        )
        .await
        .unwrap();
        assert!(ended);
        let settled = current(&w, &id).await;
        assert_eq!(sweeper.sweep().await, 0);
        assert!(
            !close_generating(
                &*w.rig.svc.responses.store,
                &stale,
                Close::Lost(Loss::ExecutorLost),
                256,
            )
            .await
            .unwrap(),
            "a close that read an older version changes nothing"
        );
        assert_eq!(current(&w, &id).await, settled);
        w.rig.close().await;
    })
    .await;
}

async fn persisted(w: &World, id: &ResponseId) {
    super::background::until("the first item is persisted", || async {
        !super::background::stored_events(w, id).await.is_empty()
    })
    .await;
}

#[tokio::test]
async fn late_settlement_after_delete_does_not_resurrect() {
    bounded(async {
        let w = world("bg_late_settle_deleted").await;
        let mut script = vec![
            super::background::opening(),
            super::background::text_delta(),
            super::background::item_finished("kept"),
            Scripted::Pause(Duration::from_millis(1500)),
        ];
        script.extend(
            super::stream_of("kept", &super::background::usage())
                .into_iter()
                .skip(3),
        );
        w.rig.stub_responses.script(script);
        let queued = super::complete(
            super::create(&w.rig, super::background::background("hi"))
                .await
                .unwrap(),
        );
        let id = super::id_of(&queued);
        persisted(&w, &id).await;

        hook(&w)
            .on_expired(&op_of(Some(id)), ExpireOutcome::Uncertain)
            .await
            .unwrap();
        assert_eq!(current(&w, &id).await.status, ResponseState::Failed);
        let caller = super::principal(&w.rig, &w.rig.stack.key.secret).await;
        super::reader(&w.rig)
            .delete(&caller, &id.to_string())
            .await
            .unwrap();
        let deleted = current(&w, &id).await;
        assert!(deleted.deleted_at.is_some());

        super::settled(&w.rig, 1).await;
        assert_eq!(
            current(&w, &id).await,
            deleted,
            "the late settlement of the executor writes nothing over a deleted resource"
        );
        let read = super::reader(&w.rig)
            .get(&caller, &id.to_string())
            .await
            .unwrap_err();
        assert!(
            matches!(read, litellm_app::error::AppError::NotFound),
            "{read:?}"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn executor_loss_through_a_real_expired_ledger_operation() {
    bounded(async {
        let w = world("bg_recovery_real_ledger").await;
        w.rig.stub_responses.script(super::background::stalling());
        let queued = super::complete(
            super::create(&w.rig, super::background::background("hi"))
                .await
                .unwrap(),
        );
        let id = super::id_of(&queued);
        persisted(&w, &id).await;
        let expired = sqlx::query!(
            "UPDATE billing_operations SET lease_until = now() - interval '1 hour'
              WHERE response_id = $1 AND state = 'dispatched'",
            id.to_string()
        )
        .execute(&w.rig.stack.fx.h.pool)
        .await
        .unwrap()
        .rows_affected();
        assert_eq!(
            expired, 1,
            "the executor's operation is dispatched with a live lease"
        );

        let (_feed, health) = litellm_app::ops::PgHealthFeed::channel();
        let stop = CancellationToken::new();
        let task = tokio::spawn(RecoveryLoop::run(
            w.rig.stack.repo.clone(),
            InstanceId::new(Ulid::new()),
            health,
            RecoveryConfig {
                interval: Duration::from_millis(100),
                batch: 100,
                lease_ttl: Duration::from_millis(200),
                paused: false,
            },
            Arc::from(vec![Arc::new(hook(&w)) as Arc<dyn ExpiredOpHook>]),
            stop.clone(),
        ));
        let ended = super::background::until_status(&w, &id, ResponseState::Failed).await;
        stop.cancel();
        task.await.unwrap();

        let body = envelope(&w.rig, &ended).await;
        assert_eq!(body["error"]["code"], "gateway_execution_lost");
        assert_eq!(items(&w.rig, &ended, true).await, vec![message("kept")]);
        let ledger = sqlx::query_scalar!(
            "SELECT state FROM billing_operations WHERE response_id = $1",
            id.to_string()
        )
        .fetch_one(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            ledger, "uncertain",
            "the operation moved before the resource ended"
        );
        w.rig
            .svc
            .responses
            .registry
            .drain(Duration::from_millis(300))
            .await;
        w.rig.close().await;
    })
    .await;
}
