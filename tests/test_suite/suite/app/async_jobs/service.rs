//! Creating, reading, cancelling and deleting jobs through `AsyncJobService`.

use std::sync::atomic::Ordering;

use litellm_app::error::AppError;
use litellm_domain::ids::DeploymentId;
use litellm_domain::jobs::{JobKind, JobTerminal};
use litellm_domain::managed::ManagedId;
use litellm_domain::state::async_job::AsyncJobState;
use ulid::Ulid;

use super::{LEAK, PROVIDER_REF, Poll, StubStatus, leaky, locked, world};
use crate::support::{bounded, capture_logs};

fn is_not_found(error: &AppError) -> bool {
    matches!(error, AppError::NotFound)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn create_hands_off_after_the_commit_and_seals_the_provider_reference() {
    bounded(async {
        let w = world("jobs_create").await;
        let owner = w.owner().await;
        let row = w.create(&owner).await.unwrap();
        assert_eq!(row.state, AsyncJobState::Running);
        assert_eq!(row.kind, JobKind::Batch);
        assert_eq!(row.job.prefix(), "batch");
        assert_eq!(row.owner.team, owner.team);
        assert_eq!(row.owner.user, owner.user);
        assert_eq!(row.key, owner.key.unwrap());
        assert_eq!(w.op_state(row.operation).await, "async_pending");
        assert_eq!(w.stub.submits.load(Ordering::SeqCst), 1);
        let sealed = row.provider_job_ref.clone().unwrap();
        assert!(
            !String::from_utf8_lossy(sealed.as_slice()).contains(PROVIDER_REF),
            "the reference is stored sealed"
        );
        let window = row.deadline_at.as_second() - w.now().as_second();
        assert!(
            (47 * 3600..=48 * 3600 + 5).contains(&window),
            "a batch times out after its window and a day: {window}"
        );
        let (state, _) = w.reservation(row.operation).await;
        assert_eq!(state.as_deref(), Some("held"), "the bound stays reserved");
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn submit_timeout_is_unknown_and_never_retried() {
    bounded(async {
        let w = world("jobs_submit_timeout").await;
        let owner = w.owner().await;
        *locked(&w.stub.submit) = Err(leaky(None, true));
        let error = w.create(&owner).await.unwrap_err();
        assert!(matches!(error, AppError::Upstream(_)), "{error:?}");
        assert_eq!(
            w.stub.submits.load(Ordering::SeqCst),
            1,
            "an upstream that may have started a paid job is not asked again"
        );
        let op = sqlx::query_scalar!(
            "SELECT id FROM billing_operations ORDER BY created_at DESC LIMIT 1"
        )
        .fetch_one(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        let state = sqlx::query_scalar!("SELECT state FROM billing_operations WHERE id = $1", op)
            .fetch_one(&w.rig.stack.fx.h.pool)
            .await
            .unwrap();
        assert_eq!(state, "uncertain");
        let jobs = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM async_jobs"#)
            .fetch_one(&w.rig.stack.fx.h.pool)
            .await
            .unwrap();
        assert_eq!(jobs, 0, "no job, no resource");
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_refusal_the_provider_does_not_bill_settles_proven_zero() {
    bounded(async {
        let w = world("jobs_submit_refused").await;
        let owner = w.owner().await;
        locked(&w.stub.no_charge).insert(400);
        let mut refused = leaky(Some(400), true);
        refused.class = litellm_domain::router::UpstreamErrorClass::BadRequest;
        *locked(&w.stub.submit) = Err(refused);
        let error = w.create(&owner).await.unwrap_err();
        assert!(matches!(error, AppError::Upstream(_)), "{error:?}");
        let row = sqlx::query!(
            "SELECT state, settled_amount FROM billing_operations
              ORDER BY created_at DESC LIMIT 1"
        )
        .fetch_one(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(row.state, "settled");
        assert_eq!(row.settled_amount, Some(rust_decimal::Decimal::ZERO));
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_deployment_outside_the_group_is_refused_before_anything_is_reserved() {
    bounded(async {
        let w = world("jobs_foreign_deployment").await;
        let owner = w.owner().await;
        let mut stranger = w.deployment_row(&owner);
        stranger.id = DeploymentId::new(Ulid::new());
        let error = w
            .rig
            .svc
            .jobs
            .create(
                &*w.stub,
                litellm_app::jobs::async_jobs::JobCreate {
                    principal: &owner,
                    request_id: litellm_domain::ids::RequestId::from_ulid(Ulid::new()),
                    group: w.group,
                    deployment: &stranger,
                    req: &(),
                    admission: w.admission("5"),
                },
            )
            .await
            .unwrap_err();
        assert!(matches!(error, AppError::ModelNotFound), "{error:?}");
        assert_eq!(w.stub.submits.load(Ordering::SeqCst), 0);
        let operations = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM billing_operations"#)
            .fetch_one(&w.rig.stack.fx.h.pool)
            .await
            .unwrap();
        assert_eq!(operations, 0);
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn cancel_is_idempotent_and_does_not_wait_for_provider() {
    bounded(async {
        let w = world("jobs_cancel_idempotent").await;
        let owner = w.owner().await;
        let row = w.create(&owner).await.unwrap();
        let first = w
            .rig
            .svc
            .jobs
            .cancel(JobKind::Batch, row.job.as_str(), &owner)
            .await
            .unwrap();
        let asked = first.cancel_requested_at.expect("the request is recorded");
        assert_eq!(
            first.state,
            AsyncJobState::Running,
            "the poller makes it cancelling"
        );
        let again = w
            .rig
            .svc
            .jobs
            .cancel(JobKind::Batch, row.job.as_str(), &owner)
            .await
            .unwrap();
        assert_eq!(
            again.cancel_requested_at,
            Some(asked),
            "asking again changes nothing"
        );
        assert_eq!(
            w.stub.cancels.load(Ordering::SeqCst),
            0,
            "the provider is not asked in the request"
        );
        assert_eq!(w.op_state(row.operation).await, "async_pending");
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn cancel_on_terminal_job_is_409_job_not_cancellable() {
    bounded(async {
        let w = world("jobs_cancel_terminal").await;
        let owner = w.owner().await;
        let row = w.create(&owner).await.unwrap();
        w.stub.script([Poll::Terminal(JobTerminal::Completed)]);
        w.due(&row.job).await;
        w.pass().await;
        assert_eq!(w.row(&row.job).await.state, AsyncJobState::Finished);
        let error = w
            .rig
            .svc
            .jobs
            .cancel(JobKind::Batch, row.job.as_str(), &owner)
            .await
            .unwrap_err();
        assert!(matches!(error, AppError::JobNotCancellable), "{error:?}");

        let second = w.create(&owner).await.unwrap();
        sqlx::query!(
            "UPDATE async_jobs SET state = 'finalizing' WHERE job_id = $1",
            second.job.as_str()
        )
        .execute(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        let provider_done = w
            .rig
            .svc
            .jobs
            .cancel(JobKind::Batch, second.job.as_str(), &owner)
            .await
            .unwrap_err();
        assert!(
            matches!(provider_done, AppError::JobNotCancellable),
            "{provider_done:?}"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn get_seeing_terminal_only_wakes_the_poller() {
    bounded(async {
        let w = world("jobs_get_wakes").await;
        let owner = w.owner().await;
        let row = w.create(&owner).await.unwrap();
        assert!(row.next_poll_at.unwrap() >= w.now(), "the first poll waits");
        w.stub.script([Poll::Terminal(JobTerminal::Completed)]);
        let view = w
            .rig
            .svc
            .jobs
            .get(&*w.stub, row.job.as_str(), &owner)
            .await
            .unwrap();
        assert_eq!(view.live, Some(StubStatus("done".to_owned())));
        let after = w.row(&row.job).await;
        assert_eq!(
            after.state,
            AsyncJobState::Running,
            "nothing settled in the request"
        );
        assert!(after.next_poll_at.unwrap() <= w.now(), "the job is due now");
        assert_eq!(after.poll_generation, 0, "only a poller claims");
        assert_eq!(w.op_state(row.operation).await, "async_pending");
        assert_eq!(w.stub.finalizes.load(Ordering::SeqCst), 0);
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn webhook_only_wakes_never_settles() {
    bounded(async {
        let w = world("jobs_webhook").await;
        let owner = w.owner().await;
        let row = w.create(&owner).await.unwrap();
        assert!(w.rig.svc.jobs.wake(&row.job).await.unwrap());
        let after = w.row(&row.job).await;
        assert_eq!(after.state, AsyncJobState::Running);
        assert!(after.next_poll_at.unwrap() <= w.now());
        assert_eq!(w.op_state(row.operation).await, "async_pending");
        let unknown = ManagedId::generate("batch", Ulid::new()).unwrap();
        assert!(!w.rig.svc.jobs.wake(&unknown).await.unwrap());
        w.stub.script([Poll::Running]);
        w.pass().await;
        assert_eq!(
            w.row(&row.job).await.state,
            AsyncJobState::Running,
            "the poller asks the provider, the webhook's word is not taken"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn job_visibility_follows_resource_rule() {
    bounded(async {
        let mut w = world("jobs_visibility").await;
        let owner = w.owner().await;
        let row = w.create(&owner).await.unwrap();
        let id = row.job.to_string();
        assert!(w.rig.svc.jobs.get(&*w.stub, &id, &owner).await.is_ok());
        let peer = w.peer().await;
        let other = w.other_team().await;
        let mut answers = Vec::new();
        for (who, p, target) in [
            ("same team, other member", &peer, id.clone()),
            ("other team", &other, id.clone()),
            (
                "nobody's id",
                &owner,
                ManagedId::generate("batch", Ulid::new())
                    .unwrap()
                    .to_string(),
            ),
            ("not an id of ours", &owner, "batch_abc".to_owned()),
        ] {
            let error = w.rig.svc.jobs.get(&*w.stub, &target, p).await.unwrap_err();
            assert!(is_not_found(&error), "{who}: {error:?}");
            answers.push(format!("{error:?}"));
        }
        assert!(
            answers.windows(2).all(|pair| pair[0] == pair[1]),
            "{answers:?}"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn every_job_entry_point_enforces_ownership() {
    bounded(async {
        let mut w = world("jobs_ownership_table").await;
        let owner = w.owner().await;
        let row = w.create(&owner).await.unwrap();
        w.stub.script([Poll::Terminal(JobTerminal::Completed)]);
        w.due(&row.job).await;
        w.pass().await;
        let finished = w.row(&row.job).await;
        assert_eq!(finished.state, AsyncJobState::Finished);
        let running = w.create(&owner).await.unwrap();
        let peer = w.peer().await;
        let other = w.other_team().await;
        let missing = ManagedId::generate("batch", Ulid::new())
            .unwrap()
            .to_string();
        let file_kind = ManagedId::generate("file", Ulid::new())
            .unwrap()
            .to_string();
        let jobs = &w.rig.svc.jobs;
        let stub = &*w.stub;
        let mut answers = Vec::new();
        for (who, p) in [("peer", &peer), ("other team", &other)] {
            for (entry, id) in [
                ("running", running.job.to_string()),
                ("finished", finished.job.to_string()),
            ] {
                let get = jobs.get(stub, &id, p).await.map(|_| ());
                let cancel = jobs.cancel(JobKind::Batch, &id, p).await.map(|_| ());
                let result = jobs.result(JobKind::Batch, &id, p).await.map(|_| ());
                let delete = jobs.delete(JobKind::Batch, &id, p).await;
                for (op, outcome) in [
                    ("get", get),
                    ("cancel", cancel),
                    ("result", result),
                    ("delete", delete),
                ] {
                    let error = outcome.expect_err(&format!("{who} {entry} {op} must be refused"));
                    assert!(is_not_found(&error), "{who} {entry} {op}: {error:?}");
                    answers.push(format!("{error:?}"));
                }
            }
        }
        for id in [&missing, &file_kind] {
            for p in [&owner, &peer] {
                assert!(
                    is_not_found(&jobs.get(stub, id, p).await.unwrap_err()),
                    "{id}"
                );
                assert!(is_not_found(
                    &jobs.cancel(JobKind::Batch, id, p).await.unwrap_err()
                ));
                assert!(is_not_found(
                    &jobs.result(JobKind::Batch, id, p).await.unwrap_err()
                ));
                assert!(is_not_found(
                    &jobs.delete(JobKind::Batch, id, p).await.unwrap_err()
                ));
            }
        }
        assert!(
            answers.windows(2).all(|pair| pair[0] == pair[1]),
            "one answer for every refusal: {answers:?}"
        );
        let cancelled = jobs
            .cancel(JobKind::Batch, running.job.as_str(), &owner)
            .await;
        assert!(cancelled.is_ok(), "{cancelled:?}");
        assert!(
            jobs.cancel(JobKind::FineTune, running.job.as_str(), &owner)
                .await
                .is_err_and(|e| is_not_found(&e)),
            "a batch id is no fine-tuning job"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn provider_job_ref_never_in_debug_or_logs() {
    bounded(async {
        let w = world("jobs_ref_secrecy").await;
        let owner = w.owner().await;
        let (logs, _guard) = capture_logs();
        let row = w.create(&owner).await.unwrap();
        w.stub.script([
            Poll::Fail(leaky(Some(401), true)),
            Poll::Terminal(JobTerminal::Completed),
        ]);
        w.due(&row.job).await;
        w.pass().await;
        w.due(&row.job).await;
        w.pass().await;
        let after = w.row(&row.job).await;
        assert_eq!(after.state, AsyncJobState::Finished);
        let text = logs.text();
        assert!(
            !text.contains(PROVIDER_REF),
            "the provider reference reached a log:\n{text}"
        );
        assert!(
            !text.contains(LEAK),
            "an upstream detail reached a log:\n{text}"
        );
        for rendered in [format!("{row:?}"), format!("{after:?}")] {
            assert!(!rendered.contains(PROVIDER_REF), "{rendered}");
        }
        assert!(
            locked(&w.stub.seen_refs)
                .iter()
                .all(|seen| seen == PROVIDER_REF),
            "the poller opened the reference the job was created with"
        );
        w.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_job_on_a_covered_deployment_is_admitted_metered_only() {
    crate::support::bounded(async {
        let mut w = world("job_covered").await;
        crate::app::inference::subscription_coverage::cover(&w.rig, w.deployment).await;
        w.rig.publish().await;
        let owner = w.owner().await;
        w.create(&owner).await.unwrap();
        let policies = sqlx::query_scalar!(
            r#"SELECT DISTINCT charge_policy AS "charge_policy!" FROM billing_operations"#
        )
        .fetch_all(w.rig.pg())
        .await
        .unwrap();
        assert_eq!(policies, ["metered_only"]);
        w.close().await;
    })
    .await;
}
