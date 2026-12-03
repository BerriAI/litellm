//! Admission refusals and give-up paths that need a real ledger and limiter: maintenance on every
//! admission entry, the held listen of an MCP server, a session whose iteration counter cannot
//! answer, a turn that cannot be armed, the hand-off of an asynchronous job that is refused or
//! never confirmed, the exit of a ticket that holds recorded settlements, and what a committed
//! settlement tells the budget windows.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use litellm_app::admission::{
    AdmissionConfig, AdmissionFailure, AdmissionShape, CallPlan, NotArmed, PlannedOp, SessionLimits,
};
use litellm_domain::billing::{AttachedRole, BillingEvent, OperationRole};
use litellm_domain::ids::GuardrailId;
use litellm_domain::jobs::JobKind;
use litellm_domain::managed::ManagedId;
use litellm_domain::resource::ResourceRef;
use litellm_domain::responses::Owner;
use litellm_ports::async_jobs::{NewAsyncJob, StreamedRun};
use litellm_ports::billing::OperationKey;
use litellm_ports::budget_window::{DeploymentSpend, SettledSpend};
use litellm_ports::limits::LimitKind;
use litellm_ports::responses::SealedBytes;
use rust_decimal::Decimal;
use serde_json::json;
use ulid::Ulid;

use super::e2e::{RedisChoice, Setup, Stack, team_limits};
use crate::infra_postgres::billing::money;
use crate::support::{bounded, capture_logs, logged_times};

fn limited() -> Setup {
    Setup {
        team_policy: Some(team_limits()),
        ..Setup::default()
    }
}

fn session(max_iterations: Option<u64>) -> SessionLimits {
    SessionLimits {
        id: "session-1".to_owned(),
        max_budget: None,
        max_iterations,
    }
}

fn new_job(s: &Stack) -> NewAsyncJob {
    NewAsyncJob {
        job: ManagedId::generate("batch", Ulid::new()).unwrap(),
        internal_id: Ulid::new(),
        kind: JobKind::Batch,
        owner: Owner {
            org: s.fx.org,
            team: s.fx.team,
            user: Some(s.fx.owner),
            service_account: None,
        },
        key: s.key.key,
        deployment: s.deployment,
        placement: vec![s.group],
        metadata: json!({}),
        provider_job_ref: SealedBytes::new(b"provider-job-ref".to_vec()),
        parent: None,
        binding: None,
        deadline_at: jiff::Timestamp::now()
            .checked_add(jiff::SignedDuration::from_hours(48))
            .unwrap(),
        first_poll_in: Duration::ZERO,
    }
}

fn streamed_run(s: &Stack) -> StreamedRun {
    StreamedRun {
        job: new_job(s),
        provider_status: "completed".to_owned(),
    }
}

/// The plan of `s` with one guardrail attachment beside the main operation; returns the keys of
/// the main operation and the attachment.
fn plan_with_attachment(s: &Stack) -> (CallPlan, [OperationKey; 2]) {
    let mut plan = s.plan(None);
    let main = plan.ops[0].key;
    let guard = PlannedOp {
        priced_at: jiff::Timestamp::UNIX_EPOCH,
        role: OperationRole::Attached(AttachedRole::GuardrailPre),
        parent: Some(main),
        resource: ResourceRef::Guardrail(GuardrailId::new(Ulid::new())),
        ..s.op(main.request_id, 0, 1, "0.001")
    };
    let guard_key = guard.key;
    plan.ops.push(guard);
    (plan, [main, guard_key])
}

/// Maintenance refuses a tool call, a session call and a held listen like a model call, before
/// any limiter or ledger write (`billing.maintenance`).
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn maintenance_refuses_tool_session_and_listen_admission() {
    bounded(async {
        let s = Stack::open("adm_maintenance_entries", limited()).await;
        let p = s.principal().await;
        let paused = s.service_with(AdmissionConfig {
            maintenance: true,
            ..s.cfg
        });
        assert_eq!(
            paused
                .admit_tool(&p, AdmissionShape::TOOL_CALL, s.tool_plan(None))
                .await
                .unwrap_err(),
            AdmissionFailure::Maintenance
        );
        assert_eq!(
            paused
                .admit_session(&p, AdmissionShape::CALL, s.plan(None), &session(Some(3)))
                .await
                .unwrap_err(),
            AdmissionFailure::Maintenance
        );
        assert_eq!(
            paused.admit_listen(&p, s.server).await.unwrap_err(),
            AdmissionFailure::Maintenance
        );
        assert_eq!(s.operations().await, 0);
        assert_eq!(s.counters(&s.team_scope()).await, (0, 0, 0));
        s.close().await;
    })
    .await;
}

/// A held listen takes one request and one concurrency permit of the server and no operation;
/// the server's cap refuses the next listen on the server's scope, ending the listen gives the
/// permit back, and a server the organization may not run (another organization's private one, a
/// disabled one) is refused before the limiter is asked.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_listen_holds_one_server_permit_and_refuses_servers_the_caller_may_not_run() {
    bounded(async {
        let s = Stack::open("adm_listen", super::tool_limits_setup(Some(10), Some(1))).await;
        let p = s.principal().await;
        let held = s.service.admit_listen(&p, s.server).await.unwrap();
        assert!(held.operations().is_empty());
        assert_eq!(s.counters(&s.server_scope()).await, (1, 0, 1));

        let refused = super::rate_limited(s.service.admit_listen(&p, s.server).await.unwrap_err());
        assert_eq!(refused.scope, s.server_scope());
        assert_eq!(refused.kind, LimitKind::Concurrency);

        s.service.abandon(held).await;
        s.counters_become(&s.server_scope(), (0, 0, 0)).await;
        let again = s.service.admit_listen(&p, s.server).await.unwrap();
        s.service.abandon(again).await;

        for foreign in [s.foreign_server, s.disabled_server] {
            assert_eq!(
                s.service.admit_listen(&p, foreign).await.unwrap_err(),
                AdmissionFailure::Forbidden
            );
        }
        s.counters_become(&s.team_scope(), (0, 0, 0)).await;
        s.close().await;
    })
    .await;
}

/// A session call whose iteration counter cannot be asked is refused (`RateLimiterUnavailable`)
/// before any operation exists; a session without an iteration cap never asks the limiter.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_iteration_counter_that_cannot_answer_refuses_the_session_call() {
    bounded(async {
        let s = Stack::open(
            "adm_iteration_unavailable",
            Setup {
                redis: RedisChoice::Unreachable,
                ..Setup::default()
            },
        )
        .await;
        let (logs, _guard) = capture_logs();
        let p = s.principal().await;
        let failure = s
            .service
            .admit_session(&p, AdmissionShape::CALL, s.plan(None), &session(Some(3)))
            .await
            .unwrap_err();
        assert_eq!(failure, AdmissionFailure::RateLimiterUnavailable);
        assert_eq!(failure.code(), "ratelimit_unavailable");
        logged_times(&logs, "iteration_counter_unavailable", 1).await;
        assert_eq!(s.operations().await, 0);

        let uncapped = s
            .service
            .admit_session(&p, AdmissionShape::CALL, s.plan(None), &session(None))
            .await
            .unwrap();
        s.service.abandon(uncapped).await;
        s.close().await;
    })
    .await;
}

/// A turn is armed only with billable operations: a shape without them is an invalid plan, the
/// limits it was granted are given back, and in a turn boundary the ended turn is left
/// unfinished (nothing settled) so it can still settle on its own.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_turn_without_billable_operations_is_not_armed_and_the_ended_turn_stays_open() {
    bounded(async {
        let s = Stack::open("adm_arm_unbillable", limited()).await;
        let p = s.principal().await;
        let failure = s
            .service
            .arm(&p, AdmissionShape::SESSION, s.plan(None))
            .await
            .unwrap_err();
        assert!(
            matches!(&failure, AdmissionFailure::InvalidPlan(reason) if reason.contains("arm")),
            "{failure:?}"
        );
        assert_eq!(s.operations().await, 0);
        s.counters_become(&s.team_scope(), (0, 0, 0)).await;

        let plan = s.plan(None);
        let key = plan.ops[0].key;
        let mut prev = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut prev, &[key]).await.unwrap();
        let op = prev.operation(&key).unwrap();
        let not_armed = s
            .service
            .settle_and_arm(
                &p,
                prev,
                vec![s.item(op, "0.01")],
                AdmissionShape::SESSION,
                s.plan(None),
                0,
            )
            .await
            .unwrap_err();
        let NotArmed { prev, failure } = *not_armed;
        assert!(
            matches!(&failure, AdmissionFailure::InvalidPlan(reason) if reason.contains("arm")),
            "{failure:?}"
        );
        assert_eq!(s.state(op).await, "dispatched", "nothing was settled");
        s.service
            .settle(prev, vec![s.item(op, "0.01")], 0)
            .await
            .unwrap();
        assert_eq!(s.state(op).await, "settled");
        s.close().await;
    })
    .await;
}

/// An asynchronous job is handed off only for a dispatched operation: for a reserved one the
/// hand-off is an invalid plan, the operation is cancelled and the limiter is given back.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_async_hand_off_of_an_undispatched_operation_is_refused_and_released() {
    bounded(async {
        let s = Stack::open("adm_accept_undispatched", limited()).await;
        let p = s.principal().await;
        for stopped_run in [false, true] {
            let plan = s.plan(None);
            let key = plan.ops[0].key;
            let t = s
                .service
                .admit(&p, AdmissionShape::CALL, plan)
                .await
                .unwrap();
            let op = t.operation(&key).unwrap();
            let failure = if stopped_run {
                s.service
                    .accept_stopped_run(t, &key, streamed_run(&s), jiff::Timestamp::now(), None, 0)
                    .await
                    .unwrap_err()
            } else {
                s.service
                    .accept_async(t, &key, new_job(&s), 0)
                    .await
                    .unwrap_err()
            };
            assert!(
                matches!(failure, AdmissionFailure::InvalidPlan(_)),
                "stopped_run {stopped_run}: {failure:?}"
            );
            assert_eq!(s.state(op).await, "cancelled", "stopped_run {stopped_run}");
            s.counters_become(&s.team_scope(), (0, 0, 0)).await;
        }
        s.close().await;
    })
    .await;
}

/// A hand-off PostgreSQL never confirms is asked for three times, the sealed provider reference
/// is tried to be kept with the operation (failing too, and logged), the ticket is given up with
/// its permits released, and the failure is the 503 `PersistenceUnavailable`; the operation stays
/// dispatched for recovery.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_async_hand_off_that_is_never_confirmed_gives_the_ticket_up() {
    bounded(async {
        let s = Stack::open("adm_accept_unconfirmed", limited()).await;
        let (logs, _guard) = capture_logs();
        let (quick, repo) = s.quick_repo().await;
        let service = s.service_on(&repo);
        let p = s.principal().await;
        for stopped_run in [false, true] {
            let plan = s.plan(None);
            let key = plan.ops[0].key;
            let mut t = service.admit(&p, AdmissionShape::CALL, plan).await.unwrap();
            service.dispatch(&mut t, &[key]).await.unwrap();
            let op = t.operation(&key).unwrap();
            let (closed, _) = s.fx.h.db.close_to_new_connections().await.unwrap();
            let failure = if stopped_run {
                service
                    .accept_stopped_run(t, &key, streamed_run(&s), jiff::Timestamp::now(), None, 0)
                    .await
                    .unwrap_err()
            } else {
                service
                    .accept_async(t, &key, new_job(&s), 0)
                    .await
                    .unwrap_err()
            };
            closed.reopen().await.unwrap();
            assert_eq!(
                failure,
                AdmissionFailure::PersistenceUnavailable,
                "stopped_run {stopped_run}"
            );
            assert_eq!(s.state(op).await, "dispatched", "stopped_run {stopped_run}");
        }
        logged_times(&logs, "async_accept_retryable", 3).await;
        logged_times(&logs, "stopped_run_accept_retryable", 3).await;
        logged_times(&logs, "async_job_reference_not_recorded", 1).await;
        logged_times(&logs, "ticket_abandoned_after_dispatch", 2).await;
        quick.close().await.unwrap();
        s.close().await;
    })
    .await;
}

/// A ticket given up after an attached operation recorded its outcome settles that outcome and
/// cancels the operations it never dispatched, in one transaction; the call's permit is given
/// back.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn abandon_settles_the_recorded_attachment_and_cancels_the_rest() {
    bounded(async {
        let s = Stack::open("adm_abandon_recorded", limited()).await;
        let p = s.principal().await;
        let (plan, [main, guard]) = plan_with_attachment(&s);
        let mut t = s
            .service
            .admit(&p, AdmissionShape::CALL, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut t, &[guard]).await.unwrap();
        let (main_op, guard_op) = (t.operation(&main).unwrap(), t.operation(&guard).unwrap());
        assert_eq!(t.recorded_cost(&guard), None);
        t.record(s.item(guard_op, "0.0002"));
        assert_eq!(t.recorded_cost(&guard), Some(money("0.0002")));
        assert_eq!(
            t.recorded_cost(&main),
            None,
            "the main call recorded nothing"
        );

        s.service.abandon(t).await;
        assert_eq!(s.state(guard_op).await, "settled");
        assert_eq!(s.state(main_op).await, "cancelled");
        s.counters_become(&s.team_scope(), (1, 1_200, 0)).await;
        s.close().await;
    })
    .await;
}

/// When the ledger is down at that exit the recorded settlement is not lost silently: it is
/// logged, the operations stay as they were for recovery, and the permit is still given back.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn abandon_with_the_ledger_down_logs_the_recorded_settlement_it_could_not_write() {
    bounded(async {
        let s = Stack::open("adm_abandon_recorded_down", limited()).await;
        let (logs, _guard) = capture_logs();
        let (quick, repo) = s.quick_repo().await;
        let service = s.service_on(&repo);
        let p = s.principal().await;
        let (plan, [main, guard]) = plan_with_attachment(&s);
        let mut t = service.admit(&p, AdmissionShape::CALL, plan).await.unwrap();
        service.dispatch(&mut t, &[guard]).await.unwrap();
        let (main_op, guard_op) = (t.operation(&main).unwrap(), t.operation(&guard).unwrap());
        t.record(s.item(guard_op, "0.0002"));

        let (closed, _) = s.fx.h.db.close_to_new_connections().await.unwrap();
        service.abandon(t).await;
        closed.reopen().await.unwrap();

        logged_times(&logs, "attached_settlement_failed", 1).await;
        assert_eq!(s.state(guard_op).await, "dispatched");
        assert_eq!(s.state(main_op).await, "reserved");
        s.counters_become(&s.team_scope(), (1, 1_200, 0)).await;
        quick.close().await.unwrap();
        s.close().await;
    })
    .await;
}

#[derive(Default)]
struct SpendLog(Mutex<Vec<Vec<DeploymentSpend>>>);

impl SettledSpend for SpendLog {
    fn settled(&self, spend: Vec<DeploymentSpend>) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(spend);
    }
}

/// After a settlement commits, the budget windows are told what the model calls charged on each
/// deployment and nothing else: a call that cost nothing and a cache hit add no spend.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_committed_settlement_tells_the_budget_windows_only_what_model_calls_charged() {
    bounded(async {
        let s = Stack::open("adm_settled_spend", limited()).await;
        let sink = Arc::new(SpendLog::default());
        let service = s.service_with(s.cfg).with_settled_spend(sink.clone());
        let p = s.principal().await;
        let mut plan = s.plan(None);
        let first = plan.ops[0].key;
        plan.ops.push(s.op(first.request_id, 1, 0, "0.05"));
        plan.ops.push(s.op(first.request_id, 2, 0, "0.05"));
        let keys = [first, plan.ops[1].key, plan.ops[2].key];
        let mut t = service.admit(&p, AdmissionShape::CALL, plan).await.unwrap();
        service.dispatch(&mut t, &keys[..2]).await.unwrap();
        let ops = keys.map(|key| t.operation(&key).unwrap());
        let mut hit = s.item(ops[2], "0");
        hit.event = BillingEvent::CacheHitSettle;
        service
            .settle(t, vec![s.item(ops[0], "0.01"), s.item(ops[1], "0"), hit], 0)
            .await
            .unwrap();
        let told = sink
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        assert_eq!(
            told,
            vec![vec![DeploymentSpend {
                deployment: s.deployment,
                amount: Decimal::new(1, 2),
            }]]
        );
        s.close().await;
    })
    .await;
}
