//! The ledger side of asynchronous jobs on real PostgreSQL (design §8.18.6; plan P4 Task 16): the
//! hand-off of a dispatched operation to its job, the settlement that finishes a job in the same
//! transaction, the suspension of a job and its operation, the claim of jobs by several
//! pollers, and the fence every write of a claim carries.

use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use litellm_domain::billing::{BillingEvent, SettlementBasis};
use litellm_domain::ids::{ApiKeyId, DeploymentId, InstanceId, OperationId, OrgId, TeamId, UserId};
use litellm_domain::jobs::JobKind;
use litellm_domain::limits::ScopeKind;
use litellm_domain::managed::ManagedId;
use litellm_domain::money::Money;
use litellm_domain::responses::Owner;
use litellm_domain::state::async_job::{self, AsyncJobEvent as JE, AsyncJobState as JS};
use litellm_domain::state::managed_resource::{BindingState, MinBindings};
use litellm_infra_postgres::async_jobs::PgAsyncJobRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::async_jobs::{
    Advance, AsyncJobRepo, CancelRequest, ClaimedJob, JobStoreError, LastError, NewAsyncJob,
    NewDerivedResource, StreamedRun, Write,
};
use litellm_ports::billing::{
    BillingError, BillingRepo, Lease, SettleEffect, SettleOutcome, SettlementBatch, Suspension,
};
use litellm_ports::resources::{NewResource, ResourceRepo};
use litellm_ports::responses::SealedBytes;
use serde_json::json;
use ulid::Ulid;

use super::{Ledger, bounded, money, monthly, settlement};

const POOL: u32 = 8;
const PROVIDER_REF: &[u8] = b"batch_PROVIDER_SECRET_REF";

fn later(hours: i64) -> Timestamp {
    Timestamp::now()
        .checked_add(SignedDuration::from_hours(hours))
        .unwrap()
}

fn owner(l: &Ledger) -> Owner {
    Owner {
        org: OrgId::new(l.tenant.org),
        team: TeamId::new(l.tenant.team),
        user: Some(UserId::new(l.tenant.user)),
        service_account: None,
    }
}

fn new_job(l: &Ledger, deployment: DeploymentId) -> NewAsyncJob {
    NewAsyncJob {
        job: ManagedId::generate("batch", Ulid::new()).unwrap(),
        internal_id: Ulid::new(),
        kind: JobKind::Batch,
        owner: owner(l),
        key: ApiKeyId::new(l.tenant.key),
        deployment,
        placement: vec![l.group],
        metadata: json!({}),
        provider_job_ref: SealedBytes::new(PROVIDER_REF.to_vec()),
        parent: None,
        binding: None,
        deadline_at: later(48),
        first_poll_in: Duration::ZERO,
    }
}

struct Job {
    op: OperationId,
    id: ManagedId,
    deployment: DeploymentId,
}

async fn open(case: &str) -> (Ledger, PgAsyncJobRepo) {
    let l = Ledger::open(case, POOL).await;
    let repo = PgAsyncJobRepo::new(&l.pools);
    (l, repo)
}

/// A dispatched operation of a new request, reserving 5 on the key's monthly budget.
async fn dispatched(l: &Ledger) -> (OperationId, Lease) {
    let batch = l.batch(vec![l.budget(ScopeKind::Key, monthly("100"))], "5");
    let op = l.repo.admit(batch).await.unwrap().ops[0].id;
    let lease = l
        .repo
        .dispatch(&[op], InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    (op, lease)
}

async fn accepted(l: &Ledger) -> Job {
    let deployment = l.deployment().await;
    let (op, lease) = dispatched(l).await;
    let new = new_job(l, deployment);
    let id = l.repo.accept_async(op, new, lease).await.unwrap();
    Job { op, id, deployment }
}

async fn claim_one(repo: &PgAsyncJobRepo) -> ClaimedJob {
    let claimed = repo
        .claim(InstanceId::new(Ulid::new()), 1, Duration::from_secs(120))
        .await
        .unwrap();
    assert_eq!(claimed.len(), 1, "{claimed:?}");
    claimed.into_iter().next().unwrap()
}

async fn expire_poll_lease(l: &Ledger, id: &ManagedId) {
    sqlx::query!(
        "UPDATE async_jobs SET poll_lease_until = now() - interval '1 second' WHERE job_id = $1",
        id.as_str()
    )
    .execute(&l.pool)
    .await
    .unwrap();
}

async fn job_state(l: &Ledger, id: &ManagedId) -> String {
    sqlx::query_scalar!(
        "SELECT state FROM async_jobs WHERE job_id = $1",
        id.as_str()
    )
    .fetch_one(&l.pool)
    .await
    .unwrap()
}

async fn set_job_state(l: &Ledger, id: &ManagedId, state: &str) {
    sqlx::query!(
        "UPDATE async_jobs SET state = $2 WHERE job_id = $1",
        id.as_str(),
        state
    )
    .execute(&l.pool)
    .await
    .unwrap();
}

async fn resource_count(l: &Ledger) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM managed_resources"#)
        .fetch_one(&l.pool)
        .await
        .unwrap()
}

fn derived(l: &Ledger, job: &Job) -> NewDerivedResource {
    NewDerivedResource {
        resource: NewResource {
            id: ManagedId::generate("file", Ulid::new()).unwrap(),
            internal_id: Ulid::new(),
            kind: "file".to_owned(),
            parent: Some(job.id.clone()),
            owner: owner(l),
            key: ApiKeyId::new(l.tenant.key),
            placement: Vec::new(),
            min: MinBindings::All,
            required: 1,
            purpose: Some("batch_output".to_owned()),
            metadata: json!({}),
            bytes: Some(10),
            expires_at: None,
        },
        deployment: job.deployment,
        provider_ref: SealedBytes::new(b"file_PROVIDER_SECRET".to_vec()),
    }
}

fn finish(
    l: &Ledger,
    job: &Job,
    generation: u64,
    amount: &str,
    derived: Vec<NewDerivedResource>,
) -> SettlementBatch {
    let basis = SettlementBasis::Authoritative;
    let mut item = settlement(l, job.op, money(amount), basis);
    item.event = BillingEvent::AsyncJobFinished { basis };
    SettlementBatch {
        lease: None,
        items: vec![item],
        release: Vec::new(),
        effects: vec![SettleEffect::FinishAsyncJob {
            op: job.op,
            job: job.id.clone(),
            poll_generation: generation,
            provider_status: "completed".to_owned(),
            derived,
        }],
    }
}

async fn to_finalizing(repo: &PgAsyncJobRepo, claim: &ClaimedJob) {
    let advanced = repo
        .advance(
            claim,
            Advance {
                event: JE::PollTerminal,
                provider_status: Some("completed".to_owned()),
                next_poll_in: Duration::ZERO,
                last_error: LastError::Keep,
            },
        )
        .await
        .unwrap();
    assert_eq!(advanced, Write::Applied(JS::Finalizing));
}

#[tokio::test]
async fn accept_async_hands_the_operation_and_the_job_over_in_one_transaction() {
    bounded(async {
        let (l, repo) = open("jobs_accept").await;
        let job = accepted(&l).await;
        assert_eq!(l.state(job.op).await, "async_pending");
        assert_eq!(job_state(&l, &job.id).await, "running");
        let row = repo.get(&job.id).await.unwrap().unwrap();
        assert_eq!(row.operation, job.op);
        assert_eq!(row.owner, owner(&l));
        assert_eq!(row.kind, JobKind::Batch);
        assert_eq!(row.state, JS::Running);
        assert_eq!(row.poll_generation, 0);
        assert_eq!(
            row.provider_job_ref.as_ref().map(SealedBytes::as_slice),
            Some(PROVIDER_REF)
        );
        let resource = l.resources_row(&job.id).await;
        assert_eq!(resource, ("active".to_owned(), "batch".to_owned()));
        let linked = sqlx::query_scalar!(
            "SELECT async_job_id FROM billing_operations WHERE id = $1",
            to_uuid(job.op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert_eq!(linked, Some(to_uuid(row.internal_id)));
        assert_eq!(l.reserved(ScopeKind::Key).await, super::dec("5"));
        l.close().await;
    })
    .await;
}

impl Ledger {
    async fn resources_row(&self, id: &ManagedId) -> (String, String) {
        let row = sqlx::query!(
            "SELECT state, kind FROM managed_resources WHERE id = $1",
            id.as_str()
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        (row.state, row.kind)
    }
}

#[tokio::test]
async fn operation_enters_async_pending_only_after_accept_async_commit() {
    bounded(async {
        let (l, repo) = open("jobs_accept_rollback").await;
        let deployment = l.deployment().await;
        let (op, lease) = dispatched(&l).await;
        sqlx::query!(
            "CREATE FUNCTION fail_job() RETURNS trigger LANGUAGE plpgsql AS \
             $$ BEGIN RAISE EXCEPTION 'injected'; END $$"
        )
        .execute(&l.pool)
        .await
        .unwrap();
        sqlx::query!(
            "CREATE TRIGGER fail_job BEFORE INSERT ON async_jobs \
             FOR EACH ROW EXECUTE FUNCTION fail_job()"
        )
        .execute(&l.pool)
        .await
        .unwrap();

        let new = new_job(&l, deployment);
        let sealed = new.provider_job_ref.clone();
        let id = new.job.clone();
        let failed = l.repo.accept_async(op, new, lease).await;
        assert!(
            matches!(failed, Err(BillingError::Persistence(_))),
            "{failed:?}"
        );
        assert_eq!(l.state(op).await, "dispatched");
        assert_eq!(
            resource_count(&l).await,
            0,
            "the resource row rolled back with the job"
        );
        assert!(repo.get(&id).await.unwrap().is_none());

        l.repo
            .record_provider_job(op, lease, sealed.clone())
            .await
            .unwrap();
        sqlx::query!(
            "UPDATE billing_operations SET lease_until = now() - interval '1 second' WHERE id = $1",
            to_uuid(op.ulid())
        )
        .execute(&l.pool)
        .await
        .unwrap();
        let expired = l
            .repo
            .claim_expired(10, false, Duration::from_secs(1))
            .await
            .unwrap();
        assert_eq!(expired.len(), 1);
        l.repo
            .expire(op, expired[0].generation, InstanceId::new(Ulid::new()))
            .await
            .unwrap();
        assert_eq!(l.state(op).await, "uncertain");
        let evidence = sqlx::query_scalar!(
            r#"SELECT evidence::text AS "evidence!" FROM billing_operations WHERE id = $1"#,
            to_uuid(op.ulid())
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert!(
            evidence.contains(&hex::encode(sealed.as_slice())),
            "the sealed reference is on record: {evidence}"
        );
        assert!(
            !evidence.contains(std::str::from_utf8(PROVIDER_REF).unwrap()),
            "the plain reference never is: {evidence}"
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn accept_async_is_idempotent_fenced_and_only_from_dispatched() {
    bounded(async {
        let (l, _repo) = open("jobs_accept_guards").await;
        let deployment = l.deployment().await;
        let batch = l.batch(Vec::new(), "1");
        let reserved = l.repo.admit(batch).await.unwrap().ops[0].id;
        let lease = Lease {
            owner: InstanceId::new(Ulid::new()),
            generation: 1,
        };
        let refused = l
            .repo
            .accept_async(reserved, new_job(&l, deployment), lease)
            .await;
        assert!(
            matches!(
                refused,
                Err(BillingError::InvalidTransition {
                    from: "reserved",
                    ..
                })
            ),
            "{refused:?}"
        );

        let (op, real) = dispatched(&l).await;
        let stale = Lease {
            generation: real.generation + 1,
            ..real
        };
        let fenced = l
            .repo
            .accept_async(op, new_job(&l, deployment), stale)
            .await;
        assert!(
            matches!(fenced, Err(BillingError::StaleGeneration { .. })),
            "{fenced:?}"
        );
        assert_eq!(l.state(op).await, "dispatched");
        assert_eq!(resource_count(&l).await, 0);

        let first = l
            .repo
            .accept_async(op, new_job(&l, deployment), real)
            .await
            .unwrap();
        let again = l
            .repo
            .accept_async(op, new_job(&l, deployment), real)
            .await
            .unwrap();
        assert_eq!(first, again, "a repeated hand-off reads back its job");
        assert_eq!(resource_count(&l).await, 1);

        let missing = OperationId::new(Ulid::new());
        let none = l
            .repo
            .accept_async(missing, new_job(&l, deployment), real)
            .await;
        assert!(matches!(none, Err(BillingError::NotFound(_))), "{none:?}");
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn finish_settles_the_operation_and_registers_derived_resources_in_one_transaction() {
    bounded(async {
        let (l, repo) = open("jobs_finish").await;
        let job = accepted(&l).await;
        let claim = claim_one(&repo).await;
        to_finalizing(&repo, &claim).await;
        let out = derived(&l, &job);
        let output_id = out.resource.id.clone();
        let settled = l
            .repo
            .settle(finish(&l, &job, claim.row.poll_generation, "2", vec![out]))
            .await
            .unwrap();
        assert!(matches!(
            settled.items[0].outcome,
            SettleOutcome::Applied { amount, .. } if amount == money("2")
        ));
        assert_eq!(l.state(job.op).await, "settled");
        assert_eq!(job_state(&l, &job.id).await, "finished");
        let row = repo.get(&job.id).await.unwrap().unwrap();
        assert_eq!(row.provider_status.as_deref(), Some("completed"));
        assert!(row.finalized_at.is_some());
        assert_eq!(row.next_poll_at, None);
        assert_eq!(l.reserved(ScopeKind::Key).await, super::dec("0"));

        let resources = litellm_infra_postgres::resources::PgResourceRepo::new(&l.pools);
        let output = resources.get(&output_id).await.unwrap().unwrap();
        assert_eq!(output.parent, Some(job.id.clone()));
        assert_eq!(output.state.name(), "active");
        let bindings = resources.bindings(&output_id).await.unwrap();
        assert_eq!(bindings.len(), 1);
        assert_eq!(bindings[0].state, BindingState::Active);
        assert_eq!(bindings[0].deployment, job.deployment);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_failed_finish_leaves_the_operation_the_job_and_the_resources_untouched() {
    bounded(async {
        let (l, repo) = open("jobs_finish_rollback").await;
        let job = accepted(&l).await;
        let claim = claim_one(&repo).await;
        to_finalizing(&repo, &claim).await;
        sqlx::query!(
            "CREATE FUNCTION fail_binding() RETURNS trigger LANGUAGE plpgsql AS \
             $$ BEGIN RAISE EXCEPTION 'injected'; END $$"
        )
        .execute(&l.pool)
        .await
        .unwrap();
        sqlx::query!(
            "CREATE TRIGGER fail_binding BEFORE INSERT ON managed_resource_bindings \
             FOR EACH ROW EXECUTE FUNCTION fail_binding()"
        )
        .execute(&l.pool)
        .await
        .unwrap();
        let out = derived(&l, &job);
        let failed = l
            .repo
            .settle(finish(&l, &job, claim.row.poll_generation, "2", vec![out]))
            .await;
        assert!(failed.is_err(), "{failed:?}");
        assert_eq!(l.state(job.op).await, "async_pending");
        assert_eq!(job_state(&l, &job.id).await, "finalizing");
        assert_eq!(
            resource_count(&l).await,
            1,
            "only the job's own resource remains"
        );
        assert_eq!(l.reserved(ScopeKind::Key).await, super::dec("5"));
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn stale_poll_generation_write_is_rejected() {
    bounded(async {
        let (l, repo) = open("jobs_stale_generation").await;
        let job = accepted(&l).await;
        let first = claim_one(&repo).await;
        assert_eq!(first.row.poll_generation, 1);
        let nothing = repo
            .claim(InstanceId::new(Ulid::new()), 5, Duration::from_secs(120))
            .await
            .unwrap();
        assert!(
            nothing.is_empty(),
            "a job whose lease is current is not claimed again"
        );
        expire_poll_lease(&l, &job.id).await;
        let second = claim_one(&repo).await;
        assert_eq!(second.row.poll_generation, 2);

        let advance = |event: JE| Advance {
            event,
            provider_status: Some("stale".to_owned()),
            next_poll_in: Duration::ZERO,
            last_error: LastError::Set("stale".to_owned()),
        };
        assert_eq!(
            repo.advance(&first, advance(JE::PollTerminal))
                .await
                .unwrap(),
            Write::Stale { current: 2 }
        );
        assert_eq!(
            repo.reschedule(&first, Duration::ZERO, LastError::Set("stale".to_owned()))
                .await
                .unwrap(),
            Write::Stale { current: 2 }
        );
        assert_eq!(
            repo.finish_late(&first, "stale".to_owned(), Vec::new())
                .await
                .unwrap(),
            Write::Stale { current: 2 }
        );
        let late = l
            .repo
            .settle(finish(&l, &job, first.row.poll_generation, "2", Vec::new()))
            .await;
        assert!(
            matches!(
                late,
                Err(BillingError::StaleGeneration {
                    presented: 1,
                    current: 2
                })
            ),
            "{late:?}"
        );
        let suspended = l
            .repo
            .suspend_async_job(
                job.op,
                job.id.clone(),
                first.row.poll_generation,
                Suspension::DeadlinePassed,
            )
            .await;
        assert!(
            matches!(suspended, Err(BillingError::StaleGeneration { .. })),
            "{suspended:?}"
        );

        let row = repo.get(&job.id).await.unwrap().unwrap();
        assert_eq!(row.state, JS::Running);
        assert_eq!(row.provider_status, None);
        assert_eq!(row.last_error, None, "the stale holder wrote nothing");
        assert_eq!(l.state(job.op).await, "async_pending");
        assert_eq!(l.reserved(ScopeKind::Key).await, super::dec("5"));

        to_finalizing(&repo, &second).await;
        l.repo
            .settle(finish(
                &l,
                &job,
                second.row.poll_generation,
                "2",
                Vec::new(),
            ))
            .await
            .unwrap();
        assert_eq!(l.state(job.op).await, "settled");
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn two_instances_claim_disjoint_jobs() {
    bounded(async {
        let (l, repo) = open("jobs_claim_disjoint").await;
        let mut ids = Vec::new();
        for _ in 0..6 {
            ids.push(accepted(&l).await.id);
        }
        let (a, b) = tokio::join!(
            repo.claim(InstanceId::new(Ulid::new()), 4, Duration::from_secs(120)),
            repo.claim(InstanceId::new(Ulid::new()), 4, Duration::from_secs(120)),
        );
        let (a, b) = (a.unwrap(), b.unwrap());
        let mut seen: Vec<ManagedId> = a.iter().chain(&b).map(|c| c.row.job.clone()).collect();
        assert_eq!(
            seen.len(),
            6,
            "every due job is claimed once: {} + {}",
            a.len(),
            b.len()
        );
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 6, "no job is claimed by both");
        assert!(a.iter().chain(&b).all(|c| c.row.poll_generation == 1));
        let mut expected = ids.clone();
        expected.sort();
        assert_eq!(seen, expected);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn job_state_changes_apply_exactly_the_whitelist() {
    bounded(async {
        let (l, repo) = open("jobs_whitelist").await;
        let job = accepted(&l).await;
        let claim = claim_one(&repo).await;
        let states = [
            JS::Submitting,
            JS::Running,
            JS::Cancelling,
            JS::Finalizing,
            JS::Finished,
            JS::FailedToSubmit,
            JS::TimedOut,
            JS::Lost,
        ];
        let events = [
            JE::ProviderAccepted,
            JE::SubmitFailed,
            JE::PollRunning,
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
        ];
        let by_the_poller = |e: JE| {
            matches!(
                e,
                JE::PollRunning
                    | JE::CancelRequested { .. }
                    | JE::PollTerminal
                    | JE::FinalizeFailed
            )
        };
        for state in states {
            for event in events {
                set_job_state(&l, &job.id, state.name()).await;
                let result = repo
                    .advance(
                        &claim,
                        Advance {
                            event,
                            provider_status: None,
                            next_poll_in: Duration::ZERO,
                            last_error: LastError::Keep,
                        },
                    )
                    .await;
                let expected = match async_job::transition(state, event) {
                    Ok(to) if by_the_poller(event) => Some(to),
                    _ => None,
                };
                match (expected, &result) {
                    (Some(to), Ok(Write::Applied(got))) => {
                        assert_eq!(*got, to, "{state:?} {event:?}");
                        assert_eq!(
                            job_state(&l, &job.id).await,
                            to.name(),
                            "{state:?} {event:?}"
                        );
                    }
                    (None, Err(JobStoreError::InvalidTransition { .. })) => {
                        assert_eq!(
                            job_state(&l, &job.id).await,
                            state.name(),
                            "a refused {event:?} leaves {state:?} alone"
                        );
                    }
                    other => panic!("{state:?} {event:?}: {other:?}"),
                }
            }
        }
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn cancel_request_is_idempotent_and_only_for_live_jobs() {
    bounded(async {
        let (l, repo) = open("jobs_cancel_request").await;
        let job = accepted(&l).await;
        assert_eq!(
            repo.request_cancel(&job.id).await.unwrap(),
            CancelRequest::Requested { already: false }
        );
        let first = repo
            .get(&job.id)
            .await
            .unwrap()
            .unwrap()
            .cancel_requested_at;
        assert!(first.is_some());
        assert_eq!(
            repo.request_cancel(&job.id).await.unwrap(),
            CancelRequest::Requested { already: true }
        );
        assert_eq!(
            repo.get(&job.id)
                .await
                .unwrap()
                .unwrap()
                .cancel_requested_at,
            first,
            "asking again keeps the first request"
        );
        for state in [
            "finalizing",
            "finished",
            "timed_out",
            "lost",
            "failed_to_submit",
        ] {
            set_job_state(&l, &job.id, state).await;
            assert_eq!(
                repo.request_cancel(&job.id).await.unwrap(),
                CancelRequest::NotCancellable,
                "{state}"
            );
        }
        let unknown = ManagedId::generate("batch", Ulid::new()).unwrap();
        assert_eq!(
            repo.request_cancel(&unknown).await.unwrap(),
            CancelRequest::NotCancellable
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn suspension_moves_the_job_and_its_operation_together() {
    bounded(async {
        let (l, repo) = open("jobs_suspend").await;
        let timed_out = accepted(&l).await;
        let lost = accepted(&l).await;
        let claims = repo
            .claim(InstanceId::new(Ulid::new()), 2, Duration::from_secs(120))
            .await
            .unwrap();
        assert_eq!(claims.len(), 2);
        for (job, cause, state, op_state) in [
            (
                &timed_out,
                Suspension::DeadlinePassed,
                "timed_out",
                "uncertain",
            ),
            (&lost, Suspension::ProviderLost, "lost", "uncertain"),
        ] {
            let claim = claims.iter().find(|c| c.row.job == job.id).unwrap();
            l.repo
                .suspend_async_job(job.op, job.id.clone(), claim.row.poll_generation, cause)
                .await
                .unwrap();
            assert_eq!(job_state(&l, &job.id).await, state);
            assert_eq!(l.state(job.op).await, op_state);
            let row = repo.get(&job.id).await.unwrap().unwrap();
            assert_eq!(row.last_error.as_deref(), Some(cause.reason()));
        }
        let timed = repo.get(&timed_out.id).await.unwrap().unwrap();
        assert!(
            timed.next_poll_at.is_some(),
            "a timed out job is polled again"
        );
        let lost_row = repo.get(&lost.id).await.unwrap().unwrap();
        assert_eq!(lost_row.next_poll_at, None, "a lost job is not");
        assert_eq!(
            l.reserved(ScopeKind::Key).await,
            super::dec("10"),
            "the reservation is kept"
        );
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn job_effects_need_their_operation_transition() {
    bounded(async {
        let (l, _repo) = open("jobs_effect_guards").await;
        let job = accepted(&l).await;
        let plain = {
            let mut batch = finish(&l, &job, 1, "2", Vec::new());
            batch.items[0].event = BillingEvent::Settle {
                basis: SettlementBasis::Authoritative,
            };
            batch
        };
        let wrong_event = l.repo.settle(plain).await;
        assert!(
            matches!(wrong_event, Err(BillingError::InvalidBatch(_))),
            "{wrong_event:?}"
        );

        let mut orphan = finish(&l, &job, 1, "2", Vec::new());
        orphan.items[0].event = BillingEvent::AsyncJobFinished {
            basis: SettlementBasis::Authoritative,
        };
        orphan.effects.clear();
        let without_effect = l.repo.settle(orphan).await;
        assert!(
            matches!(without_effect, Err(BillingError::InvalidBatch(_))),
            "{without_effect:?}"
        );

        let suspend = SettleEffect::SuspendAsyncJob {
            op: job.op,
            job: job.id.clone(),
            poll_generation: 1,
            cause: Suspension::DeadlinePassed,
        };
        let through_settle = l
            .repo
            .settle(SettlementBatch {
                lease: None,
                items: vec![settlement(
                    &l,
                    job.op,
                    Money::ZERO,
                    SettlementBasis::Authoritative,
                )],
                release: Vec::new(),
                effects: vec![suspend.clone()],
            })
            .await;
        assert!(
            matches!(through_settle, Err(BillingError::InvalidBatch(_))),
            "{through_settle:?}"
        );
        let alone = l.repo.apply_effects(vec![suspend]).await;
        assert!(
            matches!(alone, Err(BillingError::InvalidBatch(_))),
            "{alone:?}"
        );

        let other = accepted(&l).await;
        let mut crossed = finish(&l, &job, 1, "2", Vec::new());
        if let SettleEffect::FinishAsyncJob { job: named, .. } = &mut crossed.effects[0] {
            *named = other.id.clone();
        }
        let crossed = l.repo.settle(crossed).await;
        assert!(
            matches!(crossed, Err(BillingError::InvalidBatch(_))),
            "{crossed:?}"
        );
        assert_eq!(l.state(job.op).await, "async_pending");
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn late_evidence_finishes_a_timed_out_job() {
    bounded(async {
        let (l, repo) = open("jobs_late_evidence").await;
        let job = accepted(&l).await;
        let claim = claim_one(&repo).await;
        l.repo
            .suspend_async_job(
                job.op,
                job.id.clone(),
                claim.row.poll_generation,
                Suspension::DeadlinePassed,
            )
            .await
            .unwrap();
        sqlx::query!(
            "UPDATE async_jobs SET next_poll_at = now() - interval '1 second' WHERE job_id = $1",
            job.id.as_str()
        )
        .execute(&l.pool)
        .await
        .unwrap();
        let again = claim_one(&repo).await;
        assert_eq!(again.row.state, JS::TimedOut);
        assert_eq!(again.row.poll_generation, 2);
        let item = settlement(&l, job.op, money("2"), SettlementBasis::Authoritative);
        l.repo
            .submit_evidence(
                job.op,
                SettlementBasis::Authoritative,
                item.usage_detail,
                item.cost,
                json!({"source": "late_poll"}),
            )
            .await
            .unwrap();
        let out = derived(&l, &job);
        let output_id = out.resource.id.clone();
        assert_eq!(
            repo.finish_late(&again, "completed".to_owned(), vec![out])
                .await
                .unwrap(),
            Write::Applied(JS::Finished)
        );
        assert_eq!(l.state(job.op).await, "settled");
        assert_eq!(job_state(&l, &job.id).await, "finished");
        let resources = litellm_infra_postgres::resources::PgResourceRepo::new(&l.pools);
        assert!(resources.get(&output_id).await.unwrap().is_some());
        l.close().await;
    })
    .await;
}

fn streamed(l: &Ledger, deployment: DeploymentId, status: &str) -> StreamedRun {
    StreamedRun {
        job: new_job(l, deployment),
        provider_status: status.to_owned(),
    }
}

fn settle_streamed(
    l: &Ledger,
    op: OperationId,
    lease: Option<Lease>,
    run: &StreamedRun,
) -> SettlementBatch {
    SettlementBatch {
        lease,
        items: vec![settlement(
            l,
            op,
            money("3"),
            SettlementBasis::Authoritative,
        )],
        release: Vec::new(),
        effects: vec![SettleEffect::RecordStreamedRun {
            op,
            run: Box::new(run.clone()),
        }],
    }
}

async fn jobs_stored(l: &Ledger) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM async_jobs"#)
        .fetch_one(&l.pool)
        .await
        .unwrap()
}

#[tokio::test]
async fn a_streamed_run_is_recorded_finished_in_the_settlement_and_is_never_polled() {
    bounded(async {
        let (l, repo) = open("jobs_streamed_record").await;
        let deployment = l.deployment().await;
        let (op, lease) = dispatched(&l).await;
        let run = streamed(&l, deployment, "completed");
        let settled = l
            .repo
            .settle(settle_streamed(&l, op, Some(lease), &run))
            .await
            .unwrap();
        assert!(matches!(
            settled.items[0].outcome,
            SettleOutcome::Applied { .. }
        ));
        assert_eq!(l.state(op).await, "settled");
        assert_eq!(job_state(&l, &run.job.job).await, "finished");
        let row = repo.get(&run.job.job).await.unwrap().unwrap();
        assert_eq!(row.operation, op);
        assert_eq!(row.provider_status.as_deref(), Some("completed"));
        assert_eq!(row.next_poll_at, None);
        assert_eq!(
            l.resources_row(&run.job.job).await,
            ("active".to_owned(), "batch".to_owned())
        );
        let claimed = repo
            .claim(InstanceId::new(Ulid::new()), 8, Duration::from_secs(120))
            .await
            .unwrap();
        assert!(claimed.is_empty(), "a recorded run is never polled");
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn settling_a_streamed_run_twice_writes_one_job() {
    bounded(async {
        let (l, _repo) = open("jobs_streamed_twice").await;
        let deployment = l.deployment().await;
        let (op, lease) = dispatched(&l).await;
        let run = streamed(&l, deployment, "completed");
        l.repo
            .settle(settle_streamed(&l, op, Some(lease), &run))
            .await
            .unwrap();
        let again = streamed(&l, deployment, "completed");
        l.repo
            .settle(settle_streamed(&l, op, Some(lease), &again))
            .await
            .unwrap();
        assert_eq!(jobs_stored(&l).await, 1);
        assert_eq!(job_state(&l, &run.job.job).await, "finished");
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_cancelled_operation_records_no_streamed_run() {
    bounded(async {
        let (l, _repo) = open("jobs_streamed_cancelled").await;
        let deployment = l.deployment().await;
        let batch = l.batch(vec![l.budget(ScopeKind::Key, monthly("100"))], "5");
        let op = l.repo.admit(batch).await.unwrap().ops[0].id;
        l.repo.abort_before_dispatch(&[op]).await.unwrap();
        let run = streamed(&l, deployment, "completed");
        l.repo
            .apply_effects(vec![SettleEffect::RecordStreamedRun {
                op,
                run: Box::new(run),
            }])
            .await
            .unwrap();
        assert_eq!(jobs_stored(&l).await, 0);
        assert_eq!(resource_count(&l).await, 0);
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_failed_settlement_takes_the_streamed_run_back() {
    bounded(async {
        let (l, _repo) = open("jobs_streamed_rollback").await;
        let deployment = l.deployment().await;
        let (op, lease) = dispatched(&l).await;
        let stale = Lease {
            generation: lease.generation + 1,
            ..lease
        };
        let run = streamed(&l, deployment, "completed");
        let refused = l
            .repo
            .settle(settle_streamed(&l, op, Some(stale), &run))
            .await;
        assert!(refused.is_err(), "{refused:?}");
        assert_eq!(jobs_stored(&l).await, 0);
        assert_eq!(resource_count(&l).await, 0);
        assert_eq!(l.state(op).await, "dispatched");
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_streamed_run_that_stops_for_input_hands_its_operation_over_and_waits() {
    bounded(async {
        let (l, repo) = open("jobs_streamed_stop").await;
        let deployment = l.deployment().await;
        let (op, lease) = dispatched(&l).await;
        let run = streamed(&l, deployment, "requires_action");
        let observed = json!({ "prompt_tokens": 10, "completion_tokens": 4 });
        let id = l
            .repo
            .accept_stopped_run(op, run.clone(), later(1), Some(observed.clone()), lease)
            .await
            .unwrap();
        assert_eq!(id, run.job.job);
        assert_eq!(l.state(op).await, "async_pending");
        let row = repo.get(&id).await.unwrap().unwrap();
        assert_eq!(row.state, JS::AwaitingInput);
        assert_eq!(row.provider_status.as_deref(), Some("requires_action"));
        assert_eq!(row.metadata["stop_bound"], "5");
        assert_eq!(row.metadata["observed_usage"], observed);
        assert_eq!(l.reserved(ScopeKind::Key).await, super::dec("5"));
        let claimed = repo
            .claim(InstanceId::new(Ulid::new()), 8, Duration::from_secs(120))
            .await
            .unwrap();
        assert!(
            claimed.is_empty(),
            "a waiting run is not due before its end"
        );

        let again = l
            .repo
            .accept_stopped_run(op, run, later(1), Some(observed), lease)
            .await
            .unwrap();
        assert_eq!(again, id);
        assert_eq!(jobs_stored(&l).await, 1);
        l.close().await;
    })
    .await;
}

/// Seconds since the job's last recorded state change.
async fn state_change_age_secs(l: &Ledger, id: &ManagedId) -> f64 {
    sqlx::query_scalar!(
        r#"SELECT extract(epoch FROM now() - state_changed_at)::float8 AS "age!"
             FROM async_jobs WHERE job_id = $1"#,
        id.as_str()
    )
    .fetch_one(&l.pool)
    .await
    .unwrap()
}

async fn backdate_state_change(l: &Ledger, id: &ManagedId) {
    sqlx::query!(
        "UPDATE async_jobs SET state_changed_at = now() - interval '1 hour' WHERE job_id = $1",
        id.as_str()
    )
    .execute(&l.pool)
    .await
    .unwrap();
}

#[tokio::test]
async fn state_changed_at_moves_on_a_state_change_and_stays_on_a_claim_or_reschedule() {
    bounded(async {
        let (l, repo) = open("jobs_state_changed_at").await;
        let job = accepted(&l).await;
        let at_insert = sqlx::query_scalar!(
            r#"SELECT (state_changed_at = created_at) AS "same!" FROM async_jobs WHERE job_id = $1"#,
            job.id.as_str()
        )
        .fetch_one(&l.pool)
        .await
        .unwrap();
        assert!(at_insert, "the insert records the first state");

        backdate_state_change(&l, &job.id).await;
        let claim = claim_one(&repo).await;
        let kept = repo
            .reschedule(&claim, Duration::ZERO, LastError::Keep)
            .await
            .unwrap();
        assert_eq!(kept, Write::Applied(JS::Running));
        assert!(
            state_change_age_secs(&l, &job.id).await >= 3599.0,
            "neither the claim nor the reschedule changes the state"
        );

        let claim = claim_one(&repo).await;
        to_finalizing(&repo, &claim).await;
        assert!(
            state_change_age_secs(&l, &job.id).await < 60.0,
            "the move to finalizing records the change"
        );
        l.close().await;
    })
    .await;
}
