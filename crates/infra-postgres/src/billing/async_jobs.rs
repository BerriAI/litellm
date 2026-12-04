//! The ledger side of an asynchronous job (design §8.18.6): the hand-off of a dispatched
//! operation to its job, and the effects that finish or suspend a job in the settlement
//! transaction. The job row is locked after the operation row and before any budget account, so
//! the lock order stays operations, then the resource side, then accounts.

use jiff::Timestamp;
use litellm_domain::billing::{BillingEvent, BillingOpState, SettlementContract, transition};
use litellm_domain::ids::OperationId;
use litellm_domain::managed::ManagedId;
use litellm_domain::state::async_job::{
    AsyncJobEvent, AsyncJobState, transition as job_transition,
};
use litellm_domain::state::managed_resource::{BindingState, MinBindings, ResourceState};
use litellm_ports::async_jobs::{NewAsyncJob, NewDerivedResource, StreamedRun};
use litellm_ports::billing::{BillingError, Lease, Suspension};
use litellm_ports::resources::{NewBinding, NewResource, ResourceStoreError};
use litellm_ports::responses::SealedBytes;
use rust_decimal::Decimal;
use serde_json::Value;
use sqlx::{PgPool, Postgres, Transaction};

use super::{Statements, generation_of, parse_state, persistence};
use crate::ids::{duration_to_micros, to_uuid, ts_to_micros};
use crate::resources::{insert_in, put_binding_in};

const JOB_STATES: [AsyncJobState; 9] = [
    AsyncJobState::Submitting,
    AsyncJobState::Running,
    AsyncJobState::AwaitingInput,
    AsyncJobState::Cancelling,
    AsyncJobState::Finalizing,
    AsyncJobState::Finished,
    AsyncJobState::FailedToSubmit,
    AsyncJobState::TimedOut,
    AsyncJobState::Lost,
];

/// How long after it timed out a job is polled again (design §8.18.6.6).
const TIMED_OUT_POLL_MICROS: i64 = 6 * 3600 * 1_000_000;

fn store(e: ResourceStoreError) -> BillingError {
    persistence(e)
}

fn job_state(raw: &str) -> Result<AsyncJobState, BillingError> {
    JOB_STATES
        .into_iter()
        .find(|state| state.name() == raw)
        .ok_or_else(|| persistence(format!("async_jobs.state holds `{raw}`")))
}

/// `BEGIN` + the operation locked + the resource and the job inserted + the operation moved to
/// `async_pending`. The domain machine decides whether the operation may hand off (dispatched,
/// metered), and the lease generation fences a holder whose lease was taken over. An operation
/// that already handed off returns its job, so a repeated call after a lost answer is harmless.
/// How the job row enters: polled from its first poll, or waiting for input the client gives.
pub(super) enum Entry<'a> {
    Running,
    Waiting {
        provider_status: &'a str,
        abandon_at: Timestamp,
        observed_usage: Option<&'a Value>,
    },
}

pub(super) async fn accept_async(
    pool: &PgPool,
    op: OperationId,
    job: NewAsyncJob,
    entry: Entry<'_>,
    lease: Lease,
    n: &mut Statements,
) -> Result<ManagedId, BillingError> {
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    match accept_in(&mut tx, op, &job, &entry, lease, n).await {
        Ok(id) => {
            tx.commit().await.map_err(persistence)?;
            Ok(id)
        }
        Err(e) => {
            tx.rollback().await.map_err(persistence)?;
            Err(e)
        }
    }
}

async fn accept_in(
    tx: &mut Transaction<'static, Postgres>,
    op: OperationId,
    job: &NewAsyncJob,
    entry: &Entry<'_>,
    lease: Lease,
    n: &mut Statements,
) -> Result<ManagedId, BillingError> {
    let id = to_uuid(op.ulid());
    n.sent();
    let row = sqlx::query!(
        "SELECT state, settlement_contract, lease_generation, upper_bound
           FROM billing_operations WHERE id = $1 FOR UPDATE",
        id
    )
    .fetch_optional(&mut **tx)
    .await
    .map_err(persistence)?
    .ok_or(BillingError::NotFound(op))?;
    let from = parse_state(&row.state).map_err(persistence)?;
    if from == BillingOpState::AsyncPending {
        n.sent();
        let existing =
            sqlx::query_scalar!("SELECT job_id FROM async_jobs WHERE operation_id = $1", id)
                .fetch_optional(&mut **tx)
                .await
                .map_err(persistence)?
                .ok_or_else(|| persistence(format!("{op} is async_pending without a job")))?;
        return ManagedId::parse(&existing).map_err(persistence);
    }
    let contract: SettlementContract = row.settlement_contract.parse().map_err(|_| {
        persistence(format!(
            "billing_operations.settlement_contract holds `{}`",
            row.settlement_contract
        ))
    })?;
    transition(Some(from), &BillingEvent::AsyncJobAccepted, contract).map_err(|e| {
        BillingError::InvalidTransition {
            from: e.from,
            event: e.event,
        }
    })?;
    let current = generation_of(row.lease_generation)?;
    if current != lease.generation {
        return Err(BillingError::StaleGeneration {
            presented: lease.generation,
            current,
        });
    }
    n.sent();
    let mut resource = resource_of(job);
    if let Entry::Waiting { observed_usage, .. } = entry {
        resource.metadata = stopped_metadata(&job.metadata, row.upper_bound, *observed_usage);
    }
    insert_in(&mut **tx, &resource, ResourceState::Active)
        .await
        .map_err(store)?;
    if let Some(sealed) = &job.binding {
        n.sent();
        put_binding_in(
            &mut **tx,
            &NewBinding {
                resource: job.job.clone(),
                deployment: job.deployment,
                provider_ref: sealed.clone(),
                state: BindingState::Active,
                last_error: None,
            },
        )
        .await
        .map_err(store)?;
    }
    n.sent();
    match entry {
        Entry::Running => insert_job(tx, op, job).await?,
        Entry::Waiting {
            provider_status,
            abandon_at,
            ..
        } => insert_waiting_job(tx, op, job, provider_status, *abandon_at).await?,
    }
    n.sent();
    sqlx::query!(
        "UPDATE billing_operations SET state = 'async_pending', async_job_id = $2 WHERE id = $1",
        id,
        to_uuid(job.internal_id)
    )
    .execute(&mut **tx)
    .await
    .map_err(persistence)?;
    Ok(job.job.clone())
}

fn resource_of(job: &NewAsyncJob) -> NewResource {
    NewResource {
        id: job.job.clone(),
        internal_id: job.internal_id,
        kind: job.kind.resource_kind().to_owned(),
        parent: job.parent.clone(),
        owner: job.owner,
        key: job.key,
        placement: job.placement.clone(),
        min: MinBindings::All,
        required: 1,
        purpose: None,
        metadata: job.metadata.clone(),
        bytes: None,
        expires_at: None,
    }
}

async fn insert_job(
    tx: &mut Transaction<'static, Postgres>,
    op: OperationId,
    job: &NewAsyncJob,
) -> Result<(), BillingError> {
    let first_poll_us = duration_to_micros(job.first_poll_in).map_err(persistence)?;
    sqlx::query!(
        "INSERT INTO async_jobs (job_id, internal_id, kind, operation_id, team_id, owner_user_id,
                owner_service_account_id, deployment_id, provider_job_ref, state, next_poll_at,
                deadline_at)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, 'running',
                clock_timestamp() + $10::bigint * interval '1 microsecond',
                timestamptz 'epoch' + $11::bigint * interval '1 microsecond')",
        job.job.as_str(),
        to_uuid(job.internal_id),
        job.kind.name(),
        to_uuid(op.ulid()),
        to_uuid(job.owner.team.ulid()),
        job.owner.user.map(|u| to_uuid(u.ulid())),
        job.owner.service_account.map(|u| to_uuid(u.ulid())),
        to_uuid(job.deployment.ulid()),
        job.provider_job_ref.as_slice(),
        first_poll_us,
        ts_to_micros(job.deadline_at),
    )
    .execute(&mut **tx)
    .await
    .map(drop)
    .map_err(persistence)
}

/// The metadata of a job that waits for input: what its creation recorded, the bound the operation
/// held when the run stopped, and the usage the provider showed then.
fn stopped_metadata(base: &Value, stop_bound: Decimal, observed: Option<&Value>) -> Value {
    let mut metadata = base.clone();
    if let Some(map) = metadata.as_object_mut() {
        map.insert(
            "stop_bound".to_owned(),
            Value::String(stop_bound.to_string()),
        );
        map.insert(
            "observed_usage".to_owned(),
            observed.cloned().unwrap_or(Value::Null),
        );
    }
    metadata
}

async fn insert_waiting_job(
    tx: &mut Transaction<'static, Postgres>,
    op: OperationId,
    job: &NewAsyncJob,
    provider_status: &str,
    abandon_at: Timestamp,
) -> Result<(), BillingError> {
    sqlx::query!(
        "INSERT INTO async_jobs (job_id, internal_id, kind, operation_id, team_id, owner_user_id,
                owner_service_account_id, deployment_id, provider_job_ref, state, provider_status,
                next_poll_at, deadline_at)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, 'awaiting_input', $10,
                timestamptz 'epoch' + $11::bigint * interval '1 microsecond',
                timestamptz 'epoch' + $11::bigint * interval '1 microsecond')",
        job.job.as_str(),
        to_uuid(job.internal_id),
        job.kind.name(),
        to_uuid(op.ulid()),
        to_uuid(job.owner.team.ulid()),
        job.owner.user.map(|u| to_uuid(u.ulid())),
        job.owner.service_account.map(|u| to_uuid(u.ulid())),
        to_uuid(job.deployment.ulid()),
        job.provider_job_ref.as_slice(),
        provider_status,
        ts_to_micros(abandon_at),
    )
    .execute(&mut **tx)
    .await
    .map(drop)
    .map_err(persistence)
}

/// The effect of `RecordStreamedRun`: the run a streamed call ended becomes a `finished` job with
/// its managed resource, unless the operation is gone or cancelled or already has a job.
pub(super) async fn record_streamed_run(
    tx: &mut Transaction<'static, Postgres>,
    op: OperationId,
    run: &StreamedRun,
    n: &mut Statements,
) -> Result<(), BillingError> {
    let id = to_uuid(op.ulid());
    n.sent();
    let Some(state) = sqlx::query_scalar!(
        "SELECT state FROM billing_operations WHERE id = $1 FOR UPDATE",
        id
    )
    .fetch_optional(&mut **tx)
    .await
    .map_err(persistence)?
    else {
        return Ok(());
    };
    if state == BillingOpState::Cancelled.name() {
        return Ok(());
    }
    n.sent();
    let recorded = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM async_jobs WHERE operation_id = $1"#,
        id
    )
    .fetch_one(&mut **tx)
    .await
    .map_err(persistence)?;
    if recorded > 0 {
        return Ok(());
    }
    let job = &run.job;
    n.sent();
    insert_in(&mut **tx, &resource_of(job), ResourceState::Active)
        .await
        .map_err(store)?;
    if let Some(sealed) = &job.binding {
        n.sent();
        put_binding_in(
            &mut **tx,
            &NewBinding {
                resource: job.job.clone(),
                deployment: job.deployment,
                provider_ref: sealed.clone(),
                state: BindingState::Active,
                last_error: None,
            },
        )
        .await
        .map_err(store)?;
    }
    n.sent();
    sqlx::query!(
        "INSERT INTO async_jobs (job_id, internal_id, kind, operation_id, team_id, owner_user_id,
                owner_service_account_id, deployment_id, provider_job_ref, state, provider_status,
                deadline_at, finalized_at)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, 'finished', $10,
                timestamptz 'epoch' + $11::bigint * interval '1 microsecond', now())",
        job.job.as_str(),
        to_uuid(job.internal_id),
        job.kind.name(),
        id,
        to_uuid(job.owner.team.ulid()),
        job.owner.user.map(|u| to_uuid(u.ulid())),
        job.owner.service_account.map(|u| to_uuid(u.ulid())),
        to_uuid(job.deployment.ulid()),
        job.provider_job_ref.as_slice(),
        run.provider_status,
        ts_to_micros(job.deadline_at),
    )
    .execute(&mut **tx)
    .await
    .map(drop)
    .map_err(persistence)
}

/// Writes the sealed provider job reference into the evidence of a dispatched operation whose
/// hand-off failed (hex, never the plain reference), so that recovery's uncertain operation keeps
/// where the job can be found.
pub(super) async fn record_provider_job(
    pool: &PgPool,
    op: OperationId,
    lease: Lease,
    sealed: &SealedBytes,
    n: &mut Statements,
) -> Result<(), BillingError> {
    let id = to_uuid(op.ulid());
    n.sent();
    let mut tx = pool.begin().await.map_err(persistence)?;
    n.sent();
    let row = sqlx::query!(
        "SELECT state, lease_generation FROM billing_operations WHERE id = $1 FOR UPDATE",
        id
    )
    .fetch_optional(&mut *tx)
    .await
    .map_err(persistence)?
    .ok_or(BillingError::NotFound(op))?;
    let state = parse_state(&row.state).map_err(persistence)?;
    let current = generation_of(row.lease_generation)?;
    if state != BillingOpState::Dispatched {
        return Err(BillingError::InvalidTransition {
            from: state.name(),
            event: "record_provider_job",
        });
    }
    if current != lease.generation {
        return Err(BillingError::StaleGeneration {
            presented: lease.generation,
            current,
        });
    }
    n.sent();
    sqlx::query!(
        "UPDATE billing_operations
            SET evidence = COALESCE(evidence, '{}'::jsonb)
                           || jsonb_build_object('provider_job_ref_sealed', $2::text)
          WHERE id = $1",
        id,
        hex::encode(sealed.as_slice())
    )
    .execute(&mut *tx)
    .await
    .map_err(persistence)?;
    tx.commit().await.map_err(persistence)
}

struct LockedJob {
    state: AsyncJobState,
    generation: u64,
}

/// Locks the job row and checks that it belongs to `op` and is still held by `generation`.
async fn lock_job(
    tx: &mut Transaction<'static, Postgres>,
    op: OperationId,
    job: &ManagedId,
    generation: u64,
    n: &mut Statements,
) -> Result<LockedJob, BillingError> {
    n.sent();
    let row = sqlx::query!(
        "SELECT state, poll_generation, operation_id FROM async_jobs WHERE job_id = $1 FOR UPDATE",
        job.as_str()
    )
    .fetch_optional(&mut **tx)
    .await
    .map_err(persistence)?
    .ok_or(BillingError::InvalidBatch("the job does not exist"))?;
    if row.operation_id != to_uuid(op.ulid()) {
        return Err(BillingError::InvalidBatch(
            "the job belongs to another operation",
        ));
    }
    let current = u64::try_from(row.poll_generation)
        .map_err(|_| persistence("async_jobs.poll_generation is negative"))?;
    if current != generation {
        return Err(BillingError::StaleGeneration {
            presented: generation,
            current,
        });
    }
    Ok(LockedJob {
        state: job_state(&row.state)?,
        generation: current,
    })
}

fn invalid(e: litellm_domain::state::InvalidTransition) -> BillingError {
    BillingError::InvalidTransition {
        from: e.from,
        event: e.event,
    }
}

/// The effect of `FinishAsyncJob`: the job moves from finalizing to finished and what it produced
/// becomes active resources, with the job as their parent.
pub(super) async fn finish_job(
    tx: &mut Transaction<'static, Postgres>,
    op: OperationId,
    job: &ManagedId,
    generation: u64,
    provider_status: &str,
    derived: &[NewDerivedResource],
    n: &mut Statements,
) -> Result<(), BillingError> {
    let locked = lock_job(tx, op, job, generation, n).await?;
    let to = job_transition(locked.state, AsyncJobEvent::FinalizeOk).map_err(invalid)?;
    n.sent();
    sqlx::query!(
        "UPDATE async_jobs
            SET state = $2, provider_status = $3, finalized_at = now(), next_poll_at = NULL,
                state_changed_at = CASE WHEN state = $2 THEN state_changed_at ELSE now() END,
                poll_owner = NULL, poll_lease_until = NULL, last_error = NULL
          WHERE job_id = $1 AND poll_generation = $4",
        job.as_str(),
        to.name(),
        provider_status,
        i64::try_from(locked.generation).map_err(persistence)?
    )
    .execute(&mut **tx)
    .await
    .map_err(persistence)?;
    register_derived(tx, job, derived, n).await
}

/// Registers the resources a job produced; `parent` must be the job.
pub(crate) async fn register_derived(
    tx: &mut Transaction<'static, Postgres>,
    job: &ManagedId,
    derived: &[NewDerivedResource],
    n: &mut Statements,
) -> Result<(), BillingError> {
    for d in derived {
        if d.resource.parent.as_ref() != Some(job) {
            return Err(BillingError::InvalidBatch(
                "a derived resource has the job as its parent",
            ));
        }
        n.sent();
        insert_in(&mut **tx, &d.resource, ResourceState::Active)
            .await
            .map_err(store)?;
        n.sent();
        put_binding_in(
            &mut **tx,
            &NewBinding {
                resource: d.resource.id.clone(),
                deployment: d.deployment,
                provider_ref: d.provider_ref.clone(),
                state: BindingState::Active,
                last_error: None,
            },
        )
        .await
        .map_err(store)?;
    }
    Ok(())
}

/// The effect of `SuspendAsyncJob`: the job moves to `timed_out` (polled again in six hours) or
/// `lost` (no longer polled), with a fixed reason as its last error.
pub(super) async fn suspend_job(
    tx: &mut Transaction<'static, Postgres>,
    op: OperationId,
    job: &ManagedId,
    generation: u64,
    cause: Suspension,
    n: &mut Statements,
) -> Result<(), BillingError> {
    let locked = lock_job(tx, op, job, generation, n).await?;
    let event = match cause {
        Suspension::DeadlinePassed => AsyncJobEvent::DeadlinePassed,
        Suspension::ProviderLost => AsyncJobEvent::PollNotFound,
    };
    let to = job_transition(locked.state, event).map_err(invalid)?;
    let next_poll_us = (to == AsyncJobState::TimedOut).then_some(TIMED_OUT_POLL_MICROS);
    n.sent();
    sqlx::query!(
        "UPDATE async_jobs
            SET state = $2, last_error = $3, poll_owner = NULL, poll_lease_until = NULL,
                state_changed_at = CASE WHEN state = $2 THEN state_changed_at ELSE now() END,
                next_poll_at = CASE WHEN $4::bigint IS NULL THEN NULL
                                    ELSE clock_timestamp() + $4::bigint * interval '1 microsecond' END
          WHERE job_id = $1 AND poll_generation = $5",
        job.as_str(),
        to.name(),
        cause.reason(),
        next_poll_us,
        i64::try_from(locked.generation).map_err(persistence)?
    )
    .execute(&mut **tx)
    .await
    .map(drop)
    .map_err(persistence)
}
