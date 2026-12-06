//! Asynchronous provider jobs in PostgreSQL (design §8.18.6): the job rows, the claim that lets
//! several instances poll disjoint jobs, and the writes of a poller, every one fenced by the
//! `poll_generation` of its claim.

use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, CatalogVersionId, DeploymentId, InstanceId, OperationId, OrgId, RequestId,
    ServiceAccountId, TeamId, UserId,
};
use litellm_domain::jobs::JobKind;
use litellm_domain::managed::ManagedId;
use litellm_domain::money::Money;
use litellm_domain::responses::Owner;
use litellm_domain::state::async_job::{
    AsyncJobEvent, AsyncJobState, transition as job_transition,
};
use litellm_domain::state::managed_resource::ResourceState;
use litellm_ports::async_jobs::{
    Advance, AsyncJobRepo, AsyncJobRow, CancelRequest, ClaimedJob, JobStoreError, LastError,
    NewDerivedResource, OperationFacts, Park, Write,
};
use litellm_ports::responses::SealedBytes;
use rust_decimal::Decimal;
use sqlx::{PgPool, Postgres, Transaction};
use uuid::Uuid;

use crate::billing::{Statements, register_derived};
use crate::ids::{duration_to_micros, from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::pools::PgPools;

const STATES: [AsyncJobState; 9] = [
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

const RESOURCE_STATES: [ResourceState; 5] = [
    ResourceState::Creating,
    ResourceState::Active,
    ResourceState::Deleting,
    ResourceState::Deleted,
    ResourceState::Orphaned,
];

/// The events a poller applies without the ledger: the others change what the operation is owed
/// and go through the settlement transaction (`FinalizeOk`, `DeadlinePassed`, `PollNotFound`,
/// `EvidenceSubmitted`) or happen once at creation (`ProviderAccepted`, `SubmitFailed`).
fn advanceable(event: AsyncJobEvent) -> bool {
    matches!(
        event,
        AsyncJobEvent::PollRunning
            | AsyncJobEvent::CancelRequested { .. }
            | AsyncJobEvent::PollTerminal
            | AsyncJobEvent::FinalizeFailed
    )
}

/// Jobs through the admission pool on the request path, the poller through the jobs pool.
#[derive(Debug, Clone)]
pub struct PgAsyncJobRepo {
    pool: PgPool,
    jobs: PgPool,
}

impl PgAsyncJobRepo {
    pub fn new(pools: &PgPools) -> PgAsyncJobRepo {
        PgAsyncJobRepo {
            pool: pools.admission().clone(),
            jobs: pools.jobs().clone(),
        }
    }
}

fn db(e: impl std::fmt::Display) -> JobStoreError {
    JobStoreError::Db(e.to_string())
}

fn corrupt(column: &'static str) -> JobStoreError {
    JobStoreError::Corrupt(format!("column {column}"))
}

fn ts(micros: i64) -> Result<Timestamp, JobStoreError> {
    ts_from_micros(micros).map_err(db)
}

struct RawJob {
    job_id: String,
    internal_id: Uuid,
    kind: String,
    operation_id: Uuid,
    team_id: Uuid,
    org_id: Uuid,
    owner_user_id: Option<Uuid>,
    owner_service_account_id: Option<Uuid>,
    key_id: Uuid,
    deployment_id: Uuid,
    resource_state: String,
    metadata: serde_json::Value,
    state: String,
    provider_status: Option<String>,
    provider_job_ref: Option<Vec<u8>>,
    next_poll_us: Option<i64>,
    poll_generation: i64,
    deadline_us: i64,
    cancel_requested_us: Option<i64>,
    last_error: Option<String>,
    created_us: i64,
    priced_us: Option<i64>,
    catalog_version_id: Option<Uuid>,
    overrides_revision: Option<i64>,
    finalized_us: Option<i64>,
}

impl RawJob {
    fn into_row(self) -> Result<AsyncJobRow, JobStoreError> {
        Ok(AsyncJobRow {
            job: ManagedId::parse(&self.job_id).map_err(|_| corrupt("job_id"))?,
            priced_at: self.priced_us.map(ts).transpose()?,
            price_version: match (self.catalog_version_id, self.overrides_revision) {
                (Some(catalog), Some(revision)) => Some(PriceVersion {
                    catalog: CatalogVersionId::new(from_uuid(catalog)),
                    overrides: OverridesRevision(
                        u64::try_from(revision).map_err(|_| corrupt("overrides_revision"))?,
                    ),
                }),
                _ => None,
            },
            internal_id: from_uuid(self.internal_id),
            kind: self.kind.parse::<JobKind>().map_err(|_| corrupt("kind"))?,
            operation: OperationId::new(from_uuid(self.operation_id)),
            owner: Owner {
                org: OrgId::new(from_uuid(self.org_id)),
                team: TeamId::new(from_uuid(self.team_id)),
                user: self.owner_user_id.map(|u| UserId::new(from_uuid(u))),
                service_account: self
                    .owner_service_account_id
                    .map(|u| ServiceAccountId::new(from_uuid(u))),
            },
            key: ApiKeyId::new(from_uuid(self.key_id)),
            deployment: DeploymentId::new(from_uuid(self.deployment_id)),
            resource_state: RESOURCE_STATES
                .into_iter()
                .find(|s| s.name() == self.resource_state)
                .ok_or_else(|| corrupt("managed_resources.state"))?,
            metadata: self.metadata,
            state: STATES
                .into_iter()
                .find(|s| s.name() == self.state)
                .ok_or_else(|| corrupt("state"))?,
            provider_status: self.provider_status,
            provider_job_ref: self.provider_job_ref.map(SealedBytes::new),
            next_poll_at: self.next_poll_us.map(ts).transpose()?,
            poll_generation: u64::try_from(self.poll_generation)
                .map_err(|_| corrupt("poll_generation"))?,
            deadline_at: ts(self.deadline_us)?,
            cancel_requested_at: self.cancel_requested_us.map(ts).transpose()?,
            last_error: self.last_error,
            created_at: ts(self.created_us)?,
            finalized_at: self.finalized_us.map(ts).transpose()?,
        })
    }
}

struct RawClaim {
    job: RawJob,
    event_us: i64,
    catalog_version_id: Uuid,
    overrides_revision: i64,
    provider: Option<String>,
    reserved: Decimal,
    request_id: Uuid,
}

impl RawClaim {
    fn into_claim(self) -> Result<ClaimedJob, JobStoreError> {
        let row = self.job.into_row()?;
        Ok(ClaimedJob {
            facts: OperationFacts {
                operation: row.operation,
                event_at: ts(self.event_us)?,
                price_version: PriceVersion {
                    catalog: CatalogVersionId::new(from_uuid(self.catalog_version_id)),
                    overrides: OverridesRevision(
                        u64::try_from(self.overrides_revision)
                            .map_err(|_| corrupt("overrides_revision"))?,
                    ),
                },
                provider: self.provider,
                reserved: Money::new(self.reserved),
            },
            row,
            request: RequestId::from_ulid(from_uuid(self.request_id)),
        })
    }
}

fn generation_i64(claim: &ClaimedJob) -> Result<i64, JobStoreError> {
    i64::try_from(claim.row.poll_generation).map_err(|_| corrupt("poll_generation"))
}

fn micros(d: Duration) -> Result<i64, JobStoreError> {
    duration_to_micros(d).map_err(db)
}

/// The last-error column write: the flag says whether to replace, the text is the new value.
fn last_error_args(last_error: &LastError) -> (bool, Option<&str>) {
    match last_error {
        LastError::Keep => (false, None),
        LastError::Clear => (true, None),
        LastError::Set(text) => (true, Some(text.as_str())),
    }
}

struct Locked {
    state: AsyncJobState,
    generation: i64,
}

async fn lock(
    tx: &mut Transaction<'static, Postgres>,
    id: &ManagedId,
) -> Result<Option<Locked>, JobStoreError> {
    let Some(row) = sqlx::query!(
        "SELECT state, poll_generation FROM async_jobs WHERE job_id = $1 FOR UPDATE",
        id.as_str()
    )
    .fetch_optional(&mut **tx)
    .await
    .map_err(db)?
    else {
        return Ok(None);
    };
    Ok(Some(Locked {
        state: STATES
            .into_iter()
            .find(|s| s.name() == row.state)
            .ok_or_else(|| corrupt("state"))?,
        generation: row.poll_generation,
    }))
}

fn invalid(e: litellm_domain::state::InvalidTransition) -> JobStoreError {
    JobStoreError::InvalidTransition {
        from: e.from,
        event: e.event,
    }
}

fn stale(current: i64) -> Result<Write, JobStoreError> {
    Ok(Write::Stale {
        current: u64::try_from(current).map_err(|_| corrupt("poll_generation"))?,
    })
}

impl PgAsyncJobRepo {
    async fn advance_in(
        &self,
        claim: &ClaimedJob,
        advance: Advance,
    ) -> Result<Write, JobStoreError> {
        if !advanceable(advance.event) {
            return Err(JobStoreError::InvalidTransition {
                from: claim.row.state.name(),
                event: advance.event.name(),
            });
        }
        let next_poll_us = micros(advance.next_poll_in)?;
        let (replace_error, error) = last_error_args(&advance.last_error);
        let mut tx = self.jobs.begin().await.map_err(db)?;
        let Some(locked) = lock(&mut tx, &claim.row.job).await? else {
            return Err(JobStoreError::Corrupt("the job row vanished".to_owned()));
        };
        if locked.generation != generation_i64(claim)? {
            tx.rollback().await.map_err(db)?;
            return stale(locked.generation);
        }
        let to = job_transition(locked.state, advance.event).map_err(invalid)?;
        sqlx::query!(
            "UPDATE async_jobs
                SET state = $2, provider_status = COALESCE($3, provider_status),
                    state_changed_at = CASE WHEN state = $2 THEN state_changed_at ELSE now() END,
                    next_poll_at = clock_timestamp() + $4::bigint * interval '1 microsecond',
                    last_error = CASE WHEN $5 THEN $6 ELSE last_error END,
                    poll_owner = NULL, poll_lease_until = NULL
              WHERE job_id = $1",
            claim.row.job.as_str(),
            to.name(),
            advance.provider_status,
            next_poll_us,
            replace_error,
            error
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(Write::Applied(to))
    }

    async fn park_in(&self, claim: &ClaimedJob, park: Park) -> Result<Write, JobStoreError> {
        let mut tx = self.jobs.begin().await.map_err(db)?;
        let Some(locked) = lock(&mut tx, &claim.row.job).await? else {
            return Err(JobStoreError::Corrupt("the job row vanished".to_owned()));
        };
        if locked.generation != generation_i64(claim)? {
            tx.rollback().await.map_err(db)?;
            return stale(locked.generation);
        }
        let to = job_transition(locked.state, AsyncJobEvent::InputRequired).map_err(invalid)?;
        sqlx::query!(
            "UPDATE async_jobs
                SET state = $2, provider_status = $3,
                    state_changed_at = CASE WHEN state = $2 THEN state_changed_at ELSE now() END,
                    deadline_at = timestamptz 'epoch' + $4::bigint * interval '1 microsecond',
                    next_poll_at = timestamptz 'epoch' + $4::bigint * interval '1 microsecond',
                    poll_owner = NULL, poll_lease_until = NULL, last_error = NULL
              WHERE job_id = $1",
            claim.row.job.as_str(),
            to.name(),
            park.provider_status,
            ts_to_micros(park.abandon_at)
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        sqlx::query!(
            "UPDATE managed_resources
                SET metadata = metadata
                    || jsonb_build_object('stop_bound', $2::text, 'observed_usage', $3::jsonb)
              WHERE id = $1",
            claim.row.job.as_str(),
            park.stop_bound.amount().to_string(),
            park.observed_usage
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(Write::Applied(to))
    }

    async fn revert_continue_in(
        &self,
        id: &ManagedId,
        generation: u64,
        park: Park,
    ) -> Result<bool, JobStoreError> {
        let back = job_transition(AsyncJobState::Running, AsyncJobEvent::InputRequired)
            .map_err(invalid)?;
        let mut tx = self.jobs.begin().await.map_err(db)?;
        let reverted = sqlx::query!(
            "UPDATE async_jobs
                SET state = $2,
                    state_changed_at = CASE WHEN state = $2 THEN state_changed_at ELSE now() END,
                    deadline_at = timestamptz 'epoch' + $3::bigint * interval '1 microsecond',
                    next_poll_at = timestamptz 'epoch' + $3::bigint * interval '1 microsecond',
                    poll_owner = NULL, poll_lease_until = NULL
              WHERE job_id = $1 AND state = $4 AND poll_generation = $5",
            id.as_str(),
            back.name(),
            ts_to_micros(park.abandon_at),
            AsyncJobState::Running.name(),
            i64::try_from(generation).map_err(|_| corrupt("poll_generation"))?
        )
        .execute(&mut *tx)
        .await
        .map(|done| done.rows_affected() > 0)
        .map_err(db)?;
        if reverted {
            sqlx::query!(
                "UPDATE managed_resources
                    SET metadata = metadata
                        || jsonb_build_object('stop_bound', $2::text, 'observed_usage', $3::jsonb)
                  WHERE id = $1",
                id.as_str(),
                park.stop_bound.amount().to_string(),
                park.observed_usage
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        }
        tx.commit().await.map_err(db)?;
        Ok(reverted)
    }

    async fn finish_late_in(
        &self,
        claim: &ClaimedJob,
        provider_status: String,
        derived: Vec<NewDerivedResource>,
    ) -> Result<Write, JobStoreError> {
        let mut tx = self.jobs.begin().await.map_err(db)?;
        let Some(locked) = lock(&mut tx, &claim.row.job).await? else {
            return Err(JobStoreError::Corrupt("the job row vanished".to_owned()));
        };
        if locked.generation != generation_i64(claim)? {
            tx.rollback().await.map_err(db)?;
            return stale(locked.generation);
        }
        let to = job_transition(locked.state, AsyncJobEvent::EvidenceSubmitted).map_err(invalid)?;
        sqlx::query!(
            "UPDATE async_jobs
                SET state = $2, provider_status = $3, finalized_at = now(), next_poll_at = NULL,
                    state_changed_at = CASE WHEN state = $2 THEN state_changed_at ELSE now() END,
                    poll_owner = NULL, poll_lease_until = NULL, last_error = NULL
              WHERE job_id = $1",
            claim.row.job.as_str(),
            to.name(),
            provider_status
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        register_derived(
            &mut tx,
            &claim.row.job,
            &derived,
            &mut Statements::default(),
        )
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(Write::Applied(to))
    }
}

impl AsyncJobRepo for PgAsyncJobRepo {
    fn get<'a>(
        &'a self,
        id: &'a ManagedId,
    ) -> BoxFuture<'a, Result<Option<AsyncJobRow>, JobStoreError>> {
        Box::pin(async move {
            sqlx::query_as!(
                RawJob,
                r#"SELECT j.job_id, j.internal_id, j.kind, j.operation_id, j.team_id, t.org_id,
                          j.owner_user_id, j.owner_service_account_id, r.key_id, j.deployment_id,
                          r.state AS resource_state, r.metadata, j.state, j.provider_status, j.provider_job_ref, j.poll_generation,
                          j.last_error,
                          (extract(epoch from j.next_poll_at) * 1000000)::bigint AS "next_poll_us",
                          (extract(epoch from j.deadline_at) * 1000000)::bigint AS "deadline_us!",
                          (extract(epoch from j.cancel_requested_at) * 1000000)::bigint
                              AS "cancel_requested_us",
                          (extract(epoch from j.created_at) * 1000000)::bigint AS "created_us!",
                          (extract(epoch from j.finalized_at) * 1000000)::bigint AS "finalized_us",
                          (extract(epoch from o.priced_at) * 1000000)::bigint AS "priced_us",
                          o.catalog_version_id AS "catalog_version_id?",
                          o.overrides_revision AS "overrides_revision?"
                     FROM async_jobs j
                     JOIN teams t ON t.id = j.team_id
                     LEFT JOIN billing_operations o ON o.id = j.operation_id
                     JOIN managed_resources r ON r.id = j.job_id
                    WHERE j.job_id = $1"#,
                id.as_str()
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?
            .map(RawJob::into_row)
            .transpose()
        })
    }

    fn claim(
        &self,
        owner: InstanceId,
        limit: u32,
        lease: Duration,
    ) -> BoxFuture<'_, Result<Vec<ClaimedJob>, JobStoreError>> {
        Box::pin(async move {
            let lease_us = micros(lease)?;
            let raw = sqlx::query!(
                r#"WITH due AS (
                     SELECT j.job_id FROM async_jobs j
                      WHERE j.state IN ('running', 'awaiting_input', 'cancelling', 'finalizing', 'timed_out')
                        AND j.next_poll_at <= clock_timestamp()
                        AND (j.poll_lease_until IS NULL OR j.poll_lease_until < clock_timestamp())
                        AND EXISTS (SELECT 1 FROM billing_operations o WHERE o.id = j.operation_id)
                      ORDER BY j.next_poll_at
                      LIMIT $1
                        FOR UPDATE OF j SKIP LOCKED),
                   up AS (
                     UPDATE async_jobs j
                        SET poll_generation = j.poll_generation + 1, poll_owner = $2,
                            poll_lease_until = clock_timestamp() + $3::bigint * interval '1 microsecond'
                       FROM due WHERE j.job_id = due.job_id
                   RETURNING j.job_id, j.internal_id, j.kind, j.operation_id, j.team_id,
                             j.owner_user_id, j.owner_service_account_id, j.deployment_id, j.state,
                             j.provider_status, j.provider_job_ref, j.next_poll_at,
                             j.poll_generation, j.deadline_at, j.cancel_requested_at, j.last_error,
                             j.created_at, j.finalized_at)
                   SELECT up.job_id AS "job_id!", up.internal_id AS "internal_id!",
                          up.kind AS "kind!", up.operation_id AS "operation_id!",
                          up.team_id AS "team_id!", t.org_id AS "org_id!", up.owner_user_id,
                          up.owner_service_account_id, r.key_id AS "key_id!",
                          up.deployment_id AS "deployment_id!",
                          r.state AS "resource_state!", r.metadata AS "metadata!", up.state AS "state!",
                          up.provider_status, up.provider_job_ref,
                          up.poll_generation AS "poll_generation!", up.last_error,
                          (extract(epoch from up.next_poll_at) * 1000000)::bigint AS "next_poll_us",
                          (extract(epoch from up.deadline_at) * 1000000)::bigint AS "deadline_us!",
                          (extract(epoch from up.cancel_requested_at) * 1000000)::bigint
                              AS "cancel_requested_us",
                          (extract(epoch from up.created_at) * 1000000)::bigint AS "created_us!",
                          (extract(epoch from up.finalized_at) * 1000000)::bigint AS "finalized_us",
                          (extract(epoch from o.event_at) * 1000000)::bigint AS "event_us!",
                          (extract(epoch from o.priced_at) * 1000000)::bigint AS "priced_us",
                          o.catalog_version_id AS "catalog_version_id!",
                          o.overrides_revision AS "overrides_revision!", o.provider,
                          o.upper_bound AS "reserved!", o.request_id AS "request_id!"
                     FROM up
                     JOIN teams t ON t.id = up.team_id
                     JOIN managed_resources r ON r.id = up.job_id
                     JOIN billing_operations o ON o.id = up.operation_id
                    ORDER BY up.next_poll_at"#,
                i64::from(limit),
                to_uuid(owner.ulid()),
                lease_us
            )
            .fetch_all(&self.jobs)
            .await
            .map_err(db)?;
            raw.into_iter()
                .map(|r| {
                    RawClaim {
                        job: RawJob {
                            job_id: r.job_id,
                            internal_id: r.internal_id,
                            kind: r.kind,
                            operation_id: r.operation_id,
                            team_id: r.team_id,
                            org_id: r.org_id,
                            owner_user_id: r.owner_user_id,
                            owner_service_account_id: r.owner_service_account_id,
                            key_id: r.key_id,
                            deployment_id: r.deployment_id,
                            resource_state: r.resource_state,
                            metadata: r.metadata,
                            state: r.state,
                            provider_status: r.provider_status,
                            provider_job_ref: r.provider_job_ref,
                            next_poll_us: r.next_poll_us,
                            poll_generation: r.poll_generation,
                            deadline_us: r.deadline_us,
                            cancel_requested_us: r.cancel_requested_us,
                            last_error: r.last_error,
                            created_us: r.created_us,
                            finalized_us: r.finalized_us,
                            priced_us: r.priced_us,
                            catalog_version_id: Some(r.catalog_version_id),
                            overrides_revision: Some(r.overrides_revision),
                        },
                        event_us: r.event_us,
                        catalog_version_id: r.catalog_version_id,
                        overrides_revision: r.overrides_revision,
                        provider: r.provider,
                        reserved: r.reserved,
                        request_id: r.request_id,
                    }
                    .into_claim()
                })
                .collect()
        })
    }

    fn request_cancel<'a>(
        &'a self,
        id: &'a ManagedId,
    ) -> BoxFuture<'a, Result<CancelRequest, JobStoreError>> {
        Box::pin(async move {
            let updated = sqlx::query_scalar!(
                r#"WITH prev AS (SELECT cancel_requested_at FROM async_jobs
                                  WHERE job_id = $1 AND state IN ('running', 'awaiting_input', 'cancelling')
                                    FOR UPDATE)
                   UPDATE async_jobs j
                      SET cancel_requested_at = COALESCE(j.cancel_requested_at, clock_timestamp()),
                          next_poll_at = clock_timestamp()
                     FROM prev WHERE j.job_id = $1
                RETURNING (prev.cancel_requested_at IS NOT NULL) AS "already!""#,
                id.as_str()
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?;
            Ok(match updated {
                Some(already) => CancelRequest::Requested { already },
                None => CancelRequest::NotCancellable,
            })
        })
    }

    fn wake<'a>(&'a self, id: &'a ManagedId) -> BoxFuture<'a, Result<bool, JobStoreError>> {
        Box::pin(async move {
            sqlx::query!(
                "UPDATE async_jobs SET next_poll_at = clock_timestamp()
                  WHERE job_id = $1
                    AND state IN ('running', 'cancelling', 'finalizing', 'timed_out')",
                id.as_str()
            )
            .execute(&self.pool)
            .await
            .map(|done| done.rows_affected() > 0)
            .map_err(db)
        })
    }

    fn advance<'a>(
        &'a self,
        claim: &'a ClaimedJob,
        advance: Advance,
    ) -> BoxFuture<'a, Result<Write, JobStoreError>> {
        Box::pin(self.advance_in(claim, advance))
    }

    fn reschedule<'a>(
        &'a self,
        claim: &'a ClaimedJob,
        next_poll_in: Duration,
        last_error: LastError,
    ) -> BoxFuture<'a, Result<Write, JobStoreError>> {
        Box::pin(async move {
            let next_poll_us = micros(next_poll_in)?;
            let (replace_error, error) = last_error_args(&last_error);
            let written = sqlx::query_scalar!(
                "UPDATE async_jobs
                    SET next_poll_at = clock_timestamp() + $2::bigint * interval '1 microsecond',
                        last_error = CASE WHEN $3 THEN $4 ELSE last_error END,
                        poll_owner = NULL, poll_lease_until = NULL
                  WHERE job_id = $1 AND poll_generation = $5
              RETURNING state",
                claim.row.job.as_str(),
                next_poll_us,
                replace_error,
                error,
                generation_i64(claim)?
            )
            .fetch_optional(&self.jobs)
            .await
            .map_err(db)?;
            match written {
                Some(state) => Ok(Write::Applied(
                    STATES
                        .into_iter()
                        .find(|s| s.name() == state)
                        .ok_or_else(|| corrupt("state"))?,
                )),
                None => {
                    let current = sqlx::query_scalar!(
                        "SELECT poll_generation FROM async_jobs WHERE job_id = $1",
                        claim.row.job.as_str()
                    )
                    .fetch_one(&self.jobs)
                    .await
                    .map_err(db)?;
                    stale(current)
                }
            }
        })
    }

    fn park<'a>(
        &'a self,
        claim: &'a ClaimedJob,
        park: Park,
    ) -> BoxFuture<'a, Result<Write, JobStoreError>> {
        Box::pin(self.park_in(claim, park))
    }

    fn revert_continue<'a>(
        &'a self,
        id: &'a ManagedId,
        generation: u64,
        park: Park,
    ) -> BoxFuture<'a, Result<bool, JobStoreError>> {
        Box::pin(self.revert_continue_in(id, generation, park))
    }

    fn finish_late<'a>(
        &'a self,
        claim: &'a ClaimedJob,
        provider_status: String,
        derived: Vec<NewDerivedResource>,
    ) -> BoxFuture<'a, Result<Write, JobStoreError>> {
        Box::pin(self.finish_late_in(claim, provider_status, derived))
    }
}
