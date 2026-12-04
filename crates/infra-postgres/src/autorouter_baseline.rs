//! The autorouter baseline comparisons and observations (design §8.24.7).

use litellm_ports::autorouter_baseline::{
    AutorouterBaselineStore, BaselineStoreError, NewObservation, Observation, Purged, RecordOutcome,
};
use litellm_ports::jobs::{JobError, LeaderLease};
use sqlx::PgPool;

use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::jobs::fence;
use crate::pools::PgPools;

/// The comparisons through the admin pool; the leader's purge runs on the jobs pool.
#[derive(Debug, Clone)]
pub struct PgAutorouterBaselineStore {
    pool: PgPool,
    jobs: PgPool,
}

impl PgAutorouterBaselineStore {
    pub fn new(pools: &PgPools) -> PgAutorouterBaselineStore {
        PgAutorouterBaselineStore {
            pool: pools.admin().clone(),
            jobs: pools.jobs().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> BaselineStoreError {
    BaselineStoreError::Db(error.to_string())
}

fn fenced(error: JobError) -> BaselineStoreError {
    match error {
        JobError::Fenced { mine, current } => BaselineStoreError::Fenced { mine, current },
        other => db(other),
    }
}

fn corrupt(column: &'static str) -> BaselineStoreError {
    BaselineStoreError::Corrupt(format!("column {column}"))
}

impl AutorouterBaselineStore for PgAutorouterBaselineStore {
    async fn record_observation(
        &self,
        observation: &NewObservation,
    ) -> Result<RecordOutcome, BaselineStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query!(
            "INSERT INTO autorouter_baseline_comparisons
               (scope, team_id, key_id, session_hash, router_group_id, initial_equivalent)
             VALUES ($1, $2, $3, $4, $5, $6)
             ON CONFLICT (scope) DO NOTHING",
            observation.scope,
            to_uuid(observation.team.ulid()),
            observation.key.map(|key| to_uuid(key.ulid())),
            observation.session_hash,
            to_uuid(observation.router_group.ulid()),
            observation.initial_equivalent,
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        let revision = sqlx::query_scalar!(
            "UPDATE autorouter_baseline_comparisons
             SET revision = revision + 1, updated_at = now()
             WHERE scope = $1 AND NOT retired
             RETURNING revision",
            observation.scope,
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let Some(revision) = revision else {
            return Ok(RecordOutcome::Retired);
        };
        let inserted = sqlx::query!(
            "INSERT INTO autorouter_baseline_observations
               (request_id, scope, team_id, started_at, revision, data)
             VALUES ($1, $2, $3, timestamptz 'epoch' + $4::bigint * interval '1 microsecond', $5, $6)
             ON CONFLICT (request_id) DO NOTHING",
            to_uuid(observation.request_id),
            observation.scope,
            to_uuid(observation.team.ulid()),
            ts_to_micros(observation.started_at),
            revision,
            observation.data,
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?
        .rows_affected();
        if inserted == 0 {
            // A retry: the revision raised above is rolled back with the transaction.
            tx.rollback().await.map_err(db)?;
            return Ok(RecordOutcome::Duplicate);
        }
        tx.commit().await.map_err(db)?;
        Ok(RecordOutcome::Recorded {
            revision: u64::try_from(revision).map_err(|_| corrupt("revision"))?,
        })
    }

    async fn observations(
        &self,
        scope: &str,
        limit: u32,
    ) -> Result<Vec<Observation>, BaselineStoreError> {
        sqlx::query!(
            r#"SELECT request_id, (extract(epoch from started_at) * 1000000)::bigint AS "started_us!",
                      revision, data, publication, conflicted
               FROM autorouter_baseline_observations
               WHERE scope = $1
               ORDER BY started_at, request_id
               LIMIT $2"#,
            scope,
            i64::from(limit),
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?
        .into_iter()
        .map(|row| {
            Ok(Observation {
                request_id: from_uuid(row.request_id),
                started_at: ts_from_micros(row.started_us).map_err(db)?,
                revision: u64::try_from(row.revision).map_err(|_| corrupt("revision"))?,
                data: row.data,
                publication: row.publication,
                conflicted: row.conflicted,
            })
        })
        .collect()
    }

    async fn purge_before(
        &self,
        lease: &LeaderLease,
        cutoff: jiff::Timestamp,
    ) -> Result<Purged, BaselineStoreError> {
        let micros = ts_to_micros(cutoff);
        let mut tx = self.jobs.begin().await.map_err(db)?;
        fence(&mut tx, lease).await.map_err(fenced)?;
        let observations = sqlx::query!(
            "DELETE FROM autorouter_baseline_observations
             WHERE started_at < timestamptz 'epoch' + $1::bigint * interval '1 microsecond'",
            micros,
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?
        .rows_affected();
        let comparisons = sqlx::query!(
            "DELETE FROM autorouter_baseline_comparisons c
             WHERE c.updated_at < timestamptz 'epoch' + $1::bigint * interval '1 microsecond'
               AND NOT EXISTS (SELECT 1 FROM autorouter_baseline_observations o WHERE o.scope = c.scope)",
            micros,
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?
        .rows_affected();
        tx.commit().await.map_err(db)?;
        Ok(Purged {
            observations,
            comparisons,
        })
    }
}
