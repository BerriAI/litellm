//! KEK rotation state and the wrapped data keys it rewraps (design §8.13, plan D16).
//!
//! Every state transition first locks the `kek_state` row `FOR UPDATE` and checks its
//! precondition on what it read, so of two concurrent callers at most one makes it; the other
//! gets `InvalidTransition`. The lock also waits for credential writers, which hold the row
//! `FOR SHARE` while they check their KEK (D42). The leader-only transitions and every rewrap
//! access begin with the lease's [`fence`] on the same transaction.

use std::collections::BTreeSet;
use std::time::Duration;

use litellm_domain::ids::{CredentialId, OrgId, TeamId};
use litellm_ports::config::ConfigScope;
use litellm_ports::jobs::LeaderLease;
use litellm_ports::secrets::{
    ActivateOutcome, DekRepoError, DekRowId, FinishOutcome, KekId, KekState, KekStore,
    KekStoreError, RewrapPhase, WrappedDekRepo, WrappedDekRow,
};
use sqlx::{PgConnection, PgPool};

use crate::ids::{duration_to_micros, from_uuid, to_uuid};
use crate::jobs::fence;
use crate::pools::PgPools;
use crate::revision::bump;

/// `next_batch` row kinds.
const KIND_CREDENTIAL: &str = "credential";
const KIND_TEAM_DEK: &str = "team_dek";
const KIND_ORG_DEK: &str = "org_dek";

/// The `kek_state` row, on the admin pool.
#[derive(Debug, Clone)]
pub struct PgKekStore {
    pool: PgPool,
}

impl PgKekStore {
    pub fn new(pools: &PgPools) -> PgKekStore {
        PgKekStore {
            pool: pools.admin().clone(),
        }
    }
}

fn kek_db(e: impl std::fmt::Display) -> KekStoreError {
    KekStoreError::Db(e.to_string())
}

/// Builds a [`KekState`] from the `kek_state` columns.
pub(crate) fn kek_state(
    active: String,
    target: Option<String>,
    phase: &str,
) -> Result<KekState, String> {
    let phase = phase
        .parse::<RewrapPhase>()
        .map_err(|e| format!("phase {e}"))?;
    Ok(KekState {
        active: KekId(active),
        target: target.map(KekId),
        phase,
    })
}

async fn read_state(conn: &mut PgConnection) -> Result<KekState, KekStoreError> {
    let row =
        sqlx::query!("SELECT active_kek_id, target_kek_id, phase FROM kek_state WHERE id = 1")
            .fetch_optional(conn)
            .await
            .map_err(kek_db)?
            .ok_or(KekStoreError::NotInitialized)?;
    kek_state(row.active_kek_id, row.target_kek_id, &row.phase).map_err(kek_db)
}

/// Reads the row `FOR UPDATE`: waits for in-flight credential writers (which hold it
/// `FOR SHARE`, D42) and for concurrent transitions, and blocks new ones until commit. Every
/// later statement of the transaction sees what they committed.
async fn lock_state(conn: &mut PgConnection) -> Result<KekState, KekStoreError> {
    let row = sqlx::query!(
        "SELECT active_kek_id, target_kek_id, phase FROM kek_state WHERE id = 1 FOR UPDATE"
    )
    .fetch_optional(conn)
    .await
    .map_err(kek_db)?
    .ok_or(KekStoreError::NotInitialized)?;
    kek_state(row.active_kek_id, row.target_kek_id, &row.phase).map_err(kek_db)
}

fn invalid(state: &KekState, attempted: &str) -> KekStoreError {
    KekStoreError::InvalidTransition(format!(
        "{attempted} is not allowed in phase {} (active `{}`, target {:?})",
        state.phase.name(),
        state.active.0,
        state.target.as_ref().map(|t| t.0.as_str())
    ))
}

impl KekStore for PgKekStore {
    async fn initialize(&self, first: &KekId) -> Result<KekState, KekStoreError> {
        let mut tx = self.pool.begin().await.map_err(kek_db)?;
        sqlx::query!(
            "INSERT INTO kek_state (id, active_kek_id) VALUES (1, $1) ON CONFLICT (id) DO NOTHING",
            first.0
        )
        .execute(&mut *tx)
        .await
        .map_err(kek_db)?;
        let state = read_state(&mut tx).await?;
        tx.commit().await.map_err(kek_db)?;
        Ok(state)
    }

    async fn state(&self) -> Result<KekState, KekStoreError> {
        let mut conn = self.pool.acquire().await.map_err(kek_db)?;
        read_state(&mut conn).await
    }

    async fn request_rotation(&self, target: &KekId) -> Result<KekState, KekStoreError> {
        let mut tx = self.pool.begin().await.map_err(kek_db)?;
        let state = lock_state(&mut tx).await?;
        if state.phase != RewrapPhase::Idle || state.active == *target {
            return Err(invalid(&state, &format!("rotation to `{}`", target.0)));
        }
        sqlx::query!(
            "UPDATE kek_state SET target_kek_id = $1, phase = 'waiting_for_instances', \
             updated_at = now() WHERE id = 1",
            target.0
        )
        .execute(&mut *tx)
        .await
        .map_err(kek_db)?;
        tx.commit().await.map_err(kek_db)?;
        tracing::info!(
            event = "kek_rotation_requested",
            active = %state.active.0,
            target = %target.0
        );
        Ok(KekState {
            active: state.active,
            target: Some(target.clone()),
            phase: RewrapPhase::WaitingForInstances,
        })
    }

    async fn activate(
        &self,
        lease: &LeaderLease,
        target: &KekId,
        ttl: Duration,
    ) -> Result<ActivateOutcome, KekStoreError> {
        let ttl = duration_to_micros(ttl).map_err(kek_db)?;
        let mut tx = self.pool.begin().await.map_err(kek_db)?;
        fence(&mut tx, lease).await.map_err(KekStoreError::Fenced)?;
        let state = lock_state(&mut tx).await?;
        if state.phase != RewrapPhase::WaitingForInstances || state.target.as_ref() != Some(target)
        {
            return Err(invalid(&state, &format!("activating `{}`", target.0)));
        }
        // The gate again, under the row lock: a live instance without the target that
        // registered after the caller's own check still blocks the activation.
        let activated = sqlx::query!(
            "UPDATE kek_state SET active_kek_id = $1, phase = 'rewrapping', updated_at = now() \
             WHERE id = 1 AND NOT EXISTS (SELECT 1 FROM instance_heartbeats \
             WHERE last_seen_at > now() - $2::bigint * interval '1 microsecond' \
             AND NOT ($1 = ANY(kek_ids)))",
            target.0,
            ttl
        )
        .execute(&mut *tx)
        .await
        .map_err(kek_db)?
        .rows_affected();
        if activated == 0 {
            return Ok(ActivateOutcome::InstancesMissing);
        }
        bump(&mut tx, &ConfigScope::Global).await.map_err(kek_db)?;
        tx.commit().await.map_err(kek_db)?;
        Ok(ActivateOutcome::Activated(KekState {
            active: target.clone(),
            target: Some(target.clone()),
            phase: RewrapPhase::Rewrapping,
        }))
    }

    async fn finish(&self, lease: &LeaderLease) -> Result<FinishOutcome, KekStoreError> {
        let mut tx = self.pool.begin().await.map_err(kek_db)?;
        fence(&mut tx, lease).await.map_err(KekStoreError::Fenced)?;
        let state = lock_state(&mut tx).await?;
        if state.phase != RewrapPhase::Rewrapping {
            return Err(invalid(&state, "finishing the rewrap"));
        }
        // A statement after the lock: it sees every credential write committed before it.
        let remaining = sqlx::query_scalar!(
            "SELECT EXISTS (SELECT 1 FROM credentials \
             WHERE kek_id <> $1 AND shredded_at IS NULL) \
             OR EXISTS (SELECT 1 FROM team_deks WHERE kek_id <> $1) \
             OR EXISTS (SELECT 1 FROM org_deks WHERE kek_id <> $1) AS \"remaining!\"",
            state.active.0
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(kek_db)?;
        if remaining {
            return Ok(FinishOutcome::DeksRemaining);
        }
        sqlx::query!(
            "UPDATE kek_state SET target_kek_id = NULL, phase = 'idle', updated_at = now() \
             WHERE id = 1"
        )
        .execute(&mut *tx)
        .await
        .map_err(kek_db)?;
        bump(&mut tx, &ConfigScope::Global).await.map_err(kek_db)?;
        tx.commit().await.map_err(kek_db)?;
        Ok(FinishOutcome::Completed)
    }
}

/// Wrapped data keys of `credentials`, `team_deks` and `org_deks`, on the jobs pool.
#[derive(Debug, Clone)]
pub struct PgWrappedDekRepo {
    pool: PgPool,
}

impl PgWrappedDekRepo {
    pub fn new(pools: &PgPools) -> PgWrappedDekRepo {
        PgWrappedDekRepo {
            pool: pools.jobs().clone(),
        }
    }
}

fn dek_db(e: impl std::fmt::Display) -> DekRepoError {
    DekRepoError::Db(e.to_string())
}

impl WrappedDekRepo for PgWrappedDekRepo {
    async fn next_batch(
        &self,
        lease: &LeaderLease,
        not_kek: &KekId,
        limit: u32,
    ) -> Result<Vec<WrappedDekRow>, DekRepoError> {
        let mut tx = self.pool.begin().await.map_err(dek_db)?;
        fence(&mut tx, lease).await.map_err(DekRepoError::Fenced)?;
        let rows = sqlx::query!(
            "SELECT $3::text AS \"kind!\", id AS \"id!\", kek_id AS \"kek_id!\", \
             wrapped_dek AS \"wrapped_dek!\" FROM credentials \
             WHERE kek_id <> $1 AND shredded_at IS NULL \
             UNION ALL SELECT $4::text, team_id, kek_id, wrapped_dek FROM team_deks \
             WHERE kek_id <> $1 \
             UNION ALL SELECT $5::text, org_id, kek_id, wrapped_dek FROM org_deks \
             WHERE kek_id <> $1 ORDER BY 1, 2 LIMIT $2",
            not_kek.0,
            i64::from(limit),
            KIND_CREDENTIAL,
            KIND_TEAM_DEK,
            KIND_ORG_DEK
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(dek_db)?;
        tx.commit().await.map_err(dek_db)?;
        rows.into_iter()
            .map(|r| {
                let id = match r.kind.as_str() {
                    KIND_CREDENTIAL => DekRowId::Credential(CredentialId::new(from_uuid(r.id))),
                    KIND_TEAM_DEK => DekRowId::TeamDek(TeamId::new(from_uuid(r.id))),
                    KIND_ORG_DEK => DekRowId::OrgDek(OrgId::new(from_uuid(r.id))),
                    other => return Err(dek_db(format!("unknown data key row kind `{other}`"))),
                };
                Ok(WrappedDekRow {
                    id,
                    kek_id: KekId(r.kek_id),
                    wrapped_dek: r.wrapped_dek,
                })
            })
            .collect()
    }

    async fn replace(
        &self,
        lease: &LeaderLease,
        row: &WrappedDekRow,
        new_kek: &KekId,
        new_wrapped: &[u8],
    ) -> Result<bool, DekRepoError> {
        let mut tx = self.pool.begin().await.map_err(dek_db)?;
        fence(&mut tx, lease).await.map_err(DekRepoError::Fenced)?;
        let updated = match row.id {
            DekRowId::Credential(id) => {
                sqlx::query!(
                    "UPDATE credentials SET wrapped_dek = $4, kek_id = $5 \
                 WHERE id = $1 AND kek_id = $2 AND wrapped_dek = $3",
                    to_uuid(id.ulid()),
                    row.kek_id.0,
                    row.wrapped_dek,
                    new_wrapped,
                    new_kek.0
                )
                .execute(&mut *tx)
                .await
            }
            DekRowId::TeamDek(id) => {
                sqlx::query!(
                    "UPDATE team_deks SET wrapped_dek = $4, kek_id = $5 \
                 WHERE team_id = $1 AND kek_id = $2 AND wrapped_dek = $3",
                    to_uuid(id.ulid()),
                    row.kek_id.0,
                    row.wrapped_dek,
                    new_wrapped,
                    new_kek.0
                )
                .execute(&mut *tx)
                .await
            }
            DekRowId::OrgDek(id) => {
                sqlx::query!(
                    "UPDATE org_deks SET wrapped_dek = $4, kek_id = $5 \
                 WHERE org_id = $1 AND kek_id = $2 AND wrapped_dek = $3",
                    to_uuid(id.ulid()),
                    row.kek_id.0,
                    row.wrapped_dek,
                    new_wrapped,
                    new_kek.0
                )
                .execute(&mut *tx)
                .await
            }
        }
        .map_err(dek_db)?
        .rows_affected();
        tx.commit().await.map_err(dek_db)?;
        Ok(updated == 1)
    }
}

/// Every KEK that wraps at least one stored data key.
pub(crate) async fn kek_ids_in_use(
    conn: &mut PgConnection,
) -> Result<BTreeSet<KekId>, sqlx::Error> {
    let ids = sqlx::query_scalar!(
        "SELECT kek_id AS \"kek_id!\" FROM credentials WHERE shredded_at IS NULL \
         UNION SELECT kek_id FROM team_deks \
         UNION SELECT kek_id FROM org_deks"
    )
    .fetch_all(conn)
    .await?;
    Ok(ids.into_iter().map(KekId).collect())
}
