//! Team data keys (`team_deks`): one KEK-wrapped data key per team (design §5.3, §8.13).

use litellm_domain::ids::{OrgId, TeamId};
use litellm_ports::config::ConfigScope;
use litellm_ports::jobs::LeaderLease;
use litellm_ports::secrets::{
    DekRepoError, DekShredRepo, EnvelopeError, KekId, SealedDek, ShredBlock, ShredOutcome,
    StoredTeamDek, TeamDekError, TeamDekRepo,
};
use sqlx::{PgExecutor, PgPool};
use uuid::Uuid;

use crate::credentials::share_active_kek;
use crate::ids::{from_uuid, to_uuid};
use crate::jobs::fence;
use crate::pools::PgPools;
use crate::revision::bump;

/// Reads and creates team data keys through the admission pool.
#[derive(Debug, Clone)]
pub struct PgTeamDekRepo {
    pool: PgPool,
}

impl PgTeamDekRepo {
    pub fn new(pools: &PgPools) -> PgTeamDekRepo {
        PgTeamDekRepo {
            pool: pools.admission().clone(),
        }
    }
}

fn db(e: impl std::fmt::Display) -> TeamDekError {
    TeamDekError::Db(e.to_string())
}

async fn read_row<'e>(
    executor: impl PgExecutor<'e>,
    team: Uuid,
) -> Result<Option<StoredTeamDek>, TeamDekError> {
    let row = sqlx::query!(
        "SELECT kek_id, wrapped_dek, version FROM team_deks WHERE team_id = $1",
        team
    )
    .fetch_optional(executor)
    .await
    .map_err(db)?;
    row.map(|row| {
        Ok(StoredTeamDek {
            kek_id: KekId(row.kek_id),
            wrapped_dek: row.wrapped_dek,
            version: u64::try_from(row.version)
                .map_err(|_| db(format!("negative team dek version {}", row.version)))?,
        })
    })
    .transpose()
}

impl TeamDekRepo for PgTeamDekRepo {
    async fn get(&self, team: TeamId) -> Result<Option<StoredTeamDek>, TeamDekError> {
        read_row(&self.pool, to_uuid(team.ulid())).await
    }

    async fn get_or_create<W>(
        &self,
        team: TeamId,
        kek: &KekId,
        wrap: W,
    ) -> Result<StoredTeamDek, TeamDekError>
    where
        W: FnOnce() -> Result<SealedDek, EnvelopeError> + Send,
    {
        let id = to_uuid(team.ulid());
        if let Some(stored) = read_row(&self.pool, id).await? {
            return Ok(stored);
        }
        let mut tx = self.pool.begin().await.map_err(db)?;
        let active = share_active_kek(&mut tx).await.map_err(db)?;
        if active.as_ref() != Some(kek) {
            return Err(TeamDekError::StaleKek);
        }
        let live = sqlx::query_scalar!(
            "SELECT id FROM teams WHERE id = $1 AND deleted_at IS NULL FOR KEY SHARE",
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        if live.is_none() {
            return Err(TeamDekError::TeamDeleted);
        }
        let dek = wrap()?;
        if dek.kek_id != *kek {
            return Err(TeamDekError::StaleKek);
        }
        sqlx::query!(
            "INSERT INTO team_deks (team_id, wrapped_dek, kek_id) VALUES ($1, $2, $3) \
             ON CONFLICT (team_id) DO NOTHING",
            id,
            dek.wrapped_dek,
            dek.kek_id.0
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        let stored = read_row(&mut *tx, id)
            .await?
            .ok_or_else(|| db("team data key missing after insert"))?;
        tx.commit().await.map_err(db)?;
        Ok(stored)
    }
}

/// The deferred shred of team data keys and of deleted organizations' credentials, on the jobs
/// pool.
#[derive(Debug, Clone)]
pub struct PgDekShredRepo {
    pool: PgPool,
}

impl PgDekShredRepo {
    pub fn new(pools: &PgPools) -> PgDekShredRepo {
        PgDekShredRepo {
            pool: pools.jobs().clone(),
        }
    }
}

fn shred_db(e: impl std::fmt::Display) -> DekRepoError {
    DekRepoError::Db(e.to_string())
}

fn count(n: i64) -> Result<u64, DekRepoError> {
    u64::try_from(n).map_err(|_| shred_db(format!("negative count {n}")))
}

impl DekShredRepo for PgDekShredRepo {
    async fn pending(
        &self,
        lease: &LeaderLease,
        after: Option<TeamId>,
        limit: u32,
    ) -> Result<Vec<TeamId>, DekRepoError> {
        let mut tx = self.pool.begin().await.map_err(shred_db)?;
        fence(&mut tx, lease).await.map_err(DekRepoError::Fenced)?;
        let teams = sqlx::query_scalar!(
            r#"SELECT team_id AS "team_id!" FROM deferred_effects
              WHERE kind = 'dek_crypto_shred' AND completed_at IS NULL
                AND ($1::uuid IS NULL OR team_id > $1)
              ORDER BY team_id LIMIT $2"#,
            after.map(|team| to_uuid(team.ulid())),
            i64::from(limit)
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(shred_db)?;
        tx.commit().await.map_err(shred_db)?;
        Ok(teams
            .into_iter()
            .map(|id| TeamId::new(from_uuid(id)))
            .collect())
    }

    async fn shred(&self, lease: &LeaderLease, team: TeamId) -> Result<ShredOutcome, DekRepoError> {
        let id = to_uuid(team.ulid());
        let mut tx = self.pool.begin().await.map_err(shred_db)?;
        fence(&mut tx, lease).await.map_err(DekRepoError::Fenced)?;
        let locked = sqlx::query!(
            r#"SELECT org_id, deleted_at IS NOT NULL AS "deleted!" FROM teams
                WHERE id = $1 FOR UPDATE SKIP LOCKED"#,
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(shred_db)?;
        let Some(locked) = locked else {
            return Ok(ShredOutcome::Blocked(ShredBlock::Busy));
        };
        if !locked.deleted {
            return Ok(ShredOutcome::Blocked(ShredBlock::TeamLive));
        }
        let completed = sqlx::query_scalar!(
            r#"SELECT completed_at IS NOT NULL AS "completed!" FROM deferred_effects
                WHERE kind = 'dek_crypto_shred' AND team_id = $1 FOR UPDATE"#,
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(shred_db)?
        .ok_or_else(|| shred_db(format!("team {team} has no pending shred effect")))?;
        if completed {
            return Ok(ShredOutcome::AlreadyDone);
        }
        let open = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM billing_operations
                WHERE team_id = $1 AND state IN ('reserved','dispatched','async_pending','uncertain')"#,
            id
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(shred_db)?;
        if open > 0 {
            return Ok(ShredOutcome::Blocked(ShredBlock::OpenOperations(count(
                open,
            )?)));
        }
        let resources = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM managed_resources
                WHERE team_id = $1 AND state NOT IN ('deleted','orphaned')"#,
            id
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(shred_db)?;
        if resources > 0 {
            return Ok(ShredOutcome::Blocked(ShredBlock::ResourcesRemain(count(
                resources,
            )?)));
        }
        let lost = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM lost_provider_copies
                WHERE team_id = $1 AND state = 'pending'"#,
            id
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(shred_db)?;
        if lost > 0 {
            return Ok(ShredOutcome::Blocked(ShredBlock::LostCopiesPending(count(
                lost,
            )?)));
        }
        sqlx::query!("DELETE FROM team_deks WHERE team_id = $1", id)
            .execute(&mut *tx)
            .await
            .map_err(shred_db)?;
        sqlx::query!(
            "UPDATE deferred_effects SET completed_at = now()
              WHERE kind = 'dek_crypto_shred' AND team_id = $1",
            id
        )
        .execute(&mut *tx)
        .await
        .map_err(shred_db)?;
        sqlx::query!(
            "INSERT INTO audit_log (id, actor_kind, actor_id, action, target_kind, target_id, org_id)
             VALUES (gen_random_uuid(), 'system', 'dek_crypto_shred', 'team.dek_shred', 'team', $1, $2)",
            team.to_string(),
            locked.org_id
        )
        .execute(&mut *tx)
        .await
        .map_err(shred_db)?;
        tx.commit().await.map_err(shred_db)?;
        Ok(ShredOutcome::Shredded)
    }

    async fn pending_orgs(
        &self,
        lease: &LeaderLease,
        after: Option<OrgId>,
        limit: u32,
    ) -> Result<Vec<OrgId>, DekRepoError> {
        let mut tx = self.pool.begin().await.map_err(shred_db)?;
        fence(&mut tx, lease).await.map_err(DekRepoError::Fenced)?;
        let orgs = sqlx::query_scalar!(
            r#"SELECT org_id AS "org_id!" FROM deferred_effects
              WHERE kind = 'org_credential_shred' AND completed_at IS NULL
                AND ($1::uuid IS NULL OR org_id > $1)
              ORDER BY org_id LIMIT $2"#,
            after.map(|org| to_uuid(org.ulid())),
            i64::from(limit)
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(shred_db)?;
        tx.commit().await.map_err(shred_db)?;
        Ok(orgs
            .into_iter()
            .map(|id| OrgId::new(from_uuid(id)))
            .collect())
    }

    async fn shred_org_credentials(
        &self,
        lease: &LeaderLease,
        org: OrgId,
    ) -> Result<ShredOutcome, DekRepoError> {
        let id = to_uuid(org.ulid());
        let mut tx = self.pool.begin().await.map_err(shred_db)?;
        fence(&mut tx, lease).await.map_err(DekRepoError::Fenced)?;
        let deleted = sqlx::query_scalar!(
            r#"SELECT deleted_at IS NOT NULL AS "deleted!" FROM organizations
                WHERE id = $1 FOR UPDATE SKIP LOCKED"#,
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(shred_db)?;
        let Some(deleted) = deleted else {
            return Ok(ShredOutcome::Blocked(ShredBlock::Busy));
        };
        if !deleted {
            return Ok(ShredOutcome::Blocked(ShredBlock::OrgLive));
        }
        let completed = sqlx::query_scalar!(
            r#"SELECT completed_at IS NOT NULL AS "completed!" FROM deferred_effects
                WHERE kind = 'org_credential_shred' AND org_id = $1 FOR UPDATE"#,
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(shred_db)?
        .ok_or_else(|| shred_db(format!("organization {org} has no pending shred effect")))?;
        if completed {
            return Ok(ShredOutcome::AlreadyDone);
        }
        let teams = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM deferred_effects e JOIN teams t ON t.id = e.team_id
                WHERE e.kind = 'dek_crypto_shred' AND e.completed_at IS NULL AND t.org_id = $1"#,
            id
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(shred_db)?;
        if teams > 0 {
            return Ok(ShredOutcome::Blocked(ShredBlock::TeamShredsPending(count(
                teams,
            )?)));
        }
        let lost = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM lost_provider_copies
                WHERE state = 'pending'
                  AND (owner_org = $1 OR team_id IN (SELECT id FROM teams WHERE org_id = $1))"#,
            id
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(shred_db)?;
        if lost > 0 {
            return Ok(ShredOutcome::Blocked(ShredBlock::LostCopiesPending(count(
                lost,
            )?)));
        }
        let shredded = sqlx::query!(
            "UPDATE credentials
                SET ciphertext = ''::bytea, wrapped_dek = ''::bytea, shredded_at = now(),
                    version = version + 1, updated_at = now()
              WHERE owner_org = $1 AND shredded_at IS NULL",
            id
        )
        .execute(&mut *tx)
        .await
        .map_err(shred_db)?
        .rows_affected();
        sqlx::query!(
            "UPDATE deferred_effects SET completed_at = now()
              WHERE kind = 'org_credential_shred' AND org_id = $1",
            id
        )
        .execute(&mut *tx)
        .await
        .map_err(shred_db)?;
        sqlx::query!(
            "INSERT INTO audit_log
               (id, actor_kind, actor_id, action, target_kind, target_id, org_id, details)
             VALUES (gen_random_uuid(), 'system', 'dek_crypto_shred',
                     'organization.credential_shred', 'organization', $1, $2,
                     jsonb_build_object('credentials', $3::bigint))",
            org.to_string(),
            id,
            i64::try_from(shredded).map_err(shred_db)?
        )
        .execute(&mut *tx)
        .await
        .map_err(shred_db)?;
        bump(&mut tx, &ConfigScope::Org(org))
            .await
            .map_err(shred_db)?;
        tx.commit().await.map_err(shred_db)?;
        Ok(ShredOutcome::Shredded)
    }
}
