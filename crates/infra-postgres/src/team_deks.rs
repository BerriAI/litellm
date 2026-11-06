//! Team data keys (`team_deks`): one KEK-wrapped data key per team (design §5.3, §8.13).

use litellm_domain::ids::TeamId;
use litellm_ports::secrets::{
    EnvelopeError, KekId, SealedDek, StoredTeamDek, TeamDekError, TeamDekRepo,
};
use sqlx::{PgExecutor, PgPool};
use uuid::Uuid;

use crate::credentials::share_active_kek;
use crate::ids::to_uuid;
use crate::pools::PgPools;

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
