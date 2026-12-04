//! Organization data keys (`org_deks`): one KEK-wrapped data key per organization, which wraps
//! the per-row keys of per-user MCP credentials (design §8.10.9, plan P7 D7).

use litellm_domain::ids::OrgId;
use litellm_ports::secrets::{
    EnvelopeError, KekId, OrgDekError, OrgDekRepo, SealedDek, StoredOrgDek,
};
use sqlx::{PgExecutor, PgPool};
use uuid::Uuid;

use crate::credentials::share_active_kek;
use crate::ids::to_uuid;
use crate::pools::PgPools;

/// Reads and creates organization data keys through the admission pool.
#[derive(Debug, Clone)]
pub struct PgOrgDeks {
    pool: PgPool,
}

impl PgOrgDeks {
    pub fn new(pools: &PgPools) -> PgOrgDeks {
        PgOrgDeks {
            pool: pools.admission().clone(),
        }
    }
}

fn db(e: impl std::fmt::Display) -> OrgDekError {
    OrgDekError::Db(e.to_string())
}

async fn read_row<'e>(
    executor: impl PgExecutor<'e>,
    org: Uuid,
) -> Result<Option<StoredOrgDek>, OrgDekError> {
    let row = sqlx::query!(
        "SELECT kek_id, wrapped_dek, version FROM org_deks WHERE org_id = $1",
        org
    )
    .fetch_optional(executor)
    .await
    .map_err(db)?;
    row.map(|row| {
        Ok(StoredOrgDek {
            kek_id: KekId(row.kek_id),
            wrapped_dek: row.wrapped_dek,
            version: u64::try_from(row.version)
                .map_err(|_| db(format!("negative org dek version {}", row.version)))?,
        })
    })
    .transpose()
}

impl OrgDekRepo for PgOrgDeks {
    async fn get(&self, org: OrgId) -> Result<Option<StoredOrgDek>, OrgDekError> {
        read_row(&self.pool, to_uuid(org.ulid())).await
    }

    async fn get_or_create<W>(
        &self,
        org: OrgId,
        kek: &KekId,
        wrap: W,
    ) -> Result<StoredOrgDek, OrgDekError>
    where
        W: FnOnce() -> Result<SealedDek, EnvelopeError> + Send,
    {
        let id = to_uuid(org.ulid());
        if let Some(stored) = read_row(&self.pool, id).await? {
            return Ok(stored);
        }
        let mut tx = self.pool.begin().await.map_err(db)?;
        let active = share_active_kek(&mut tx).await.map_err(db)?;
        if active.as_ref() != Some(kek) {
            return Err(OrgDekError::StaleKek);
        }
        let live = sqlx::query_scalar!(
            "SELECT id FROM organizations WHERE id = $1 AND deleted_at IS NULL FOR KEY SHARE",
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        if live.is_none() {
            return Err(OrgDekError::OrgDeleted);
        }
        let dek = wrap()?;
        if dek.kek_id != *kek {
            return Err(OrgDekError::StaleKek);
        }
        sqlx::query!(
            "INSERT INTO org_deks (org_id, wrapped_dek, kek_id) VALUES ($1, $2, $3) \
             ON CONFLICT (org_id) DO NOTHING",
            id,
            dek.wrapped_dek,
            dek.kek_id.0
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        let stored = read_row(&mut *tx, id)
            .await?
            .ok_or_else(|| db("org data key missing after insert"))?;
        tx.commit().await.map_err(db)?;
        Ok(stored)
    }
}
