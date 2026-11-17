//! `router_profile_embeddings` (design §8.24.2): fenced writes of the embeddings job on the jobs
//! pool, reads for the request path on the admin pool.

use litellm_domain::ids::RouterProfileId;
use litellm_ports::jobs::{JobError, LeaderLease};
use litellm_ports::router_embeddings::{RouterEmbeddingError, RouterEmbeddingStore, StoredVector};
use sqlx::PgPool;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};
use crate::jobs::fence;
use crate::pools::PgPools;

#[derive(Debug, Clone)]
pub struct PgRouterEmbeddings {
    jobs: PgPool,
    reads: PgPool,
}

impl PgRouterEmbeddings {
    pub fn new(pools: &PgPools) -> PgRouterEmbeddings {
        PgRouterEmbeddings {
            jobs: pools.jobs().clone(),
            reads: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> RouterEmbeddingError {
    RouterEmbeddingError::Db(error.to_string())
}

fn fenced(error: JobError) -> RouterEmbeddingError {
    match error {
        JobError::Fenced { mine, current } => RouterEmbeddingError::Fenced { mine, current },
        other => db(other),
    }
}

fn version_i64(version: u64) -> Result<i64, RouterEmbeddingError> {
    i64::try_from(version).map_err(db)
}

impl RouterEmbeddingStore for PgRouterEmbeddings {
    async fn load(
        &self,
        profile: RouterProfileId,
        version: u64,
    ) -> Result<Vec<StoredVector>, RouterEmbeddingError> {
        let rows = sqlx::query!(
            "SELECT route_name, utterance_idx, vector FROM router_profile_embeddings \
             WHERE profile_id = $1 AND version = $2 ORDER BY utterance_idx",
            to_uuid(profile.ulid()),
            version_i64(version)?
        )
        .fetch_all(&self.reads)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|r| {
                Ok(StoredVector {
                    route: r.route_name,
                    utterance_idx: u32::try_from(r.utterance_idx).map_err(db)?,
                    vector: r.vector,
                })
            })
            .collect()
    }

    async fn ready_versions(
        &self,
        profiles: &[RouterProfileId],
    ) -> Result<Vec<(RouterProfileId, u64)>, RouterEmbeddingError> {
        let ids: Vec<Uuid> = profiles.iter().map(|p| to_uuid(p.ulid())).collect();
        let rows = sqlx::query!(
            r#"SELECT DISTINCT profile_id, version FROM router_profile_embeddings
               WHERE profile_id = ANY($1) ORDER BY profile_id, version"#,
            &ids
        )
        .fetch_all(&self.reads)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|r| {
                Ok((
                    RouterProfileId::new(from_uuid(r.profile_id)),
                    u64::try_from(r.version).map_err(db)?,
                ))
            })
            .collect()
    }

    async fn replace(
        &self,
        lease: &LeaderLease,
        profile: RouterProfileId,
        version: u64,
        rows: &[StoredVector],
    ) -> Result<(), RouterEmbeddingError> {
        let mut tx = self.jobs.begin().await.map_err(db)?;
        fence(&mut tx, lease).await.map_err(fenced)?;
        let profile_id = to_uuid(profile.ulid());
        let version = version_i64(version)?;
        sqlx::query!(
            "DELETE FROM router_profile_embeddings WHERE profile_id = $1",
            profile_id
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        for row in rows {
            let index = i32::try_from(row.utterance_idx).map_err(db)?;
            sqlx::query!(
                "INSERT INTO router_profile_embeddings \
                 (profile_id, version, utterance_idx, route_name, vector) \
                 VALUES ($1, $2, $3, $4, $5)",
                profile_id,
                version,
                index,
                row.route,
                &row.vector
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        }
        tx.commit().await.map_err(db)
    }
}
