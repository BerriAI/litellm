//! `discovered_models` (design §8.4.2.4, plan P-7): fenced writes of the discovery job on the
//! jobs pool, reads for `/v1/models` on the admin pool.

use litellm_domain::ids::{DeploymentId, OrgId};
use litellm_ports::config::ConfigScope;
use litellm_ports::jobs::{JobError, LeaderLease};
use litellm_ports::models::{DiscoveredModel, DiscoveryError, DiscoveryRepo};
use sqlx::PgPool;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::jobs::fence;
use crate::pools::PgPools;
use crate::revision::bump;

#[derive(Debug, Clone)]
pub struct PgDiscoveryRepo {
    jobs: PgPool,
    reads: PgPool,
}

impl PgDiscoveryRepo {
    pub fn new(pools: &PgPools) -> PgDiscoveryRepo {
        PgDiscoveryRepo {
            jobs: pools.jobs().clone(),
            reads: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> DiscoveryError {
    DiscoveryError::Db(error.to_string())
}

fn fenced(error: JobError) -> DiscoveryError {
    match error {
        JobError::Fenced { mine, current } => DiscoveryError::Fenced { mine, current },
        other => db(other),
    }
}

impl DiscoveryRepo for PgDiscoveryRepo {
    async fn discovered(
        &self,
        deployments: &[DeploymentId],
    ) -> Result<Vec<DiscoveredModel>, DiscoveryError> {
        let ids: Vec<Uuid> = deployments.iter().map(|d| to_uuid(d.ulid())).collect();
        let rows = sqlx::query!(
            r#"SELECT deployment_id, model_id,
                      (extract(epoch from last_seen_at) * 1000000)::bigint AS "last_seen_us!"
               FROM discovered_models WHERE deployment_id = ANY($1)
               ORDER BY deployment_id, model_id"#,
            &ids
        )
        .fetch_all(&self.reads)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|r| {
                Ok(DiscoveredModel {
                    deployment: DeploymentId::new(from_uuid(r.deployment_id)),
                    model_id: r.model_id,
                    last_seen_at: ts_from_micros(r.last_seen_us).map_err(db)?,
                })
            })
            .collect()
    }

    async fn record(
        &self,
        lease: &LeaderLease,
        deployment: DeploymentId,
        models: &[String],
    ) -> Result<(), DiscoveryError> {
        let mut tx = self.jobs.begin().await.map_err(db)?;
        fence(&mut tx, lease).await.map_err(fenced)?;
        let deployment_id = to_uuid(deployment.ulid());
        let inserted = sqlx::query_scalar!(
            "INSERT INTO discovered_models (deployment_id, model_id) \
             SELECT DISTINCT $1::uuid, m FROM unnest($2::text[]) AS m \
             ON CONFLICT (deployment_id, model_id) DO NOTHING RETURNING model_id",
            deployment_id,
            models
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(db)?;
        sqlx::query!(
            "UPDATE discovered_models SET last_seen_at = now() \
             WHERE deployment_id = $1 AND model_id = ANY($2)",
            deployment_id,
            models
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if !inserted.is_empty() {
            let owner = sqlx::query_scalar!(
                "SELECT owner_org FROM deployments WHERE id = $1",
                deployment_id
            )
            .fetch_one(&mut *tx)
            .await
            .map_err(db)?;
            let scope = owner.map_or(ConfigScope::Global, |o| {
                ConfigScope::Org(OrgId::new(from_uuid(o)))
            });
            bump(&mut tx, &scope).await.map_err(db)?;
        }
        tx.commit().await.map_err(db)
    }
}
