//! The deployment health check history (design §8.26.6; plan P10 Task 21): `HealthCheckLog` and
//! `HealthCheckReads` over `deployment_health_checks`.

use futures_util::future::BoxFuture;
use litellm_domain::ids::{DeploymentId, InstanceId, ModelGroupId, OrgId};
use litellm_domain::router::policy::Endpoint;
use litellm_ports::health_log::{
    CheckSource, DeploymentFacts, HealthCheckEntry, HealthCheckLog, HealthCheckReads,
    HealthHistoryQuery, HealthLogError, StoredHealthCheck,
};
use sqlx::PgPool;
use ulid::Ulid;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::pools::PgPools;

#[derive(Debug, Clone)]
pub struct PgHealthChecks {
    pool: PgPool,
}

impl PgHealthChecks {
    pub fn new(pools: &PgPools) -> PgHealthChecks {
        PgHealthChecks {
            pool: pools.admin().clone(),
        }
    }
}

fn unavailable(error: impl std::fmt::Display) -> HealthLogError {
    tracing::warn!(%error, "the health check log failed");
    HealthLogError::Unavailable
}

impl HealthCheckLog for PgHealthChecks {
    fn record(&self, e: HealthCheckEntry) -> BoxFuture<'_, Result<(), HealthLogError>> {
        Box::pin(async move {
            sqlx::query!(
                "INSERT INTO deployment_health_checks
                   (check_id, deployment_id, model_group_id, checked_at, source, status, latency_ms,
                    error_class, error_message, checked_by, instance_id)
                 VALUES ($1, $2, $3, timestamptz 'epoch' + $4::bigint * interval '1 microsecond',
                         $5, $6, $7, $8, $9, $10, $11)",
                to_uuid(Ulid::new()),
                to_uuid(e.deployment_id.ulid()),
                e.model_group_id.map(|id| to_uuid(id.ulid())),
                ts_to_micros(e.checked_at),
                e.source.name(),
                e.status,
                e.latency_ms.map(i32::try_from).transpose().map_err(unavailable)?,
                e.error_class,
                e.error_message,
                e.checked_by,
                e.instance_id.map(|id| to_uuid(id.ulid())),
            )
            .execute(&self.pool)
            .await
            .map(drop)
            .map_err(unavailable)
        })
    }
}

struct Raw {
    check_id: Uuid,
    deployment_id: Uuid,
    model_group_id: Option<Uuid>,
    checked_us: i64,
    source: String,
    status: String,
    latency_ms: Option<i32>,
    error_class: Option<String>,
    error_message: Option<String>,
    checked_by: Option<String>,
    instance_id: Option<Uuid>,
}

impl Raw {
    fn into_stored(self) -> Result<StoredHealthCheck, HealthLogError> {
        Ok(StoredHealthCheck {
            check_id: self.check_id.to_string(),
            entry: HealthCheckEntry {
                deployment_id: DeploymentId::new(from_uuid(self.deployment_id)),
                model_group_id: self
                    .model_group_id
                    .map(|id| ModelGroupId::new(from_uuid(id))),
                checked_at: ts_from_micros(self.checked_us).map_err(unavailable)?,
                source: CheckSource::parse(&self.source)
                    .ok_or_else(|| unavailable("unknown source"))?,
                status: self.status,
                latency_ms: self
                    .latency_ms
                    .map(u32::try_from)
                    .transpose()
                    .map_err(unavailable)?,
                error_class: self.error_class,
                error_message: self.error_message,
                checked_by: self.checked_by,
                instance_id: self.instance_id.map(|id| InstanceId::new(from_uuid(id))),
            },
        })
    }
}

impl HealthCheckReads for PgHealthChecks {
    async fn history(
        &self,
        q: &HealthHistoryQuery,
    ) -> Result<Vec<StoredHealthCheck>, HealthLogError> {
        let (after_us, after_id) = match &q.after {
            Some((at, id)) => (
                Some(ts_to_micros(*at)),
                Some(id.parse::<Uuid>().map_err(unavailable)?),
            ),
            None => (None, None),
        };
        sqlx::query_as!(
            Raw,
            r#"SELECT check_id, deployment_id, model_group_id,
                      (extract(epoch from checked_at) * 1000000)::bigint AS "checked_us!",
                      source, status, latency_ms, error_class, error_message, checked_by, instance_id
                 FROM deployment_health_checks
                WHERE deployment_id = $1
                  AND ($2::text IS NULL OR source = $2)
                  AND ($3::bigint IS NULL OR checked_at >= timestamptz 'epoch' + $3::bigint * interval '1 microsecond')
                  AND ($4::bigint IS NULL OR checked_at <= timestamptz 'epoch' + $4::bigint * interval '1 microsecond')
                  AND ($5::bigint IS NULL OR (checked_at, check_id) <
                        (timestamptz 'epoch' + $5::bigint * interval '1 microsecond', $6::uuid))
                ORDER BY checked_at DESC, check_id DESC
                LIMIT $7"#,
            to_uuid(q.deployment.ulid()),
            q.source.map(CheckSource::name),
            q.from.map(ts_to_micros),
            q.to.map(ts_to_micros),
            after_us,
            after_id,
            i64::from(q.limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(unavailable)?
        .into_iter()
        .map(Raw::into_stored)
        .collect()
    }

    async fn latest(
        &self,
        orgs: Option<Vec<OrgId>>,
    ) -> Result<Vec<StoredHealthCheck>, HealthLogError> {
        let orgs: Option<Vec<Uuid>> =
            orgs.map(|orgs| orgs.into_iter().map(|o| to_uuid(o.ulid())).collect());
        sqlx::query_as!(
            Raw,
            r#"SELECT DISTINCT ON (c.deployment_id)
                      c.check_id, c.deployment_id, c.model_group_id,
                      (extract(epoch from c.checked_at) * 1000000)::bigint AS "checked_us!",
                      c.source, c.status, c.latency_ms, c.error_class, c.error_message,
                      c.checked_by, c.instance_id
                 FROM deployment_health_checks c
                 JOIN deployments d ON d.id = c.deployment_id AND d.deleted_at IS NULL
                WHERE ($1::uuid[] IS NULL OR d.owner_org = ANY($1))
                ORDER BY c.deployment_id, c.checked_at DESC, c.check_id DESC"#,
            orgs.as_deref()
        )
        .fetch_all(&self.pool)
        .await
        .map_err(unavailable)?
        .into_iter()
        .map(Raw::into_stored)
        .collect()
    }

    async fn last_manual_at(
        &self,
        id: DeploymentId,
    ) -> Result<Option<jiff::Timestamp>, HealthLogError> {
        let latest = sqlx::query_scalar!(
            r#"SELECT (extract(epoch from max(checked_at)) * 1000000)::bigint AS "latest_us?"
                 FROM deployment_health_checks
                WHERE deployment_id = $1 AND source = 'manual'"#,
            to_uuid(id.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .map_err(unavailable)?;
        latest
            .map(ts_from_micros)
            .transpose()
            .map_err(unavailable)
    }

    async fn deployment(
        &self,
        id: DeploymentId,
    ) -> Result<Option<DeploymentFacts>, HealthLogError> {
        let Some(row) = sqlx::query!(
            "SELECT id, owner_org, model_group_id, provider, endpoint
               FROM deployments WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(unavailable)?
        else {
            return Ok(None);
        };
        let endpoint: Endpoint = serde_json::from_value(row.endpoint).map_err(unavailable)?;
        Ok(Some(DeploymentFacts {
            id,
            org: row.owner_org.map(|o| OrgId::new(from_uuid(o))),
            model_group: ModelGroupId::new(from_uuid(row.model_group_id)),
            provider: row.provider,
            k8s: match endpoint {
                Endpoint::K8sService(k8s) => Some(k8s),
                Endpoint::Url { .. } => None,
            },
        }))
    }
}
