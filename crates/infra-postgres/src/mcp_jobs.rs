//! The fenced writes of the leader-elected MCP jobs (design §8.16): server health, the refresh of
//! stored OpenAPI documents and the cleanup of OAuth records. Each write transaction starts with
//! the fence of the lease, so a deposed leader fails instead of writing.

use jiff::Timestamp;
use litellm_domain::ids::{McpOpenapiSpecId, McpServerId};
use litellm_ports::jobs::LeaderLease;
use litellm_ports::mcp_server_ops::{
    HealthErrorClass, HealthStatus, McpJobStore, McpJobStoreError, OauthPurge, StoredOpenApiSpec,
};
use sqlx::PgPool;

use crate::ids::{from_uuid, to_uuid};
use crate::jobs::fence;
use crate::mcp_openapi_specs::fetch;
use crate::pools::PgPools;

#[derive(Debug, Clone)]
pub struct PgMcpJobStore {
    pool: PgPool,
}

impl PgMcpJobStore {
    pub fn new(pools: &PgPools) -> PgMcpJobStore {
        PgMcpJobStore {
            pool: pools.jobs().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> McpJobStoreError {
    McpJobStoreError::Db(error.to_string())
}

impl McpJobStore for PgMcpJobStore {
    async fn record_health(
        &self,
        lease: &LeaderLease,
        server: McpServerId,
        status: HealthStatus,
        error_class: Option<HealthErrorClass>,
        checked_by_instance: &str,
    ) -> Result<(), McpJobStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease)
            .await
            .map_err(McpJobStoreError::Fenced)?;
        sqlx::query!(
            "INSERT INTO mcp_server_health (server_id, status, checked_at, error_class, checked_by_instance)
             SELECT id, $2, now(), $3, $4 FROM mcp_servers WHERE id = $1 AND deleted_at IS NULL
             ON CONFLICT (server_id) DO UPDATE
                SET status = EXCLUDED.status, checked_at = EXCLUDED.checked_at,
                    error_class = EXCLUDED.error_class,
                    checked_by_instance = EXCLUDED.checked_by_instance",
            to_uuid(server.ulid()),
            status.name(),
            error_class.map(HealthErrorClass::name),
            checked_by_instance
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)
    }

    async fn refreshable_specs(&self) -> Result<Vec<StoredOpenApiSpec>, McpJobStoreError> {
        let ids = sqlx::query!(
            r#"SELECT id AS "id!" FROM mcp_openapi_specs WHERE source_url IS NOT NULL ORDER BY id"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        let mut conn = self.pool.acquire().await.map_err(db)?;
        let mut specs = Vec::with_capacity(ids.len());
        for row in ids {
            let id = McpOpenapiSpecId::new(from_uuid(row.id));
            if let Some(spec) = fetch(&mut conn, id).await.map_err(db)? {
                specs.push(spec);
            }
        }
        Ok(specs)
    }

    async fn refresh_spec(
        &self,
        lease: &LeaderLease,
        id: McpOpenapiSpecId,
        content: &str,
        content_sha256: [u8; 32],
        fetched_at: Timestamp,
        expected_version: u64,
    ) -> Result<bool, McpJobStoreError> {
        let expected = i64::try_from(expected_version).map_err(db)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease)
            .await
            .map_err(McpJobStoreError::Fenced)?;
        let updated = sqlx::query!(
            "UPDATE mcp_openapi_specs
                SET content = $3, content_sha256 = $4,
                    fetched_at = to_timestamp($5::bigint::double precision / 1000000.0),
                    version = version + 1, updated_at = now()
              WHERE id = $1 AND version = $2",
            to_uuid(id.ulid()),
            expected,
            content,
            &content_sha256[..],
            fetched_at.as_microsecond()
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?
        .rows_affected();
        tx.commit().await.map_err(db)?;
        Ok(updated == 1)
    }

    async fn purge_oauth(
        &self,
        lease: &LeaderLease,
        grants_expired_before: Timestamp,
        clients_idle_since: Timestamp,
    ) -> Result<OauthPurge, McpJobStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease)
            .await
            .map_err(McpJobStoreError::Fenced)?;
        let grants = sqlx::query!(
            "DELETE FROM oauth_grants g
              WHERE g.expires_at < to_timestamp($1::bigint::double precision / 1000000.0)
                AND NOT EXISTS (SELECT 1 FROM oauth_grants o WHERE o.replaced_by = g.id
                                  AND o.expires_at >= to_timestamp($1::bigint::double precision / 1000000.0))",
            grants_expired_before.as_microsecond()
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?
        .rows_affected();
        let clients = sqlx::query!(
            "DELETE FROM oauth_clients c
              WHERE COALESCE(c.last_used_at, c.created_at)
                    < to_timestamp($1::bigint::double precision / 1000000.0)
                AND NOT EXISTS (SELECT 1 FROM oauth_grants g WHERE g.client_id = c.client_id)",
            clients_idle_since.as_microsecond()
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?
        .rows_affected();
        let upstream_clients = sqlx::query!(
            "DELETE FROM mcp_oauth_clients c
              WHERE c.expires_at IS NOT NULL
                AND c.expires_at < to_timestamp($1::bigint::double precision / 1000000.0)
                AND NOT EXISTS (SELECT 1 FROM mcp_servers s WHERE s.oauth_client_id = c.id)",
            grants_expired_before.as_microsecond()
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?
        .rows_affected();
        tx.commit().await.map_err(db)?;
        Ok(OauthPurge {
            grants,
            clients,
            upstream_clients,
        })
    }
}
