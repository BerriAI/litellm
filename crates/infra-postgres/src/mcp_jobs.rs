//! The fenced writes of the leader-elected MCP jobs (design §8.16): server health, the refresh of
//! stored OpenAPI documents and the cleanup of OAuth records. Each write transaction starts with
//! the fence of the lease, so a deposed leader fails instead of writing.

use jiff::Timestamp;
use litellm_domain::ids::{EventId, McpOpenapiSpecId, McpServerId, OrgId};
use litellm_ports::jobs::LeaderLease;
use litellm_ports::mcp_server_ops::{
    HealthErrorClass, HealthStatus, McpJobStore, McpJobStoreError, OauthPurge, StoredOpenApiSpec,
};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use sqlx::{Acquire, PgPool};
use ulid::Ulid;

use crate::ids::{from_uuid, to_uuid};
use crate::jobs::fence;
use crate::mcp_openapi_specs::fetch;
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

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
        let (upstream_clients, credentials) =
            purge_upstream_clients(&mut tx, lease, grants_expired_before).await?;
        tx.commit().await.map_err(db)?;
        Ok(OauthPurge {
            grants,
            clients,
            upstream_clients,
            credentials,
        })
    }
}

/// Deletes the registered upstream clients that expired before `expired_before` and that no
/// server uses, then the sealed credential row each of them held, but only when nothing else
/// refers to that row (a credential another server, client or integration still uses stays: the
/// delete runs in a savepoint and a foreign key violation skips it). Each deleted credential
/// leaves an audit row. Returns the number of clients and of credentials deleted.
async fn purge_upstream_clients(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    lease: &LeaderLease,
    expired_before: Timestamp,
) -> Result<(u64, u64), McpJobStoreError> {
    let expired = sqlx::query!(
        r#"SELECT c.id AS "id!", c.credential_id, cr.owner_org
             FROM mcp_oauth_clients c LEFT JOIN credentials cr ON cr.id = c.credential_id
            WHERE c.expires_at IS NOT NULL
              AND c.expires_at < to_timestamp($1::bigint::double precision / 1000000.0)
              AND NOT EXISTS (SELECT 1 FROM mcp_servers s WHERE s.oauth_client_id = c.id)
            FOR UPDATE OF c"#,
        expired_before.as_microsecond()
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(db)?;
    let (mut clients, mut credentials) = (0_u64, 0_u64);
    for row in expired {
        clients += sqlx::query!("DELETE FROM mcp_oauth_clients WHERE id = $1", row.id)
            .execute(&mut **tx)
            .await
            .map_err(db)?
            .rows_affected();
        let Some(credential) = row.credential_id else {
            continue;
        };
        let mut savepoint = tx.begin().await.map_err(db)?;
        let deleted = sqlx::query!(
            "DELETE FROM credentials WHERE id = $1 AND credential_kind = 'oauth_client_credentials'",
            credential
        )
        .execute(&mut *savepoint)
        .await;
        match deleted {
            Ok(done) if done.rows_affected() == 1 => {
                savepoint.commit().await.map_err(db)?;
                credentials += 1;
                let audit = AuditEntry {
                    id: EventId::new(Ulid::new()),
                    actor_kind: AuditActorKind::System,
                    actor_id: lease.job.0.to_owned(),
                };
                write_audit_details(
                    &mut **tx,
                    &audit,
                    Audited {
                        action: "mcp_oauth_client.expire",
                        target_kind: "credential",
                        target_id: from_uuid(credential).to_string(),
                        org: row.owner_org.map(|org| OrgId::new(from_uuid(org))),
                        team: None,
                    },
                    &serde_json::json!({"client": from_uuid(row.id).to_string()}),
                )
                .await
                .map_err(db)?;
            }
            Ok(_) => savepoint.rollback().await.map_err(db)?,
            Err(error) if is_foreign_key_violation(&error) => {
                savepoint.rollback().await.map_err(db)?;
            }
            Err(error) => return Err(db(error)),
        }
    }
    Ok((clients, credentials))
}

fn is_foreign_key_violation(error: &sqlx::Error) -> bool {
    error
        .as_database_error()
        .is_some_and(|d| d.code().as_deref() == Some("23503"))
}
