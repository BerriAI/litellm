//! Management of server rows (design §8.10.15, plan P7 Task 30). Each write bumps the revision of
//! the owner scope and writes its audit entry in the transaction of the write.

use litellm_domain::ids::{McpServerId, OrgId, UserId};
use litellm_domain::mcp::server::{ApprovalStatus, McpServerDef, ProtocolPin};
use litellm_ports::config::McpServerRow;
use litellm_ports::mcp::{McpServerRepo, ServerRepoError};
use litellm_ports::tenancy::AuditEntry;
use serde_json::json;
use sqlx::{PgConnection, PgPool};
use url::Url;

use crate::ids::to_uuid;
use crate::mcp::{McpRepoError, fetch_scope_servers, fetch_server, insert_row, scope_of};
use crate::pools::PgPools;
use crate::revision;
use crate::tenancy::{Audited, write_audit_details};

#[derive(Debug, Clone)]
pub struct PgMcpServerRepo {
    pool: PgPool,
}

impl PgMcpServerRepo {
    pub fn new(pools: &PgPools) -> PgMcpServerRepo {
        PgMcpServerRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> ServerRepoError {
    ServerRepoError::Db(error.to_string())
}

impl From<McpRepoError> for ServerRepoError {
    fn from(error: McpRepoError) -> ServerRepoError {
        match error {
            McpRepoError::NameTaken => ServerRepoError::NameTaken,
            McpRepoError::PrefixTaken => ServerRepoError::PrefixTaken,
            McpRepoError::UnknownServer => ServerRepoError::NotFound,
            McpRepoError::Db(detail) => ServerRepoError::Db(detail),
        }
    }
}

fn unique_violation(error: sqlx::Error) -> ServerRepoError {
    let constraint = error
        .as_database_error()
        .and_then(|d| d.constraint())
        .unwrap_or_default();
    match constraint {
        "mcp_servers_short_prefix_live" => ServerRepoError::PrefixTaken,
        "mcp_servers_owner_name_live" => ServerRepoError::NameTaken,
        _ => db(error),
    }
}

async fn audit(
    tx: &mut PgConnection,
    entry: &AuditEntry,
    action: &'static str,
    id: McpServerId,
    owner: Option<OrgId>,
    details: serde_json::Value,
) -> Result<(), ServerRepoError> {
    write_audit_details(
        tx,
        entry,
        Audited {
            action,
            target_kind: "mcp_server",
            target_id: id.to_string(),
            org: owner,
            team: None,
        },
        &details,
    )
    .await
    .map_err(db)
}

async fn owner_of(
    tx: &mut PgConnection,
    id: McpServerId,
) -> Result<Option<Option<OrgId>>, ServerRepoError> {
    Ok(fetch_server(tx, id)
        .await
        .map_err(db)?
        .map(|row| row.def.owner_org))
}

impl McpServerRepo for PgMcpServerRepo {
    async fn get(&self, id: McpServerId) -> Result<Option<McpServerRow>, ServerRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_server(&mut conn, id).await.map_err(db)
    }

    async fn list(&self, owner: Option<OrgId>) -> Result<Vec<McpServerRow>, ServerRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_scope_servers(&mut conn, owner).await.map_err(db)
    }

    async fn create(
        &self,
        entry: &AuditEntry,
        id: McpServerId,
        def: &McpServerDef,
        created_by: UserId,
    ) -> Result<(), ServerRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        insert_row(&mut tx, id, def, Some(created_by)).await?;
        if def.approval_status == ApprovalStatus::PendingReview {
            sqlx::query!(
                "UPDATE mcp_servers SET submitted_by_user_id = $2, submitted_at = now() WHERE id = $1",
                to_uuid(id.ulid()),
                to_uuid(created_by.ulid())
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        }
        revision::bump(&mut tx, &scope_of(def.owner_org))
            .await
            .map_err(db)?;
        let action = if def.approval_status == ApprovalStatus::PendingReview {
            "mcp_server.submit"
        } else {
            "mcp_server.create"
        };
        audit(
            &mut tx,
            entry,
            action,
            id,
            def.owner_org,
            json!({"name": def.name, "transport": def.transport.name()}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn update(
        &self,
        entry: &AuditEntry,
        id: McpServerId,
        def: &McpServerDef,
        expected_version: u64,
        updated_by: UserId,
    ) -> Result<McpServerRow, ServerRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let auth = serde_json::to_value(&def.auth).map_err(db)?;
        let headers = serde_json::to_value(&def.static_headers).map_err(db)?;
        let protocol = match def.protocol {
            ProtocolPin::Auto => "auto",
            ProtocolPin::Fixed(version) => version.name(),
        };
        let expected = i64::try_from(expected_version).map_err(db)?;
        let updated = sqlx::query!(
            "UPDATE mcp_servers
                SET alias = $3, short_prefix = $4, url = $5, protocol_version = $6, auth = $7,
                    static_headers = $8, forward_headers = $9, visibility = $10,
                    network_exposure = $11, version = version + 1,
                    config_version = config_version + 1, updated_by_user_id = $12,
                    updated_at = now()
              WHERE id = $1 AND deleted_at IS NULL AND version = $2",
            to_uuid(id.ulid()),
            expected,
            def.alias.as_deref(),
            def.short_prefix.as_deref(),
            def.url.as_ref().map(Url::as_str),
            protocol,
            auth,
            headers,
            &def.forward_headers,
            def.visibility.name(),
            def.network_exposure.name(),
            to_uuid(updated_by.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(unique_violation)?;
        if updated.rows_affected() == 0 {
            return Err(match owner_of(&mut tx, id).await? {
                Some(_) => ServerRepoError::VersionConflict,
                None => ServerRepoError::NotFound,
            });
        }
        revision::bump(&mut tx, &scope_of(def.owner_org))
            .await
            .map_err(db)?;
        audit(
            &mut tx,
            entry,
            "mcp_server.update",
            id,
            def.owner_org,
            json!({"name": def.name}),
        )
        .await?;
        let row = fetch_server(&mut tx, id)
            .await
            .map_err(db)?
            .ok_or(ServerRepoError::NotFound)?;
        tx.commit().await.map_err(db)?;
        Ok(row)
    }

    async fn delete(&self, entry: &AuditEntry, id: McpServerId) -> Result<(), ServerRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let owner = owner_of(&mut tx, id)
            .await?
            .ok_or(ServerRepoError::NotFound)?;
        sqlx::query!(
            "UPDATE mcp_servers SET deleted_at = now(), version = version + 1, updated_at = now()
              WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        revision::bump(&mut tx, &scope_of(owner))
            .await
            .map_err(db)?;
        audit(&mut tx, entry, "mcp_server.delete", id, owner, json!({})).await?;
        tx.commit().await.map_err(db)
    }

    async fn review(
        &self,
        entry: &AuditEntry,
        id: McpServerId,
        reviewer: UserId,
        approve: bool,
        notes: Option<&str>,
    ) -> Result<McpServerRow, ServerRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let owner = owner_of(&mut tx, id)
            .await?
            .ok_or(ServerRepoError::NotFound)?;
        let decided = sqlx::query!(
            "UPDATE mcp_servers
                SET approval_status = CASE WHEN $2 THEN 'active' ELSE 'rejected' END,
                    reviewed_by_user_id = $3, reviewed_at = now(), review_notes = $4,
                    config_version = config_version + CASE WHEN $2 THEN 1 ELSE 0 END,
                    version = version + 1, updated_at = now()
              WHERE id = $1 AND deleted_at IS NULL
                AND (approval_status = 'pending_review' OR ($2 AND approval_status = 'rejected'))",
            to_uuid(id.ulid()),
            approve,
            to_uuid(reviewer.ulid()),
            notes
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if decided.rows_affected() == 0 {
            return Err(ServerRepoError::NotReviewable);
        }
        revision::bump(&mut tx, &scope_of(owner))
            .await
            .map_err(db)?;
        audit(
            &mut tx,
            entry,
            if approve {
                "mcp_server.approve"
            } else {
                "mcp_server.reject"
            },
            id,
            owner,
            json!({}),
        )
        .await?;
        let row = fetch_server(&mut tx, id)
            .await
            .map_err(db)?
            .ok_or(ServerRepoError::NotFound)?;
        tx.commit().await.map_err(db)?;
        Ok(row)
    }
}
