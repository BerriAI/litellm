//! Management of toolsets (design §8.10.7, plan P7 Task 31): a named set of tools per server, a
//! grant unit and a route scope. Each write bumps the revision of the owner scope and writes its
//! audit entry in the same transaction.

use std::collections::{BTreeMap, BTreeSet};

use litellm_domain::ids::{McpServerId, McpToolsetId, OrgId};
use litellm_domain::mcp::permission::ToolsetDef;
use litellm_ports::config::McpToolsetRow;
use litellm_ports::mcp::{McpToolsetRepo, ToolsetRepoError};
use litellm_ports::platform::AdminReach;
use litellm_ports::tenancy::AuditEntry;
use serde_json::json;
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};
use crate::mcp::scope_of;
use crate::memories::reach_params;
use crate::pools::PgPools;
use crate::revision;
use crate::tenancy::{Audited, write_audit_details};

#[derive(Debug, Clone)]
pub struct PgMcpToolsetRepo {
    pool: PgPool,
}

impl PgMcpToolsetRepo {
    pub fn new(pools: &PgPools) -> PgMcpToolsetRepo {
        PgMcpToolsetRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> ToolsetRepoError {
    ToolsetRepoError::Db(error.to_string())
}

async fn members_of(
    conn: &mut PgConnection,
    sets: &[Uuid],
) -> Result<BTreeMap<Uuid, ToolsetDef>, ToolsetRepoError> {
    let members = sqlx::query!(
        "SELECT t.toolset_id, t.server_id, t.tool_name FROM mcp_toolset_tools t
           JOIN mcp_servers s ON s.id = t.server_id AND s.deleted_at IS NULL
          WHERE t.toolset_id = ANY($1) ORDER BY t.toolset_id, t.server_id, t.tool_name",
        sets
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    let mut tools: BTreeMap<Uuid, ToolsetDef> = BTreeMap::new();
    for member in members {
        tools
            .entry(member.toolset_id)
            .or_default()
            .tools
            .entry(McpServerId::new(from_uuid(member.server_id)))
            .or_default()
            .insert(member.tool_name);
    }
    Ok(tools)
}

fn row(
    id: Uuid,
    owner: Option<Uuid>,
    name: String,
    version: i64,
    tools: ToolsetDef,
) -> Result<McpToolsetRow, ToolsetRepoError> {
    Ok(McpToolsetRow {
        id: McpToolsetId::new(from_uuid(id)),
        owner_org: owner.map(|org| OrgId::new(from_uuid(org))),
        name,
        tools,
        version: u64::try_from(version).map_err(db)?,
    })
}

async fn fetch(
    conn: &mut PgConnection,
    id: McpToolsetId,
) -> Result<Option<McpToolsetRow>, ToolsetRepoError> {
    let found = sqlx::query!(
        "SELECT id, owner_org, name, version FROM mcp_toolsets WHERE id = $1",
        to_uuid(id.ulid())
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(db)?;
    let Some(set) = found else {
        return Ok(None);
    };
    let mut tools = members_of(conn, &[set.id]).await?;
    row(
        set.id,
        set.owner_org,
        set.name,
        set.version,
        tools.remove(&set.id).unwrap_or_default(),
    )
    .map(Some)
}

/// Every server must be live and visible to the toolset: a global toolset lists global servers
/// only, an organization toolset lists global servers and its own.
async fn check_members(
    conn: &mut PgConnection,
    owner: Option<OrgId>,
    tools: &ToolsetDef,
) -> Result<(), ToolsetRepoError> {
    let wanted: Vec<Uuid> = tools.tools.keys().map(|id| to_uuid(id.ulid())).collect();
    let found = sqlx::query!(
        "SELECT id, owner_org FROM mcp_servers
          WHERE id = ANY($1) AND deleted_at IS NULL AND approval_status = 'active'",
        &wanted
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    let visible = |server_owner: Option<Uuid>| match (owner, server_owner) {
        (_, None) => true,
        (Some(org), Some(server_org)) => to_uuid(org.ulid()) == server_org,
        (None, Some(_)) => false,
    };
    let reachable: BTreeSet<Uuid> = found
        .iter()
        .filter(|server| visible(server.owner_org))
        .map(|server| server.id)
        .collect();
    if wanted.iter().all(|id| reachable.contains(id)) {
        Ok(())
    } else {
        Err(ToolsetRepoError::UnknownServer)
    }
}

async fn write_members(
    conn: &mut PgConnection,
    id: McpToolsetId,
    tools: &ToolsetDef,
) -> Result<(), ToolsetRepoError> {
    let mut servers = Vec::new();
    let mut names = Vec::new();
    for (server, listed) in &tools.tools {
        for name in listed {
            servers.push(to_uuid(server.ulid()));
            names.push(name.clone());
        }
    }
    sqlx::query!(
        "INSERT INTO mcp_toolset_tools (toolset_id, server_id, tool_name)
         SELECT $1, u.server_id, u.tool_name FROM UNNEST($2::uuid[], $3::text[]) AS u(server_id, tool_name)",
        to_uuid(id.ulid()),
        &servers,
        &names
    )
    .execute(conn)
    .await
    .map_err(db)?;
    Ok(())
}

async fn audit(
    conn: &mut PgConnection,
    entry: &AuditEntry,
    action: &'static str,
    id: McpToolsetId,
    owner: Option<OrgId>,
    details: serde_json::Value,
) -> Result<(), ToolsetRepoError> {
    write_audit_details(
        conn,
        entry,
        Audited {
            action,
            target_kind: "mcp_toolset",
            target_id: id.to_string(),
            org: owner,
            team: None,
        },
        &details,
    )
    .await
    .map_err(db)
}

impl McpToolsetRepo for PgMcpToolsetRepo {
    async fn get(&self, id: McpToolsetId) -> Result<Option<McpToolsetRow>, ToolsetRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch(&mut conn, id).await
    }

    async fn list(
        &self,
        reach: &AdminReach,
        org: Option<OrgId>,
    ) -> Result<Vec<McpToolsetRow>, ToolsetRepoError> {
        let (all, orgs) = reach_params(reach);
        let mut conn = self.pool.acquire().await.map_err(db)?;
        let sets = sqlx::query!(
            "SELECT id, owner_org, name, version FROM mcp_toolsets
              WHERE ($1 OR owner_org = ANY($2)) AND ($3::uuid IS NULL OR owner_org = $3)
              ORDER BY name, id",
            all,
            &orgs,
            org.map(|org| to_uuid(org.ulid()))
        )
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        let ids: Vec<Uuid> = sets.iter().map(|set| set.id).collect();
        let mut tools = members_of(&mut conn, &ids).await?;
        sets.into_iter()
            .map(|set| {
                row(
                    set.id,
                    set.owner_org,
                    set.name,
                    set.version,
                    tools.remove(&set.id).unwrap_or_default(),
                )
            })
            .collect()
    }

    async fn create(
        &self,
        entry: &AuditEntry,
        id: McpToolsetId,
        owner: Option<OrgId>,
        name: &str,
        tools: &ToolsetDef,
    ) -> Result<(), ToolsetRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        check_members(&mut tx, owner, tools).await?;
        sqlx::query!(
            "INSERT INTO mcp_toolsets (id, owner_org, name) VALUES ($1, $2, $3)",
            to_uuid(id.ulid()),
            owner.map(|org| to_uuid(org.ulid())),
            name
        )
        .execute(&mut *tx)
        .await
        .map_err(|error| {
            if error
                .as_database_error()
                .is_some_and(|d| d.code().as_deref() == Some("23505"))
            {
                ToolsetRepoError::NameTaken
            } else {
                db(error)
            }
        })?;
        write_members(&mut tx, id, tools).await?;
        revision::bump(&mut tx, &scope_of(owner))
            .await
            .map_err(db)?;
        audit(
            &mut tx,
            entry,
            "mcp_toolset.create",
            id,
            owner,
            json!({"name": name}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn replace_tools(
        &self,
        entry: &AuditEntry,
        id: McpToolsetId,
        expected_version: u64,
        tools: &ToolsetDef,
    ) -> Result<McpToolsetRow, ToolsetRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let current = fetch(&mut tx, id)
            .await?
            .ok_or(ToolsetRepoError::NotFound)?;
        check_members(&mut tx, current.owner_org, tools).await?;
        let expected = i64::try_from(expected_version).map_err(db)?;
        let bumped = sqlx::query!(
            "UPDATE mcp_toolsets SET version = version + 1, updated_at = now()
              WHERE id = $1 AND version = $2",
            to_uuid(id.ulid()),
            expected
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if bumped.rows_affected() == 0 {
            return Err(ToolsetRepoError::VersionConflict);
        }
        sqlx::query!(
            "DELETE FROM mcp_toolset_tools WHERE toolset_id = $1",
            to_uuid(id.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        write_members(&mut tx, id, tools).await?;
        revision::bump(&mut tx, &scope_of(current.owner_org))
            .await
            .map_err(db)?;
        audit(
            &mut tx,
            entry,
            "mcp_toolset.update",
            id,
            current.owner_org,
            json!({"name": current.name}),
        )
        .await?;
        let updated = fetch(&mut tx, id)
            .await?
            .ok_or(ToolsetRepoError::NotFound)?;
        tx.commit().await.map_err(db)?;
        Ok(updated)
    }

    async fn delete(&self, entry: &AuditEntry, id: McpToolsetId) -> Result<(), ToolsetRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let current = fetch(&mut tx, id)
            .await?
            .ok_or(ToolsetRepoError::NotFound)?;
        sqlx::query!("DELETE FROM mcp_toolsets WHERE id = $1", to_uuid(id.ulid()))
            .execute(&mut *tx)
            .await
            .map_err(|error| {
                if error
                    .as_database_error()
                    .is_some_and(|d| d.code().as_deref() == Some("23503"))
                {
                    ToolsetRepoError::InUse
                } else {
                    db(error)
                }
            })?;
        revision::bump(&mut tx, &scope_of(current.owner_org))
            .await
            .map_err(db)?;
        audit(
            &mut tx,
            entry,
            "mcp_toolset.delete",
            id,
            current.owner_org,
            json!({"name": current.name}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }
}
