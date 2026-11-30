//! PostgreSQL implementation of the MCP access management contracts (design §8.10.7, §8.10.23;
//! plan P7 Task 31): access groups, grants, permission rows, tool prices and the tool registry.
//! Each write bumps the revision of the scope it changes and writes its audit entry in the same
//! transaction.

use std::collections::{BTreeMap, BTreeSet};

use litellm_domain::ids::{
    AccessGroupId, ApiKeyId, GrantId, McpServerId, McpToolId, McpToolsetId, OrgId, ProjectId,
    TeamId, ToolId, UserId,
};
use litellm_domain::mcp::permission::{McpPermissionSet, TriState};
use litellm_domain::money::Money;
use litellm_ports::config::{ConfigScope, Grantee};
use litellm_ports::mcp_catalog::{
    AccessGroupRepo, AccessGroupRow, CatalogRepoError, GrantAdminRepo, GrantResource, GrantRow,
    OverrideTarget, PermissionAdminRepo, SeenMcpTool, StoredPermissions, SubjectDirectory,
    SubjectInfo, SubjectRef, ToolOverrideRow, ToolPolicy, ToolPolicyRow, ToolPriceRepo,
    ToolPriceRow, ToolRegistryRepo, ToolRow, ToolSpend,
};
use litellm_ports::tenancy::AuditEntry;
use serde_json::{Value, json};
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};
use crate::mcp::{permission_set, scope_of};
use crate::pools::PgPools;
use crate::revision;
use crate::tenancy::{Audited, write_audit_details};

#[derive(Debug, Clone)]
pub struct PgMcpCatalogRepo {
    pool: PgPool,
}

impl PgMcpCatalogRepo {
    pub fn new(pools: &PgPools) -> PgMcpCatalogRepo {
        PgMcpCatalogRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> CatalogRepoError {
    CatalogRepoError::Db(error.to_string())
}

fn org_of(id: Uuid) -> OrgId {
    OrgId::new(from_uuid(id))
}

fn unsigned(value: i64) -> Result<u64, CatalogRepoError> {
    u64::try_from(value).map_err(db)
}

fn sql_state(error: &sqlx::Error, code: &str) -> bool {
    error
        .as_database_error()
        .is_some_and(|d| d.code().as_deref() == Some(code))
}

const UNIQUE_VIOLATION: &str = "23505";
const FOREIGN_KEY_VIOLATION: &str = "23503";

async fn bump(conn: &mut PgConnection, scope: &ConfigScope) -> Result<(), CatalogRepoError> {
    revision::bump(conn, scope).await.map(|_| ()).map_err(db)
}

async fn audit(
    conn: &mut PgConnection,
    entry: &AuditEntry,
    action: &'static str,
    target_kind: &'static str,
    target_id: String,
    org: Option<OrgId>,
    details: Value,
) -> Result<(), CatalogRepoError> {
    write_audit_details(
        conn,
        entry,
        Audited {
            action,
            target_kind,
            target_id,
            org,
            team: None,
        },
        &details,
    )
    .await
    .map_err(db)
}

/// Every server must be live, approved and visible to `owner`: a global scope sees global
/// servers only, an organization sees global servers and its own.
async fn check_servers(
    conn: &mut PgConnection,
    owner: Option<OrgId>,
    servers: &[Uuid],
) -> Result<(), CatalogRepoError> {
    let found = sqlx::query!(
        "SELECT id, owner_org FROM mcp_servers
          WHERE id = ANY($1) AND deleted_at IS NULL AND approval_status = 'active'",
        servers
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    let owner = owner.map(|org| to_uuid(org.ulid()));
    let reachable: BTreeSet<Uuid> = found
        .iter()
        .filter(|server| server.owner_org.is_none() || server.owner_org == owner)
        .map(|server| server.id)
        .collect();
    if servers.iter().all(|id| reachable.contains(id)) {
        Ok(())
    } else {
        Err(CatalogRepoError::UnknownServer)
    }
}

async fn check_toolsets(
    conn: &mut PgConnection,
    owner: Option<OrgId>,
    toolsets: &[Uuid],
) -> Result<(), CatalogRepoError> {
    let found = sqlx::query!(
        "SELECT id, owner_org FROM mcp_toolsets WHERE id = ANY($1)",
        toolsets
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    let owner = owner.map(|org| to_uuid(org.ulid()));
    let reachable: BTreeSet<Uuid> = found
        .iter()
        .filter(|set| set.owner_org.is_none() || set.owner_org == owner)
        .map(|set| set.id)
        .collect();
    if toolsets.iter().all(|id| reachable.contains(id)) {
        Ok(())
    } else {
        Err(CatalogRepoError::UnknownToolset)
    }
}

fn uuids<T>(ids: impl IntoIterator<Item = T>, to: impl Fn(T) -> Uuid) -> Vec<Uuid> {
    ids.into_iter().map(to).collect()
}

fn server_uuid(id: &McpServerId) -> Uuid {
    to_uuid(id.ulid())
}

// ---------------------------------------------------------------------------------------------
// Access groups
// ---------------------------------------------------------------------------------------------

async fn fetch_group(
    conn: &mut PgConnection,
    id: AccessGroupId,
) -> Result<Option<AccessGroupRow>, CatalogRepoError> {
    let Some(group) = sqlx::query!(
        "SELECT id, owner_org, name, description, version FROM access_groups WHERE id = $1",
        to_uuid(id.ulid())
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(db)?
    else {
        return Ok(None);
    };
    let members = sqlx::query!(
        r#"SELECT m.mcp_server_id AS "server_id!" FROM access_group_members m
             JOIN mcp_servers s ON s.id = m.mcp_server_id AND s.deleted_at IS NULL
            WHERE m.access_group_id = $1 AND m.mcp_server_id IS NOT NULL"#,
        group.id
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    Ok(Some(AccessGroupRow {
        id: AccessGroupId::new(from_uuid(group.id)),
        owner_org: group.owner_org.map(org_of),
        name: group.name,
        description: group.description,
        servers: members
            .into_iter()
            .map(|m| McpServerId::new(from_uuid(m.server_id)))
            .collect(),
        version: unsigned(group.version)?,
    }))
}

async fn write_group_members(
    conn: &mut PgConnection,
    id: AccessGroupId,
    servers: &BTreeSet<McpServerId>,
) -> Result<(), CatalogRepoError> {
    let wanted = uuids(servers, server_uuid);
    sqlx::query!(
        "INSERT INTO access_group_members (id, access_group_id, mcp_server_id)
         SELECT gen_random_uuid(), $1, u.server_id FROM UNNEST($2::uuid[]) AS u(server_id)",
        to_uuid(id.ulid()),
        &wanted
    )
    .execute(conn)
    .await
    .map_err(db)?;
    Ok(())
}

impl AccessGroupRepo for PgMcpCatalogRepo {
    async fn get(&self, id: AccessGroupId) -> Result<Option<AccessGroupRow>, CatalogRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_group(&mut conn, id).await
    }

    async fn list(&self, owner: Option<OrgId>) -> Result<Vec<AccessGroupRow>, CatalogRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        let ids = sqlx::query!(
            "SELECT id FROM access_groups WHERE owner_org IS NOT DISTINCT FROM $1 ORDER BY name, id",
            owner.map(|org| to_uuid(org.ulid()))
        )
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        let mut groups = Vec::with_capacity(ids.len());
        for row in ids {
            if let Some(group) =
                fetch_group(&mut conn, AccessGroupId::new(from_uuid(row.id))).await?
            {
                groups.push(group);
            }
        }
        Ok(groups)
    }

    async fn create(
        &self,
        entry: &AuditEntry,
        id: AccessGroupId,
        owner: Option<OrgId>,
        name: &str,
        description: Option<&str>,
        servers: &BTreeSet<McpServerId>,
    ) -> Result<(), CatalogRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        check_servers(&mut tx, owner, &uuids(servers, server_uuid)).await?;
        sqlx::query!(
            "INSERT INTO access_groups (id, owner_org, name, description) VALUES ($1, $2, $3, $4)",
            to_uuid(id.ulid()),
            owner.map(|org| to_uuid(org.ulid())),
            name,
            description
        )
        .execute(&mut *tx)
        .await
        .map_err(|error| {
            if sql_state(&error, UNIQUE_VIOLATION) {
                CatalogRepoError::NameTaken
            } else {
                db(error)
            }
        })?;
        write_group_members(&mut tx, id, servers).await?;
        bump(&mut tx, &scope_of(owner)).await?;
        audit(
            &mut tx,
            entry,
            "access_group.create",
            "access_group",
            id.to_string(),
            owner,
            json!({"name": name}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn replace(
        &self,
        entry: &AuditEntry,
        id: AccessGroupId,
        expected_version: u64,
        description: Option<&str>,
        servers: &BTreeSet<McpServerId>,
    ) -> Result<AccessGroupRow, CatalogRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let current = fetch_group(&mut tx, id)
            .await?
            .ok_or(CatalogRepoError::NotFound)?;
        check_servers(&mut tx, current.owner_org, &uuids(servers, server_uuid)).await?;
        let bumped = sqlx::query!(
            "UPDATE access_groups SET description = $3, version = version + 1, updated_at = now()
              WHERE id = $1 AND version = $2",
            to_uuid(id.ulid()),
            i64::try_from(expected_version).map_err(db)?,
            description
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if bumped.rows_affected() == 0 {
            return Err(CatalogRepoError::VersionConflict);
        }
        // Members of other kinds (model groups, agents) belong to other resources and stay.
        sqlx::query!(
            "DELETE FROM access_group_members WHERE access_group_id = $1 AND mcp_server_id IS NOT NULL",
            to_uuid(id.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        write_group_members(&mut tx, id, servers).await?;
        bump(&mut tx, &scope_of(current.owner_org)).await?;
        audit(
            &mut tx,
            entry,
            "access_group.update",
            "access_group",
            id.to_string(),
            current.owner_org,
            json!({"name": current.name}),
        )
        .await?;
        let updated = fetch_group(&mut tx, id)
            .await?
            .ok_or(CatalogRepoError::NotFound)?;
        tx.commit().await.map_err(db)?;
        Ok(updated)
    }

    async fn delete(&self, entry: &AuditEntry, id: AccessGroupId) -> Result<(), CatalogRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let current = fetch_group(&mut tx, id)
            .await?
            .ok_or(CatalogRepoError::NotFound)?;
        sqlx::query!(
            "DELETE FROM access_groups WHERE id = $1",
            to_uuid(id.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(|error| {
            if sql_state(&error, FOREIGN_KEY_VIOLATION) {
                CatalogRepoError::InUse
            } else {
                db(error)
            }
        })?;
        bump(&mut tx, &scope_of(current.owner_org)).await?;
        audit(
            &mut tx,
            entry,
            "access_group.delete",
            "access_group",
            id.to_string(),
            current.owner_org,
            json!({"name": current.name}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }
}

// ---------------------------------------------------------------------------------------------
// Grants
// ---------------------------------------------------------------------------------------------

struct GrantFilter {
    id: Option<Uuid>,
    server: Option<Uuid>,
    toolset: Option<Uuid>,
    group: Option<Uuid>,
    grantee_org: Option<Uuid>,
}

async fn fetch_grants(
    conn: &mut PgConnection,
    filter: GrantFilter,
) -> Result<Vec<GrantRow>, CatalogRepoError> {
    let rows = sqlx::query!(
        r#"SELECT g.id, g.mcp_server_id, g.mcp_toolset_id, g.access_group_id,
                  g.org_id, g.team_id, g.project_id,
                  COALESCE(g.org_id, t.org_id, p.org_id) AS "grantee_org!",
                  COALESCE(s.owner_org, ts.owner_org, ag.owner_org) AS resource_owner
             FROM grants g
             LEFT JOIN teams t ON t.id = g.team_id
             LEFT JOIN projects p ON p.id = g.project_id
             LEFT JOIN mcp_servers s ON s.id = g.mcp_server_id
             LEFT JOIN mcp_toolsets ts ON ts.id = g.mcp_toolset_id
             LEFT JOIN access_groups ag ON ag.id = g.access_group_id
            WHERE (g.mcp_server_id IS NOT NULL OR g.mcp_toolset_id IS NOT NULL
                   OR g.access_group_id IS NOT NULL)
              AND ($1::uuid IS NULL OR g.id = $1)
              AND ($2::uuid IS NULL OR g.mcp_server_id = $2)
              AND ($3::uuid IS NULL OR g.mcp_toolset_id = $3)
              AND ($4::uuid IS NULL OR g.access_group_id = $4)
              AND ($5::uuid IS NULL OR COALESCE(g.org_id, t.org_id, p.org_id) = $5)
            ORDER BY g.id"#,
        filter.id,
        filter.server,
        filter.toolset,
        filter.group,
        filter.grantee_org
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.into_iter()
        .map(|r| {
            let resource = match (r.mcp_server_id, r.mcp_toolset_id, r.access_group_id) {
                (Some(s), None, None) => GrantResource::Server(McpServerId::new(from_uuid(s))),
                (None, Some(t), None) => GrantResource::Toolset(McpToolsetId::new(from_uuid(t))),
                (None, None, Some(g)) => {
                    GrantResource::AccessGroup(AccessGroupId::new(from_uuid(g)))
                }
                _ => return Err(db("a grant does not name exactly one MCP resource")),
            };
            let grantee = match (r.org_id, r.team_id, r.project_id) {
                (Some(o), None, None) => Grantee::Org(org_of(o)),
                (None, Some(t), None) => Grantee::Team(TeamId::new(from_uuid(t))),
                (None, None, Some(p)) => Grantee::Project(ProjectId::new(from_uuid(p))),
                _ => return Err(db("a grant does not name exactly one grantee")),
            };
            Ok(GrantRow {
                id: GrantId::new(from_uuid(r.id)),
                resource,
                grantee,
                grantee_org: org_of(r.grantee_org),
                resource_owner: r.resource_owner.map(org_of),
            })
        })
        .collect()
}

impl GrantAdminRepo for PgMcpCatalogRepo {
    async fn resource_owner(
        &self,
        resource: GrantResource,
    ) -> Result<Option<Option<OrgId>>, CatalogRepoError> {
        let owner = match resource {
            GrantResource::Server(id) => sqlx::query!(
                "SELECT owner_org FROM mcp_servers WHERE id = $1 AND deleted_at IS NULL",
                to_uuid(id.ulid())
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?
            .map(|row| row.owner_org),
            GrantResource::Toolset(id) => sqlx::query!(
                "SELECT owner_org FROM mcp_toolsets WHERE id = $1",
                to_uuid(id.ulid())
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?
            .map(|row| row.owner_org),
            GrantResource::AccessGroup(id) => sqlx::query!(
                "SELECT owner_org FROM access_groups WHERE id = $1",
                to_uuid(id.ulid())
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?
            .map(|row| row.owner_org),
        };
        Ok(owner.map(|org| org.map(org_of)))
    }

    async fn grantee_org(&self, grantee: Grantee) -> Result<Option<OrgId>, CatalogRepoError> {
        let org = match grantee {
            Grantee::Org(id) => sqlx::query!(
                "SELECT id AS org_id FROM organizations WHERE id = $1 AND deleted_at IS NULL",
                to_uuid(id.ulid())
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?
            .map(|row| row.org_id),
            Grantee::Team(id) => sqlx::query!(
                "SELECT org_id FROM teams WHERE id = $1 AND deleted_at IS NULL",
                to_uuid(id.ulid())
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?
            .map(|row| row.org_id),
            Grantee::Project(id) => sqlx::query!(
                "SELECT org_id FROM projects WHERE id = $1 AND deleted_at IS NULL",
                to_uuid(id.ulid())
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?
            .map(|row| row.org_id),
        };
        Ok(org.map(org_of))
    }

    async fn get(&self, id: GrantId) -> Result<Option<GrantRow>, CatalogRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        let filter = GrantFilter {
            id: Some(to_uuid(id.ulid())),
            server: None,
            toolset: None,
            group: None,
            grantee_org: None,
        };
        Ok(fetch_grants(&mut conn, filter).await?.into_iter().next())
    }

    async fn list(
        &self,
        resource: Option<GrantResource>,
        grantee_org: Option<OrgId>,
    ) -> Result<Vec<GrantRow>, CatalogRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        let filter = GrantFilter {
            id: None,
            server: match resource {
                Some(GrantResource::Server(id)) => Some(to_uuid(id.ulid())),
                _ => None,
            },
            toolset: match resource {
                Some(GrantResource::Toolset(id)) => Some(to_uuid(id.ulid())),
                _ => None,
            },
            group: match resource {
                Some(GrantResource::AccessGroup(id)) => Some(to_uuid(id.ulid())),
                _ => None,
            },
            grantee_org: grantee_org.map(|org| to_uuid(org.ulid())),
        };
        fetch_grants(&mut conn, filter).await
    }

    async fn create(
        &self,
        entry: &AuditEntry,
        id: GrantId,
        resource: GrantResource,
        grantee: Grantee,
        created_by: UserId,
    ) -> Result<(), CatalogRepoError> {
        let (server, toolset, group) = match resource {
            GrantResource::Server(r) => (Some(to_uuid(r.ulid())), None, None),
            GrantResource::Toolset(r) => (None, Some(to_uuid(r.ulid())), None),
            GrantResource::AccessGroup(r) => (None, None, Some(to_uuid(r.ulid()))),
        };
        let (org, team, project) = match grantee {
            Grantee::Org(g) => (Some(to_uuid(g.ulid())), None, None),
            Grantee::Team(g) => (None, Some(to_uuid(g.ulid())), None),
            Grantee::Project(g) => (None, None, Some(to_uuid(g.ulid()))),
        };
        let mut tx = self.pool.begin().await.map_err(db)?;
        let grantee_org = match grantee {
            Grantee::Org(org) => org,
            Grantee::Team(_) | Grantee::Project(_) => {
                let found = sqlx::query!(
                    r#"SELECT COALESCE(t.org_id, p.org_id) AS "org_id!" FROM (SELECT 1) one
                         LEFT JOIN teams t ON t.id = $1 AND t.deleted_at IS NULL
                         LEFT JOIN projects p ON p.id = $2 AND p.deleted_at IS NULL
                        WHERE t.id IS NOT NULL OR p.id IS NOT NULL"#,
                    team,
                    project
                )
                .fetch_optional(&mut *tx)
                .await
                .map_err(db)?
                .ok_or(CatalogRepoError::UnknownGrantee)?;
                org_of(found.org_id)
            }
        };
        sqlx::query!(
            "INSERT INTO grants (id, mcp_server_id, mcp_toolset_id, access_group_id,
                                 org_id, team_id, project_id, created_by_user_id)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
            to_uuid(id.ulid()),
            server,
            toolset,
            group,
            org,
            team,
            project,
            to_uuid(created_by.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(|error| {
            if sql_state(&error, UNIQUE_VIOLATION) {
                CatalogRepoError::Duplicate
            } else if sql_state(&error, FOREIGN_KEY_VIOLATION) {
                CatalogRepoError::NotFound
            } else {
                db(error)
            }
        })?;
        bump(&mut tx, &ConfigScope::Org(grantee_org)).await?;
        audit(
            &mut tx,
            entry,
            "mcp_grant.create",
            "grant",
            id.to_string(),
            Some(grantee_org),
            json!({"resource": format!("{resource:?}"), "grantee": format!("{grantee:?}")}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn delete(&self, entry: &AuditEntry, id: GrantId) -> Result<(), CatalogRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let filter = GrantFilter {
            id: Some(to_uuid(id.ulid())),
            server: None,
            toolset: None,
            group: None,
            grantee_org: None,
        };
        let row = fetch_grants(&mut tx, filter)
            .await?
            .into_iter()
            .next()
            .ok_or(CatalogRepoError::NotFound)?;
        sqlx::query!("DELETE FROM grants WHERE id = $1", to_uuid(id.ulid()))
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        bump(&mut tx, &ConfigScope::Org(row.grantee_org)).await?;
        audit(
            &mut tx,
            entry,
            "mcp_grant.delete",
            "grant",
            id.to_string(),
            Some(row.grantee_org),
            json!({"resource": format!("{:?}", row.resource), "grantee": format!("{:?}", row.grantee)}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }
}

// ---------------------------------------------------------------------------------------------
// Subjects and permission rows
// ---------------------------------------------------------------------------------------------

impl SubjectDirectory for PgMcpCatalogRepo {
    async fn resolve(&self, subject: SubjectRef) -> Result<Option<SubjectInfo>, CatalogRepoError> {
        let info = match subject {
            SubjectRef::Org(id) => sqlx::query!(
                "SELECT id FROM organizations WHERE id = $1 AND deleted_at IS NULL",
                to_uuid(id.ulid())
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?
            .map(|_| SubjectInfo {
                org: Some(id),
                ..SubjectInfo::default()
            }),
            SubjectRef::Team(id) => sqlx::query!(
                "SELECT org_id FROM teams WHERE id = $1 AND deleted_at IS NULL",
                to_uuid(id.ulid())
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?
            .map(|row| SubjectInfo {
                org: Some(org_of(row.org_id)),
                team: Some(id),
                ..SubjectInfo::default()
            }),
            SubjectRef::Project(id) => sqlx::query!(
                "SELECT org_id, team_id FROM projects WHERE id = $1 AND deleted_at IS NULL",
                to_uuid(id.ulid())
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?
            .map(|row| SubjectInfo {
                org: Some(org_of(row.org_id)),
                team: Some(TeamId::new(from_uuid(row.team_id))),
                project: Some(id),
                ..SubjectInfo::default()
            }),
            SubjectRef::Key(id) => sqlx::query!(
                "SELECT org_id, team_id, project_id, owner_user_id FROM api_keys
                  WHERE id = $1 AND state <> 'revoked' AND deleted_at IS NULL",
                to_uuid(id.ulid())
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?
            .map(|row| SubjectInfo {
                org: Some(org_of(row.org_id)),
                team: Some(TeamId::new(from_uuid(row.team_id))),
                project: row.project_id.map(|p| ProjectId::new(from_uuid(p))),
                owner_user: row.owner_user_id.map(|u| UserId::new(from_uuid(u))),
                key: Some(id),
            }),
            SubjectRef::User(id) => {
                sqlx::query!("SELECT id FROM users WHERE id = $1", to_uuid(id.ulid()))
                    .fetch_optional(&self.pool)
                    .await
                    .map_err(db)?
                    .map(|_| SubjectInfo {
                        owner_user: Some(id),
                        ..SubjectInfo::default()
                    })
            }
            SubjectRef::EndUser(id) => sqlx::query!(
                "SELECT org_id FROM end_users WHERE id = $1",
                to_uuid(id.ulid())
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?
            .map(|row| SubjectInfo {
                org: Some(org_of(row.org_id)),
                ..SubjectInfo::default()
            }),
            SubjectRef::Agent(id) => sqlx::query!(
                "SELECT owner_org FROM agents WHERE id = $1 AND deleted_at IS NULL",
                to_uuid(id.ulid())
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?
            .map(|row| SubjectInfo {
                org: row.owner_org.map(org_of),
                ..SubjectInfo::default()
            }),
        };
        Ok(info)
    }
}

fn stored(
    id: Uuid,
    row: (Vec<Uuid>, Vec<Uuid>, Value, Value, Option<bool>, i64),
) -> Result<StoredPermissions, CatalogRepoError> {
    let (servers, toolsets, tool_allow, tool_block, tool_search, version) = row;
    Ok(StoredPermissions {
        set: permission_set(id, servers, toolsets, tool_allow, tool_block, tool_search)
            .map_err(db)?,
        version: unsigned(version)?,
    })
}

fn tool_allow_json(set: &McpPermissionSet) -> Value {
    json!(set.tool_allow.clone().unwrap_or_default())
}

fn tool_block_json(set: &McpPermissionSet) -> Value {
    Value::Array(
        set.tool_block
            .iter()
            .map(|(server, tool)| json!({"server": server, "tool": tool}))
            .collect(),
    )
}

fn tool_search_column(set: &McpPermissionSet) -> Option<bool> {
    match set.tool_search {
        TriState::Inherit => None,
        TriState::On => Some(true),
        TriState::Off => Some(false),
    }
}

fn subject_uuid(subject: SubjectRef) -> Result<Uuid, CatalogRepoError> {
    let raw = subject.id();
    raw.parse::<ulid::Ulid>().map(to_uuid).map_err(db)
}

impl PermissionAdminRepo for PgMcpCatalogRepo {
    async fn get(
        &self,
        subject: SubjectRef,
    ) -> Result<Option<StoredPermissions>, CatalogRepoError> {
        let row = sqlx::query!(
            "SELECT id, servers, toolsets, tool_allow, tool_block, tool_search_enabled, version
               FROM mcp_permissions WHERE subject_kind = $1 AND subject_id = $2",
            subject.kind(),
            subject_uuid(subject)?
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(|r| {
            stored(
                r.id,
                (
                    r.servers,
                    r.toolsets,
                    r.tool_allow,
                    r.tool_block,
                    r.tool_search_enabled,
                    r.version,
                ),
            )
        })
        .transpose()
    }

    async fn upper_layers(
        &self,
        subject: SubjectRef,
        info: &SubjectInfo,
    ) -> Result<Vec<McpPermissionSet>, CatalogRepoError> {
        // Outermost first; a layer above the subject is one the subject nests inside.
        let mut layers: Vec<(&'static str, Uuid)> = Vec::new();
        let mut push = |kind: &'static str, id: Option<Uuid>| {
            if let Some(id) = id {
                layers.push((kind, id));
            }
        };
        let org = info.org.map(|org| to_uuid(org.ulid()));
        let team = info.team.map(|team| to_uuid(team.ulid()));
        let project = info.project.map(|project| to_uuid(project.ulid()));
        match subject {
            SubjectRef::Org(_) | SubjectRef::User(_) => {}
            SubjectRef::Team(_) => push("org", org),
            SubjectRef::Project(_) => {
                push("org", org);
                push("team", team);
            }
            SubjectRef::Key(_) => {
                push("org", org);
                push("team", team);
                push("project", project);
            }
            SubjectRef::EndUser(_) | SubjectRef::Agent(_) => push("org", org),
        }
        let kinds: Vec<String> = layers.iter().map(|(kind, _)| (*kind).to_owned()).collect();
        let ids: Vec<Uuid> = layers.iter().map(|(_, id)| *id).collect();
        let rows = sqlx::query!(
            "SELECT mp.id, mp.subject_kind, mp.servers, mp.toolsets, mp.tool_allow, mp.tool_block,
                    mp.tool_search_enabled, mp.version
               FROM mcp_permissions mp
               JOIN UNNEST($1::text[], $2::uuid[]) AS w(kind, id)
                 ON mp.subject_kind = w.kind AND mp.subject_id = w.id",
            &kinds,
            &ids
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        let mut by_kind: BTreeMap<String, McpPermissionSet> = BTreeMap::new();
        for r in rows {
            let layer = stored(
                r.id,
                (
                    r.servers,
                    r.toolsets,
                    r.tool_allow,
                    r.tool_block,
                    r.tool_search_enabled,
                    r.version,
                ),
            )?;
            by_kind.insert(r.subject_kind, layer.set);
        }
        Ok(layers
            .iter()
            .filter_map(|(kind, _)| by_kind.remove(*kind))
            .collect())
    }

    async fn put(
        &self,
        entry: &AuditEntry,
        subject: SubjectRef,
        info: &SubjectInfo,
        set: &McpPermissionSet,
        expected_version: Option<u64>,
    ) -> Result<StoredPermissions, CatalogRepoError> {
        let servers = uuids(set.servers.iter().flatten(), server_uuid);
        let toolsets = uuids(set.toolsets.iter().flatten(), |t| to_uuid(t.ulid()));
        let mut tx = self.pool.begin().await.map_err(db)?;
        let mut listed = servers.clone();
        listed.extend(
            set.tool_allow
                .iter()
                .flatten()
                .map(|(server, _)| server_uuid(server)),
        );
        listed.extend(set.tool_block.iter().map(|(server, _)| server_uuid(server)));
        check_servers(&mut tx, info.org, &listed).await?;
        check_toolsets(&mut tx, info.org, &toolsets).await?;
        let kind = subject.kind();
        let subject_id = subject_uuid(subject)?;
        let allow = tool_allow_json(set);
        let block = tool_block_json(set);
        let search = tool_search_column(set);
        let version = match expected_version {
            None => {
                let created = sqlx::query!(
                    "INSERT INTO mcp_permissions
                       (id, subject_kind, subject_id, servers, toolsets, tool_allow, tool_block,
                        tool_search_enabled)
                     VALUES (gen_random_uuid(), $1, $2, $3, $4, $5, $6, $7)
                     ON CONFLICT (subject_kind, subject_id) DO NOTHING
                     RETURNING version",
                    kind,
                    subject_id,
                    &servers,
                    &toolsets,
                    allow,
                    block,
                    search
                )
                .fetch_optional(&mut *tx)
                .await
                .map_err(db)?
                .ok_or(CatalogRepoError::Duplicate)?;
                created.version
            }
            Some(version) => {
                let updated = sqlx::query!(
                    "UPDATE mcp_permissions
                        SET servers = $4, toolsets = $5, tool_allow = $6, tool_block = $7,
                            tool_search_enabled = $8, version = version + 1, updated_at = now()
                      WHERE subject_kind = $1 AND subject_id = $2 AND version = $3
                      RETURNING version",
                    kind,
                    subject_id,
                    i64::try_from(version).map_err(db)?,
                    &servers,
                    &toolsets,
                    allow,
                    block,
                    search
                )
                .fetch_optional(&mut *tx)
                .await
                .map_err(db)?
                .ok_or(CatalogRepoError::VersionConflict)?;
                updated.version
            }
        };
        bump(
            &mut tx,
            &info.org.map_or(ConfigScope::Global, ConfigScope::Org),
        )
        .await?;
        audit(
            &mut tx,
            entry,
            "mcp_permissions.put",
            "mcp_permissions",
            format!("{kind}:{}", subject.id()),
            info.org,
            json!({}),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(StoredPermissions {
            set: set.clone(),
            version: unsigned(version)?,
        })
    }

    async fn delete(
        &self,
        entry: &AuditEntry,
        subject: SubjectRef,
        info: &SubjectInfo,
    ) -> Result<(), CatalogRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let deleted = sqlx::query!(
            "DELETE FROM mcp_permissions WHERE subject_kind = $1 AND subject_id = $2",
            subject.kind(),
            subject_uuid(subject)?
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if deleted.rows_affected() == 0 {
            return Err(CatalogRepoError::NotFound);
        }
        bump(
            &mut tx,
            &info.org.map_or(ConfigScope::Global, ConfigScope::Org),
        )
        .await?;
        audit(
            &mut tx,
            entry,
            "mcp_permissions.delete",
            "mcp_permissions",
            format!("{}:{}", subject.kind(), subject.id()),
            info.org,
            json!({}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }
}

// ---------------------------------------------------------------------------------------------
// Tool prices
// ---------------------------------------------------------------------------------------------

impl ToolPriceRepo for PgMcpCatalogRepo {
    async fn server_owner(
        &self,
        server: McpServerId,
    ) -> Result<Option<Option<OrgId>>, CatalogRepoError> {
        self.resource_owner(GrantResource::Server(server)).await
    }

    async fn list(&self, server: McpServerId) -> Result<Vec<ToolPriceRow>, CatalogRepoError> {
        let rows = sqlx::query!(
            "SELECT tool_name, unit_price FROM mcp_tool_prices WHERE server_id = $1 ORDER BY tool_name",
            server_uuid(&server)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|r| ToolPriceRow {
                server,
                tool: r.tool_name,
                unit_price: Money::new(r.unit_price),
            })
            .collect())
    }

    async fn put(
        &self,
        entry: &AuditEntry,
        owner: Option<OrgId>,
        row: &ToolPriceRow,
    ) -> Result<(), CatalogRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query!(
            "INSERT INTO mcp_tool_prices (server_id, tool_name, unit_price) VALUES ($1, $2, $3)
             ON CONFLICT (server_id, tool_name)
             DO UPDATE SET unit_price = EXCLUDED.unit_price, updated_at = now()",
            server_uuid(&row.server),
            row.tool,
            row.unit_price.amount()
        )
        .execute(&mut *tx)
        .await
        .map_err(|error| {
            if sql_state(&error, FOREIGN_KEY_VIOLATION) {
                CatalogRepoError::NotFound
            } else {
                db(error)
            }
        })?;
        bump(&mut tx, &scope_of(owner)).await?;
        audit(
            &mut tx,
            entry,
            "mcp_tool_price.put",
            "mcp_server",
            row.server.to_string(),
            owner,
            json!({"tool": row.tool, "unit_price": row.unit_price.amount().to_string()}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn delete(
        &self,
        entry: &AuditEntry,
        owner: Option<OrgId>,
        server: McpServerId,
        tool: &str,
    ) -> Result<(), CatalogRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let deleted = sqlx::query!(
            "DELETE FROM mcp_tool_prices WHERE server_id = $1 AND tool_name = $2",
            server_uuid(&server),
            tool
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if deleted.rows_affected() == 0 {
            return Err(CatalogRepoError::NotFound);
        }
        bump(&mut tx, &scope_of(owner)).await?;
        audit(
            &mut tx,
            entry,
            "mcp_tool_price.delete",
            "mcp_server",
            server.to_string(),
            owner,
            json!({"tool": tool}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }
}

// ---------------------------------------------------------------------------------------------
// Tool registry
// ---------------------------------------------------------------------------------------------

fn policy_of(raw: &str) -> Result<ToolPolicy, CatalogRepoError> {
    ToolPolicy::parse(raw).ok_or_else(|| db(format!("unknown tool policy {raw}")))
}

/// Registers the tools seen on live servers that the registry has not met yet. The registry
/// owner scope of a tool is its server's.
async fn register_seen_tools(conn: &mut PgConnection) -> Result<(), CatalogRepoError> {
    sqlx::query!(
        "INSERT INTO tools (id, name, kind, mcp_tool_id, org_id)
         SELECT gen_random_uuid(), t.tool_name, 'mcp', t.id, s.owner_org
           FROM mcp_tools t JOIN mcp_servers s ON s.id = t.server_id AND s.deleted_at IS NULL
          WHERE NOT EXISTS (SELECT 1 FROM tools x WHERE x.mcp_tool_id = t.id)
         ON CONFLICT (mcp_tool_id) DO NOTHING"
    )
    .execute(conn)
    .await
    .map_err(db)?;
    Ok(())
}

async fn fetch_tools(
    conn: &mut PgConnection,
    id: Option<Uuid>,
    name: Option<&str>,
) -> Result<Vec<ToolRow>, CatalogRepoError> {
    let rows = sqlx::query!(
        r#"SELECT t.id, t.name, t.mcp_tool_id, mt.server_id AS "server_id?", t.org_id,
                  tp.policy AS "policy?", tp.version AS "policy_version?"
             FROM tools t
             LEFT JOIN mcp_tools mt ON mt.id = t.mcp_tool_id
             LEFT JOIN mcp_servers s ON s.id = mt.server_id
             LEFT JOIN tool_policies tp ON tp.tool_id = t.id
            WHERE (s.id IS NULL OR s.deleted_at IS NULL)
              AND ($1::uuid IS NULL OR t.id = $1) AND ($2::text IS NULL OR t.name = $2)
            ORDER BY t.id"#,
        id,
        name
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.into_iter()
        .map(|r| {
            let policy = match (r.policy, r.policy_version) {
                (Some(policy), Some(version)) => Some(ToolPolicyRow {
                    policy: policy_of(&policy)?,
                    version: unsigned(version)?,
                }),
                _ => None,
            };
            Ok(ToolRow {
                id: ToolId::new(from_uuid(r.id)),
                name: r.name,
                mcp_tool: r.mcp_tool_id.map(|t| McpToolId::new(from_uuid(t))),
                server: r.server_id.map(|s| McpServerId::new(from_uuid(s))),
                owner_org: r.org_id.map(org_of),
                policy,
            })
        })
        .collect()
}

fn override_row(
    id: Uuid,
    key: Option<Uuid>,
    team: Option<Uuid>,
    policy: &str,
    version: i64,
) -> Result<ToolOverrideRow, CatalogRepoError> {
    let target = match (key, team) {
        (Some(k), None) => OverrideTarget::Key(ApiKeyId::new(from_uuid(k))),
        (None, Some(t)) => OverrideTarget::Team(TeamId::new(from_uuid(t))),
        _ => return Err(db("an override does not name exactly one key or team")),
    };
    Ok(ToolOverrideRow {
        id,
        target,
        policy: policy_of(policy)?,
        version: unsigned(version)?,
    })
}

fn target_columns(target: OverrideTarget) -> (Option<Uuid>, Option<Uuid>) {
    match target {
        OverrideTarget::Key(key) => (Some(to_uuid(key.ulid())), None),
        OverrideTarget::Team(team) => (None, Some(to_uuid(team.ulid()))),
    }
}

impl ToolRegistryRepo for PgMcpCatalogRepo {
    async fn mcp_tools(&self) -> Result<Vec<SeenMcpTool>, CatalogRepoError> {
        let rows = sqlx::query!(
            "SELECT t.id, t.server_id, t.tool_name, s.owner_org
               FROM mcp_tools t JOIN mcp_servers s ON s.id = t.server_id AND s.deleted_at IS NULL
              ORDER BY t.server_id, t.tool_name"
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|r| SeenMcpTool {
                id: McpToolId::new(from_uuid(r.id)),
                server: McpServerId::new(from_uuid(r.server_id)),
                server_owner: r.owner_org.map(org_of),
                name: r.tool_name,
            })
            .collect())
    }

    async fn list(&self, name: Option<&str>) -> Result<Vec<ToolRow>, CatalogRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        register_seen_tools(&mut conn).await?;
        fetch_tools(&mut conn, None, name).await
    }

    async fn get(&self, id: ToolId) -> Result<Option<ToolRow>, CatalogRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        register_seen_tools(&mut conn).await?;
        Ok(fetch_tools(&mut conn, Some(to_uuid(id.ulid())), None)
            .await?
            .into_iter()
            .next())
    }

    async fn overrides(&self, id: ToolId) -> Result<Vec<ToolOverrideRow>, CatalogRepoError> {
        let rows = sqlx::query!(
            "SELECT id, key_id, team_id, policy, version FROM tool_policy_overrides
              WHERE tool_id = $1 ORDER BY id",
            to_uuid(id.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|r| override_row(r.id, r.key_id, r.team_id, &r.policy, r.version))
            .collect()
    }

    async fn get_override(
        &self,
        tool: ToolId,
        id: Uuid,
    ) -> Result<Option<ToolOverrideRow>, CatalogRepoError> {
        let row = sqlx::query!(
            "SELECT id, key_id, team_id, policy, version FROM tool_policy_overrides
              WHERE tool_id = $1 AND id = $2",
            to_uuid(tool.ulid()),
            id
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(|r| override_row(r.id, r.key_id, r.team_id, &r.policy, r.version))
            .transpose()
    }

    async fn spend(&self, id: ToolId) -> Result<ToolSpend, CatalogRepoError> {
        // One `org_team` row exists per operation, so summing it counts every call once.
        let row = sqlx::query!(
            r#"SELECT COALESCE(SUM(r.cost), 0) AS "cost!",
                      COALESCE(SUM(r.requests), 0)::bigint AS "requests!"
                 FROM spend_rollups r JOIN tools t ON t.mcp_tool_id = r.resource_id
                WHERE t.id = $1 AND r.resource_kind = 'mcp_tool'
                  AND r.scope_type = 'org_team' AND r.period_type = 'month'"#,
            to_uuid(id.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .map_err(db)?;
        Ok(ToolSpend {
            cost: row.cost,
            requests: unsigned(row.requests)?,
        })
    }

    async fn set_policy(
        &self,
        entry: &AuditEntry,
        tool: &ToolRow,
        policy: ToolPolicy,
        expected_version: Option<u64>,
        by: Option<UserId>,
    ) -> Result<ToolPolicyRow, CatalogRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let tool_id = to_uuid(tool.id.ulid());
        let by = by.map(|user| to_uuid(user.ulid()));
        let version = match expected_version {
            None => {
                sqlx::query!(
                "INSERT INTO tool_policies (tool_id, policy, updated_by_user_id) VALUES ($1, $2, $3)
                 ON CONFLICT (tool_id) DO NOTHING RETURNING version",
                tool_id,
                policy.name(),
                by
            )
                .fetch_optional(&mut *tx)
                .await
                .map_err(db)?
                .ok_or(CatalogRepoError::Duplicate)?
                .version
            }
            Some(expected) => {
                sqlx::query!(
                    "UPDATE tool_policies SET policy = $2, version = version + 1,
                        updated_by_user_id = $3, updated_at = now()
                  WHERE tool_id = $1 AND version = $4 RETURNING version",
                    tool_id,
                    policy.name(),
                    by,
                    i64::try_from(expected).map_err(db)?
                )
                .fetch_optional(&mut *tx)
                .await
                .map_err(db)?
                .ok_or(CatalogRepoError::VersionConflict)?
                .version
            }
        };
        bump(&mut tx, &scope_of(tool.owner_org)).await?;
        audit(
            &mut tx,
            entry,
            "tool_policy.set",
            "tool",
            tool.id.to_string(),
            tool.owner_org,
            json!({"name": tool.name, "policy": policy.name()}),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(ToolPolicyRow {
            policy,
            version: unsigned(version)?,
        })
    }

    async fn put_override(
        &self,
        entry: &AuditEntry,
        tool: &ToolRow,
        target: OverrideTarget,
        org: OrgId,
        policy: ToolPolicy,
    ) -> Result<ToolOverrideRow, CatalogRepoError> {
        let (key, team) = target_columns(target);
        let mut tx = self.pool.begin().await.map_err(db)?;
        let row = sqlx::query!(
            "INSERT INTO tool_policy_overrides (id, tool_id, key_id, team_id, policy)
             VALUES (gen_random_uuid(), $1, $2, $3, $4)
             ON CONFLICT (tool_id, key_id, team_id)
             DO UPDATE SET policy = EXCLUDED.policy, version = tool_policy_overrides.version + 1
             RETURNING id, version",
            to_uuid(tool.id.ulid()),
            key,
            team,
            policy.name()
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        bump(&mut tx, &ConfigScope::Org(org)).await?;
        audit(
            &mut tx,
            entry,
            "tool_policy_override.put",
            "tool",
            tool.id.to_string(),
            Some(org),
            json!({"name": tool.name, "policy": policy.name(), "target": format!("{target:?}")}),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(ToolOverrideRow {
            id: row.id,
            target,
            policy,
            version: unsigned(row.version)?,
        })
    }

    async fn delete_override(
        &self,
        entry: &AuditEntry,
        tool: &ToolRow,
        id: Uuid,
    ) -> Result<(), CatalogRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let found = sqlx::query!(
            r#"SELECT o.key_id, o.team_id,
                      COALESCE((SELECT k.org_id FROM api_keys k WHERE k.id = o.key_id),
                               (SELECT t.org_id FROM teams t WHERE t.id = o.team_id)) AS org_id
                 FROM tool_policy_overrides o WHERE o.id = $1 AND o.tool_id = $2"#,
            id,
            to_uuid(tool.id.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(CatalogRepoError::NotFound)?;
        sqlx::query!("DELETE FROM tool_policy_overrides WHERE id = $1", id)
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        let org = found.org_id.map(org_of);
        bump(&mut tx, &org.map_or(ConfigScope::Global, ConfigScope::Org)).await?;
        audit(
            &mut tx,
            entry,
            "tool_policy_override.delete",
            "tool",
            tool.id.to_string(),
            org,
            json!({"name": tool.name}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }
}

impl litellm_ports::mcp_catalog::ToolPolicySource for PgMcpCatalogRepo {
    fn effective<'a>(
        &'a self,
        tool: McpToolId,
        key: Option<ApiKeyId>,
        team: TeamId,
    ) -> futures_util::future::BoxFuture<'a, Result<Option<ToolPolicy>, CatalogRepoError>> {
        Box::pin(async move {
            let row = sqlx::query!(
                r#"SELECT COALESCE(
                       (SELECT o.policy FROM tool_policy_overrides o
                          JOIN tools t ON t.id = o.tool_id
                         WHERE t.mcp_tool_id = $1 AND o.key_id = $2),
                       (SELECT o.policy FROM tool_policy_overrides o
                          JOIN tools t ON t.id = o.tool_id
                         WHERE t.mcp_tool_id = $1 AND o.team_id = $3),
                       (SELECT p.policy FROM tool_policies p
                          JOIN tools t ON t.id = p.tool_id
                         WHERE t.mcp_tool_id = $1)
                   ) AS "policy?""#,
                to_uuid(tool.ulid()),
                key.map(|id| to_uuid(id.ulid())),
                to_uuid(team.ulid()),
            )
            .fetch_one(&self.pool)
            .await
            .map_err(db)?;
            row.policy.as_deref().map(policy_of).transpose()
        })
    }

    fn denied<'a>(
        &'a self,
        servers: &'a [McpServerId],
        key: Option<ApiKeyId>,
        team: TeamId,
    ) -> futures_util::future::BoxFuture<
        'a,
        Result<BTreeSet<(McpServerId, String)>, CatalogRepoError>,
    > {
        Box::pin(async move {
            let ids: Vec<Uuid> = servers.iter().map(|id| to_uuid(id.ulid())).collect();
            let rows = sqlx::query!(
                r#"SELECT m.server_id AS "server_id!", m.tool_name AS "tool_name!", COALESCE(
                       (SELECT o.policy FROM tool_policy_overrides o
                         WHERE o.tool_id = t.id AND o.key_id = $2),
                       (SELECT o.policy FROM tool_policy_overrides o
                         WHERE o.tool_id = t.id AND o.team_id = $3),
                       (SELECT p.policy FROM tool_policies p WHERE p.tool_id = t.id)
                   ) AS "policy?"
                     FROM tools t JOIN mcp_tools m ON m.id = t.mcp_tool_id
                    WHERE m.server_id = ANY($1)"#,
                &ids,
                key.map(|id| to_uuid(id.ulid())),
                to_uuid(team.ulid()),
            )
            .fetch_all(&self.pool)
            .await
            .map_err(db)?;
            let mut denied = BTreeSet::new();
            for row in rows {
                let Some(policy) = row.policy.as_deref() else {
                    continue;
                };
                if policy_of(policy)? == ToolPolicy::Deny {
                    denied.insert((McpServerId::new(from_uuid(row.server_id)), row.tool_name));
                }
            }
            Ok(denied)
        })
    }
}
