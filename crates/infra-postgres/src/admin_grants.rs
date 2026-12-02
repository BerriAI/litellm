//! Grants (reads) and access groups with their model group members for the management API (design
//! §8.11.2 `grants`, `access-groups`; plan P10 Task 10). Every write is one transaction: the
//! version check, the change, the audit row and the revision bump of the group's owner scope.

use std::collections::BTreeSet;

use litellm_domain::admin::VisibleScope;
use litellm_domain::ids::{AccessGroupId, GrantId, ModelGroupId, OrgId, ProjectId, TeamId, UserId};
use litellm_ports::config::Grantee;
use litellm_ports::tenancy::{
    AccessGroupMember, AccessGroupRow, AuditEntry, ConflictKind, GrantAdminRepo, GrantFilter,
    GrantRow, MemberSet, TenancyError,
};
use sqlx::PgPool;
use uuid::Uuid;

use crate::admin_tenancy::{
    check_violation, expected, nonneg, scope_arrays, stale_or_missing, version_of,
};
use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;
use crate::tenancy::{
    Audited, blocked_by, bump_owner, commit, org_id, persistence, record, write_error,
};

/// Grants and access groups through the admin pool.
#[derive(Debug, Clone)]
pub struct PgGrantAdminRepo {
    pool: PgPool,
}

impl PgGrantAdminRepo {
    pub fn new(pools: &PgPools) -> PgGrantAdminRepo {
        PgGrantAdminRepo {
            pool: pools.admin().clone(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn grant_row(
    id: Uuid,
    kind: String,
    resource: Uuid,
    org: Option<Uuid>,
    team: Option<Uuid>,
    project: Option<Uuid>,
    created_by: Uuid,
) -> Result<GrantRow, TenancyError> {
    let grantee = match (org, team, project) {
        (Some(o), None, None) => Grantee::Org(org_id(o)),
        (None, Some(t), None) => Grantee::Team(TeamId::new(from_uuid(t))),
        (None, None, Some(p)) => Grantee::Project(ProjectId::new(from_uuid(p))),
        _ => return Err(persistence("a grant has exactly one grantee")),
    };
    Ok(GrantRow {
        id: GrantId::new(from_uuid(id)),
        resource_kind: kind,
        resource_id: from_uuid(resource).to_string(),
        grantee,
        created_by: UserId::new(from_uuid(created_by)),
    })
}

fn group_row(
    id: Uuid,
    owner: Option<Uuid>,
    name: String,
    description: Option<String>,
    version: i64,
) -> Result<AccessGroupRow, TenancyError> {
    Ok(AccessGroupRow {
        id: AccessGroupId::new(from_uuid(id)),
        owner_org: owner.map(org_id),
        name,
        description,
        version: nonneg(version)?,
    })
}

/// The owner scope of an access group's revision: a global group moves the global revision.
fn owner_orgs(owner: Option<Uuid>) -> (Option<OrgId>, BTreeSet<OrgId>) {
    let owner = owner.map(org_id);
    (owner, owner.into_iter().collect())
}

impl GrantAdminRepo for PgGrantAdminRepo {
    async fn list_grants(
        &self,
        scope: &VisibleScope,
        filter: &GrantFilter,
        after: Option<GrantId>,
        limit: u32,
    ) -> Result<Vec<GrantRow>, TenancyError> {
        let Some((platform, orgs, teams, projects)) = scope_arrays(scope) else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query!(
            r#"SELECT x.id AS "id!", x.kind AS "kind!", x.resource AS "resource!", x.org_id,
                      x.team_id, x.project_id, x.created_by AS "created_by!"
                 FROM (SELECT g.id, g.org_id, g.team_id, g.project_id, g.created_by_user_id AS created_by,
                              CASE WHEN g.model_group_id IS NOT NULL THEN 'model_group'
                                   WHEN g.access_group_id IS NOT NULL THEN 'access_group'
                                   WHEN g.mcp_server_id IS NOT NULL THEN 'mcp_server'
                                   WHEN g.mcp_toolset_id IS NOT NULL THEN 'mcp_toolset'
                                   WHEN g.search_tool_id IS NOT NULL THEN 'search_tool'
                                   WHEN g.claude_code_plugin_id IS NOT NULL THEN 'claude_code_plugin'
                                   WHEN g.prompt_id IS NOT NULL THEN 'prompt'
                                   WHEN g.skill_id IS NOT NULL THEN 'skill'
                                   WHEN g.agent_id IS NOT NULL THEN 'agent'
                                   ELSE 'sandbox_profile' END AS kind,
                              COALESCE(g.model_group_id, g.access_group_id, g.mcp_server_id,
                                       g.mcp_toolset_id, g.search_tool_id, g.claude_code_plugin_id,
                                       g.prompt_id, g.skill_id, g.agent_id, g.sandbox_profile_id) AS resource
                         FROM grants g
                        WHERE ($1 OR g.org_id = ANY($2) OR g.team_id = ANY($3) OR g.project_id = ANY($4)
                               OR g.team_id IN (SELECT id FROM teams WHERE org_id = ANY($2))
                               OR g.project_id IN (SELECT id FROM projects
                                                    WHERE org_id = ANY($2) OR team_id = ANY($3)))
                          AND ($5::uuid IS NULL OR g.org_id = $5)
                          AND ($6::uuid IS NULL OR g.team_id = $6)
                          AND ($7::uuid IS NULL OR g.project_id = $7)
                          AND ($8::uuid IS NULL OR g.id > $8)) x
                WHERE $9::text IS NULL OR x.kind = $9
                ORDER BY x.id
                LIMIT $10"#,
            platform,
            &orgs,
            &teams,
            &projects,
            filter.grantee_org.map(|o| to_uuid(o.ulid())),
            filter.grantee_team.map(|t| to_uuid(t.ulid())),
            filter.grantee_project.map(|p| to_uuid(p.ulid())),
            after.map(|g| to_uuid(g.ulid())),
            filter.resource_kind,
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        rows.into_iter()
            .map(|r| {
                grant_row(
                    r.id,
                    r.kind,
                    r.resource,
                    r.org_id,
                    r.team_id,
                    r.project_id,
                    r.created_by,
                )
            })
            .collect()
    }

    async fn get_grant(&self, id: GrantId) -> Result<GrantRow, TenancyError> {
        let r = sqlx::query!(
            r#"SELECT g.id, g.org_id, g.team_id, g.project_id, g.created_by_user_id AS created_by,
                      CASE WHEN g.model_group_id IS NOT NULL THEN 'model_group'
                           WHEN g.access_group_id IS NOT NULL THEN 'access_group'
                           WHEN g.mcp_server_id IS NOT NULL THEN 'mcp_server'
                           WHEN g.mcp_toolset_id IS NOT NULL THEN 'mcp_toolset'
                           WHEN g.search_tool_id IS NOT NULL THEN 'search_tool'
                           WHEN g.claude_code_plugin_id IS NOT NULL THEN 'claude_code_plugin'
                           WHEN g.prompt_id IS NOT NULL THEN 'prompt'
                           WHEN g.skill_id IS NOT NULL THEN 'skill'
                           WHEN g.agent_id IS NOT NULL THEN 'agent'
                           ELSE 'sandbox_profile' END AS "kind!",
                      COALESCE(g.model_group_id, g.access_group_id, g.mcp_server_id,
                               g.mcp_toolset_id, g.search_tool_id, g.claude_code_plugin_id,
                               g.prompt_id, g.skill_id, g.agent_id, g.sandbox_profile_id) AS "resource!"
                 FROM grants g WHERE g.id = $1"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        grant_row(
            r.id,
            r.kind,
            r.resource,
            r.org_id,
            r.team_id,
            r.project_id,
            r.created_by,
        )
    }

    async fn create_access_group(
        &self,
        audit: &AuditEntry,
        id: AccessGroupId,
        owner_org: Option<OrgId>,
        name: &str,
        description: Option<&str>,
    ) -> Result<(), TenancyError> {
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        sqlx::query!(
            "INSERT INTO access_groups (id, owner_org, name, description) VALUES ($1, $2, $3, $4)",
            to_uuid(id.ulid()),
            owner_org.map(|o| to_uuid(o.ulid())),
            name,
            description
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        record(
            &mut tx,
            audit,
            Audited {
                action: "access_group.create",
                target_kind: "access_group",
                target_id: id.to_string(),
                org: owner_org,
                team: None,
            },
        )
        .await?;
        commit(tx).await
    }

    async fn get_access_group(&self, id: AccessGroupId) -> Result<AccessGroupRow, TenancyError> {
        let r = sqlx::query!(
            "SELECT owner_org, name, description, version FROM access_groups WHERE id = $1",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        group_row(
            to_uuid(id.ulid()),
            r.owner_org,
            r.name,
            r.description,
            r.version,
        )
    }

    async fn list_access_groups(
        &self,
        scope: &VisibleScope,
        after: Option<AccessGroupId>,
        limit: u32,
    ) -> Result<Vec<AccessGroupRow>, TenancyError> {
        let Some((platform, orgs, teams, _projects)) = scope_arrays(scope) else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query!(
            "SELECT id, owner_org, name, description, version FROM access_groups
              WHERE ($1 OR owner_org IS NULL OR owner_org = ANY($2)
                     OR owner_org IN (SELECT org_id FROM teams WHERE id = ANY($3)))
                AND ($4::uuid IS NULL OR id > $4)
              ORDER BY id LIMIT $5",
            platform,
            &orgs,
            &teams,
            after.map(|a| to_uuid(a.ulid())),
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        rows.into_iter()
            .map(|r| group_row(r.id, r.owner_org, r.name, r.description, r.version))
            .collect()
    }

    async fn update_access_group(
        &self,
        audit: &AuditEntry,
        id: AccessGroupId,
        expected_version: u64,
        name: Option<&str>,
        description: Option<Option<&str>>,
    ) -> Result<u64, TenancyError> {
        let version = expected(expected_version)?;
        let raw = to_uuid(id.ulid());
        let description_set = description.is_some();
        let description = description.flatten();
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let updated = sqlx::query!(
            r#"UPDATE access_groups
                  SET name = COALESCE($3, name),
                      description = CASE WHEN $4 THEN $5 ELSE description END,
                      version = version + 1, updated_at = now()
                WHERE id = $1 AND version = $2
            RETURNING owner_org, version"#,
            raw,
            version,
            name,
            description_set,
            description
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(check_violation)?;
        let Some(row) = updated else {
            let exists = sqlx::query_scalar!(
                r#"SELECT true AS "x!" FROM access_groups WHERE id = $1"#,
                raw
            )
            .fetch_optional(&mut *tx)
            .await
            .map_err(persistence)?
            .is_some();
            return Err(stale_or_missing(exists, expected_version));
        };
        let (owner, orgs) = owner_orgs(row.owner_org);
        record(
            &mut tx,
            audit,
            Audited {
                action: "access_group.update",
                target_kind: "access_group",
                target_id: id.to_string(),
                org: owner,
                team: None,
            },
        )
        .await?;
        bump_owner(&mut tx, owner, &orgs).await?;
        commit(tx).await?;
        version_of(row.version)
    }

    async fn delete_access_group(
        &self,
        audit: &AuditEntry,
        id: AccessGroupId,
    ) -> Result<(), TenancyError> {
        let raw = to_uuid(id.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let owner = sqlx::query_scalar!(
            "SELECT owner_org FROM access_groups WHERE id = $1 FOR UPDATE",
            raw
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        let grants = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM grants WHERE access_group_id = $1"#,
            raw
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(persistence)?;
        blocked_by(ConflictKind::Grants, grants)?;
        sqlx::query!("DELETE FROM access_groups WHERE id = $1", raw)
            .execute(&mut *tx)
            .await
            .map_err(write_error)?;
        let (owner, orgs) = owner_orgs(owner);
        record(
            &mut tx,
            audit,
            Audited {
                action: "access_group.delete",
                target_kind: "access_group",
                target_id: id.to_string(),
                org: owner,
                team: None,
            },
        )
        .await?;
        bump_owner(&mut tx, owner, &orgs).await?;
        commit(tx).await
    }

    async fn access_group_members(
        &self,
        id: AccessGroupId,
    ) -> Result<Vec<AccessGroupMember>, TenancyError> {
        let rows = sqlx::query!(
            "SELECT model_group_id, mcp_server_id, agent_id, claude_code_plugin_id FROM access_group_members
              WHERE access_group_id = $1 ORDER BY id",
            to_uuid(id.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|r| AccessGroupMember {
                model_group: r.model_group_id.map(|m| ModelGroupId::new(from_uuid(m))),
                mcp_server: r
                    .mcp_server_id
                    .map(|m| litellm_domain::ids::McpServerId::new(from_uuid(m))),
                agent: r
                    .agent_id
                    .map(|a| litellm_domain::ids::AgentId::new(from_uuid(a))),
                claude_code_plugin: r
                    .claude_code_plugin_id
                    .map(|p| litellm_domain::ids::ClaudeCodePluginId::new(from_uuid(p))),
            })
            .collect())
    }

    async fn set_members(
        &self,
        audit: &AuditEntry,
        id: AccessGroupId,
        expected_version: u64,
        members: &MemberSet,
    ) -> Result<u64, TenancyError> {
        let version = expected(expected_version)?;
        let raw = to_uuid(id.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let updated = sqlx::query!(
            r#"UPDATE access_groups SET version = version + 1, updated_at = now()
                WHERE id = $1 AND version = $2
            RETURNING owner_org, version"#,
            raw,
            version
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?;
        let Some(row) = updated else {
            let exists = sqlx::query_scalar!(
                r#"SELECT true AS "x!" FROM access_groups WHERE id = $1"#,
                raw
            )
            .fetch_optional(&mut *tx)
            .await
            .map_err(persistence)?
            .is_some();
            return Err(stale_or_missing(exists, expected_version));
        };
        if let Some(model_groups) = &members.model_groups {
            let wanted: Vec<Uuid> = model_groups.iter().map(|m| to_uuid(m.ulid())).collect();
            sqlx::query!(
                "DELETE FROM access_group_members WHERE access_group_id = $1 AND model_group_id IS NOT NULL",
                raw
            )
            .execute(&mut *tx)
            .await
            .map_err(persistence)?;
            // The member row ids are not read anywhere; the database makes them.
            sqlx::query!(
                "INSERT INTO access_group_members (id, access_group_id, model_group_id)
                 SELECT gen_random_uuid(), $1, m FROM unnest($2::uuid[]) AS m",
                raw,
                &wanted
            )
            .execute(&mut *tx)
            .await
            .map_err(write_error)?;
        }
        if let Some(servers) = &members.mcp_servers {
            let wanted: Vec<Uuid> = servers.iter().map(|s| to_uuid(s.ulid())).collect();
            sqlx::query!(
                "DELETE FROM access_group_members WHERE access_group_id = $1 AND mcp_server_id IS NOT NULL",
                raw
            )
            .execute(&mut *tx)
            .await
            .map_err(persistence)?;
            sqlx::query!(
                "INSERT INTO access_group_members (id, access_group_id, mcp_server_id)
                 SELECT gen_random_uuid(), $1, s FROM unnest($2::uuid[]) AS s",
                raw,
                &wanted
            )
            .execute(&mut *tx)
            .await
            .map_err(write_error)?;
        }
        if let Some(plugins) = &members.claude_code_plugins {
            let wanted: Vec<Uuid> = plugins.iter().map(|p| to_uuid(p.ulid())).collect();
            sqlx::query!(
                "DELETE FROM access_group_members WHERE access_group_id = $1 AND claude_code_plugin_id IS NOT NULL",
                raw
            )
            .execute(&mut *tx)
            .await
            .map_err(persistence)?;
            sqlx::query!(
                "INSERT INTO access_group_members (id, access_group_id, claude_code_plugin_id)
                 SELECT gen_random_uuid(), $1, p FROM unnest($2::uuid[]) AS p",
                raw,
                &wanted
            )
            .execute(&mut *tx)
            .await
            .map_err(write_error)?;
        }
        let (owner, orgs) = owner_orgs(row.owner_org);
        record(
            &mut tx,
            audit,
            Audited {
                action: "access_group.members_set",
                target_kind: "access_group",
                target_id: id.to_string(),
                org: owner,
                team: None,
            },
        )
        .await?;
        bump_owner(&mut tx, owner, &orgs).await?;
        commit(tx).await?;
        version_of(row.version)
    }

    async fn mcp_server_owners(
        &self,
        ids: &[litellm_domain::ids::McpServerId],
    ) -> Result<Vec<(litellm_domain::ids::McpServerId, Option<OrgId>)>, TenancyError> {
        let raw: Vec<Uuid> = ids.iter().map(|s| to_uuid(s.ulid())).collect();
        let rows = sqlx::query!(
            "SELECT id, owner_org FROM mcp_servers
              WHERE id = ANY($1) AND deleted_at IS NULL AND approval_status = 'active'",
            &raw
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|r| {
                (
                    litellm_domain::ids::McpServerId::new(from_uuid(r.id)),
                    r.owner_org.map(org_id),
                )
            })
            .collect())
    }

    async fn claude_code_plugin_owners(
        &self,
        ids: &[litellm_domain::ids::ClaudeCodePluginId],
    ) -> Result<Vec<(litellm_domain::ids::ClaudeCodePluginId, Option<OrgId>)>, TenancyError> {
        let raw: Vec<Uuid> = ids.iter().map(|p| to_uuid(p.ulid())).collect();
        let rows = sqlx::query!(
            "SELECT id, owner_org FROM claude_code_plugins WHERE id = ANY($1) AND deleted_at IS NULL",
            &raw
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|r| {
                (
                    litellm_domain::ids::ClaudeCodePluginId::new(from_uuid(r.id)),
                    r.owner_org.map(org_id),
                )
            })
            .collect())
    }

    async fn model_group_owners(
        &self,
        ids: &[ModelGroupId],
    ) -> Result<Vec<(ModelGroupId, Option<OrgId>)>, TenancyError> {
        let raw: Vec<Uuid> = ids.iter().map(|m| to_uuid(m.ulid())).collect();
        let rows = sqlx::query!(
            "SELECT id, owner_org FROM model_groups WHERE id = ANY($1) AND deleted_at IS NULL",
            &raw
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        let found: BTreeSet<Uuid> = rows.iter().map(|r| r.id).collect();
        if raw.iter().any(|m| !found.contains(m)) {
            return Err(TenancyError::NotFound);
        }
        Ok(rows
            .into_iter()
            .map(|r| (ModelGroupId::new(from_uuid(r.id)), r.owner_org.map(org_id)))
            .collect())
    }
}
