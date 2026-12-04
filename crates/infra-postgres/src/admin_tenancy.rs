//! Updates and scoped lists of tenancy rows for the management API (design §8.11.2; plan P10
//! Task 8). Every update is one transaction: the version check, the update, the audit row and the
//! organization revision bump.

use std::collections::BTreeSet;

use litellm_domain::admin::VisibleScope;
use litellm_domain::authz::Role;
use litellm_domain::ids::{AgentId, GuardrailId, MembershipId, OrgId, ProjectId, TeamId, UserId};
use litellm_ports::idempotency::{IdemOutcome, IdempotencyKey};
use litellm_ports::tenancy::{
    AuditEntry, BulkFailure, BulkMembersOutcome, BulkNewMember, MemberRow, OrgPatch, OrgRow,
    ProjectPatch, ProjectRow, TeamDetail, TeamJoinRepo, TeamPatch, TeamRow, TenancyAdminRepo,
    TenancyError, TenancyReadRepo,
};
use sqlx::PgPool;
use uuid::Uuid;

use crate::idempotency::{claim, finish};
use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;
use crate::tenancy::{Audited, bump_org, insert_membership, persistence, record};

/// Tenancy updates through the admin pool.
#[derive(Debug, Clone)]
pub struct PgTenancyAdminRepo {
    pool: PgPool,
}

impl PgTenancyAdminRepo {
    pub fn new(pools: &PgPools) -> PgTenancyAdminRepo {
        PgTenancyAdminRepo {
            pool: pools.admin().clone(),
        }
    }
}

pub(crate) fn expected(v: u64) -> Result<i64, TenancyError> {
    i64::try_from(v)
        .map_err(|_| TenancyError::Validation("expected_version is out of range".into()))
}

pub(crate) fn version_of(v: i64) -> Result<u64, TenancyError> {
    u64::try_from(v).map_err(persistence)
}

pub(crate) fn check_violation(e: sqlx::Error) -> TenancyError {
    match e.as_database_error().and_then(|d| d.code()).as_deref() {
        Some("23514") => TenancyError::Validation("a value violates a constraint".to_owned()),
        _ => persistence(e),
    }
}

pub(crate) fn stale_or_missing(exists: bool, version: u64) -> TenancyError {
    if exists {
        TenancyError::Conflict(format!("the row is no longer at version {version}"))
    } else {
        TenancyError::NotFound
    }
}

impl TenancyAdminRepo for PgTenancyAdminRepo {
    async fn add_members_bulk(
        &self,
        idem: &IdempotencyKey,
        items: &[BulkNewMember],
        reply: &serde_json::Value,
    ) -> Result<BulkMembersOutcome, BulkFailure> {
        let whole = |error| BulkFailure { index: 0, error };
        let mut tx = self.pool.begin().await.map_err(|e| whole(persistence(e)))?;
        match claim(&mut tx, idem)
            .await
            .map_err(|e| whole(persistence(e)))?
        {
            IdemOutcome::Fresh => {}
            IdemOutcome::Mismatch => return Ok(BulkMembersOutcome::Mismatch),
            IdemOutcome::Replay {
                status,
                body: Some(body),
                ..
            } if status != 0 => return Ok(BulkMembersOutcome::Replayed(body)),
            IdemOutcome::Replay { .. } => {
                return Err(whole(TenancyError::Persistence(
                    "the idempotency record has no stored reply".to_owned(),
                )));
            }
        }
        for (index, item) in items.iter().enumerate() {
            insert_membership(&mut tx, &item.audit, &item.membership, item.id)
                .await
                .map_err(|error| BulkFailure { index, error })?;
        }
        finish(&mut tx, idem, None, 201, Some(reply))
            .await
            .map_err(|e| whole(persistence(e)))?;
        tx.commit().await.map_err(|e| whole(persistence(e)))?;
        Ok(BulkMembersOutcome::Applied)
    }

    async fn update_org(
        &self,
        audit: &AuditEntry,
        id: OrgId,
        expected_version: u64,
        patch: &OrgPatch,
    ) -> Result<u64, TenancyError> {
        let version = expected(expected_version)?;
        let policy_set = patch.end_user_default_policy.is_some();
        let policy = patch
            .end_user_default_policy
            .as_ref()
            .and_then(Option::as_ref)
            .map(serde_json::to_value)
            .transpose()
            .map_err(persistence)?;
        let raw = to_uuid(id.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let updated = sqlx::query_scalar!(
            r#"UPDATE organizations
                  SET name = COALESCE($3, name),
                      allowed_models = COALESCE($4::text[], allowed_models),
                      end_user_auto_create = COALESCE($5, end_user_auto_create),
                      end_user_cap = COALESCE($6, end_user_cap),
                      end_user_default_policy = CASE WHEN $7 THEN $8::jsonb ELSE end_user_default_policy END,
                      blocked_end_users = COALESCE($9::text[], blocked_end_users),
                      version = version + 1, updated_at = now()
                WHERE id = $1 AND version = $2 AND deleted_at IS NULL
            RETURNING version AS "version!""#,
            raw,
            version,
            patch.name,
            patch.allowed_models.as_deref(),
            patch.end_user_auto_create,
            patch.end_user_cap,
            policy_set,
            policy,
            patch.blocked_end_users.as_deref()
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(check_violation)?;
        let Some(new_version) = updated else {
            let exists = sqlx::query_scalar!(
                r#"SELECT true AS "x!" FROM organizations WHERE id = $1 AND deleted_at IS NULL"#,
                raw
            )
            .fetch_optional(&mut *tx)
            .await
            .map_err(persistence)?
            .is_some();
            return Err(stale_or_missing(exists, expected_version));
        };
        record(
            &mut tx,
            audit,
            Audited {
                action: "organization.update",
                target_kind: "organization",
                target_id: id.to_string(),
                org: Some(id),
                team: None,
            },
        )
        .await?;
        bump_org(&mut tx, id).await?;
        tx.commit().await.map_err(persistence)?;
        version_of(new_version)
    }

    async fn update_team(
        &self,
        audit: &AuditEntry,
        id: TeamId,
        expected_version: u64,
        patch: &TeamPatch,
    ) -> Result<u64, TenancyError> {
        let version = expected(expected_version)?;
        let aliases = patch
            .model_aliases
            .as_ref()
            .map(serde_json::to_value)
            .transpose()
            .map_err(persistence)?;
        let ptu_set = patch.ptu_share.is_some();
        let ptu = patch.ptu_share.flatten();
        let store_set = patch.store_policy.is_some();
        let store = patch
            .store_policy
            .flatten()
            .map(serde_json::to_value)
            .transpose()
            .map_err(persistence)?;
        let opted_out: Option<Vec<Uuid>> = patch
            .opted_out_global_guardrails
            .as_ref()
            .map(|ids| ids.iter().map(|id| to_uuid(id.ulid())).collect());
        let priority_set = patch.priority_class.is_some();
        let priority = patch.priority_class.clone().flatten();
        let allowed_agents: Option<Vec<Uuid>> = patch
            .allowed_agents
            .as_ref()
            .and_then(|list| list.as_ref())
            .map(|list| list.iter().map(|id| to_uuid(id.ulid())).collect());
        let raw = to_uuid(id.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let updated = sqlx::query!(
            r#"UPDATE teams
                  SET name = COALESCE($3, name),
                      allowed_models = COALESCE($4::text[], allowed_models),
                      model_aliases = COALESCE($5::jsonb, model_aliases),
                      blocked = COALESCE($6, blocked),
                      allowed_tags = COALESCE($7::text[], allowed_tags),
                      default_tags = COALESCE($8::text[], default_tags),
                      end_user_sources = COALESCE($9::text[], end_user_sources),
                      priority_class = CASE WHEN $10 THEN $11 ELSE priority_class END,
                      ptu_share = CASE WHEN $12 THEN $13::numeric ELSE ptu_share END,
                      store_policy = CASE WHEN $14 THEN $15::jsonb ELSE store_policy END,
                      joinable = COALESCE($16, joinable),
                      policies = COALESCE($17::text[], policies),
                      allowed_prompts = COALESCE($18::text[], allowed_prompts),
                      allowed_plugins = COALESCE($19::text[], allowed_plugins),
                      allowed_search_tools = COALESCE($20::text[], allowed_search_tools),
                      allowed_harnesses = COALESCE($21::text[], allowed_harnesses),
                      allow_request_modification = COALESCE($22, allow_request_modification),
                      disable_global_guardrails = COALESCE($23, disable_global_guardrails),
                      opted_out_global_guardrails = COALESCE($24::uuid[], opted_out_global_guardrails),
                      allowed_agents = CASE WHEN $25 THEN $26::uuid[] ELSE allowed_agents END,
                      version = version + 1, updated_at = now()
                WHERE id = $1 AND version = $2 AND deleted_at IS NULL
            RETURNING org_id, version"#,
            raw,
            version,
            patch.name,
            patch.allowed_models.as_deref(),
            aliases,
            patch.blocked,
            patch.allowed_tags.as_deref(),
            patch.default_tags.as_deref(),
            patch.end_user_sources.as_deref(),
            priority_set,
            priority,
            ptu_set,
            ptu,
            store_set,
            store,
            patch.joinable,
            patch.policies.as_deref(),
            patch.allowed_prompts.as_deref(),
            patch.allowed_plugins.as_deref(),
            patch.allowed_search_tools.as_deref(),
            patch.allowed_harnesses.as_deref(),
            patch.allow_request_modification,
            patch.disable_global_guardrails,
            opted_out.as_deref(),
            patch.allowed_agents.is_some(),
            allowed_agents.as_deref()
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(check_violation)?;
        let Some(row) = updated else {
            let exists = sqlx::query_scalar!(
                r#"SELECT true AS "x!" FROM teams WHERE id = $1 AND deleted_at IS NULL"#,
                raw
            )
            .fetch_optional(&mut *tx)
            .await
            .map_err(persistence)?
            .is_some();
            return Err(stale_or_missing(exists, expected_version));
        };
        let org = OrgId::new(from_uuid(row.org_id));
        if let Some(list) = &allowed_agents
            && !crate::admin_keys::agents_reachable(&mut tx, org, list)
                .await
                .map_err(persistence)?
        {
            return Err(TenancyError::Validation(
                "`allowed_agents` names an agent that does not exist or is not reachable"
                    .to_owned(),
            ));
        }
        record(
            &mut tx,
            audit,
            Audited {
                action: "team.update",
                target_kind: "team",
                target_id: id.to_string(),
                org: Some(org),
                team: Some(id),
            },
        )
        .await?;
        bump_org(&mut tx, org).await?;
        tx.commit().await.map_err(persistence)?;
        version_of(row.version)
    }

    async fn update_project(
        &self,
        audit: &AuditEntry,
        id: ProjectId,
        expected_version: u64,
        patch: &ProjectPatch,
    ) -> Result<u64, TenancyError> {
        let version = expected(expected_version)?;
        let priority_set = patch.priority_class.is_some();
        let priority = patch.priority_class.clone().flatten();
        let raw = to_uuid(id.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let updated = sqlx::query!(
            r#"UPDATE projects
                  SET name = COALESCE($3, name),
                      allowed_models = COALESCE($4::text[], allowed_models),
                      priority_class = CASE WHEN $5 THEN $6 ELSE priority_class END,
                      policies = COALESCE($7::text[], policies),
                      allowed_prompts = COALESCE($8::text[], allowed_prompts),
                      allowed_plugins = COALESCE($9::text[], allowed_plugins),
                      allowed_search_tools = COALESCE($10::text[], allowed_search_tools),
                      allowed_harnesses = COALESCE($11::text[], allowed_harnesses),
                      version = version + 1, updated_at = now()
                WHERE id = $1 AND version = $2 AND deleted_at IS NULL
            RETURNING org_id, team_id, version"#,
            raw,
            version,
            patch.name,
            patch.allowed_models.as_deref(),
            priority_set,
            priority,
            patch.policies.as_deref(),
            patch.allowed_prompts.as_deref(),
            patch.allowed_plugins.as_deref(),
            patch.allowed_search_tools.as_deref(),
            patch.allowed_harnesses.as_deref()
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(check_violation)?;
        let Some(row) = updated else {
            let exists = sqlx::query_scalar!(
                r#"SELECT true AS "x!" FROM projects WHERE id = $1 AND deleted_at IS NULL"#,
                raw
            )
            .fetch_optional(&mut *tx)
            .await
            .map_err(persistence)?
            .is_some();
            return Err(stale_or_missing(exists, expected_version));
        };
        let org = OrgId::new(from_uuid(row.org_id));
        record(
            &mut tx,
            audit,
            Audited {
                action: "project.update",
                target_kind: "project",
                target_id: id.to_string(),
                org: Some(org),
                team: Some(TeamId::new(from_uuid(row.team_id))),
            },
        )
        .await?;
        bump_org(&mut tx, org).await?;
        tx.commit().await.map_err(persistence)?;
        version_of(row.version)
    }

    async fn update_membership_role(
        &self,
        audit: &AuditEntry,
        id: MembershipId,
        expected_version: u64,
        role: Role,
    ) -> Result<u64, TenancyError> {
        let version = expected(expected_version)?;
        let raw = to_uuid(id.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let updated = sqlx::query!(
            r#"UPDATE memberships SET role = $3, version = version + 1, updated_at = now()
                WHERE id = $1 AND version = $2
            RETURNING org_id, team_id, version"#,
            raw,
            version,
            role.name()
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(check_violation)?;
        let Some(row) = updated else {
            let exists =
                sqlx::query_scalar!(r#"SELECT true AS "x!" FROM memberships WHERE id = $1"#, raw)
                    .fetch_optional(&mut *tx)
                    .await
                    .map_err(persistence)?
                    .is_some();
            return Err(stale_or_missing(exists, expected_version));
        };
        let org = OrgId::new(from_uuid(row.org_id));
        record(
            &mut tx,
            audit,
            Audited {
                action: "membership.update",
                target_kind: "membership",
                target_id: id.to_string(),
                org: Some(org),
                team: row.team_id.map(|t| TeamId::new(from_uuid(t))),
            },
        )
        .await?;
        bump_org(&mut tx, org).await?;
        tx.commit().await.map_err(persistence)?;
        version_of(row.version)
    }

    async fn visible_model_group_names(
        &self,
        org: OrgId,
    ) -> Result<BTreeSet<String>, TenancyError> {
        let names = sqlx::query_scalar!(
            r#"SELECT name AS "name!" FROM model_groups
                WHERE deleted_at IS NULL AND (owner_org IS NULL OR owner_org = $1)"#,
            to_uuid(org.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(names.into_iter().collect())
    }

    async fn list_teams(
        &self,
        scope: &VisibleScope,
        deleted: bool,
        q: Option<&str>,
        org: Option<litellm_domain::ids::OrgId>,
        after: Option<(String, TeamId)>,
        limit: u32,
    ) -> Result<Vec<TeamRow>, TenancyError> {
        let (platform, orgs, teams) = match scope {
            VisibleScope::Platform => (true, Vec::new(), Vec::new()),
            VisibleScope::Orgs(orgs) => (false, ids(orgs.iter().map(|o| o.ulid())), Vec::new()),
            VisibleScope::Teams(teams) => (false, Vec::new(), ids(teams.iter().map(|t| t.ulid()))),
            VisibleScope::Scoped { orgs, teams, .. } => (
                false,
                ids(orgs.iter().map(|o| o.ulid())),
                ids(teams.iter().map(|t| t.ulid())),
            ),
            VisibleScope::Own { .. } | VisibleScope::Projects(_) | VisibleScope::Nothing => {
                return Ok(Vec::new());
            }
        };
        let (after_name, after_id) = match after {
            Some((name, id)) => (Some(name), Some(to_uuid(id.ulid()))),
            None => (None, None),
        };
        let rows = sqlx::query!(
            r#"SELECT id, org_id, name, version, blocked, deleted_at IS NOT NULL AS "deleted!"
                 FROM teams
                WHERE ($1 OR org_id = ANY($2) OR id = ANY($3))
                  AND (deleted_at IS NOT NULL) = $4
                  AND ($5::text IS NULL OR (name, id) > ($5, $6::uuid))
                  AND ($8::text IS NULL OR strpos(lower(name), lower($8)) > 0)
                  AND ($9::uuid IS NULL OR org_id = $9)
                ORDER BY name, id
                LIMIT $7"#,
            platform,
            &orgs,
            &teams,
            deleted,
            after_name,
            after_id,
            i64::from(limit),
            q,
            org.map(|o| to_uuid(o.ulid()))
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        rows.into_iter()
            .map(|r| {
                Ok(TeamRow {
                    id: TeamId::new(from_uuid(r.id)),
                    org: OrgId::new(from_uuid(r.org_id)),
                    name: r.name,
                    version: version_of(r.version)?,
                    blocked: r.blocked,
                    deleted: r.deleted,
                })
            })
            .collect()
    }
}

pub(crate) fn ids(ulids: impl Iterator<Item = ulid::Ulid>) -> Vec<Uuid> {
    ulids.map(to_uuid).collect()
}

/// Whether a scope reaches every row, then the organizations, teams and projects it reaches.
pub(crate) type ScopeArrays = (bool, Vec<Uuid>, Vec<Uuid>, Vec<Uuid>);

/// The rows a scope reaches; `None` when it reaches no row of a tenancy table (a user's own
/// objects are not tenancy rows).
pub(crate) fn scope_arrays(scope: &VisibleScope) -> Option<ScopeArrays> {
    let of = |orgs: Vec<Uuid>, teams: Vec<Uuid>, projects: Vec<Uuid>| {
        Some((false, orgs, teams, projects))
    };
    match scope {
        VisibleScope::Platform => Some((true, Vec::new(), Vec::new(), Vec::new())),
        VisibleScope::Orgs(orgs) => of(ids(orgs.iter().map(|o| o.ulid())), Vec::new(), Vec::new()),
        VisibleScope::Teams(teams) => {
            of(Vec::new(), ids(teams.iter().map(|t| t.ulid())), Vec::new())
        }
        VisibleScope::Projects(projects) => of(
            Vec::new(),
            Vec::new(),
            ids(projects.iter().map(|p| p.ulid())),
        ),
        VisibleScope::Scoped {
            orgs,
            teams,
            projects,
            ..
        } => of(
            ids(orgs.iter().map(|o| o.ulid())),
            ids(teams.iter().map(|t| t.ulid())),
            ids(projects.iter().map(|p| p.ulid())),
        ),
        VisibleScope::Own { .. } | VisibleScope::Nothing => None,
    }
}

pub(crate) fn nonneg(v: i64) -> Result<u64, TenancyError> {
    u64::try_from(v).map_err(persistence)
}

impl TenancyReadRepo for PgTenancyAdminRepo {
    async fn get_org(&self, id: OrgId) -> Result<OrgRow, TenancyError> {
        let r = sqlx::query!(
            r#"SELECT name, version, allowed_models, end_user_auto_create, end_user_cap, blocked_end_users
                 FROM organizations WHERE id = $1 AND deleted_at IS NULL"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        Ok(OrgRow {
            id,
            name: r.name,
            version: nonneg(r.version)?,
            allowed_models: r.allowed_models,
            end_user_auto_create: r.end_user_auto_create,
            end_user_cap: r.end_user_cap,
            blocked_end_users: r.blocked_end_users,
        })
    }

    async fn get_team(&self, id: TeamId) -> Result<TeamDetail, TenancyError> {
        let r = sqlx::query!(
            r#"SELECT org_id, name, version, blocked, deleted_at IS NOT NULL AS "deleted!",
                      allowed_models, model_aliases, allowed_tags, default_tags, end_user_sources,
                      priority_class, ptu_share::text AS ptu_share, store_policy, joinable,
                      policies, allowed_prompts, allowed_plugins, allowed_search_tools,
                      allowed_harnesses, allow_request_modification, disable_global_guardrails,
                      opted_out_global_guardrails, allowed_agents
                 FROM teams WHERE id = $1"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        Ok(TeamDetail {
            row: TeamRow {
                id,
                org: OrgId::new(from_uuid(r.org_id)),
                name: r.name,
                version: nonneg(r.version)?,
                blocked: r.blocked,
                deleted: r.deleted,
            },
            allowed_models: r.allowed_models,
            model_aliases: r.model_aliases,
            allowed_tags: r.allowed_tags,
            default_tags: r.default_tags,
            end_user_sources: r.end_user_sources,
            priority_class: r.priority_class,
            ptu_share: r.ptu_share,
            store_policy: r.store_policy,
            joinable: r.joinable,
            policies: r.policies,
            allowed_prompts: r.allowed_prompts,
            allowed_plugins: r.allowed_plugins,
            allowed_search_tools: r.allowed_search_tools,
            allowed_harnesses: r.allowed_harnesses,
            allow_request_modification: r.allow_request_modification,
            disable_global_guardrails: r.disable_global_guardrails,
            opted_out_global_guardrails: r
                .opted_out_global_guardrails
                .into_iter()
                .map(|id| GuardrailId::new(from_uuid(id)))
                .collect(),
            allowed_agents: r.allowed_agents.map(|ids| {
                ids.into_iter()
                    .map(|id| AgentId::new(from_uuid(id)))
                    .collect()
            }),
        })
    }

    async fn get_project(&self, id: ProjectId) -> Result<ProjectRow, TenancyError> {
        let r = sqlx::query!(
            r#"SELECT org_id, team_id, name, version, allowed_models, priority_class, policies,
                      allowed_prompts, allowed_plugins, allowed_search_tools, allowed_harnesses
                 FROM projects WHERE id = $1 AND deleted_at IS NULL"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        Ok(ProjectRow {
            id,
            org: OrgId::new(from_uuid(r.org_id)),
            team: TeamId::new(from_uuid(r.team_id)),
            name: r.name,
            version: nonneg(r.version)?,
            allowed_models: r.allowed_models,
            priority_class: r.priority_class,
            policies: r.policies,
            allowed_prompts: r.allowed_prompts,
            allowed_plugins: r.allowed_plugins,
            allowed_search_tools: r.allowed_search_tools,
            allowed_harnesses: r.allowed_harnesses,
        })
    }

    async fn list_projects(
        &self,
        scope: &VisibleScope,
        after: Option<ProjectId>,
        limit: u32,
    ) -> Result<Vec<ProjectRow>, TenancyError> {
        let Some((platform, orgs, teams, projects)) = scope_arrays(scope) else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query!(
            r#"SELECT id, org_id, team_id, name, version, allowed_models, priority_class, policies,
                      allowed_prompts, allowed_plugins, allowed_search_tools, allowed_harnesses
                 FROM projects
                WHERE ($1 OR org_id = ANY($2) OR team_id = ANY($3) OR id = ANY($6))
                  AND deleted_at IS NULL AND ($4::uuid IS NULL OR id > $4)
                ORDER BY id LIMIT $5"#,
            platform,
            &orgs,
            &teams,
            after.map(|p| to_uuid(p.ulid())),
            i64::from(limit),
            &projects
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        rows.into_iter()
            .map(|r| {
                Ok(ProjectRow {
                    id: ProjectId::new(from_uuid(r.id)),
                    org: OrgId::new(from_uuid(r.org_id)),
                    team: TeamId::new(from_uuid(r.team_id)),
                    name: r.name,
                    version: nonneg(r.version)?,
                    allowed_models: r.allowed_models,
                    priority_class: r.priority_class,
                    policies: r.policies,
                    allowed_prompts: r.allowed_prompts,
                    allowed_plugins: r.allowed_plugins,
                    allowed_search_tools: r.allowed_search_tools,
                    allowed_harnesses: r.allowed_harnesses,
                })
            })
            .collect()
    }

    async fn list_orgs(
        &self,
        scope: &VisibleScope,
        after: Option<OrgId>,
        limit: u32,
    ) -> Result<Vec<OrgRow>, TenancyError> {
        let Some((platform, orgs, teams, _projects)) = scope_arrays(scope) else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query!(
            "SELECT id, name, version, allowed_models, end_user_auto_create, end_user_cap, blocked_end_users
               FROM organizations
              WHERE ($1 OR id = ANY($2) OR id IN (SELECT org_id FROM teams WHERE id = ANY($3)))
                AND deleted_at IS NULL AND ($4::uuid IS NULL OR id > $4)
              ORDER BY id LIMIT $5",
            platform,
            &orgs,
            &teams,
            after.map(|o| to_uuid(o.ulid())),
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        rows.into_iter()
            .map(|r| {
                Ok(OrgRow {
                    id: OrgId::new(from_uuid(r.id)),
                    name: r.name,
                    version: nonneg(r.version)?,
                    allowed_models: r.allowed_models,
                    end_user_auto_create: r.end_user_auto_create,
                    end_user_cap: r.end_user_cap,
                    blocked_end_users: r.blocked_end_users,
                })
            })
            .collect()
    }

    async fn list_members(
        &self,
        scope: &VisibleScope,
        org: Option<OrgId>,
        team: Option<TeamId>,
        after: Option<MembershipId>,
        limit: u32,
    ) -> Result<Vec<MemberRow>, TenancyError> {
        let Some((platform, orgs, teams, _projects)) = scope_arrays(scope) else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query!(
            r#"SELECT id, user_id, org_id, team_id, project_id, role, version
                 FROM memberships
                WHERE ($1 OR org_id = ANY($2) OR team_id = ANY($3))
                  AND ($4::uuid IS NULL OR team_id = $4)
                  AND ($5::uuid IS NULL OR id > $5)
                  AND ($7::uuid IS NULL OR org_id = $7)
                ORDER BY id LIMIT $6"#,
            platform,
            &orgs,
            &teams,
            team.map(|t| to_uuid(t.ulid())),
            after.map(|m| to_uuid(m.ulid())),
            i64::from(limit),
            org.map(|o| to_uuid(o.ulid()))
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        rows.into_iter()
            .map(|r| {
                Ok(MemberRow {
                    id: MembershipId::new(from_uuid(r.id)),
                    user: UserId::new(from_uuid(r.user_id)),
                    org: OrgId::new(from_uuid(r.org_id)),
                    team: r.team_id.map(|t| TeamId::new(from_uuid(t))),
                    project: r.project_id.map(|p| ProjectId::new(from_uuid(p))),
                    role: r.role.parse().map_err(persistence)?,
                    version: nonneg(r.version)?,
                })
            })
            .collect()
    }
}

impl TeamJoinRepo for PgTenancyAdminRepo {
    async fn list_joinable_teams(
        &self,
        user: UserId,
        after: Option<(String, TeamId)>,
        limit: u32,
    ) -> Result<Vec<TeamRow>, TenancyError> {
        let (after_name, after_id) = match after {
            Some((name, id)) => (Some(name), Some(to_uuid(id.ulid()))),
            None => (None, None),
        };
        let rows = sqlx::query!(
            r#"SELECT t.id, t.org_id, t.name, t.version, t.blocked
                 FROM teams t
                WHERE t.joinable AND t.deleted_at IS NULL AND NOT t.is_system AND NOT t.blocked
                  AND t.org_id IN (SELECT org_id FROM memberships WHERE user_id = $1)
                  AND NOT EXISTS (SELECT 1 FROM memberships m
                                   WHERE m.user_id = $1 AND m.team_id = t.id)
                  AND ($2::text IS NULL OR (t.name, t.id) > ($2, $3::uuid))
                ORDER BY t.name, t.id
                LIMIT $4"#,
            to_uuid(user.ulid()),
            after_name,
            after_id,
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        rows.into_iter()
            .map(|r| {
                Ok(TeamRow {
                    id: TeamId::new(from_uuid(r.id)),
                    org: OrgId::new(from_uuid(r.org_id)),
                    name: r.name,
                    version: nonneg(r.version)?,
                    blocked: r.blocked,
                    deleted: false,
                })
            })
            .collect()
    }

    async fn join_team(
        &self,
        audit: &AuditEntry,
        team: TeamId,
        user: UserId,
        id: MembershipId,
    ) -> Result<MembershipId, TenancyError> {
        let team_raw = to_uuid(team.ulid());
        let user_raw = to_uuid(user.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        // The team row is locked `FOR KEY SHARE`, so it cannot be deleted or edited out of
        // `joinable` while the membership goes in.
        let found = sqlx::query!(
            r#"SELECT org_id FROM teams
                WHERE id = $1 AND joinable AND deleted_at IS NULL AND NOT is_system AND NOT blocked
                FOR KEY SHARE"#,
            team_raw
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?;
        let Some(found) = found else {
            return Err(TenancyError::Forbidden);
        };
        let in_org = sqlx::query_scalar!(
            r#"SELECT true AS "x!" FROM memberships WHERE user_id = $1 AND org_id = $2 LIMIT 1"#,
            user_raw,
            found.org_id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .is_some();
        if !in_org {
            return Err(TenancyError::Forbidden);
        }
        let existing = sqlx::query_scalar!(
            "SELECT id FROM memberships WHERE user_id = $1 AND org_id = $2 AND team_id = $3 AND project_id IS NULL",
            user_raw,
            found.org_id,
            team_raw
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?;
        if let Some(existing) = existing {
            return Ok(MembershipId::new(from_uuid(existing)));
        }
        sqlx::query!(
            "INSERT INTO memberships (id, user_id, org_id, team_id, role) VALUES ($1, $2, $3, $4, 'member')",
            to_uuid(id.ulid()),
            user_raw,
            found.org_id,
            team_raw
        )
        .execute(&mut *tx)
        .await
        .map_err(check_violation)?;
        let org = OrgId::new(from_uuid(found.org_id));
        record(
            &mut tx,
            audit,
            Audited {
                action: "membership.add",
                target_kind: "membership",
                target_id: id.to_string(),
                org: Some(org),
                team: Some(team),
            },
        )
        .await?;
        bump_org(&mut tx, org).await?;
        tx.commit().await.map_err(persistence)?;
        Ok(id)
    }
}
