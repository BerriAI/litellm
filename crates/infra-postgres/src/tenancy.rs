//! Tenancy writes (design §6.1, §8.11.2; plan Task 14): each method is one transaction that
//! writes the entity, bumps the affected organization's configuration revision (D17) and
//! records an `audit_log` row with its `admin_audit` outbox event.

use std::collections::BTreeSet;
use std::str::FromStr;

use litellm_domain::authz::{Role, RoleGrant, RoleScope, Target};
use litellm_domain::ids::{
    GrantId, MembershipId, ModelGroupId, OrgId, ProjectId, ServiceAccountId, TagId, TeamId, UserId,
};
use litellm_domain::limits::{LimitPolicy, LimitScope, ScopeKind};
use litellm_domain::resource::ResourceRef;
use litellm_ports::config::{ConfigScope, Grantee};
use litellm_ports::tenancy::{
    AuditEntry, GrantInfo, LimitTarget, NewGrant, NewMembership, NewOrg, NewProject,
    NewServiceAccount, NewTag, NewTeam, NewUser, TenancyError, TenancyRepo,
};
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::billing::refresh_limit_copies;
use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;
use crate::revision::bump;

/// Name of the system team every organization gets at creation (D30).
pub const ORG_SYSTEM_TEAM: &str = "org-system";

/// Tenancy persistence through the admin pool.
#[derive(Debug, Clone)]
pub struct PgTenancyRepo {
    pool: PgPool,
}

impl PgTenancyRepo {
    pub fn new(pools: &PgPools) -> PgTenancyRepo {
        PgTenancyRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn persistence(e: impl std::fmt::Display) -> TenancyError {
    TenancyError::Persistence(e.to_string())
}

/// Maps constraint violations to caller errors: unique → `Conflict`, foreign key →
/// `NotFound`, check → `Validation`.
fn write_error(e: sqlx::Error) -> TenancyError {
    let classified = e.as_database_error().and_then(|d| {
        let constraint = d.constraint().unwrap_or_default().to_owned();
        match d.code().as_deref() {
            Some("23505") => Some(TenancyError::Conflict(constraint)),
            Some("23503") => Some(TenancyError::NotFound),
            Some("23514") => Some(TenancyError::Validation(constraint)),
            _ => None,
        }
    });
    classified.unwrap_or_else(|| persistence(e))
}

fn org_id(u: Uuid) -> OrgId {
    OrgId::new(from_uuid(u))
}

fn team_id(u: Uuid) -> TeamId {
    TeamId::new(from_uuid(u))
}

fn project_id(u: Uuid) -> ProjectId {
    ProjectId::new(from_uuid(u))
}

fn policy_json(policy: Option<&LimitPolicy>) -> Result<Option<serde_json::Value>, TenancyError> {
    policy
        .map(serde_json::to_value)
        .transpose()
        .map_err(persistence)
}

async fn bump_org(conn: &mut PgConnection, org: OrgId) -> Result<(), TenancyError> {
    bump(conn, &ConfigScope::Org(org))
        .await
        .map(|_| ())
        .map_err(persistence)
}

/// What an audited write touched.
struct Audited<'a> {
    action: &'a str,
    target_kind: &'a str,
    target_id: String,
    org: Option<OrgId>,
    team: Option<TeamId>,
}

/// One statement: the `audit_log` row and its `admin_audit` outbox event (same id).
async fn record(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    what: Audited<'_>,
) -> Result<(), TenancyError> {
    sqlx::query!(
        "WITH a AS (
           INSERT INTO audit_log (id, actor_kind, actor_id, action, target_kind, target_id, org_id)
           VALUES ($1, $2, $3, $4, $5, $6, $7) RETURNING id)
         INSERT INTO event_outbox (event_id, kind, org_id, team_id, metadata)
         SELECT a.id, 'admin_audit', $7, $8,
                jsonb_build_object('action', $4::text, 'target_kind', $5::text,
                                   'target_id', $6::text, 'actor_kind', $2::text,
                                   'actor_id', $3::text)
           FROM a",
        to_uuid(audit.id.ulid()),
        audit.actor_kind.name(),
        audit.actor_id,
        what.action,
        what.target_kind,
        what.target_id,
        what.org.map(|o| to_uuid(o.ulid())),
        what.team.map(|t| to_uuid(t.ulid()))
    )
    .execute(conn)
    .await
    .map(|_| ())
    .map_err(persistence)
}

async fn commit(tx: sqlx::Transaction<'_, sqlx::Postgres>) -> Result<(), TenancyError> {
    tx.commit().await.map_err(persistence)
}

impl TenancyRepo for PgTenancyRepo {
    async fn create_org(
        &self,
        audit: &AuditEntry,
        o: &NewOrg,
        id: OrgId,
        system_team: TeamId,
    ) -> Result<(), TenancyError> {
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        sqlx::query!(
            "INSERT INTO organizations (id, name) VALUES ($1, $2)",
            to_uuid(id.ulid()),
            o.name
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        sqlx::query!(
            "INSERT INTO teams (id, org_id, name, is_system) VALUES ($1, $2, $3, true)",
            to_uuid(system_team.ulid()),
            to_uuid(id.ulid()),
            ORG_SYSTEM_TEAM
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        bump_org(&mut tx, id).await?;
        let what = Audited {
            action: "organization.create",
            target_kind: "organization",
            target_id: id.to_string(),
            org: Some(id),
            team: None,
        };
        record(&mut tx, audit, what).await?;
        commit(tx).await
    }

    async fn create_team(
        &self,
        audit: &AuditEntry,
        t: &NewTeam,
        id: TeamId,
    ) -> Result<(), TenancyError> {
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let inserted = sqlx::query!(
            "INSERT INTO teams (id, org_id, name)
             SELECT $1, id, $3 FROM organizations WHERE id = $2 AND deleted_at IS NULL",
            to_uuid(id.ulid()),
            to_uuid(t.org.ulid()),
            t.name
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        if inserted.rows_affected() == 0 {
            return Err(TenancyError::NotFound);
        }
        bump_org(&mut tx, t.org).await?;
        let what = Audited {
            action: "team.create",
            target_kind: "team",
            target_id: id.to_string(),
            org: Some(t.org),
            team: Some(id),
        };
        record(&mut tx, audit, what).await?;
        commit(tx).await
    }

    async fn create_project(
        &self,
        audit: &AuditEntry,
        p: &NewProject,
        id: ProjectId,
    ) -> Result<(), TenancyError> {
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let org = sqlx::query_scalar!(
            "INSERT INTO projects (id, org_id, team_id, name)
             SELECT $1, org_id, id, $3 FROM teams WHERE id = $2 AND deleted_at IS NULL
             RETURNING org_id",
            to_uuid(id.ulid()),
            to_uuid(p.team.ulid()),
            p.name
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_error)?
        .map(org_id)
        .ok_or(TenancyError::NotFound)?;
        bump_org(&mut tx, org).await?;
        let what = Audited {
            action: "project.create",
            target_kind: "project",
            target_id: id.to_string(),
            org: Some(org),
            team: Some(p.team),
        };
        record(&mut tx, audit, what).await?;
        commit(tx).await
    }

    async fn create_user(
        &self,
        audit: &AuditEntry,
        u: &NewUser,
        id: UserId,
    ) -> Result<(), TenancyError> {
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        sqlx::query!(
            "INSERT INTO users (id, email, platform_role) VALUES ($1, $2, $3)",
            to_uuid(id.ulid()),
            u.email,
            u.platform_role.map(|r| r.name())
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        let what = Audited {
            action: "user.create",
            target_kind: "user",
            target_id: id.to_string(),
            org: None,
            team: None,
        };
        record(&mut tx, audit, what).await?;
        commit(tx).await
    }

    async fn add_membership(
        &self,
        audit: &AuditEntry,
        m: &NewMembership,
        id: MembershipId,
    ) -> Result<(), TenancyError> {
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let team = m.team.map(|t| to_uuid(t.ulid()));
        // A system team takes no members (D30).
        let inserted = sqlx::query!(
            "INSERT INTO memberships (id, user_id, org_id, team_id, project_id, role)
             SELECT $1, $2, $3, $4, $5, $6
              WHERE NOT EXISTS (SELECT 1 FROM teams WHERE id = $4 AND is_system)",
            to_uuid(id.ulid()),
            to_uuid(m.user.ulid()),
            to_uuid(m.org.ulid()),
            team,
            m.project.map(|p| to_uuid(p.ulid())),
            m.role.name()
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        if inserted.rows_affected() == 0 {
            return Err(TenancyError::Validation(
                "a system team has no members".to_owned(),
            ));
        }
        bump_org(&mut tx, m.org).await?;
        let what = Audited {
            action: "membership.add",
            target_kind: "membership",
            target_id: id.to_string(),
            org: Some(m.org),
            team: m.team,
        };
        record(&mut tx, audit, what).await?;
        commit(tx).await
    }

    async fn create_service_account(
        &self,
        audit: &AuditEntry,
        s: &NewServiceAccount,
        id: ServiceAccountId,
        created_by: UserId,
    ) -> Result<(), TenancyError> {
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let org = sqlx::query_scalar!(
            "INSERT INTO service_accounts (id, org_id, team_id, name, role, created_by_user_id)
             SELECT $1, org_id, id, $3, $4, $5 FROM teams WHERE id = $2 AND deleted_at IS NULL
             RETURNING org_id",
            to_uuid(id.ulid()),
            to_uuid(s.team.ulid()),
            s.name,
            s.role.name(),
            to_uuid(created_by.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_error)?
        .map(org_id)
        .ok_or(TenancyError::NotFound)?;
        bump_org(&mut tx, org).await?;
        let what = Audited {
            action: "service_account.create",
            target_kind: "service_account",
            target_id: id.to_string(),
            org: Some(org),
            team: Some(s.team),
        };
        record(&mut tx, audit, what).await?;
        commit(tx).await
    }

    async fn create_tag(
        &self,
        audit: &AuditEntry,
        t: &NewTag,
        id: TagId,
    ) -> Result<(), TenancyError> {
        let policy = policy_json(t.policy.as_ref())?;
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let inserted = sqlx::query!(
            "INSERT INTO tags (id, org_id, name, limit_policy)
             SELECT $1, id, $3, $4 FROM organizations WHERE id = $2 AND deleted_at IS NULL",
            to_uuid(id.ulid()),
            to_uuid(t.org.ulid()),
            t.name,
            policy
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        if inserted.rows_affected() == 0 {
            return Err(TenancyError::NotFound);
        }
        bump_org(&mut tx, t.org).await?;
        let what = Audited {
            action: "tag.create",
            target_kind: "tag",
            target_id: id.to_string(),
            org: Some(t.org),
            team: None,
        };
        record(&mut tx, audit, what).await?;
        commit(tx).await
    }

    async fn grant(
        &self,
        audit: &AuditEntry,
        g: &NewGrant,
        id: GrantId,
        created_by: UserId,
    ) -> Result<(), TenancyError> {
        let (org, team, project) = grantee_columns(g.grantee);
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let grantee_org = sqlx::query_scalar!(
            r#"INSERT INTO grants (id, model_group_id, org_id, team_id, project_id, created_by_user_id)
               VALUES ($1, $2, $3, $4, $5, $6)
               RETURNING COALESCE(org_id, (SELECT t.org_id FROM teams t WHERE t.id = team_id),
                                  (SELECT p.org_id FROM projects p WHERE p.id = project_id))
                         AS "org!""#,
            to_uuid(id.ulid()),
            to_uuid(g.model_group.ulid()),
            org,
            team,
            project,
            to_uuid(created_by.ulid())
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(write_error)
        .map(org_id)?;
        bump_org(&mut tx, grantee_org).await?;
        let what = Audited {
            action: "grant.create",
            target_kind: "grant",
            target_id: id.to_string(),
            org: Some(grantee_org),
            team: None,
        };
        record(&mut tx, audit, what).await?;
        commit(tx).await
    }

    async fn revoke_grant(&self, audit: &AuditEntry, id: GrantId) -> Result<(), TenancyError> {
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let grantee_org = sqlx::query_scalar!(
            r#"DELETE FROM grants WHERE id = $1
               RETURNING COALESCE(org_id, (SELECT t.org_id FROM teams t WHERE t.id = team_id),
                                  (SELECT p.org_id FROM projects p WHERE p.id = project_id))
                         AS "org!""#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_error)?
        .map(org_id)
        .ok_or(TenancyError::NotFound)?;
        bump_org(&mut tx, grantee_org).await?;
        let what = Audited {
            action: "grant.revoke",
            target_kind: "grant",
            target_id: id.to_string(),
            org: Some(grantee_org),
            team: None,
        };
        record(&mut tx, audit, what).await?;
        commit(tx).await
    }

    /// Version CAS on the entity row, then (D5) the limit copies of the entity's current-period
    /// budget accounts, then the organization bump and audit. End users are not in the
    /// configuration snapshot (§6.1), so an end-user policy bumps no revision.
    async fn set_limit_policy(
        &self,
        audit: &AuditEntry,
        target: LimitTarget,
        policy: Option<&LimitPolicy>,
        expected_version: u64,
    ) -> Result<u64, TenancyError> {
        let json = policy_json(policy)?;
        let expected = i64::try_from(expected_version)
            .map_err(|_| TenancyError::Validation("expected_version is out of range".into()))?;
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let cas = limit_cas(&mut tx, target, json, expected).await?;
        let new_version = match cas {
            None => return Err(TenancyError::NotFound),
            Some(Cas { updated: None, .. }) => {
                return Err(TenancyError::Conflict(format!(
                    "limit policy is no longer at version {expected_version}"
                )));
            }
            Some(Cas {
                org,
                old,
                updated: Some(v),
            }) => {
                let version = u64::try_from(v).map_err(persistence)?;
                let old = stored_policy(old)?;
                refresh_copies(&mut tx, target, old.as_ref(), policy, version).await?;
                if !matches!(target, LimitTarget::EndUser(_)) {
                    bump_org(&mut tx, org).await?;
                }
                let (kind, id) = limit_target_name(target);
                let what = Audited {
                    action: "limit_policy.set",
                    target_kind: kind,
                    target_id: id,
                    org: Some(org),
                    team: None,
                };
                record(&mut tx, audit, what).await?;
                version
            }
        };
        commit(tx).await?;
        Ok(new_version)
    }

    async fn load_target(&self, r: LimitTarget) -> Result<Target, TenancyError> {
        let mut conn = self.pool.acquire().await.map_err(persistence)?;
        load_target(&mut conn, r)
            .await?
            .ok_or(TenancyError::NotFound)
    }

    async fn member_grants(
        &self,
        user: UserId,
        org: OrgId,
    ) -> Result<Vec<RoleGrant>, TenancyError> {
        let mut conn = self.pool.acquire().await.map_err(persistence)?;
        let platform = sqlx::query_scalar!(
            "SELECT platform_role FROM users WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(user.ulid())
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        let mut grants = Vec::new();
        if let Some(name) = platform {
            grants.push(RoleGrant {
                role: role(&name)?,
                scope: RoleScope::Platform,
            });
        }
        let rows = sqlx::query!(
            "SELECT role, team_id, project_id FROM memberships WHERE user_id = $1 AND org_id = $2",
            to_uuid(user.ulid()),
            to_uuid(org.ulid())
        )
        .fetch_all(&mut *conn)
        .await
        .map_err(persistence)?;
        for r in rows {
            let scope = match (r.project_id, r.team_id) {
                (Some(p), _) => RoleScope::Project(project_id(p)),
                (None, Some(t)) => RoleScope::Team(team_id(t)),
                (None, None) => RoleScope::Org(org),
            };
            grants.push(RoleGrant {
                role: role(&r.role)?,
                scope,
            });
        }
        Ok(grants)
    }

    async fn membership_user(&self, id: MembershipId) -> Result<UserId, TenancyError> {
        sqlx::query_scalar!(
            "SELECT user_id FROM memberships WHERE id = $1",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .map(|u| UserId::new(from_uuid(u)))
        .ok_or(TenancyError::NotFound)
    }

    async fn model_group_owner(&self, id: ModelGroupId) -> Result<Option<OrgId>, TenancyError> {
        sqlx::query_scalar!(
            "SELECT owner_org FROM model_groups WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .map(|owner| owner.map(org_id))
        .ok_or(TenancyError::NotFound)
    }

    async fn load_grant(&self, id: GrantId) -> Result<GrantInfo, TenancyError> {
        let r = sqlx::query!(
            "SELECT g.org_id, g.team_id, g.project_id, mg.owner_org
               FROM grants g JOIN model_groups mg ON mg.id = g.model_group_id
              WHERE g.id = $1",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        let grantee = match (r.org_id, r.team_id, r.project_id) {
            (Some(o), _, _) => Grantee::Org(org_id(o)),
            (None, Some(t), _) => Grantee::Team(team_id(t)),
            (None, None, Some(p)) => Grantee::Project(project_id(p)),
            (None, None, None) => return Err(persistence(format!("grant {id} has no grantee"))),
        };
        Ok(GrantInfo {
            group_owner: r.owner_org.map(org_id),
            grantee,
        })
    }
}

fn role(name: &str) -> Result<Role, TenancyError> {
    Role::from_str(name).map_err(persistence)
}

fn grantee_columns(g: Grantee) -> (Option<Uuid>, Option<Uuid>, Option<Uuid>) {
    match g {
        Grantee::Org(o) => (Some(to_uuid(o.ulid())), None, None),
        Grantee::Team(t) => (None, Some(to_uuid(t.ulid())), None),
        Grantee::Project(p) => (None, None, Some(to_uuid(p.ulid()))),
    }
}

fn limit_target_name(t: LimitTarget) -> (&'static str, String) {
    match t {
        LimitTarget::Org(id) => ("organization", id.to_string()),
        LimitTarget::Team(id) => ("team", id.to_string()),
        LimitTarget::Project(id) => ("project", id.to_string()),
        LimitTarget::Key(id) => ("key", id.to_string()),
        LimitTarget::Membership(id) => ("membership", id.to_string()),
        LimitTarget::Tag(id) => ("tag", id.to_string()),
        LimitTarget::EndUser(id) => ("end_user", id.to_string()),
    }
}

/// A policy read back from its row; a stored policy always decodes (it was validated on write).
fn stored_policy(json: Option<serde_json::Value>) -> Result<Option<LimitPolicy>, TenancyError> {
    json.map(serde_json::from_value)
        .transpose()
        .map_err(persistence)
}

/// The budget-account owner scope of a limit target (the scope id is the entity's ULID).
fn owner_scope(t: LimitTarget) -> LimitScope {
    let (kind, id) = match t {
        LimitTarget::Org(id) => (ScopeKind::Org, id.to_string()),
        LimitTarget::Team(id) => (ScopeKind::Team, id.to_string()),
        LimitTarget::Project(id) => (ScopeKind::Project, id.to_string()),
        LimitTarget::Key(id) => (ScopeKind::Key, id.to_string()),
        LimitTarget::Membership(id) => (ScopeKind::Membership, id.to_string()),
        LimitTarget::Tag(id) => (ScopeKind::Tag, id.to_string()),
        LimitTarget::EndUser(id) => (ScopeKind::EndUser, id.to_string()),
    };
    LimitScope::owner(kind, id)
}

/// Writes the new limit copies (D5) into the entity's current-period accounts: the owner
/// budget and every per-resource budget of the old or the new policy (a dropped resource
/// gets no limit).
async fn refresh_copies(
    conn: &mut PgConnection,
    target: LimitTarget,
    old: Option<&LimitPolicy>,
    new: Option<&LimitPolicy>,
    version: u64,
) -> Result<(), TenancyError> {
    let owner = owner_scope(target);
    refresh_limit_copies(conn, &owner, new.and_then(|p| p.budget), version)
        .await
        .map_err(persistence)?;
    let resources: BTreeSet<&ResourceRef> = old
        .into_iter()
        .chain(new)
        .flat_map(|p| p.resource_budgets.keys())
        .collect();
    for resource in resources {
        let budget = new.and_then(|p| p.resource_budgets.get(resource)).copied();
        let scope = owner.clone().with_resource(*resource);
        refresh_limit_copies(conn, &scope, budget, version)
            .await
            .map_err(persistence)?;
    }
    Ok(())
}

/// The CAS outcome of a live entity: its organization and, when the version matched, the new
/// version.
struct Cas {
    org: OrgId,
    /// The policy before the write.
    old: Option<serde_json::Value>,
    updated: Option<i64>,
}

/// Locks the live entity row and replaces its policy when it is at `expected`; `None` when the
/// entity does not exist (or is deleted).
async fn limit_cas(
    conn: &mut PgConnection,
    target: LimitTarget,
    policy: Option<serde_json::Value>,
    expected: i64,
) -> Result<Option<Cas>, TenancyError> {
    macro_rules! cas {
        ($sql:literal, $id:expr) => {
            sqlx::query!($sql, to_uuid($id.ulid()), policy, expected)
                .fetch_optional(&mut *conn)
                .await
                .map_err(persistence)?
                .map(|r| Cas {
                    org: org_id(r.org),
                    old: r.old,
                    updated: r.updated,
                })
        };
    }
    let cas = match target {
        LimitTarget::Org(id) => cas!(
            r#"WITH cur AS (SELECT id, version, limit_policy FROM organizations
                             WHERE id = $1 AND deleted_at IS NULL FOR UPDATE),
                    upd AS (UPDATE organizations e SET limit_policy = $2, version = e.version + 1,
                                   updated_at = now()
                              FROM cur WHERE e.id = cur.id AND cur.version = $3
                            RETURNING e.version)
               SELECT cur.id AS "org!", cur.limit_policy AS old, (SELECT version FROM upd) AS updated FROM cur"#,
            id
        ),
        LimitTarget::Team(id) => cas!(
            r#"WITH cur AS (SELECT id, org_id, version, limit_policy FROM teams
                             WHERE id = $1 AND deleted_at IS NULL FOR UPDATE),
                    upd AS (UPDATE teams e SET limit_policy = $2, version = e.version + 1,
                                   updated_at = now()
                              FROM cur WHERE e.id = cur.id AND cur.version = $3
                            RETURNING e.version)
               SELECT cur.org_id AS "org!", cur.limit_policy AS old, (SELECT version FROM upd) AS updated FROM cur"#,
            id
        ),
        LimitTarget::Project(id) => cas!(
            r#"WITH cur AS (SELECT id, org_id, version, limit_policy FROM projects
                             WHERE id = $1 AND deleted_at IS NULL FOR UPDATE),
                    upd AS (UPDATE projects e SET limit_policy = $2, version = e.version + 1,
                                   updated_at = now()
                              FROM cur WHERE e.id = cur.id AND cur.version = $3
                            RETURNING e.version)
               SELECT cur.org_id AS "org!", cur.limit_policy AS old, (SELECT version FROM upd) AS updated FROM cur"#,
            id
        ),
        LimitTarget::Key(id) => cas!(
            r#"WITH cur AS (SELECT id, org_id, version, limit_policy FROM api_keys
                             WHERE id = $1 AND deleted_at IS NULL FOR UPDATE),
                    upd AS (UPDATE api_keys e SET limit_policy = $2, version = e.version + 1,
                                   updated_at = now()
                              FROM cur WHERE e.id = cur.id AND cur.version = $3
                            RETURNING e.version)
               SELECT cur.org_id AS "org!", cur.limit_policy AS old, (SELECT version FROM upd) AS updated FROM cur"#,
            id
        ),
        LimitTarget::Membership(id) => cas!(
            r#"WITH cur AS (SELECT id, org_id, version, limit_policy FROM memberships WHERE id = $1 FOR UPDATE),
                    upd AS (UPDATE memberships e SET limit_policy = $2, version = e.version + 1,
                                   updated_at = now()
                              FROM cur WHERE e.id = cur.id AND cur.version = $3
                            RETURNING e.version)
               SELECT cur.org_id AS "org!", cur.limit_policy AS old, (SELECT version FROM upd) AS updated FROM cur"#,
            id
        ),
        LimitTarget::Tag(id) => cas!(
            r#"WITH cur AS (SELECT id, org_id, version, limit_policy FROM tags
                             WHERE id = $1 AND deleted_at IS NULL FOR UPDATE),
                    upd AS (UPDATE tags e SET limit_policy = $2, version = e.version + 1,
                                   updated_at = now()
                              FROM cur WHERE e.id = cur.id AND cur.version = $3
                            RETURNING e.version)
               SELECT cur.org_id AS "org!", cur.limit_policy AS old, (SELECT version FROM upd) AS updated FROM cur"#,
            id
        ),
        LimitTarget::EndUser(id) => cas!(
            r#"WITH cur AS (SELECT id, org_id, version, limit_policy FROM end_users WHERE id = $1 FOR UPDATE),
                    upd AS (UPDATE end_users e SET limit_policy = $2, version = e.version + 1
                              FROM cur WHERE e.id = cur.id AND cur.version = $3
                            RETURNING e.version)
               SELECT cur.org_id AS "org!", cur.limit_policy AS old, (SELECT version FROM upd) AS updated FROM cur"#,
            id
        ),
    };
    Ok(cas)
}

/// The ancestry of a live entity, from its rows.
async fn load_target(
    conn: &mut PgConnection,
    r: LimitTarget,
) -> Result<Option<Target>, TenancyError> {
    let target = match r {
        LimitTarget::Org(id) => sqlx::query_scalar!(
            "SELECT id FROM organizations WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(persistence)?
        .map(|o| Target {
            org: Some(org_id(o)),
            ..Target::default()
        }),
        LimitTarget::Team(id) => sqlx::query_scalar!(
            "SELECT org_id FROM teams WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(persistence)?
        .map(|o| Target {
            org: Some(org_id(o)),
            team: Some(id),
            ..Target::default()
        }),
        LimitTarget::Project(id) => sqlx::query!(
            "SELECT org_id, team_id FROM projects WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(persistence)?
        .map(|p| Target {
            org: Some(org_id(p.org_id)),
            team: Some(team_id(p.team_id)),
            project: Some(id),
            ..Target::default()
        }),
        LimitTarget::Key(id) => sqlx::query!(
            "SELECT org_id, team_id, project_id, owner_user_id FROM api_keys
              WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(persistence)?
        .map(|k| Target {
            org: Some(org_id(k.org_id)),
            team: Some(team_id(k.team_id)),
            project: k.project_id.map(project_id),
            owner_user: k.owner_user_id.map(|u| UserId::new(from_uuid(u))),
            key: Some(id),
        }),
        LimitTarget::Membership(id) => sqlx::query!(
            "SELECT org_id, team_id, project_id FROM memberships WHERE id = $1",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(persistence)?
        .map(|m| Target {
            org: Some(org_id(m.org_id)),
            team: m.team_id.map(team_id),
            project: m.project_id.map(project_id),
            ..Target::default()
        }),
        LimitTarget::Tag(id) => sqlx::query_scalar!(
            "SELECT org_id FROM tags WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(persistence)?
        .map(|o| Target {
            org: Some(org_id(o)),
            ..Target::default()
        }),
        LimitTarget::EndUser(id) => sqlx::query_scalar!(
            "SELECT org_id FROM end_users WHERE id = $1",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(persistence)?
        .map(|o| Target {
            org: Some(org_id(o)),
            ..Target::default()
        }),
    };
    Ok(target)
}
