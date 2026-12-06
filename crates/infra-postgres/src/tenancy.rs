//! Tenancy writes (design §6.1, §8.11.2; plan Task 14): each method is one transaction that
//! writes the entity, bumps the affected organization's configuration revision (D17) and
//! records an `audit_log` row with its `admin_audit` outbox event.

use std::collections::BTreeSet;
use std::str::FromStr;

use litellm_domain::admin::settings::OrgBounds;
use litellm_domain::admission::end_user;
use litellm_domain::authz::{Role, RoleGrant, RoleScope, Target};
use litellm_domain::ids::{
    CredentialId, GrantId, MembershipId, ModelGroupId, OrgId, ProjectId, ServiceAccountId, TagId,
    TeamId, UserId,
};
use litellm_domain::license::limits::{LimitCounter, Limits};
use litellm_domain::limits::{Budget, LimitPolicy, LimitScope, ScopeKind};
use litellm_domain::resource::ResourceRef;
use litellm_domain::state::api_key::{
    ApiKeyEvent, ApiKeyState, ApiKeyStatus, BlockReason, KeyCascade, transition,
};
use litellm_ports::config::{ConfigScope, Grantee};
use litellm_ports::license::LimitContext;
use litellm_ports::tenancy::{
    AuditEntry, CascadeEffects, CascadeMode, ConflictKind, GrantInfo, LimitTarget, NewGrant,
    NewMembership, NewOrg, NewProject, NewServiceAccount, NewTag, NewTeam, NewUser, TenancyError,
    TenancyRepo,
};
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::billing::{LimitCopy, refresh_limit_copies};
use crate::end_users::notify_end_user;
use crate::ids::{from_uuid, to_uuid};
use crate::license::{UsageChange, adjust_usage};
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

pub(crate) fn persistence(e: impl std::fmt::Display) -> TenancyError {
    TenancyError::Persistence(e.to_string())
}

/// Maps constraint violations to caller errors: unique → `Conflict`, foreign key →
/// `NotFound`, check → `Validation`.
pub(crate) fn write_error(e: sqlx::Error) -> TenancyError {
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

pub(crate) fn org_id(u: Uuid) -> OrgId {
    OrgId::new(from_uuid(u))
}

pub(crate) fn team_id(u: Uuid) -> TeamId {
    TeamId::new(from_uuid(u))
}

fn project_id(u: Uuid) -> ProjectId {
    ProjectId::new(from_uuid(u))
}

pub(crate) fn policy_json(
    policy: Option<&LimitPolicy>,
) -> Result<Option<serde_json::Value>, TenancyError> {
    policy
        .map(serde_json::to_value)
        .transpose()
        .map_err(persistence)
}

/// Adds a membership inside the caller's transaction: the parent (team, else organization) must
/// be live and a system team takes no members; bumps the organization revision and audits.
pub(crate) async fn insert_membership(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    m: &NewMembership,
    id: MembershipId,
) -> Result<(), TenancyError> {
    let org = to_uuid(m.org.ulid());
    // The parent (team, else organization) must be live (C2); a system team takes no
    // members (D30).
    let system = match m.team {
        Some(t) => sqlx::query_scalar!(
            "SELECT is_system FROM teams WHERE id = $1 AND org_id = $2 AND deleted_at IS NULL
                FOR KEY SHARE",
            to_uuid(t.ulid()),
            org
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(persistence)?,
        None => sqlx::query_scalar!(
            r#"SELECT false AS "system!" FROM organizations WHERE id = $1 AND deleted_at IS NULL
                FOR KEY SHARE"#,
            org
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(persistence)?,
    }
    .ok_or(TenancyError::NotFound)?;
    if system {
        return Err(TenancyError::Validation(
            "a system team has no members".to_owned(),
        ));
    }
    sqlx::query!(
        "INSERT INTO memberships (id, user_id, org_id, team_id, project_id, role)
         VALUES ($1, $2, $3, $4, $5, $6)",
        to_uuid(id.ulid()),
        to_uuid(m.user.ulid()),
        org,
        m.team.map(|t| to_uuid(t.ulid())),
        m.project.map(|p| to_uuid(p.ulid())),
        m.role.name()
    )
    .execute(&mut *conn)
    .await
    .map_err(write_error)?;
    bump_org(&mut *conn, m.org).await?;
    let what = Audited {
        action: "membership.add",
        target_kind: "membership",
        target_id: id.to_string(),
        org: Some(m.org),
        team: m.team,
    };
    record(&mut *conn, audit, what).await
}

pub(crate) async fn bump_org(conn: &mut PgConnection, org: OrgId) -> Result<(), TenancyError> {
    bump(conn, &ConfigScope::Org(org))
        .await
        .map(|_| ())
        .map_err(persistence)
}

/// What an audited write touched.
pub(crate) struct Audited<'a> {
    pub(crate) action: &'a str,
    pub(crate) target_kind: &'a str,
    pub(crate) target_id: String,
    pub(crate) org: Option<OrgId>,
    pub(crate) team: Option<TeamId>,
}

/// The tenancy error mapping of [`write_audit`].
pub(crate) async fn record(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    what: Audited<'_>,
) -> Result<(), TenancyError> {
    write_audit(conn, audit, what).await.map_err(persistence)
}

/// One statement: the `audit_log` row and its `admin_audit` outbox event (same id). Every
/// audited administrative write (tenancy, end users, billing) records through it.
pub(crate) async fn write_audit(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    what: Audited<'_>,
) -> Result<(), sqlx::Error> {
    write_audit_details(conn, audit, what, &serde_json::json!({})).await
}

/// [`write_audit`] with `details` (an object, no secrets): stored as `audit_log.details` and
/// merged into the outbox metadata.
pub(crate) async fn write_audit_details(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    what: Audited<'_>,
    details: &serde_json::Value,
) -> Result<(), sqlx::Error> {
    sqlx::query!(
        "WITH a AS (
           INSERT INTO audit_log
             (id, actor_kind, actor_id, action, target_kind, target_id, org_id, details)
           VALUES ($1, $2, $3, $4, $5, $6, $7, $9) RETURNING id)
         INSERT INTO event_outbox (event_id, kind, org_id, team_id, metadata)
         SELECT a.id, 'admin_audit', $7, $8,
                $9::jsonb || jsonb_build_object('action', $4::text, 'target_kind', $5::text,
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
        what.team.map(|t| to_uuid(t.ulid())),
        details
    )
    .execute(conn)
    .await
    .map(|_| ())
}

pub(crate) async fn commit(tx: sqlx::Transaction<'_, sqlx::Postgres>) -> Result<(), TenancyError> {
    tx.commit().await.map_err(persistence)
}

impl TenancyRepo for PgTenancyRepo {
    async fn create_org(
        &self,
        audit: &AuditEntry,
        o: &NewOrg,
        id: OrgId,
        system_team: TeamId,
        limit: &LimitContext,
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
        adjust_usage(&mut tx, UsageChange::Add(limit, audit)).await?;
        commit(tx).await
    }

    async fn create_team(
        &self,
        audit: &AuditEntry,
        t: &NewTeam,
        id: TeamId,
        limit: &LimitContext,
    ) -> Result<(), TenancyError> {
        let policy = policy_json(t.limit_policy.as_ref())?;
        let models: &[String] = t.allowed_models.as_deref().unwrap_or_default();
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let inserted = sqlx::query!(
            "INSERT INTO teams (id, org_id, name, limit_policy, allowed_models)
             SELECT $1, id, $3, $4, $5 FROM organizations WHERE id = $2 AND deleted_at IS NULL
                FOR KEY SHARE",
            to_uuid(id.ulid()),
            to_uuid(t.org.ulid()),
            t.name,
            policy,
            models
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        if inserted.rows_affected() == 0 {
            return Err(TenancyError::NotFound);
        }
        // The team's own budget account copies its policy at version 1, as a later write would.
        if let Some(own) = &t.limit_policy {
            let owner = owner_scope(LimitTarget::Team(id), to_uuid(id.ulid()));
            refresh_copies(&mut tx, owner, None, Some(own), 1).await?;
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
        adjust_usage(&mut tx, UsageChange::Add(limit, audit)).await?;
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
                FOR KEY SHARE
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
        limit: &LimitContext,
    ) -> Result<(), TenancyError> {
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        insert_user(&mut tx, audit, u, id, limit).await?;
        commit(tx).await
    }

    async fn add_membership(
        &self,
        audit: &AuditEntry,
        m: &NewMembership,
        id: MembershipId,
    ) -> Result<(), TenancyError> {
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        insert_membership(&mut tx, audit, m, id).await?;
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
                FOR KEY SHARE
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
             SELECT $1, id, $3, $4 FROM organizations WHERE id = $2 AND deleted_at IS NULL
                FOR KEY SHARE",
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
        lock_live_grant_parents(&mut tx, g).await?;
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
                owner,
                old,
                updated: Some(v),
            }) => {
                let version = u64::try_from(v).map_err(persistence)?;
                let old = stored_policy(old)?;
                let copies = match target {
                    LimitTarget::EndUser(_) => {
                        end_user_copies(&mut tx, org, old, policy, version).await?
                    }
                    _ => Copies {
                        old,
                        new: policy.cloned(),
                        version,
                    },
                };
                refresh_copies(
                    &mut tx,
                    owner_scope(target, owner),
                    copies.old.as_ref(),
                    copies.new.as_ref(),
                    copies.version,
                )
                .await?;
                // End users are not part of the configuration snapshot: their change evicts the
                // EndUser cache entry instead of bumping the organization (D16).
                match target {
                    LimitTarget::EndUser(id) => notify_end_user(&mut tx, org, id)
                        .await
                        .map_err(persistence)?,
                    _ => bump_org(&mut tx, org).await?,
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

    async fn tenant_defaults(
        &self,
        namespace: &str,
        org: Option<OrgId>,
    ) -> Result<Option<serde_json::Value>, TenancyError> {
        Ok(
            crate::settings::read_setting(&self.pool, namespace, org, None)
                .await?
                .map(|row| row.value),
        )
    }

    async fn org_bounds(&self, org: OrgId) -> Result<OrgBounds, TenancyError> {
        crate::settings::read_org_bounds(&self.pool, org).await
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

    async fn delete_team(
        &self,
        audit: &AuditEntry,
        team: TeamId,
        mode: CascadeMode,
        limits: Option<&Limits>,
    ) -> Result<CascadeEffects, TenancyError> {
        let id = to_uuid(team.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let locked = sqlx::query!(
            "SELECT org_id, is_system FROM teams WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        if locked.is_system {
            return Err(TenancyError::Validation(
                "a system team is deleted with its organization".to_owned(),
            ));
        }
        let org = org_id(locked.org_id);
        let pending = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM billing_operations
                WHERE team_id = $1 AND state IN ('reserved','dispatched','async_pending','uncertain')"#,
            id
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(persistence)?;
        blocked_by(ConflictKind::PendingOperations, pending)?;
        let keys = team_keys(&mut tx, id).await?;
        if mode == CascadeMode::Reject {
            blocked_by(ConflictKind::ActiveKeys, keys.len())?;
        }
        let mut effects = CascadeEffects::default();
        apply_key_cascade(&mut tx, &keys, KeyCascade::Revoke, &mut effects).await?;
        retire_team(&mut tx, id, &mut effects).await?;
        bump_org(&mut tx, org).await?;
        effects.bumped_orgs.insert(org);
        let what = Audited {
            action: "team.delete",
            target_kind: "team",
            target_id: team.to_string(),
            org: Some(org),
            team: Some(team),
        };
        record(&mut tx, audit, what).await?;
        release_usage(&mut tx, &[LimitCounter::Teams], limits).await?;
        commit(tx).await?;
        Ok(effects)
    }

    async fn delete_project(
        &self,
        audit: &AuditEntry,
        project: ProjectId,
    ) -> Result<CascadeEffects, TenancyError> {
        let id = to_uuid(project.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let locked = sqlx::query!(
            "SELECT org_id, team_id FROM projects WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        let org = org_id(locked.org_id);
        let live_keys = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM api_keys
                WHERE project_id = $1 AND state NOT IN ('expired','revoked') AND deleted_at IS NULL"#,
            id
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(persistence)?;
        blocked_by(ConflictKind::ActiveKeys, live_keys)?;
        sqlx::query!("DELETE FROM grants WHERE project_id = $1", id)
            .execute(&mut *tx)
            .await
            .map_err(persistence)?;
        sqlx::query!("DELETE FROM memberships WHERE project_id = $1", id)
            .execute(&mut *tx)
            .await
            .map_err(persistence)?;
        sqlx::query!(
            "UPDATE projects SET deleted_at = now(), updated_at = now() WHERE id = $1",
            id
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?;
        bump_org(&mut tx, org).await?;
        let what = Audited {
            action: "project.delete",
            target_kind: "project",
            target_id: project.to_string(),
            org: Some(org),
            team: Some(team_id(locked.team_id)),
        };
        record(&mut tx, audit, what).await?;
        commit(tx).await?;
        let mut effects = CascadeEffects::default();
        effects.bumped_orgs.insert(org);
        Ok(effects)
    }

    async fn delete_org(
        &self,
        audit: &AuditEntry,
        org: OrgId,
        limits: Option<&Limits>,
    ) -> Result<CascadeEffects, TenancyError> {
        let id = to_uuid(org.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let system = sqlx::query_scalar!(
            "SELECT is_system FROM organizations WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        if system {
            return Err(TenancyError::Validation(
                "the system organization cannot be deleted".to_owned(),
            ));
        }
        let pending = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM billing_operations
                WHERE org_id = $1 AND state IN ('reserved','dispatched','async_pending','uncertain')"#,
            id
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(persistence)?;
        blocked_by(ConflictKind::PendingOperations, pending)?;
        let teams = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM teams
                WHERE org_id = $1 AND deleted_at IS NULL AND NOT is_system"#,
            id
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(persistence)?;
        blocked_by(ConflictKind::Teams, teams)?;
        let mut effects = CascadeEffects::default();
        let system_teams = sqlx::query_scalar!(
            "SELECT id FROM teams WHERE org_id = $1 AND deleted_at IS NULL AND is_system
              ORDER BY id FOR UPDATE",
            id
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(persistence)?;
        for team in system_teams {
            let keys = team_keys(&mut tx, team).await?;
            apply_key_cascade(&mut tx, &keys, KeyCascade::Revoke, &mut effects).await?;
            retire_team(&mut tx, team, &mut effects).await?;
        }
        retire_org_resources(&mut tx, id).await?;
        bump_org(&mut tx, org).await?;
        effects.bumped_orgs.insert(org);
        let what = Audited {
            action: "organization.delete",
            target_kind: "organization",
            target_id: org.to_string(),
            org: Some(org),
            team: None,
        };
        record(&mut tx, audit, what).await?;
        release_usage(&mut tx, &[LimitCounter::Orgs], limits).await?;
        commit(tx).await?;
        Ok(effects)
    }

    async fn remove_member(
        &self,
        audit: &AuditEntry,
        membership: MembershipId,
    ) -> Result<CascadeEffects, TenancyError> {
        let id = to_uuid(membership.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let row = sqlx::query!("SELECT org_id, team_id FROM memberships WHERE id = $1", id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(persistence)?
            .ok_or(TenancyError::NotFound)?;
        // Parent before child (organization → team → keys, the cascades' lock order): a live
        // parent under `FOR KEY SHARE` waits for a cascade deleting it and then re-checks it.
        let parent = match row.team_id {
            Some(team) => {
                sqlx::query_scalar!(
                    "SELECT id FROM teams WHERE id = $1 AND deleted_at IS NULL FOR KEY SHARE",
                    team
                )
                .fetch_optional(&mut *tx)
                .await
            }
            None => sqlx::query_scalar!(
                "SELECT id FROM organizations WHERE id = $1 AND deleted_at IS NULL FOR KEY SHARE",
                row.org_id
            )
            .fetch_optional(&mut *tx)
            .await,
        }
        .map_err(persistence)?;
        if parent.is_none() {
            return Err(TenancyError::NotFound);
        }
        let removed = sqlx::query!(
            "DELETE FROM memberships WHERE id = $1 RETURNING user_id, org_id, team_id, project_id",
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        let org = org_id(removed.org_id);
        // Ruling S1: the user's live keys in the membership's scope (organization, team or
        // project) are revoked unless another of the user's memberships still covers them.
        let keys = sqlx::query!(
            "SELECT k.id, k.org_id, k.state, k.block_reasons FROM api_keys k
              WHERE k.owner_user_id = $1 AND k.org_id = $2
                AND ($3::uuid IS NULL OR k.team_id = $3)
                AND ($4::uuid IS NULL OR k.project_id = $4)
                AND k.state NOT IN ('expired','revoked') AND k.deleted_at IS NULL
                AND NOT EXISTS (
                      SELECT 1 FROM memberships m
                       WHERE m.user_id = k.owner_user_id AND m.org_id = k.org_id
                         AND (m.team_id IS NULL
                              OR (m.team_id = k.team_id
                                  AND (m.project_id IS NULL OR m.project_id = k.project_id))))
              ORDER BY k.id FOR UPDATE OF k",
            removed.user_id,
            removed.org_id,
            removed.team_id,
            removed.project_id
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(persistence)?
        .into_iter()
        .map(|k| locked_key(k.id, k.org_id, &k.state, &k.block_reasons))
        .collect::<Result<Vec<_>, _>>()?;
        let mut effects = CascadeEffects::default();
        apply_key_cascade(&mut tx, &keys, KeyCascade::Revoke, &mut effects).await?;
        bump_org(&mut tx, org).await?;
        effects.bumped_orgs.insert(org);
        let what = Audited {
            action: "membership.remove",
            target_kind: "membership",
            target_id: membership.to_string(),
            org: Some(org),
            team: removed.team_id.map(team_id),
        };
        record(&mut tx, audit, what).await?;
        commit(tx).await?;
        Ok(effects)
    }

    async fn disable_user(
        &self,
        audit: &AuditEntry,
        user: UserId,
        authorized_orgs: Option<&BTreeSet<OrgId>>,
        limits: Option<&Limits>,
    ) -> Result<Option<CascadeEffects>, TenancyError> {
        let id = to_uuid(user.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        guard_last_platform_admin(&mut tx, id).await?;
        let status = sqlx::query_scalar!(
            "SELECT status FROM users WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        if status == "disabled" {
            return Ok(None);
        }
        // The organizations the use case authorized against must still be the user's (F4): a
        // membership or key added since would otherwise escape that authorization.
        if let Some(authorized) = authorized_orgs
            && *authorized != live_user_orgs(&mut tx, id).await?
        {
            return Err(TenancyError::Forbidden);
        }
        sqlx::query!(
            "UPDATE users SET status = 'disabled', session_epoch = session_epoch + 1,
                              version = version + 1, updated_at = now()
              WHERE id = $1",
            id
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?;
        purge_user_mcp_state(&mut tx, id).await?;
        let keys = sqlx::query!(
            "SELECT id, org_id, state, block_reasons FROM api_keys
              WHERE owner_user_id = $1 AND state NOT IN ('expired','revoked') AND deleted_at IS NULL
              ORDER BY id FOR UPDATE",
            id
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(persistence)?
        .into_iter()
        .map(|k| locked_key(k.id, k.org_id, &k.state, &k.block_reasons))
        .collect::<Result<Vec<_>, _>>()?;
        let mut effects = CascadeEffects::default();
        let mut orgs =
            apply_key_cascade(&mut tx, &keys, KeyCascade::OwnerDisabled, &mut effects).await?;
        let member_orgs = sqlx::query_scalar!(
            "SELECT DISTINCT m.org_id FROM memberships m
               JOIN organizations o ON o.id = m.org_id AND o.deleted_at IS NULL
              WHERE m.user_id = $1",
            id
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(persistence)?;
        orgs.extend(member_orgs.into_iter().map(org_id));
        for org in &orgs {
            bump_org(&mut tx, *org).await?;
        }
        effects.bumped_orgs = orgs;
        let what = Audited {
            action: "user.disable",
            target_kind: "user",
            target_id: user.to_string(),
            org: None,
            team: None,
        };
        record(&mut tx, audit, what).await?;
        if status == "active" {
            let counters = user_counters(&mut tx, id).await?;
            release_usage(&mut tx, &counters, limits).await?;
        }
        commit(tx).await?;
        Ok(Some(effects))
    }

    async fn delete_model_group(
        &self,
        audit: &AuditEntry,
        group: ModelGroupId,
    ) -> Result<CascadeEffects, TenancyError> {
        let id = to_uuid(group.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let owner = sqlx::query_scalar!(
            "SELECT owner_org FROM model_groups WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?
        .map(org_id);
        if owner.is_none() {
            let grants = sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM grants WHERE model_group_id = $1"#,
                id
            )
            .fetch_one(&mut *tx)
            .await
            .map_err(persistence)?;
            blocked_by(ConflictKind::Grants, grants)?;
        } else {
            sqlx::query!("DELETE FROM grants WHERE model_group_id = $1", id)
                .execute(&mut *tx)
                .await
                .map_err(persistence)?;
        }
        let deployment_owners = sqlx::query_scalar!(
            "UPDATE deployments SET deleted_at = now(), updated_at = now(), credential_id = NULL
              WHERE model_group_id = $1 AND deleted_at IS NULL
             RETURNING owner_org",
            id
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(persistence)?;
        sqlx::query!(
            "UPDATE model_groups SET deleted_at = now(), updated_at = now() WHERE id = $1",
            id
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?;
        let orgs: BTreeSet<OrgId> = owner
            .into_iter()
            .chain(deployment_owners.into_iter().flatten().map(org_id))
            .collect();
        let mut effects = CascadeEffects::default();
        bump_owner(&mut tx, owner, &orgs).await?;
        effects.bumped_orgs = orgs;
        let what = Audited {
            action: "model_group.delete",
            target_kind: "model_group",
            target_id: group.to_string(),
            org: owner,
            team: None,
        };
        record(&mut tx, audit, what).await?;
        commit(tx).await?;
        Ok(effects)
    }

    async fn delete_credential(
        &self,
        audit: &AuditEntry,
        credential: CredentialId,
    ) -> Result<CascadeEffects, TenancyError> {
        let id = to_uuid(credential.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let owner = sqlx::query_scalar!(
            "SELECT owner_org FROM credentials WHERE id = $1 FOR UPDATE",
            id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?
        .map(org_id);
        let users = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM deployments WHERE credential_id = $1"#,
            id
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(persistence)?;
        blocked_by(ConflictKind::Deployments, users)?;
        sqlx::query!("DELETE FROM credentials WHERE id = $1", id)
            .execute(&mut *tx)
            .await
            .map_err(persistence)?;
        let orgs: BTreeSet<OrgId> = owner.into_iter().collect();
        let mut effects = CascadeEffects::default();
        bump_owner(&mut tx, owner, &orgs).await?;
        effects.bumped_orgs = orgs;
        let what = Audited {
            action: "credential.delete",
            target_kind: "credential",
            target_id: credential.to_string(),
            org: owner,
            team: None,
        };
        record(&mut tx, audit, what).await?;
        commit(tx).await?;
        Ok(effects)
    }

    async fn user_orgs(&self, user: UserId) -> Result<BTreeSet<OrgId>, TenancyError> {
        let id = to_uuid(user.ulid());
        let mut conn = self.pool.acquire().await.map_err(persistence)?;
        sqlx::query_scalar!(
            "SELECT id FROM users WHERE id = $1 AND deleted_at IS NULL",
            id
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        live_user_orgs(&mut conn, id).await
    }

    async fn credential_owner(&self, id: CredentialId) -> Result<Option<OrgId>, TenancyError> {
        sqlx::query_scalar!(
            "SELECT owner_org FROM credentials WHERE id = $1",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .map(|owner| owner.map(org_id))
        .ok_or(TenancyError::NotFound)
    }
}

/// Releases `counters` in the entity transaction of a deletion or deactivation.
pub(crate) async fn release_usage(
    conn: &mut PgConnection,
    counters: &[LimitCounter],
    limits: Option<&Limits>,
) -> Result<(), TenancyError> {
    adjust_usage(conn, UsageChange::Release { counters, limits }).await
}

/// The counters an active user holds: `users`, and `idp_users` with a controlled-channel
/// identity link (the recount rules of `reconcile_usage`).
pub(crate) async fn user_counters(
    conn: &mut PgConnection,
    user: Uuid,
) -> Result<Vec<LimitCounter>, TenancyError> {
    let controlled = sqlx::query_scalar!(
        r#"SELECT EXISTS (SELECT 1 FROM user_identities
                           WHERE user_id = $1
                             AND channel IN ('saml','org_idp','scim','jwt','custom_sso')) AS "controlled!""#,
        user
    )
    .fetch_one(conn)
    .await
    .map_err(persistence)?;
    Ok(if controlled {
        vec![LimitCounter::Users, LimitCounter::IdpUsers]
    } else {
        vec![LimitCounter::Users]
    })
}

/// The live organizations where `user` holds a membership or owns a live key.
pub(crate) async fn live_user_orgs(
    conn: &mut PgConnection,
    user: Uuid,
) -> Result<BTreeSet<OrgId>, TenancyError> {
    let orgs = sqlx::query_scalar!(
        "SELECT o.id FROM organizations o
           JOIN (SELECT org_id FROM memberships WHERE user_id = $1
                 UNION
                 SELECT org_id FROM api_keys
                  WHERE owner_user_id = $1 AND state NOT IN ('expired','revoked')
                    AND deleted_at IS NULL) x ON x.org_id = o.id
          WHERE o.deleted_at IS NULL",
        user
    )
    .fetch_all(conn)
    .await
    .map_err(persistence)?;
    Ok(orgs.into_iter().map(org_id).collect())
}

/// Inserts a user, audits it and counts it against the license (one statement group in the
/// caller's transaction).
pub(crate) async fn insert_user(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    u: &NewUser,
    id: UserId,
    limit: &LimitContext,
) -> Result<(), TenancyError> {
    sqlx::query!(
        "INSERT INTO users (id, email, platform_role) VALUES ($1, $2, $3)",
        to_uuid(id.ulid()),
        u.email,
        u.platform_role.map(|r| r.name())
    )
    .execute(&mut *conn)
    .await
    .map_err(write_error)?;
    let what = Audited {
        action: "user.create",
        target_kind: "user",
        target_id: id.to_string(),
        org: None,
        team: None,
    };
    record(&mut *conn, audit, what).await?;
    adjust_usage(&mut *conn, UsageChange::Add(limit, audit)).await
}

/// `CascadeConflict(LastPlatformAdmin)` when `user` is the only active platform administrator.
/// An active administrator locks the whole set of them first (in id order), so two of them
/// cannot disable or demote each other at once.
pub(crate) async fn guard_last_platform_admin(
    conn: &mut PgConnection,
    user: Uuid,
) -> Result<(), TenancyError> {
    let is_admin = sqlx::query_scalar!(
        r#"SELECT (COALESCE(platform_role = 'platform_admin', false) AND status = 'active') AS "admin!"
             FROM users WHERE id = $1 AND deleted_at IS NULL"#,
        user
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(persistence)?;
    if is_admin != Some(true) {
        return Ok(());
    }
    let admins = sqlx::query_scalar!(
        "SELECT id FROM users
          WHERE platform_role = 'platform_admin' AND status = 'active' AND deleted_at IS NULL
          ORDER BY id FOR UPDATE"
    )
    .fetch_all(&mut *conn)
    .await
    .map_err(persistence)?;
    blocked_by(
        ConflictKind::LastPlatformAdmin,
        usize::from(admins.iter().all(|admin| *admin == user)),
    )
}

/// Lifts the `owner_disabled` block of the user's keys by the domain transition: a key that is
/// blocked for another reason stays blocked. Returns the organizations of the changed keys.
pub(crate) async fn clear_owner_disabled(
    conn: &mut PgConnection,
    user: Uuid,
) -> Result<BTreeSet<OrgId>, TenancyError> {
    let keys = sqlx::query!(
        "SELECT id, org_id, state, block_reasons FROM api_keys
          WHERE owner_user_id = $1 AND 'owner_disabled' = ANY(block_reasons) AND deleted_at IS NULL
          ORDER BY id FOR UPDATE",
        user
    )
    .fetch_all(&mut *conn)
    .await
    .map_err(persistence)?;
    let mut ids = Vec::new();
    let mut states = Vec::new();
    let mut reasons = Vec::new();
    let mut orgs = BTreeSet::new();
    for key in keys {
        let from = key_state(&key.state, &key.block_reasons)?;
        let to = transition(&from, &ApiKeyEvent::Unblock(BlockReason::OwnerDisabled))
            .map_err(persistence)?;
        let (status, block) = to.to_parts();
        ids.push(key.id);
        states.push(status.name().to_owned());
        reasons.push(
            block
                .iter()
                .map(BlockReason::name)
                .collect::<Vec<_>>()
                .join(","),
        );
        orgs.insert(org_id(key.org_id));
    }
    if !ids.is_empty() {
        sqlx::query!(
            "UPDATE api_keys k
                SET state = u.state, block_reasons = string_to_array(u.reasons, ','),
                    version = k.version + 1, updated_at = now()
               FROM unnest($1::uuid[], $2::text[], $3::text[]) AS u(id, state, reasons)
              WHERE k.id = u.id",
            &ids,
            &states,
            &reasons
        )
        .execute(&mut *conn)
        .await
        .map_err(persistence)?;
    }
    Ok(orgs)
}

/// `CascadeConflict` when `count` dependents of `kind` block a deletion.
pub(crate) fn blocked_by<N>(kind: ConflictKind, count: N) -> Result<(), TenancyError>
where
    u64: TryFrom<N>,
    <u64 as TryFrom<N>>::Error: std::fmt::Display,
{
    match u64::try_from(count).map_err(persistence)? {
        0 => Ok(()),
        count => Err(TenancyError::CascadeConflict { kind, count }),
    }
}

/// Bumps the revision of a deleted resource's owner scope (`None` = global) and of every
/// organization in `orgs`.
pub(crate) async fn bump_owner(
    conn: &mut PgConnection,
    owner: Option<OrgId>,
    orgs: &BTreeSet<OrgId>,
) -> Result<(), TenancyError> {
    if owner.is_none() {
        bump(conn, &ConfigScope::Global)
            .await
            .map_err(persistence)?;
    }
    for org in orgs {
        bump_org(conn, *org).await?;
    }
    Ok(())
}

/// A live key a cascade holds `FOR UPDATE`.
pub(crate) struct LockedKey {
    id: Uuid,
    org: Uuid,
    state: ApiKeyState,
}

pub(crate) fn locked_key(
    id: Uuid,
    org: Uuid,
    state: &str,
    reasons: &[String],
) -> Result<LockedKey, TenancyError> {
    let state = key_state(state, reasons)?;
    Ok(LockedKey { id, org, state })
}

/// The `ApiKeyState` of a key row's `state` and `block_reasons` columns.
pub(crate) fn key_state(state: &str, reasons: &[String]) -> Result<ApiKeyState, TenancyError> {
    let status = ApiKeyStatus::from_str(state).map_err(persistence)?;
    let reasons = reasons
        .iter()
        .map(|r| BlockReason::from_str(r))
        .collect::<Result<Vec<_>, _>>()
        .map_err(persistence)?;
    ApiKeyState::from_parts(status, reasons).map_err(persistence)
}

/// The live keys of a team, locked in id order.
async fn team_keys(conn: &mut PgConnection, team: Uuid) -> Result<Vec<LockedKey>, TenancyError> {
    sqlx::query!(
        "SELECT id, org_id, state, block_reasons FROM api_keys
          WHERE team_id = $1 AND state NOT IN ('expired','revoked') AND deleted_at IS NULL
          ORDER BY id FOR UPDATE",
        team
    )
    .fetch_all(conn)
    .await
    .map_err(persistence)?
    .into_iter()
    .map(|k| locked_key(k.id, k.org_id, &k.state, &k.block_reasons))
    .collect()
}

/// Moves every key by the domain transition of `cascade`, counts the outcomes into `effects`
/// and writes the changed keys in one statement; returns the organizations of the changed keys.
/// A cascade ends a key in `revoked` or `blocked`.
pub(crate) async fn apply_key_cascade(
    conn: &mut PgConnection,
    keys: &[LockedKey],
    cascade: KeyCascade,
    effects: &mut CascadeEffects,
) -> Result<BTreeSet<OrgId>, TenancyError> {
    let mut ids = Vec::new();
    let mut states = Vec::new();
    let mut reasons = Vec::new();
    let mut orgs = BTreeSet::new();
    for key in keys {
        let to = transition(&key.state, &cascade.event(&key.state)).map_err(persistence)?;
        if to == key.state {
            continue;
        }
        match (&key.state, &to) {
            (ApiKeyState::PendingClaim, _) => effects.revoked_pending += 1,
            (_, ApiKeyState::Blocked(_)) => effects.blocked_keys += 1,
            _ => effects.revoked_keys += 1,
        }
        let (status, block) = to.to_parts();
        ids.push(key.id);
        states.push(status.name().to_owned());
        reasons.push(
            block
                .iter()
                .map(BlockReason::name)
                .collect::<Vec<_>>()
                .join(","),
        );
        orgs.insert(org_id(key.org));
    }
    if !ids.is_empty() {
        sqlx::query!(
            "UPDATE api_keys k
                SET state = u.state, block_reasons = string_to_array(u.reasons, ','),
                    version = k.version + 1, updated_at = now()
               FROM unnest($1::uuid[], $2::text[], $3::text[]) AS u(id, state, reasons)
              WHERE k.id = u.id",
            &ids,
            &states,
            &reasons
        )
        .execute(conn)
        .await
        .map_err(persistence)?;
    }
    Ok(orgs)
}

/// The rest of a team's deletion once its keys are handled (the caller holds the team row):
/// its ServiceAccounts are disabled, the grants to it or its projects and its memberships
/// deleted (F3), its projects and then the team soft-deleted.
async fn retire_team(
    conn: &mut PgConnection,
    team: Uuid,
    effects: &mut CascadeEffects,
) -> Result<(), TenancyError> {
    effects.disabled_service_accounts += sqlx::query!(
        "UPDATE service_accounts SET status = 'disabled', version = version + 1, updated_at = now()
          WHERE team_id = $1 AND status = 'active' AND deleted_at IS NULL",
        team
    )
    .execute(&mut *conn)
    .await
    .map_err(persistence)?
    .rows_affected();
    sqlx::query!(
        "DELETE FROM grants
          WHERE team_id = $1 OR project_id IN (SELECT id FROM projects WHERE team_id = $1)",
        team
    )
    .execute(&mut *conn)
    .await
    .map_err(persistence)?;
    sqlx::query!("DELETE FROM memberships WHERE team_id = $1", team)
        .execute(&mut *conn)
        .await
        .map_err(persistence)?;
    sqlx::query!(
        "UPDATE projects SET deleted_at = now(), updated_at = now()
          WHERE team_id = $1 AND deleted_at IS NULL",
        team
    )
    .execute(&mut *conn)
    .await
    .map_err(persistence)?;
    sqlx::query!(
        "UPDATE teams SET deleted_at = now(), updated_at = now() WHERE id = $1",
        team
    )
    .execute(&mut *conn)
    .await
    .map_err(persistence)?;
    let retired = crate::resources::retire_team_resources(&mut *conn, team)
        .await
        .map_err(persistence)?;
    tracing::info!(event = "team_resources_retired", %team, resources = retired);
    sqlx::query!(
        "INSERT INTO deferred_effects (kind, team_id) VALUES ('dek_crypto_shred', $1)
         ON CONFLICT DO NOTHING",
        team
    )
    .execute(conn)
    .await
    .map_err(persistence)?;
    Ok(())
}

/// The rest of an organization's deletion once its teams are gone (the caller holds the
/// organization row; refused while provider copies sit on its deployments, see
/// [`refuse_bound_deployments`]): its private model groups (locked first) and every deployment
/// it owns or that sits in them are soft-deleted, every grant to it, its teams or projects or of
/// its groups and its memberships are deleted, its data key is deleted (crypto-shred of the
/// per-user MCP credentials sealed under it), the deferred shred of its own credentials is
/// recorded (done by the `dek_crypto_shred` job once its teams are shredded), and the
/// organization is soft-deleted.
/// Ledger and audit rows stay. Its sandbox profiles go with their tools, grants and price entries.
async fn retire_org_resources(conn: &mut PgConnection, org: Uuid) -> Result<(), TenancyError> {
    sqlx::query_scalar!(
        "SELECT id FROM model_groups WHERE owner_org = $1 AND deleted_at IS NULL
          ORDER BY id FOR UPDATE",
        org
    )
    .fetch_all(&mut *conn)
    .await
    .map_err(persistence)?;
    refuse_bound_deployments(&mut *conn, org).await?;
    sqlx::query!(
        "DELETE FROM grants
          WHERE org_id = $1
             OR team_id IN (SELECT id FROM teams WHERE org_id = $1)
             OR project_id IN (SELECT id FROM projects WHERE org_id = $1)
             OR model_group_id IN (SELECT id FROM model_groups WHERE owner_org = $1)",
        org
    )
    .execute(&mut *conn)
    .await
    .map_err(persistence)?;
    sqlx::query!(
        "UPDATE deployments SET deleted_at = now(), updated_at = now()
          WHERE deleted_at IS NULL
            AND (owner_org = $1
                 OR model_group_id IN (SELECT id FROM model_groups WHERE owner_org = $1))",
        org
    )
    .execute(&mut *conn)
    .await
    .map_err(persistence)?;
    sqlx::query!(
        "UPDATE model_groups SET deleted_at = now(), updated_at = now()
          WHERE owner_org = $1 AND deleted_at IS NULL",
        org
    )
    .execute(&mut *conn)
    .await
    .map_err(persistence)?;
    retire_org_agents(&mut *conn, org).await?;
    sqlx::query!(
        "UPDATE search_tools SET deleted_at = now(), updated_at = now(), version = version + 1
          WHERE owner_org = $1 AND deleted_at IS NULL",
        org
    )
    .execute(&mut *conn)
    .await
    .map_err(persistence)?;
    crate::sandbox_profiles::retire_org_sandbox(&mut *conn, org)
        .await
        .map_err(persistence)?;
    sqlx::query!("DELETE FROM memberships WHERE org_id = $1", org)
        .execute(&mut *conn)
        .await
        .map_err(persistence)?;
    purge_org_mcp_state(&mut *conn, org).await?;
    sqlx::query!("DELETE FROM org_deks WHERE org_id = $1", org)
        .execute(&mut *conn)
        .await
        .map_err(persistence)?;
    sqlx::query!(
        "INSERT INTO deferred_effects (kind, org_id) VALUES ('org_credential_shred', $1)
         ON CONFLICT DO NOTHING",
        org
    )
    .execute(&mut *conn)
    .await
    .map_err(persistence)?;
    sqlx::query!(
        "UPDATE organizations SET deleted_at = now(), updated_at = now() WHERE id = $1",
        org
    )
    .execute(conn)
    .await
    .map_err(persistence)?;
    Ok(())
}

/// Refuses an organization's deletion while provider copies of managed resources sit on the
/// deployments it would soft-delete (user ruling 79): bindings that are `creating`, `active` or
/// `deleting` on a resource that is not `deleted`, and `pending` lost copies (ruling 80, counted
/// under the same rule). Once the deployments are gone the compensation could no longer reach
/// those copies. The deployments are locked `FOR UPDATE` first (after the
/// model groups, the global lock order): a binding write holds `KEY SHARE` on its deployment, so
/// one in flight is committed (and counted) before the count, and a later one waits for this
/// transaction.
async fn refuse_bound_deployments(conn: &mut PgConnection, org: Uuid) -> Result<(), TenancyError> {
    sqlx::query_scalar!(
        "SELECT id FROM deployments
          WHERE deleted_at IS NULL
            AND (owner_org = $1
                 OR model_group_id IN (SELECT id FROM model_groups WHERE owner_org = $1))
          ORDER BY id FOR UPDATE",
        org
    )
    .fetch_all(&mut *conn)
    .await
    .map_err(persistence)?;
    let bound = sqlx::query!(
        r#"SELECT count(*) AS "count!",
                  coalesce(array_agg(DISTINCT copies.kind ORDER BY copies.kind), '{}') AS "kinds!"
             FROM (SELECT r.kind
                     FROM managed_resource_bindings b
                     JOIN managed_resources r ON r.id = b.resource_id
                     JOIN deployments d ON d.id = b.deployment_id
                    WHERE d.deleted_at IS NULL
                      AND (d.owner_org = $1
                           OR d.model_group_id IN (SELECT id FROM model_groups WHERE owner_org = $1))
                      AND b.state IN ('creating','active','deleting')
                      AND r.state <> 'deleted'
                   UNION ALL
                   SELECT c.kind
                     FROM lost_provider_copies c
                     JOIN deployments d ON d.id = c.deployment_id
                    WHERE d.deleted_at IS NULL
                      AND (d.owner_org = $1
                           OR d.model_group_id IN (SELECT id FROM model_groups WHERE owner_org = $1))
                      AND c.state = 'pending') copies"#,
        org
    )
    .fetch_one(&mut *conn)
    .await
    .map_err(persistence)?;
    match u64::try_from(bound.count).map_err(persistence)? {
        0 => Ok(()),
        count => Err(TenancyError::ResourceBindings {
            count,
            kinds: bound.kinds,
        }),
    }
}

/// The private agents of an organization: their grants and access group memberships are removed,
/// their identities stop authenticating, and the agents are retired and soft-deleted.
async fn retire_org_agents(conn: &mut PgConnection, org: Uuid) -> Result<(), TenancyError> {
    sqlx::query!(
        "DELETE FROM grants WHERE agent_id IN (SELECT id FROM agents WHERE owner_org = $1)",
        org
    )
    .execute(&mut *conn)
    .await
    .map_err(persistence)?;
    sqlx::query!(
        "DELETE FROM access_group_members
          WHERE agent_id IN (SELECT id FROM agents WHERE owner_org = $1)",
        org
    )
    .execute(&mut *conn)
    .await
    .map_err(persistence)?;
    sqlx::query!(
        "UPDATE agent_identities SET active = false, revision = revision + 1
          WHERE agent_id IN (SELECT id FROM agents WHERE owner_org = $1)",
        org
    )
    .execute(&mut *conn)
    .await
    .map_err(persistence)?;
    sqlx::query!(
        "INSERT INTO retired_agents (original_agent_id)
         SELECT id FROM agents WHERE owner_org = $1 AND deleted_at IS NULL
         ON CONFLICT DO NOTHING",
        org
    )
    .execute(&mut *conn)
    .await
    .map_err(persistence)?;
    sqlx::query!(
        "UPDATE agents SET deleted_at = now(), updated_at = now(), enabled = false,
                version = version + 1
          WHERE owner_org = $1 AND deleted_at IS NULL",
        org
    )
    .execute(conn)
    .await
    .map_err(persistence)?;
    Ok(())
}

/// The per-user MCP state of an organization: the variables, the login assertions and the
/// upstream credentials its users stored. They are sealed under the organization key, which the
/// deletion destroys, and are removed here as well so no unreadable row stays behind.
async fn purge_org_mcp_state(conn: &mut PgConnection, org: Uuid) -> Result<(), TenancyError> {
    sqlx::query!("DELETE FROM mcp_user_variables WHERE org_id = $1", org)
        .execute(&mut *conn)
        .await
        .map_err(persistence)?;
    sqlx::query!("DELETE FROM mcp_sso_assertions WHERE org_id = $1", org)
        .execute(&mut *conn)
        .await
        .map_err(persistence)?;
    sqlx::query!("DELETE FROM mcp_user_credentials WHERE org_id = $1", org)
        .execute(conn)
        .await
        .map_err(persistence)?;
    Ok(())
}

/// The per-user MCP state of one user in every organization: a disabled user keeps no stored
/// upstream secret and no authorization server grant (CLI, MCP clients), so a refresh token the
/// user holds stops working in the same transaction that disables the user.
pub(crate) async fn purge_user_mcp_state(
    conn: &mut PgConnection,
    user: Uuid,
) -> Result<(), TenancyError> {
    sqlx::query!("DELETE FROM mcp_user_variables WHERE user_id = $1", user)
        .execute(&mut *conn)
        .await
        .map_err(persistence)?;
    sqlx::query!("DELETE FROM mcp_sso_assertions WHERE user_id = $1", user)
        .execute(&mut *conn)
        .await
        .map_err(persistence)?;
    sqlx::query!("DELETE FROM mcp_user_credentials WHERE user_id = $1", user)
        .execute(&mut *conn)
        .await
        .map_err(persistence)?;
    sqlx::query!(
        "UPDATE oauth_grants SET revoked_at = now() WHERE user_id = $1 AND revoked_at IS NULL",
        user
    )
    .execute(conn)
    .await
    .map_err(persistence)?;
    Ok(())
}

/// Grant parents must be live (C2): `FOR KEY SHARE` on the grantee's row (a project's team,
/// whose lock a team cascade holds) and then on the model group waits for a cascade deleting
/// either and then re-checks it. The order follows the global lock order of the cascades
/// (organization → team → project → model group → keys), so a grant never deadlocks with them.
pub(crate) async fn lock_live_grantee(
    conn: &mut PgConnection,
    grantee: Grantee,
) -> Result<bool, TenancyError> {
    match grantee {
        Grantee::Org(o) => {
            sqlx::query_scalar!(
                "SELECT id FROM organizations WHERE id = $1 AND deleted_at IS NULL FOR KEY SHARE",
                to_uuid(o.ulid())
            )
            .fetch_optional(&mut *conn)
            .await
        }
        Grantee::Team(t) => {
            sqlx::query_scalar!(
                "SELECT id FROM teams WHERE id = $1 AND deleted_at IS NULL FOR KEY SHARE",
                to_uuid(t.ulid())
            )
            .fetch_optional(&mut *conn)
            .await
        }
        Grantee::Project(p) => {
            sqlx::query_scalar!(
                "SELECT p.id FROM projects p JOIN teams t ON t.id = p.team_id
              WHERE p.id = $1 AND p.deleted_at IS NULL AND t.deleted_at IS NULL
                FOR KEY SHARE OF t",
                to_uuid(p.ulid())
            )
            .fetch_optional(&mut *conn)
            .await
        }
    }
    .map(|row| row.is_some())
    .map_err(persistence)
}

async fn lock_live_grant_parents(
    conn: &mut PgConnection,
    g: &NewGrant,
) -> Result<(), TenancyError> {
    let grantee = lock_live_grantee(&mut *conn, g.grantee)
        .await?
        .then_some(());
    let group = sqlx::query_scalar!(
        "SELECT id FROM model_groups WHERE id = $1 AND deleted_at IS NULL FOR KEY SHARE",
        to_uuid(g.model_group.ulid())
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(persistence)?;
    match (group, grantee) {
        (Some(_), Some(_)) => Ok(()),
        _ => Err(TenancyError::NotFound),
    }
}

pub(crate) fn role(name: &str) -> Result<Role, TenancyError> {
    Role::from_str(name).map_err(persistence)
}

pub(crate) fn grantee_columns(g: Grantee) -> (Option<Uuid>, Option<Uuid>, Option<Uuid>) {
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
pub(crate) fn stored_policy(
    json: Option<serde_json::Value>,
) -> Result<Option<LimitPolicy>, TenancyError> {
    json.map(serde_json::from_value)
        .transpose()
        .map_err(persistence)
}

/// The budget-account owner scope of a limit target whose rows name `owner` as the account owner
/// (`Cas::owner`: the entity's id; a key's lineage root, E-FR-1 ②).
fn owner_scope(t: LimitTarget, owner: Uuid) -> LimitScope {
    let kind = match t {
        LimitTarget::Org(_) => ScopeKind::Org,
        LimitTarget::Team(_) => ScopeKind::Team,
        LimitTarget::Project(_) => ScopeKind::Project,
        LimitTarget::Key(_) => ScopeKind::Key,
        LimitTarget::Membership(_) => ScopeKind::Membership,
        LimitTarget::Tag(_) => ScopeKind::Tag,
        LimitTarget::EndUser(_) => ScopeKind::EndUser,
    };
    LimitScope::owner(kind, from_uuid(owner).to_string())
}

/// The policies and version a limit write refreshes the budget-account copies with.
struct Copies {
    old: Option<LimitPolicy>,
    new: Option<LimitPolicy>,
    version: u64,
}

/// An end user is held to its own policy, else its organization's default (D15-a): the copies
/// follow the effective policies before and after the write, under the combined end-user and
/// organization version. The organization row is read without a lock; a concurrent change of
/// its default carries a higher combined version, which admission adopts (D5).
async fn end_user_copies(
    conn: &mut PgConnection,
    org: OrgId,
    old: Option<LimitPolicy>,
    new: Option<&LimitPolicy>,
    end_user_version: u64,
) -> Result<Copies, TenancyError> {
    let o = sqlx::query!(
        "SELECT version, end_user_default_policy FROM organizations WHERE id = $1",
        to_uuid(org.ulid())
    )
    .fetch_one(&mut *conn)
    .await
    .map_err(persistence)?;
    let default = stored_policy(o.end_user_default_policy)?;
    let org_version = u64::try_from(o.version).map_err(persistence)?;
    Ok(Copies {
        old: end_user::effective_policy(old.as_ref(), default.as_ref()).cloned(),
        new: end_user::effective_policy(new, default.as_ref()).cloned(),
        version: end_user::policy_version(end_user_version, org_version),
    })
}

/// Writes the new limit copies (D5) into the entity's current-period accounts: the owner
/// budget and every per-resource budget of the old or the new policy (a dropped resource
/// gets no limit).
async fn refresh_copies(
    conn: &mut PgConnection,
    owner: LimitScope,
    old: Option<&LimitPolicy>,
    new: Option<&LimitPolicy>,
    version: u64,
) -> Result<(), TenancyError> {
    let resources: BTreeSet<&ResourceRef> = old
        .into_iter()
        .chain(new)
        .flat_map(|p| p.resource_budgets.keys())
        .collect();
    let scopes: Vec<(LimitScope, Option<Budget>)> =
        std::iter::once((owner.clone(), new.and_then(|p| p.budget)))
            .chain(resources.into_iter().map(|resource| {
                let budget = new.and_then(|p| p.resource_budgets.get(resource)).copied();
                (owner.clone().with_resource(*resource), budget)
            }))
            .collect();
    let copies: Vec<LimitCopy<'_>> = scopes
        .iter()
        .map(|(scope, budget)| LimitCopy {
            scope,
            budget: *budget,
        })
        .collect();
    // One statement over the owner and every resource account, locked in id order (E-FR-1 ①).
    refresh_limit_copies(conn, &copies, version)
        .await
        .map_err(persistence)?;
    Ok(())
}

/// The CAS outcome of a live entity: its organization and, when the version matched, the new
/// version.
struct Cas {
    org: OrgId,
    /// The owner id of the entity's budget accounts: the entity itself, or a key's lineage root.
    owner: Uuid,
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
                    owner: r.owner,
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
               SELECT cur.id AS "org!", cur.id AS "owner!", cur.limit_policy AS old, (SELECT version FROM upd) AS updated FROM cur"#,
            id
        ),
        LimitTarget::Team(id) => cas!(
            r#"WITH cur AS (SELECT id, org_id, version,
                           COALESCE(limit_policy, (SELECT p.policy FROM limit_policy_templates p
                                                    WHERE p.id = teams.limit_template_id AND p.deleted_at IS NULL)) AS limit_policy
                      FROM teams WHERE id = $1 AND deleted_at IS NULL FOR UPDATE),
                    upd AS (UPDATE teams e SET limit_policy = $2, limit_template_id = NULL, version = e.version + 1,
                                   updated_at = now()
                              FROM cur WHERE e.id = cur.id AND cur.version = $3
                            RETURNING e.version)
               SELECT cur.org_id AS "org!", cur.id AS "owner!", cur.limit_policy AS old, (SELECT version FROM upd) AS updated FROM cur"#,
            id
        ),
        LimitTarget::Project(id) => cas!(
            r#"WITH cur AS (SELECT id, org_id, version, limit_policy FROM projects
                             WHERE id = $1 AND deleted_at IS NULL FOR UPDATE),
                    upd AS (UPDATE projects e SET limit_policy = $2, version = e.version + 1,
                                   updated_at = now()
                              FROM cur WHERE e.id = cur.id AND cur.version = $3
                            RETURNING e.version)
               SELECT cur.org_id AS "org!", cur.id AS "owner!", cur.limit_policy AS old, (SELECT version FROM upd) AS updated FROM cur"#,
            id
        ),
        // A key's limit is its lineage's (E-FR-2): the write goes to the lineage root row under
        // `FOR UPDATE` (writes through any key of one lineage serialize) and bumps its
        // `limit_version`, which state changes never touch; `expected` is that version.
        LimitTarget::Key(id) => cas!(
            r#"WITH cur AS (SELECT r.id, r.org_id, r.limit_version,
                           COALESCE(r.limit_policy, (SELECT p.policy FROM limit_policy_templates p
                                                      WHERE p.id = r.limit_template_id AND p.deleted_at IS NULL)) AS limit_policy
                              FROM api_keys k JOIN api_keys r ON r.id = k.lineage_root_id
                             WHERE k.id = $1 AND k.deleted_at IS NULL FOR UPDATE OF r),
                    upd AS (UPDATE api_keys e SET limit_policy = $2, limit_template_id = NULL,
                                   limit_version = e.limit_version + 1, updated_at = now()
                              FROM cur WHERE e.id = cur.id AND cur.limit_version = $3
                            RETURNING e.limit_version)
               SELECT cur.org_id AS "org!", cur.id AS "owner!", cur.limit_policy AS old, (SELECT limit_version FROM upd) AS updated FROM cur"#,
            id
        ),
        LimitTarget::Membership(id) => cas!(
            r#"WITH cur AS (SELECT id, org_id, version, limit_policy FROM memberships WHERE id = $1 FOR UPDATE),
                    upd AS (UPDATE memberships e SET limit_policy = $2, version = e.version + 1,
                                   updated_at = now()
                              FROM cur WHERE e.id = cur.id AND cur.version = $3
                            RETURNING e.version)
               SELECT cur.org_id AS "org!", cur.id AS "owner!", cur.limit_policy AS old, (SELECT version FROM upd) AS updated FROM cur"#,
            id
        ),
        LimitTarget::Tag(id) => cas!(
            r#"WITH cur AS (SELECT id, org_id, version, limit_policy FROM tags
                             WHERE id = $1 AND deleted_at IS NULL FOR UPDATE),
                    upd AS (UPDATE tags e SET limit_policy = $2, version = e.version + 1,
                                   updated_at = now()
                              FROM cur WHERE e.id = cur.id AND cur.version = $3
                            RETURNING e.version)
               SELECT cur.org_id AS "org!", cur.id AS "owner!", cur.limit_policy AS old, (SELECT version FROM upd) AS updated FROM cur"#,
            id
        ),
        LimitTarget::EndUser(id) => cas!(
            r#"WITH cur AS (SELECT id, org_id, version,
                           COALESCE(limit_policy, (SELECT p.policy FROM limit_policy_templates p
                                                    WHERE p.id = end_users.limit_template_id AND p.deleted_at IS NULL)) AS limit_policy
                      FROM end_users WHERE id = $1 FOR UPDATE),
                    upd AS (UPDATE end_users e SET limit_policy = $2, limit_template_id = NULL, version = e.version + 1
                              FROM cur WHERE e.id = cur.id AND cur.version = $3
                            RETURNING e.version)
               SELECT cur.org_id AS "org!", cur.id AS "owner!", cur.limit_policy AS old, (SELECT version FROM upd) AS updated FROM cur"#,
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
            provider_scope: None,
            owner_reach: None,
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
