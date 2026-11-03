//! Local credentials and session subjects (design §8.21.10, D13; plan Task 18). Reads go through
//! the auth pool: a session subject is read on every cookie-authenticated request. Password
//! writes go through the admin pool in one transaction with their audit row.

use std::str::FromStr;

use litellm_domain::authz::{Role, RoleGrant, RoleScope};
use litellm_domain::identity::login::UserStatus;
use litellm_domain::ids::{OrgId, ProjectId, TeamId, UserId};
use litellm_ports::identity::{IdentityRepoError, LocalCredential, LoginRepo, SessionSubject};
use litellm_ports::tenancy::AuditEntry;
use sqlx::PgPool;

use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit};

/// [`LoginRepo`] over PostgreSQL.
#[derive(Debug, Clone)]
pub struct PgLoginRepo {
    auth: PgPool,
    admin: PgPool,
}

impl PgLoginRepo {
    pub fn new(pools: &PgPools) -> PgLoginRepo {
        PgLoginRepo {
            auth: pools.auth().clone(),
            admin: pools.admin().clone(),
        }
    }
}

fn persistence(e: impl std::fmt::Display) -> IdentityRepoError {
    IdentityRepoError::Persistence(e.to_string())
}

fn status(name: &str) -> Result<UserStatus, IdentityRepoError> {
    UserStatus::from_str(name).map_err(persistence)
}

fn epoch(raw: i64) -> Result<u64, IdentityRepoError> {
    u64::try_from(raw).map_err(|_| persistence(format!("negative session_epoch {raw}")))
}

impl LoginRepo for PgLoginRepo {
    async fn password_hash(&self, user: UserId) -> Result<Option<String>, IdentityRepoError> {
        let row = sqlx::query_scalar!(
            "SELECT password_hash FROM users WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(user.ulid())
        )
        .fetch_optional(&self.auth)
        .await
        .map_err(persistence)?;
        Ok(row.flatten())
    }

    async fn local_credentials(
        &self,
        login_name: &str,
    ) -> Result<Option<LocalCredential>, IdentityRepoError> {
        let Some(row) = sqlx::query!(
            "SELECT id, password_hash, status, home_org_id, platform_role
               FROM users WHERE lower(email) = $1 AND deleted_at IS NULL",
            login_name
        )
        .fetch_optional(&self.auth)
        .await
        .map_err(persistence)?
        else {
            return Ok(None);
        };
        Ok(Some(LocalCredential {
            user: UserId::new(from_uuid(row.id)),
            phc: row.password_hash,
            status: status(&row.status)?,
            home_org: row.home_org_id.map(|o| OrgId::new(from_uuid(o))),
            is_platform_admin: row.platform_role.as_deref() == Some(Role::PlatformAdmin.name()),
        }))
    }

    async fn set_password(
        &self,
        audit: &AuditEntry,
        user: UserId,
        phc: &str,
    ) -> Result<(), IdentityRepoError> {
        let mut tx = self.admin.begin().await.map_err(persistence)?;
        let changed = sqlx::query!(
            "UPDATE users
                SET password_hash = $2, password_changed_at = now(),
                    session_epoch = session_epoch + 1, updated_at = now(), version = version + 1
              WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(user.ulid()),
            phc
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?
        .rows_affected();
        if changed == 0 {
            return Err(IdentityRepoError::NotFound);
        }
        let what = Audited {
            action: "user.password_change",
            target_kind: "user",
            target_id: user.to_string(),
            org: None,
            team: None,
        };
        write_audit(&mut tx, audit, what)
            .await
            .map_err(persistence)?;
        tx.commit().await.map_err(persistence)
    }

    async fn upgrade_password_hash(
        &self,
        user: UserId,
        current_phc: &str,
        new_phc: &str,
    ) -> Result<bool, IdentityRepoError> {
        let changed = sqlx::query!(
            "UPDATE users SET password_hash = $3, updated_at = now()
              WHERE id = $1 AND password_hash = $2 AND deleted_at IS NULL",
            to_uuid(user.ulid()),
            current_phc,
            new_phc
        )
        .execute(&self.admin)
        .await
        .map_err(persistence)?
        .rows_affected();
        Ok(changed == 1)
    }

    async fn session_subject(
        &self,
        user: UserId,
    ) -> Result<Option<SessionSubject>, IdentityRepoError> {
        let id = to_uuid(user.ulid());
        let Some(row) = sqlx::query!(
            "SELECT status, session_epoch, platform_role
               FROM users WHERE id = $1 AND deleted_at IS NULL",
            id
        )
        .fetch_optional(&self.auth)
        .await
        .map_err(persistence)?
        else {
            return Ok(None);
        };
        let memberships = sqlx::query!(
            "SELECT role, org_id, team_id, project_id FROM memberships
              WHERE user_id = $1 ORDER BY id",
            id
        )
        .fetch_all(&self.auth)
        .await
        .map_err(persistence)?;
        let platform = row
            .platform_role
            .as_deref()
            .map(|name| {
                Role::from_str(name).map(|role| RoleGrant {
                    role,
                    scope: RoleScope::Platform,
                })
            })
            .transpose()
            .map_err(persistence)?;
        let held = memberships
            .into_iter()
            .map(|m| {
                let scope = match (m.project_id, m.team_id) {
                    (Some(p), _) => RoleScope::Project(ProjectId::new(from_uuid(p))),
                    (None, Some(t)) => RoleScope::Team(TeamId::new(from_uuid(t))),
                    (None, None) => RoleScope::Org(OrgId::new(from_uuid(m.org_id))),
                };
                Role::from_str(&m.role)
                    .map(|role| RoleGrant { role, scope })
                    .map_err(persistence)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Some(SessionSubject {
            status: status(&row.status)?,
            session_epoch: epoch(row.session_epoch)?,
            grants: platform.into_iter().chain(held).collect(),
        }))
    }
}
