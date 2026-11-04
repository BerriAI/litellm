//! Local credentials and session subjects (design §8.21.10, D13; plan Task 18). Reads go through
//! the auth pool: a session subject is read on every cookie-authenticated request. Password
//! writes go through the admin pool in one transaction with their audit row.

use std::collections::BTreeSet;
use std::str::FromStr;

use litellm_domain::authz::{Role, RoleGrant, RoleScope};
use litellm_domain::identity::login::{
    InvitationMatch, LinkedUser, LoginPlan, UserStatus, email_domain_of,
};
use litellm_domain::identity::mapping::{GrantTarget, RoleDiff};
use litellm_domain::ids::{
    IdentityProviderId, InvitationId, MembershipId, OrgId, ProjectId, TeamId, UserId,
};
use litellm_ports::config::ConfigScope;
use litellm_ports::identity::{
    AppliedPlan, IdentityRepoError, LocalCredential, LoginApplied, LoginLookup, LoginRepo,
    LoginRepoError, SessionSubject,
};
use litellm_ports::license::LimitContext;
use litellm_ports::tenancy::{AuditActorKind, AuditEntry, TenancyError};
use serde_json::json;
use sha2::{Digest, Sha256};
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};
use crate::license::{UsageChange, adjust_usage};
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, write_audit, write_audit_details};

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

    async fn login_facts(
        &self,
        provider: IdentityProviderId,
        subject: &str,
        email: Option<&str>,
    ) -> Result<LoginLookup, IdentityRepoError> {
        self.lookup(provider, subject, email).await
    }

    async fn apply_login(
        &self,
        audit: &AuditEntry,
        plan: &AppliedPlan,
    ) -> Result<LoginApplied, LoginRepoError> {
        let result = self.apply(audit, plan).await;
        if let (Err(LoginRepoError::LastPlatformAdmin), Some(user)) =
            (&result, existing_user(&plan.plan))
        {
            self.alert_last_platform_admin(plan, user).await;
        }
        result
    }
}

fn db(e: impl std::fmt::Display) -> LoginRepoError {
    LoginRepoError::Persistence(e.to_string())
}

fn existing_user(plan: &LoginPlan) -> Option<UserId> {
    match plan {
        LoginPlan::Existing(u) | LoginPlan::LinkInvited(u) => Some(*u),
        LoginPlan::JitPlatform | LoginPlan::JitOrg(_) => None,
    }
}

fn grant_label(target: &GrantTarget) -> String {
    match target {
        GrantTarget::Platform(role) => format!("platform:{}", role.name()),
        GrantTarget::Org(org, role) => format!("org:{org}:{}", role.name()),
        GrantTarget::Team(org, team, role) => format!("team:{org}:{team}:{}", role.name()),
    }
}

fn role_of(name: &str) -> Result<Role, IdentityRepoError> {
    Role::from_str(name).map_err(persistence)
}

impl PgLoginRepo {
    async fn lookup(
        &self,
        provider: IdentityProviderId,
        subject: &str,
        email: Option<&str>,
    ) -> Result<LoginLookup, IdentityRepoError> {
        let provider_id = to_uuid(provider.ulid());
        let linked = sqlx::query!(
            r#"SELECT u.id, u.status, u.home_org_id, u.platform_role,
                      u.platform_role_granted_by_provider_id,
                      (u.deleted_at IS NOT NULL) AS "deleted!"
                 FROM user_identities i JOIN users u ON u.id = i.user_id
                WHERE i.provider_id = $1 AND i.subject = $2"#,
            provider_id,
            subject
        )
        .fetch_optional(&self.auth)
        .await
        .map_err(persistence)?;
        let verified_domain_org = match email.and_then(email_domain_of) {
            Some(domain) => sqlx::query_scalar!(
                "SELECT org_id FROM org_email_domains WHERE domain = $1 AND status = 'verified'",
                domain
            )
            .fetch_optional(&self.auth)
            .await
            .map_err(persistence)?
            .map(|o| OrgId::new(from_uuid(o))),
            None => None,
        };
        let Some(row) = linked else {
            let invitation = match email {
                Some(email) => self.pending_invitation(provider, email).await?,
                None => None,
            };
            return Ok(LoginLookup {
                invitation: invitation.map(|i| i.0),
                invitation_id: invitation.map(|i| i.1),
                user_is_platform_admin: invitation.is_some_and(|i| i.2),
                verified_domain_org,
                ..LoginLookup::default()
            });
        };
        let user = UserId::new(from_uuid(row.id));
        let user_status = if row.deleted {
            UserStatus::Disabled
        } else {
            status(&row.status)?
        };
        let mut grants = self.membership_grants(user, provider).await?;
        if let (Some(name), Some(by)) = (
            row.platform_role.as_deref(),
            row.platform_role_granted_by_provider_id,
        ) && by == provider_id
        {
            grants.insert(GrantTarget::Platform(role_of(name)?));
        }
        Ok(LoginLookup {
            linked: Some(LinkedUser {
                id: user,
                status: user_status,
                home_org: row.home_org_id.map(|o| OrgId::new(from_uuid(o))),
            }),
            verified_domain_org,
            current_provider_grants: grants,
            user_is_platform_admin: row.platform_role.as_deref()
                == Some(Role::PlatformAdmin.name()),
            ..LoginLookup::default()
        })
    }

    async fn membership_grants(
        &self,
        user: UserId,
        provider: IdentityProviderId,
    ) -> Result<BTreeSet<GrantTarget>, IdentityRepoError> {
        sqlx::query!(
            "SELECT org_id, team_id, role FROM memberships
              WHERE user_id = $1 AND granted_by_provider_id = $2 AND project_id IS NULL",
            to_uuid(user.ulid()),
            to_uuid(provider.ulid())
        )
        .fetch_all(&self.auth)
        .await
        .map_err(persistence)?
        .into_iter()
        .map(|m| {
            let org = OrgId::new(from_uuid(m.org_id));
            let role = role_of(&m.role)?;
            Ok(match m.team_id {
                Some(team) => GrantTarget::Team(org, TeamId::new(from_uuid(team)), role),
                None => GrantTarget::Org(org, role),
            })
        })
        .collect()
    }

    /// The newest pending invitation of the live, active user whose e-mail is `email`, unless
    /// that user already has an identity at `provider`; with the invited user's platform_admin
    /// flag.
    async fn pending_invitation(
        &self,
        provider: IdentityProviderId,
        email: &str,
    ) -> Result<Option<(InvitationMatch, InvitationId, bool)>, IdentityRepoError> {
        let row = sqlx::query!(
            r#"SELECT i.id, u.id AS "user_id!", i.org_id, u.home_org_id, u.platform_role
                 FROM invitations i JOIN users u ON u.id = i.user_id
                WHERE lower(u.email) = $1 AND u.deleted_at IS NULL AND u.status = 'active'
                  AND i.accepted_at IS NULL AND i.revoked_at IS NULL AND i.expires_at > now()
                  AND NOT EXISTS (SELECT 1 FROM user_identities x
                                   WHERE x.user_id = u.id AND x.provider_id = $2)
                ORDER BY i.created_at DESC, i.id DESC LIMIT 1"#,
            email,
            to_uuid(provider.ulid())
        )
        .fetch_optional(&self.auth)
        .await
        .map_err(persistence)?;
        Ok(row.map(|r| {
            (
                InvitationMatch {
                    user: UserId::new(from_uuid(r.user_id)),
                    org: OrgId::new(from_uuid(r.org_id)),
                    user_home_org: r.home_org_id.map(|o| OrgId::new(from_uuid(o))),
                },
                InvitationId::new(from_uuid(r.id)),
                r.platform_role.as_deref() == Some(Role::PlatformAdmin.name()),
            )
        }))
    }

    async fn apply(
        &self,
        audit: &AuditEntry,
        plan: &AppliedPlan,
    ) -> Result<LoginApplied, LoginRepoError> {
        let mut tx = self.admin.begin().await.map_err(db)?;
        lock_subject(&mut tx, plan).await?;
        let mut touched = BTreeSet::new();
        let (user, created) = match plan.plan {
            LoginPlan::Existing(user) => {
                touch_existing(&mut tx, plan, user).await?;
                (user, false)
            }
            LoginPlan::LinkInvited(user) => {
                link_invited(&mut tx, audit, plan, user, &mut touched).await?;
                (user, false)
            }
            LoginPlan::JitPlatform => {
                create_jit_user(&mut tx, audit, plan, None).await?;
                (plan.ids.user, true)
            }
            LoginPlan::JitOrg(org) => {
                create_jit_user(&mut tx, audit, plan, Some(org)).await?;
                touched.insert(org);
                (plan.ids.user, true)
            }
        };
        if let Some(name) = &plan.display_name {
            sqlx::query!(
                "UPDATE users SET display_name = $2, updated_at = now() WHERE id = $1",
                to_uuid(user.ulid()),
                name
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        }
        sync_roles(&mut tx, plan, user, created, &mut touched).await?;
        for org in touched {
            bump(&mut tx, &ConfigScope::Org(org)).await.map_err(db)?;
        }
        tx.commit().await.map_err(db)?;
        Ok(LoginApplied { user, created })
    }

    /// Queues the `identity` alert for a refused removal. The login transaction rolled back, so
    /// the alert goes in on its own; a failure to queue it is logged and never hides the refusal.
    async fn alert_last_platform_admin(&self, plan: &AppliedPlan, user: UserId) {
        let metadata = json!({
            "alert_type": "last_platform_admin_protected",
            "user": user.to_string(),
            "provider": plan.provider.to_string(),
        });
        let queued = sqlx::query!(
            "INSERT INTO event_outbox (event_id, kind, metadata, dedup_key)
             VALUES ($1, 'identity', $2,
                     'identity_last_platform_admin:' || $3::text || ':'
                       || to_char(now() AT TIME ZONE 'utc', 'YYYY-MM-DD'))
             ON CONFLICT (dedup_key) WHERE dedup_key IS NOT NULL DO NOTHING",
            to_uuid(plan.ids.alert.ulid()),
            metadata,
            user.to_string()
        )
        .execute(&self.admin)
        .await;
        if let Err(error) = queued {
            tracing::error!(%error, "the last-platform-admin alert could not be queued");
        }
    }
}

/// Serializes logins of one `(provider, subject)` and rejects a plan that no longer fits the
/// stored link: a user to create or link must not have a link yet, an existing one must still
/// own its link.
async fn lock_subject(conn: &mut PgConnection, plan: &AppliedPlan) -> Result<(), LoginRepoError> {
    let digest = Sha256::digest(format!("litellm-login:{}:{}", plan.provider, plan.subject));
    let prefix = digest
        .first_chunk::<8>()
        .ok_or_else(|| db("short digest"))?;
    sqlx::query!(
        "SELECT pg_advisory_xact_lock($1)",
        i64::from_be_bytes(*prefix)
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    let owner = sqlx::query_scalar!(
        "SELECT user_id FROM user_identities WHERE provider_id = $1 AND subject = $2",
        to_uuid(plan.provider.ulid()),
        plan.subject
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(db)?;
    let consistent = match (plan.plan, owner) {
        (LoginPlan::Existing(user), Some(owner)) => owner == to_uuid(user.ulid()),
        (LoginPlan::Existing(_), None) => false,
        (LoginPlan::LinkInvited(_) | LoginPlan::JitPlatform | LoginPlan::JitOrg(_), owner) => {
            owner.is_none()
        }
    };
    if consistent {
        Ok(())
    } else {
        Err(LoginRepoError::Raced)
    }
}

async fn touch_existing(
    conn: &mut PgConnection,
    plan: &AppliedPlan,
    user: UserId,
) -> Result<(), LoginRepoError> {
    let state = sqlx::query_scalar!(
        "SELECT status FROM users WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
        to_uuid(user.ulid())
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(db)?;
    if state.as_deref() != Some("active") {
        return Err(LoginRepoError::Raced);
    }
    sqlx::query!(
        "UPDATE user_identities SET last_login_at = now() WHERE provider_id = $1 AND subject = $2",
        to_uuid(plan.provider.ulid()),
        plan.subject
    )
    .execute(conn)
    .await
    .map(drop)
    .map_err(db)
}

async fn insert_identity(
    conn: &mut PgConnection,
    plan: &AppliedPlan,
    user: UserId,
) -> Result<(), LoginRepoError> {
    sqlx::query!(
        "INSERT INTO user_identities
           (id, user_id, provider_id, subject, channel, linked_by, last_login_at)
         VALUES ($1, $2, $3, $4, $5, 'sso_login', now())",
        to_uuid(plan.ids.identity.ulid()),
        to_uuid(user.ulid()),
        to_uuid(plan.provider.ulid()),
        plan.subject,
        plan.channel.name()
    )
    .execute(conn)
    .await
    .map(drop)
    .map_err(
        |e| match e.as_database_error().and_then(|d| d.code()).as_deref() {
            Some("23505") => LoginRepoError::Raced,
            _ => db(e),
        },
    )
}

async fn count_license(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    limit: Option<&LimitContext>,
) -> Result<(), LoginRepoError> {
    let Some(limit) = limit else {
        return Ok(());
    };
    adjust_usage(conn, UsageChange::Add(limit, audit))
        .await
        .map_err(|e| match e {
            TenancyError::LicenseLimit(rejected) => LoginRepoError::LicenseLimit(rejected),
            other => db(other),
        })
}

async fn create_jit_user(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    plan: &AppliedPlan,
    org: Option<OrgId>,
) -> Result<(), LoginRepoError> {
    let email = plan
        .email
        .as_deref()
        .ok_or_else(|| db("a just-in-time user needs an e-mail"))?;
    if let Some(org) = org {
        let domain = email_domain_of(email).ok_or(LoginRepoError::Raced)?;
        let verified = sqlx::query_scalar!(
            "SELECT id FROM org_email_domains
              WHERE domain = $1 AND org_id = $2 AND status = 'verified' FOR SHARE",
            domain,
            to_uuid(org.ulid())
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)?;
        if verified.is_none() {
            return Err(LoginRepoError::Raced);
        }
    }
    sqlx::query!(
        "INSERT INTO users (id, email, home_org_id, managed_by_provider_id)
         VALUES ($1, $2, $3, $4)",
        to_uuid(plan.ids.user.ulid()),
        email,
        org.map(|o| to_uuid(o.ulid())),
        to_uuid(plan.provider.ulid())
    )
    .execute(&mut *conn)
    .await
    .map_err(|e| match e.as_database_error() {
        Some(d)
            if d.code().as_deref() == Some("23505")
                && d.constraint() == Some("users_email_live") =>
        {
            LoginRepoError::EmailInUse
        }
        _ => db(e),
    })?;
    insert_identity(conn, plan, plan.ids.user).await?;
    let details = json!({
        "provider": plan.provider.to_string(),
        "channel": plan.channel.name(),
    });
    let what = Audited {
        action: "identity.login_jit",
        target_kind: "user",
        target_id: plan.ids.user.to_string(),
        org,
        team: None,
    };
    write_audit_details(conn, audit, what, &details)
        .await
        .map_err(db)?;
    count_license(conn, audit, plan.limit.as_ref()).await
}

async fn link_invited(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    plan: &AppliedPlan,
    user: UserId,
    touched: &mut BTreeSet<OrgId>,
) -> Result<(), LoginRepoError> {
    let (Some(invitation), Some(email)) = (plan.invitation, plan.email.as_deref()) else {
        return Err(db(
            "linking an invited user needs the invitation and e-mail",
        ));
    };
    let state = sqlx::query_scalar!(
        "SELECT status FROM users
          WHERE id = $1 AND deleted_at IS NULL AND lower(email) = $2 FOR UPDATE",
        to_uuid(user.ulid()),
        email
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(db)?;
    if state.as_deref() != Some("active") {
        return Err(LoginRepoError::Raced);
    }
    let accepted = sqlx::query!(
        "UPDATE invitations SET accepted_at = now()
          WHERE id = $1 AND user_id = $2 AND accepted_at IS NULL AND revoked_at IS NULL
            AND expires_at > now()
        RETURNING org_id, team_id, role",
        to_uuid(invitation.ulid()),
        to_uuid(user.ulid())
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(db)?
    .ok_or(LoginRepoError::Raced)?;
    let had_controlled = sqlx::query_scalar!(
        r#"SELECT EXISTS (SELECT 1 FROM user_identities
                           WHERE user_id = $1
                             AND channel IN ('saml','org_idp','scim','jwt','custom_sso')) AS "had!""#,
        to_uuid(user.ulid())
    )
    .fetch_one(&mut *conn)
    .await
    .map_err(db)?;
    let membership = plan
        .ids
        .memberships
        .last()
        .ok_or_else(|| db("no membership id for the invitation"))?;
    sqlx::query!(
        "INSERT INTO memberships (id, user_id, org_id, team_id, role) VALUES ($1, $2, $3, $4, $5)
         ON CONFLICT DO NOTHING",
        to_uuid(membership.ulid()),
        to_uuid(user.ulid()),
        accepted.org_id,
        accepted.team_id,
        accepted.role
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    let org = OrgId::new(from_uuid(accepted.org_id));
    touched.insert(org);
    insert_identity(conn, plan, user).await?;
    let details = json!({
        "provider": plan.provider.to_string(),
        "channel": plan.channel.name(),
        "invitation": invitation.to_string(),
    });
    let what = Audited {
        action: "identity.link",
        target_kind: "user",
        target_id: user.to_string(),
        org: Some(org),
        team: None,
    };
    write_audit_details(conn, audit, what, &details)
        .await
        .map_err(db)?;
    let counts = plan.channel.controlled() && !had_controlled;
    count_license(conn, audit, plan.limit.as_ref().filter(|_| counts)).await
}

/// Applies `plan.diff` to what the provider granted: removals first, then additions that never
/// overwrite a manual grant. Raises the user's `session_epoch` when anything was removed.
async fn sync_roles(
    conn: &mut PgConnection,
    plan: &AppliedPlan,
    user: UserId,
    created: bool,
    touched: &mut BTreeSet<OrgId>,
) -> Result<(), LoginRepoError> {
    if plan.diff == RoleDiff::default() {
        return Ok(());
    }
    let mut removed = false;
    for target in &plan.diff.remove {
        removed |= remove_grant(conn, plan.provider, user, target).await?;
        touched.extend(target.org());
    }
    let mut ids = plan.ids.memberships.iter();
    for target in &plan.diff.add {
        let id = ids
            .next()
            .ok_or_else(|| db("no membership id for a granted role"))?;
        add_grant(conn, plan.provider, user, *id, target).await?;
        touched.extend(target.org());
    }
    if removed && !created {
        sqlx::query!(
            "UPDATE users
                SET session_epoch = session_epoch + 1, updated_at = now(), version = version + 1
              WHERE id = $1",
            to_uuid(user.ulid())
        )
        .execute(&mut *conn)
        .await
        .map_err(db)?;
    }
    let details = json!({
        "provider": plan.provider.to_string(),
        "added": plan.diff.add.iter().map(grant_label).collect::<Vec<_>>(),
        "removed": plan.diff.remove.iter().map(grant_label).collect::<Vec<_>>(),
    });
    let what = Audited {
        action: "identity.role_sync",
        target_kind: "user",
        target_id: user.to_string(),
        org: None,
        team: None,
    };
    let audit = AuditEntry {
        id: plan.ids.sync_audit,
        actor_kind: AuditActorKind::User,
        actor_id: user.to_string(),
    };
    write_audit_details(conn, &audit, what, &details)
        .await
        .map_err(db)
}

pub(crate) async fn remove_grant(
    conn: &mut PgConnection,
    provider: IdentityProviderId,
    user: UserId,
    target: &GrantTarget,
) -> Result<bool, LoginRepoError> {
    let provider = to_uuid(provider.ulid());
    match target {
        GrantTarget::Platform(role) => remove_platform_role(conn, user, provider, *role).await,
        GrantTarget::Org(org, role) => {
            delete_membership(conn, user, provider, *org, None, *role).await
        }
        GrantTarget::Team(org, team, role) => {
            delete_membership(conn, user, provider, *org, Some(*team), *role).await
        }
    }
}

async fn delete_membership(
    conn: &mut PgConnection,
    user: UserId,
    provider: Uuid,
    org: OrgId,
    team: Option<TeamId>,
    role: Role,
) -> Result<bool, LoginRepoError> {
    sqlx::query!(
        "DELETE FROM memberships
          WHERE user_id = $1 AND granted_by_provider_id = $2 AND org_id = $3
            AND team_id IS NOT DISTINCT FROM $4 AND project_id IS NULL AND role = $5",
        to_uuid(user.ulid()),
        provider,
        to_uuid(org.ulid()),
        team.map(|t| to_uuid(t.ulid())),
        role.name()
    )
    .execute(conn)
    .await
    .map(|done| done.rows_affected() > 0)
    .map_err(db)
}

/// Removes a platform role the provider granted. Removing a platform_admin takes the lock on every
/// platform_admin row first and refuses unless another active platform_admin keeps a local
/// password (the break-glass key is bootstrap configuration the database cannot see, so it does
/// not count).
async fn remove_platform_role(
    conn: &mut PgConnection,
    user: UserId,
    provider: Uuid,
    role: Role,
) -> Result<bool, LoginRepoError> {
    let admin = role == Role::PlatformAdmin;
    if admin {
        sqlx::query!(
            "SELECT id FROM users WHERE platform_role = 'platform_admin' AND deleted_at IS NULL
              ORDER BY id FOR UPDATE"
        )
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
    }
    let changed = sqlx::query!(
        "UPDATE users
            SET platform_role = NULL, platform_role_granted_by_provider_id = NULL,
                updated_at = now(), version = version + 1
          WHERE id = $1 AND platform_role = $2 AND platform_role_granted_by_provider_id = $3",
        to_uuid(user.ulid()),
        role.name(),
        provider
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?
    .rows_affected()
        > 0;
    if admin && changed {
        let remaining = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM users
                WHERE platform_role = 'platform_admin' AND deleted_at IS NULL
                  AND status = 'active' AND password_hash IS NOT NULL"#
        )
        .fetch_one(&mut *conn)
        .await
        .map_err(db)?;
        if remaining == 0 {
            return Err(LoginRepoError::LastPlatformAdmin);
        }
    }
    Ok(changed)
}

/// Adds a grant unless the user already holds something at that location: a manual membership or
/// platform role is never overwritten. A team or organization that is gone, or a system team,
/// takes no member.
pub(crate) async fn add_grant(
    conn: &mut PgConnection,
    provider: IdentityProviderId,
    user: UserId,
    id: MembershipId,
    target: &GrantTarget,
) -> Result<(), LoginRepoError> {
    let (user, provider, id) = (
        to_uuid(user.ulid()),
        to_uuid(provider.ulid()),
        to_uuid(id.ulid()),
    );
    let granted = match target {
        GrantTarget::Platform(role) => sqlx::query!(
            "UPDATE users
                SET platform_role = $2, platform_role_granted_by_provider_id = $3,
                    updated_at = now(), version = version + 1
              WHERE id = $1 AND platform_role IS NULL",
            user,
            role.name(),
            provider
        )
        .execute(conn)
        .await
        .map(|done| done.rows_affected()),
        GrantTarget::Org(org, role) => sqlx::query!(
            "INSERT INTO memberships (id, user_id, org_id, team_id, role, granted_by_provider_id)
             SELECT $1, $2, o.id, NULL::uuid, $4, $5 FROM organizations o
              WHERE o.id = $3 AND o.deleted_at IS NULL
             ON CONFLICT DO NOTHING",
            id,
            user,
            to_uuid(org.ulid()),
            role.name(),
            provider
        )
        .execute(conn)
        .await
        .map(|done| done.rows_affected()),
        GrantTarget::Team(org, team, role) => sqlx::query!(
            "INSERT INTO memberships (id, user_id, org_id, team_id, role, granted_by_provider_id)
             SELECT $1, $2, t.org_id, t.id, $5, $6 FROM teams t
              WHERE t.id = $4 AND t.org_id = $3 AND t.deleted_at IS NULL AND NOT t.is_system
             ON CONFLICT DO NOTHING",
            id,
            user,
            to_uuid(org.ulid()),
            to_uuid(team.ulid()),
            role.name(),
            provider
        )
        .execute(conn)
        .await
        .map(|done| done.rows_affected()),
    }
    .map_err(db)?;
    if granted == 0 {
        tracing::warn!(grant = %grant_label(target), "a mapped role was not granted: the location is taken or gone");
    }
    Ok(())
}
