//! Invitations (design §8.23.23, §8.11.1; plan Task 27): every method is one transaction that
//! writes the invitation, the user it addresses or the claimed account, and records its audit
//! row. Only the sha256 of an invitation token is stored.

use std::str::FromStr;

use jiff::Timestamp;
use litellm_domain::authz::Role;
use litellm_domain::ids::{InvitationId, OrgId, TeamId, UserId};
use litellm_domain::license::limits::{LimitCounter, Limits};
use litellm_ports::identity::{
    ClaimError, IdentityRepoError, InvitationClaim, InvitationRepo, InvitationRow, NewInvitation,
};
use litellm_ports::license::LimitContext;
use litellm_ports::tenancy::{AuditEntry, TenancyError};
use serde_json::json;
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::license::{UsageChange, adjust_usage};
use crate::pools::PgPools;
use crate::tenancy::{Audited, bump_org, release_usage, write_audit_details};

/// [`InvitationRepo`] over PostgreSQL. Reads of unauthenticated lookups go through the auth pool,
/// writes through the admin pool.
#[derive(Debug, Clone)]
pub struct PgInvitationRepo {
    auth: PgPool,
    admin: PgPool,
}

impl PgInvitationRepo {
    pub fn new(pools: &PgPools) -> PgInvitationRepo {
        PgInvitationRepo {
            auth: pools.auth().clone(),
            admin: pools.admin().clone(),
        }
    }
}

fn persistence(e: impl std::fmt::Display) -> IdentityRepoError {
    IdentityRepoError::Persistence(e.to_string())
}

fn claim_failed(e: impl std::fmt::Display) -> ClaimError {
    ClaimError::Persistence(e.to_string())
}

fn org_id(u: Uuid) -> OrgId {
    OrgId::new(from_uuid(u))
}

fn team_id(u: Uuid) -> TeamId {
    TeamId::new(from_uuid(u))
}

fn micros(us: i64) -> Result<Timestamp, IdentityRepoError> {
    ts_from_micros(us).map_err(persistence)
}

struct RawInvitation {
    id: Uuid,
    org_id: Uuid,
    team_id: Option<Uuid>,
    user_id: Uuid,
    email: String,
    role: String,
    expires_us: i64,
    accepted_us: Option<i64>,
    revoked_us: Option<i64>,
    created_by: String,
    created_us: i64,
}

impl RawInvitation {
    fn into_row(self) -> Result<InvitationRow, IdentityRepoError> {
        Ok(InvitationRow {
            id: InvitationId::new(from_uuid(self.id)),
            org: org_id(self.org_id),
            team: self.team_id.map(team_id),
            user: UserId::new(from_uuid(self.user_id)),
            email: self.email,
            role: Role::from_str(&self.role).map_err(persistence)?,
            expires_at: micros(self.expires_us)?,
            accepted_at: self.accepted_us.map(micros).transpose()?,
            revoked_at: self.revoked_us.map(micros).transpose()?,
            created_by: self.created_by,
            created_at: micros(self.created_us)?,
        })
    }
}

async fn select_rows(
    pool: &PgPool,
    id: Option<Uuid>,
    org: Option<Uuid>,
    token: Option<&[u8]>,
) -> Result<Vec<InvitationRow>, IdentityRepoError> {
    sqlx::query_as!(
        RawInvitation,
        r#"SELECT i.id, i.org_id, i.team_id, i.user_id, u.email, i.role,
                  (extract(epoch from i.expires_at) * 1000000)::bigint AS "expires_us!",
                  (extract(epoch from i.accepted_at) * 1000000)::bigint AS "accepted_us?",
                  (extract(epoch from i.revoked_at) * 1000000)::bigint AS "revoked_us?",
                  i.created_by,
                  (extract(epoch from i.created_at) * 1000000)::bigint AS "created_us!"
             FROM invitations i JOIN users u ON u.id = i.user_id
            WHERE ($1::uuid IS NULL OR i.id = $1) AND ($2::uuid IS NULL OR i.org_id = $2)
              AND ($3::bytea IS NULL OR i.token_sha256 = $3)
            ORDER BY i.created_at DESC, i.id DESC"#,
        id,
        org,
        token
    )
    .fetch_all(pool)
    .await
    .map_err(persistence)?
    .into_iter()
    .map(RawInvitation::into_row)
    .collect()
}

/// The audit row of an invitation write; `details` carries no token.
async fn audit_invitation(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    action: &str,
    row: (InvitationId, OrgId, Option<TeamId>),
    details: &serde_json::Value,
) -> Result<(), sqlx::Error> {
    let what = Audited {
        action,
        target_kind: "invitation",
        target_id: row.0.to_string(),
        org: Some(row.1),
        team: row.2,
    };
    write_audit_details(conn, audit, what, details).await
}

/// The live user whose e-mail is `email`, locked, with whether it is still a pending invitee:
/// active, no password, no platform role, not provider-managed, no identity link, and homed in
/// `org` (the organization of the invitation).
struct Invitee {
    id: Uuid,
    pending: bool,
}

async fn lock_invitee(
    conn: &mut PgConnection,
    email: &str,
    org: Uuid,
) -> Result<Option<Invitee>, IdentityRepoError> {
    let row = sqlx::query!(
        r#"SELECT u.id,
                  (u.status = 'active' AND u.password_hash IS NULL AND u.platform_role IS NULL
                   AND u.managed_by_provider_id IS NULL AND u.home_org_id IS NOT DISTINCT FROM $2
                   AND NOT EXISTS (SELECT 1 FROM user_identities x WHERE x.user_id = u.id)
                  ) AS "pending!"
             FROM users u
            WHERE lower(u.email) = $1 AND u.deleted_at IS NULL FOR UPDATE"#,
        email,
        org
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(persistence)?;
    Ok(row.map(|r| Invitee {
        id: r.id,
        pending: r.pending,
    }))
}

async fn require_live_parents(
    conn: &mut PgConnection,
    org: Uuid,
    team: Option<Uuid>,
) -> Result<(), IdentityRepoError> {
    sqlx::query_scalar!(
        "SELECT id FROM organizations WHERE id = $1 AND deleted_at IS NULL FOR KEY SHARE",
        org
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(persistence)?
    .ok_or(IdentityRepoError::NotFound)?;
    let Some(team) = team else {
        return Ok(());
    };
    sqlx::query_scalar!(
        "SELECT id FROM teams
          WHERE id = $1 AND org_id = $2 AND deleted_at IS NULL AND NOT is_system FOR KEY SHARE",
        team,
        org
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(persistence)?
    .map(drop)
    .ok_or(IdentityRepoError::NotFound)
}

/// The invitee of `new`: the pending user already holding its e-mail, else a new user homed in
/// the organization (counted against the license under `limit`). Returns the user and whether
/// it was created.
async fn invitee_for(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    new: &NewInvitation,
    limit: &LimitContext,
) -> Result<UserId, IdentityRepoError> {
    let org = to_uuid(new.org.ulid());
    if let Some(existing) = lock_invitee(conn, &new.email, org).await? {
        return if existing.pending {
            Ok(UserId::new(from_uuid(existing.id)))
        } else {
            Err(IdentityRepoError::Duplicate("user".to_owned()))
        };
    }
    sqlx::query!(
        "INSERT INTO users (id, email, home_org_id) VALUES ($1, $2, $3)",
        to_uuid(new.user.ulid()),
        new.email,
        org
    )
    .execute(&mut *conn)
    .await
    .map_err(
        |e| match e.as_database_error().and_then(|d| d.code()).as_deref() {
            Some("23505") => IdentityRepoError::Duplicate("user".to_owned()),
            _ => persistence(e),
        },
    )?;
    adjust_usage(conn, UsageChange::Add(limit, audit))
        .await
        .map_err(|e| match e {
            TenancyError::LicenseLimit(rejected) => IdentityRepoError::LicenseLimit(rejected),
            other => persistence(other),
        })?;
    Ok(new.user)
}

impl InvitationRepo for PgInvitationRepo {
    async fn create(
        &self,
        audit: &AuditEntry,
        new: &NewInvitation,
        limit: &LimitContext,
    ) -> Result<(InvitationId, UserId), IdentityRepoError> {
        let mut tx = self.admin.begin().await.map_err(persistence)?;
        require_live_parents(
            &mut tx,
            to_uuid(new.org.ulid()),
            new.team.map(|t| to_uuid(t.ulid())),
        )
        .await?;
        let user = invitee_for(&mut tx, audit, new, limit).await?;
        sqlx::query!(
            "INSERT INTO invitations
               (id, org_id, team_id, user_id, role, token_sha256, expires_at, created_by)
             VALUES ($1, $2, $3, $4, $5, $6,
                     timestamptz 'epoch' + $7::bigint * interval '1 microsecond', $8)",
            to_uuid(new.id.ulid()),
            to_uuid(new.org.ulid()),
            new.team.map(|t| to_uuid(t.ulid())),
            to_uuid(user.ulid()),
            new.role.name(),
            new.token_sha256.as_slice(),
            ts_to_micros(new.expires_at),
            audit.actor_id
        )
        .execute(&mut *tx)
        .await
        .map_err(
            |e| match e.as_database_error().map(|d| d.is_check_violation()) {
                Some(true) => IdentityRepoError::Invalid("role and team do not agree".to_owned()),
                _ => persistence(e),
            },
        )?;
        let details = json!({"user": user.to_string(), "role": new.role.name()});
        audit_invitation(
            &mut tx,
            audit,
            "invitation.create",
            (new.id, new.org, new.team),
            &details,
        )
        .await
        .map_err(persistence)?;
        tx.commit().await.map_err(persistence)?;
        Ok((new.id, user))
    }

    async fn get_by_token(
        &self,
        token_sha256: &[u8; 32],
    ) -> Result<Option<InvitationRow>, IdentityRepoError> {
        Ok(
            select_rows(&self.auth, None, None, Some(token_sha256.as_slice()))
                .await?
                .into_iter()
                .next(),
        )
    }

    async fn get(&self, id: InvitationId) -> Result<Option<InvitationRow>, IdentityRepoError> {
        Ok(
            select_rows(&self.auth, Some(to_uuid(id.ulid())), None, None)
                .await?
                .into_iter()
                .next(),
        )
    }

    async fn list(&self, org: OrgId) -> Result<Vec<InvitationRow>, IdentityRepoError> {
        select_rows(&self.auth, None, Some(to_uuid(org.ulid())), None).await
    }

    async fn revoke(
        &self,
        audit: &AuditEntry,
        id: InvitationId,
        limits: Option<&Limits>,
    ) -> Result<(), IdentityRepoError> {
        let mut tx = self.admin.begin().await.map_err(persistence)?;
        let invitee = sqlx::query_scalar!(
            "SELECT user_id FROM invitations WHERE id = $1",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(IdentityRepoError::NotFound)?;
        sqlx::query_scalar!("SELECT id FROM users WHERE id = $1 FOR UPDATE", invitee)
            .fetch_optional(&mut *tx)
            .await
            .map_err(persistence)?;
        let revoked = sqlx::query!(
            "UPDATE invitations SET revoked_at = now()
              WHERE id = $1 AND accepted_at IS NULL AND revoked_at IS NULL
            RETURNING org_id, team_id, user_id",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(IdentityRepoError::NotFound)?;
        let removed = sqlx::query!(
            "UPDATE users SET deleted_at = now(), updated_at = now(), version = version + 1
              WHERE id = $1 AND deleted_at IS NULL AND status = 'active'
                AND password_hash IS NULL AND platform_role IS NULL
                AND managed_by_provider_id IS NULL
                AND NOT EXISTS (SELECT 1 FROM user_identities x WHERE x.user_id = users.id)
                AND NOT EXISTS (SELECT 1 FROM memberships m WHERE m.user_id = users.id)
                AND NOT EXISTS (SELECT 1 FROM invitations o
                                 WHERE o.user_id = users.id AND o.accepted_at IS NULL
                                   AND o.revoked_at IS NULL)",
            revoked.user_id
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?
        .rows_affected()
            == 1;
        if removed {
            release_usage(&mut tx, &[LimitCounter::Users], limits)
                .await
                .map_err(persistence)?;
        }
        audit_invitation(
            &mut tx,
            audit,
            "invitation.revoke",
            (id, org_id(revoked.org_id), revoked.team_id.map(team_id)),
            &json!({"invitee_removed": removed}),
        )
        .await
        .map_err(persistence)?;
        tx.commit().await.map_err(persistence)
    }

    async fn account_visible_to_org(
        &self,
        email: &str,
        org: OrgId,
    ) -> Result<bool, IdentityRepoError> {
        sqlx::query_scalar!(
            r#"SELECT EXISTS (SELECT 1 FROM users u
                               WHERE lower(u.email) = $1 AND u.deleted_at IS NULL
                                 AND (u.home_org_id = $2
                                      OR EXISTS (SELECT 1 FROM memberships m
                                                  WHERE m.user_id = u.id AND m.org_id = $2))) AS "visible!""#,
            email,
            to_uuid(org.ulid())
        )
        .fetch_one(&self.auth)
        .await
        .map_err(persistence)
    }

    async fn update(
        &self,
        audit: &AuditEntry,
        id: InvitationId,
        expires_at: Timestamp,
        role: Role,
    ) -> Result<(), IdentityRepoError> {
        let mut tx = self.admin.begin().await.map_err(persistence)?;
        let updated = sqlx::query!(
            "UPDATE invitations
                SET expires_at = timestamptz 'epoch' + $2::bigint * interval '1 microsecond',
                    role = $3
              WHERE id = $1 AND accepted_at IS NULL AND revoked_at IS NULL
            RETURNING org_id, team_id",
            to_uuid(id.ulid()),
            ts_to_micros(expires_at),
            role.name()
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(
            |e| match e.as_database_error().map(|d| d.is_check_violation()) {
                Some(true) => IdentityRepoError::Invalid("role and team do not agree".to_owned()),
                _ => persistence(e),
            },
        )?
        .ok_or(IdentityRepoError::NotFound)?;
        let details = json!({"role": role.name()});
        audit_invitation(
            &mut tx,
            audit,
            "invitation.update",
            (id, org_id(updated.org_id), updated.team_id.map(team_id)),
            &details,
        )
        .await
        .map_err(persistence)?;
        tx.commit().await.map_err(persistence)
    }

    async fn claim(
        &self,
        audit: &AuditEntry,
        now: Timestamp,
        claim: &InvitationClaim,
        phc: &str,
    ) -> Result<(), ClaimError> {
        let mut tx = self.admin.begin().await.map_err(claim_failed)?;
        let (invitation, user) = (to_uuid(claim.invitation.ulid()), to_uuid(claim.user.ulid()));
        let claimable = sqlx::query_scalar!(
            "SELECT id FROM users
              WHERE id = $1 AND deleted_at IS NULL AND status = 'active'
                AND password_hash IS NULL AND platform_role IS NULL
                AND managed_by_provider_id IS NULL
                AND NOT EXISTS (SELECT 1 FROM user_identities x WHERE x.user_id = users.id)
                FOR UPDATE",
            user
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(claim_failed)?;
        let accepted = match claimable {
            Some(_) => accept(&mut tx, invitation, user, now).await?,
            None => None,
        };
        let Some(accepted) = accepted else {
            return Err(classify(&mut tx, invitation, user, now).await);
        };
        sqlx::query!(
            "UPDATE users
                SET password_hash = $2, password_changed_at = now(),
                    session_epoch = session_epoch + 1, updated_at = now(), version = version + 1
              WHERE id = $1",
            user,
            phc
        )
        .execute(&mut *tx)
        .await
        .map_err(claim_failed)?;
        sqlx::query!(
            "INSERT INTO memberships (id, user_id, org_id, team_id, role) VALUES ($1, $2, $3, $4, $5)
             ON CONFLICT DO NOTHING",
            to_uuid(claim.membership.ulid()),
            user,
            accepted.org_id,
            accepted.team_id,
            accepted.role
        )
        .execute(&mut *tx)
        .await
        .map_err(claim_failed)?;
        let org = org_id(accepted.org_id);
        bump_org(&mut tx, org).await.map_err(claim_failed)?;
        let details = json!({"user": claim.user.to_string(), "role": accepted.role});
        audit_invitation(
            &mut tx,
            audit,
            "invitation.claim",
            (claim.invitation, org, accepted.team_id.map(team_id)),
            &details,
        )
        .await
        .map_err(claim_failed)?;
        tx.commit().await.map_err(claim_failed)
    }
}

struct Accepted {
    org_id: Uuid,
    team_id: Option<Uuid>,
    role: String,
}

async fn accept(
    conn: &mut PgConnection,
    invitation: Uuid,
    user: Uuid,
    now: Timestamp,
) -> Result<Option<Accepted>, ClaimError> {
    let row = sqlx::query!(
        "UPDATE invitations
            SET accepted_at = timestamptz 'epoch' + $3::bigint * interval '1 microsecond'
          WHERE id = $1 AND user_id = $2 AND accepted_at IS NULL AND revoked_at IS NULL
            AND expires_at > timestamptz 'epoch' + $3::bigint * interval '1 microsecond'
            AND EXISTS (SELECT 1 FROM organizations o
                         WHERE o.id = invitations.org_id AND o.deleted_at IS NULL)
            AND (team_id IS NULL OR EXISTS (SELECT 1 FROM teams t
                         WHERE t.id = invitations.team_id AND t.deleted_at IS NULL))
        RETURNING org_id, team_id, role",
        invitation,
        user,
        ts_to_micros(now)
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(claim_failed)?;
    Ok(row.map(|r| Accepted {
        org_id: r.org_id,
        team_id: r.team_id,
        role: r.role,
    }))
}

/// Why the invitation could not be accepted, read after the conditional update changed nothing;
/// an invitation of another user or a user that is no longer a pending invitee is `NotClaimable`.
async fn classify(
    conn: &mut PgConnection,
    invitation: Uuid,
    user: Uuid,
    now: Timestamp,
) -> ClaimError {
    let state = sqlx::query!(
        r#"SELECT accepted_at IS NOT NULL AS "accepted!", revoked_at IS NOT NULL AS "revoked!",
                  expires_at <= timestamptz 'epoch' + $3::bigint * interval '1 microsecond'
                    AS "expired!"
             FROM invitations WHERE id = $1 AND user_id = $2"#,
        invitation,
        user,
        ts_to_micros(now)
    )
    .fetch_optional(&mut *conn)
    .await;
    match state {
        Ok(Some(s)) if s.accepted => ClaimError::AlreadyAccepted,
        Ok(Some(s)) if s.revoked => ClaimError::Revoked,
        Ok(Some(s)) if s.expired => ClaimError::Expired,
        Ok(_) => ClaimError::NotClaimable,
        Err(e) => claim_failed(e),
    }
}
