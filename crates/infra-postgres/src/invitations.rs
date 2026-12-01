//! Invitations (design §8.23.23, §8.11.1; plan Task 27, E-T27-2): every method is one
//! transaction that writes the invitation or the claimed account and records its audit row. An
//! invitation names an address and no account; only the sha256 of its token is stored.

use std::str::FromStr;

use jiff::Timestamp;
use litellm_domain::authz::Role;
use litellm_domain::ids::{InvitationId, OrgId, TeamId};
use litellm_ports::identity::{
    AcceptError, ClaimError, ExistingAcceptance, IdentityRepoError, InvitationClaim,
    InvitationRepo, InvitationRow, NewInvitation, TokenRotation,
};
use litellm_ports::license::LimitContext;
use litellm_ports::tenancy::{AuditEntry, TenancyError};
use serde_json::json;
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::license::{UsageChange, adjust_usage};
use crate::pools::PgPools;
use crate::tenancy::{Audited, bump_org, write_audit_details};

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
        r#"SELECT i.id, i.org_id, i.team_id, i.email, i.role,
                  (extract(epoch from i.expires_at) * 1000000)::bigint AS "expires_us!",
                  (extract(epoch from i.accepted_at) * 1000000)::bigint AS "accepted_us?",
                  (extract(epoch from i.revoked_at) * 1000000)::bigint AS "revoked_us?",
                  i.created_by,
                  (extract(epoch from i.created_at) * 1000000)::bigint AS "created_us!"
             FROM invitations i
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

fn invitation_write_error(e: sqlx::Error) -> IdentityRepoError {
    let violated = e
        .as_database_error()
        .filter(|d| d.is_check_violation())
        .and_then(|d| d.constraint());
    match violated {
        Some("invitations_check") => {
            IdentityRepoError::Invalid("role and team do not agree".to_owned())
        }
        Some("invitations_role_check") => {
            IdentityRepoError::Invalid("role cannot be granted by an invitation".to_owned())
        }
        Some("invitations_email_check") => {
            IdentityRepoError::Invalid("address is not normalized".to_owned())
        }
        _ => persistence(e),
    }
}

fn accept_failed(e: impl std::fmt::Display) -> AcceptError {
    AcceptError::Persistence(e.to_string())
}

impl InvitationRepo for PgInvitationRepo {
    async fn accept_existing(
        &self,
        audit: &AuditEntry,
        now: Timestamp,
        a: &ExistingAcceptance,
    ) -> Result<(), AcceptError> {
        let mut tx = self.admin.begin().await.map_err(accept_failed)?;
        let invitation = to_uuid(a.invitation.ulid());
        let accepted = accept(&mut tx, invitation, now)
            .await
            .map_err(accept_failed)?
            .ok_or(AcceptError::NotAcceptable)?;
        let inserted = sqlx::query!(
            "INSERT INTO memberships (id, user_id, org_id, team_id, role)
             VALUES ($1, $2, $3, $4, $5) ON CONFLICT DO NOTHING",
            to_uuid(a.membership.ulid()),
            to_uuid(a.user.ulid()),
            accepted.org_id,
            accepted.team_id,
            accepted.role
        )
        .execute(&mut *tx)
        .await
        .map_err(accept_failed)?;
        if inserted.rows_affected() == 0 {
            // Dropping the transaction rolls the acceptance back: the invitation stays pending.
            return Err(AcceptError::AlreadyMember);
        }
        let org = org_id(accepted.org_id);
        bump_org(&mut tx, org).await.map_err(accept_failed)?;
        let details = json!({"user": a.user.to_string(), "role": accepted.role});
        audit_invitation(
            &mut tx,
            audit,
            "invitation.accept_existing",
            (a.invitation, org, accepted.team_id.map(team_id)),
            &details,
        )
        .await
        .map_err(accept_failed)?;
        tx.commit().await.map_err(accept_failed)
    }

    async fn rotate_token(
        &self,
        audit: &AuditEntry,
        id: InvitationId,
        expect: Option<&[u8; 32]>,
        new: &[u8; 32],
        why: TokenRotation,
    ) -> Result<[u8; 32], IdentityRepoError> {
        let mut tx = self.admin.begin().await.map_err(persistence)?;
        let rotated = sqlx::query!(
            r#"WITH previous AS (
                 SELECT id, token_sha256 FROM invitations
                  WHERE id = $1 AND ($2::bytea IS NULL OR token_sha256 = $2)
                    AND accepted_at IS NULL AND revoked_at IS NULL
                  FOR UPDATE)
               UPDATE invitations i SET token_sha256 = $3
                 FROM previous p WHERE i.id = p.id
             RETURNING i.org_id, i.team_id, p.token_sha256 AS "previous!""#,
            to_uuid(id.ulid()),
            expect.map(<[u8; 32]>::as_slice),
            new.as_slice()
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(IdentityRepoError::NotFound)?;
        let previous = <[u8; 32]>::try_from(rotated.previous.as_slice())
            .map_err(|_| persistence("stored token hash has the wrong length"))?;
        let action = match why {
            TokenRotation::Resend => "invitation.resend",
            TokenRotation::UndoResend => "invitation.resend_undelivered",
        };
        audit_invitation(
            &mut tx,
            audit,
            action,
            (id, org_id(rotated.org_id), rotated.team_id.map(team_id)),
            &json!({}),
        )
        .await
        .map_err(persistence)?;
        tx.commit().await.map_err(persistence)?;
        Ok(previous)
    }

    async fn create(
        &self,
        audit: &AuditEntry,
        new: &NewInvitation,
    ) -> Result<InvitationId, IdentityRepoError> {
        if !new.email.is_ascii() || new.email != new.email.to_ascii_lowercase() {
            return Err(IdentityRepoError::Invalid(
                "address is not normalized".to_owned(),
            ));
        }
        let mut tx = self.admin.begin().await.map_err(persistence)?;
        require_live_parents(
            &mut tx,
            to_uuid(new.org.ulid()),
            new.team.map(|t| to_uuid(t.ulid())),
        )
        .await?;
        sqlx::query!(
            "INSERT INTO invitations
               (id, org_id, team_id, email, role, token_sha256, expires_at, created_by)
             VALUES ($1, $2, $3, $4, $5, $6,
                     timestamptz 'epoch' + $7::bigint * interval '1 microsecond', $8)",
            to_uuid(new.id.ulid()),
            to_uuid(new.org.ulid()),
            new.team.map(|t| to_uuid(t.ulid())),
            new.email,
            new.role.name(),
            new.token_sha256.as_slice(),
            ts_to_micros(new.expires_at),
            audit.actor_id
        )
        .execute(&mut *tx)
        .await
        .map_err(invitation_write_error)?;
        let details = json!({"role": new.role.name()});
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
        Ok(new.id)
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

    async fn revoke(&self, audit: &AuditEntry, id: InvitationId) -> Result<(), IdentityRepoError> {
        let mut tx = self.admin.begin().await.map_err(persistence)?;
        let revoked = sqlx::query!(
            "UPDATE invitations SET revoked_at = now()
              WHERE id = $1 AND accepted_at IS NULL AND revoked_at IS NULL
            RETURNING org_id, team_id",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(IdentityRepoError::NotFound)?;
        audit_invitation(
            &mut tx,
            audit,
            "invitation.revoke",
            (id, org_id(revoked.org_id), revoked.team_id.map(team_id)),
            &json!({}),
        )
        .await
        .map_err(persistence)?;
        tx.commit().await.map_err(persistence)
    }

    async fn discard(&self, audit: &AuditEntry, id: InvitationId) -> Result<(), IdentityRepoError> {
        let mut tx = self.admin.begin().await.map_err(persistence)?;
        let removed = sqlx::query!(
            "DELETE FROM invitations
              WHERE id = $1 AND accepted_at IS NULL AND revoked_at IS NULL
            RETURNING org_id, team_id",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(IdentityRepoError::NotFound)?;
        audit_invitation(
            &mut tx,
            audit,
            "invitation.undelivered",
            (id, org_id(removed.org_id), removed.team_id.map(team_id)),
            &json!({}),
        )
        .await
        .map_err(persistence)?;
        tx.commit().await.map_err(persistence)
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
        .map_err(invitation_write_error)?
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
        limit: &LimitContext,
    ) -> Result<(), ClaimError> {
        let mut tx = self.admin.begin().await.map_err(claim_failed)?;
        let invitation = to_uuid(claim.invitation.ulid());
        let Some(accepted) = accept(&mut tx, invitation, now).await? else {
            return Err(classify(&mut tx, invitation, now).await);
        };
        let user = to_uuid(claim.user.ulid());
        sqlx::query!(
            "INSERT INTO users (id, email, password_hash, password_changed_at, home_org_id)
             VALUES ($1, $2, $3, now(), $4)",
            user,
            accepted.email,
            phc,
            accepted.org_id
        )
        .execute(&mut *tx)
        .await
        .map_err(
            |e| match e.as_database_error().and_then(|d| d.code()).as_deref() {
                Some("23505") => ClaimError::AccountExists,
                _ => claim_failed(e),
            },
        )?;
        adjust_usage(&mut tx, UsageChange::Add(limit, audit))
            .await
            .map_err(|e| match e {
                TenancyError::LicenseLimit(rejected) => ClaimError::LicenseLimit(rejected),
                other => claim_failed(other),
            })?;
        sqlx::query!(
            "INSERT INTO memberships (id, user_id, org_id, team_id, role) VALUES ($1, $2, $3, $4, $5)",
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
    email: String,
}

/// Accepts a pending address invitation whose organization and team are live.
async fn accept(
    conn: &mut PgConnection,
    invitation: Uuid,
    now: Timestamp,
) -> Result<Option<Accepted>, ClaimError> {
    let row = sqlx::query!(
        r#"UPDATE invitations
              SET accepted_at = timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
            WHERE id = $1
              AND accepted_at IS NULL AND revoked_at IS NULL
              AND expires_at > timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
              AND EXISTS (SELECT 1 FROM organizations o
                           WHERE o.id = invitations.org_id AND o.deleted_at IS NULL)
              AND (team_id IS NULL OR EXISTS (SELECT 1 FROM teams t
                           WHERE t.id = invitations.team_id AND t.deleted_at IS NULL))
        RETURNING org_id, team_id, role, email AS "email!""#,
        invitation,
        ts_to_micros(now)
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(claim_failed)?;
    Ok(row.map(|r| Accepted {
        org_id: r.org_id,
        team_id: r.team_id,
        role: r.role,
        email: r.email,
    }))
}

/// Why the invitation could not be accepted, read after the conditional update changed nothing.
async fn classify(conn: &mut PgConnection, invitation: Uuid, now: Timestamp) -> ClaimError {
    let state = sqlx::query!(
        r#"SELECT accepted_at IS NOT NULL AS "accepted!", revoked_at IS NOT NULL AS "revoked!",
                  expires_at <= timestamptz 'epoch' + $2::bigint * interval '1 microsecond'
                    AS "expired!"
             FROM invitations WHERE id = $1"#,
        invitation,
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
