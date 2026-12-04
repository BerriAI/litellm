//! Identity configuration writes and the directory read (design §8.21.2, §8.21.3, §8.21.6,
//! §8.21.14; plan Task 16): each write method is one transaction that writes the entity, bumps the
//! configuration revision of the affected scope, and records an `audit_log` row with its
//! `admin_audit` outbox event. Platform-level rows bump the global scope, organization-level rows
//! that organization's. No secret passes through this module: credentials are referenced by id.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use ipnet::IpNet;
use jiff::Timestamp;
use litellm_domain::authz::role_rank;
use litellm_domain::authz::{Role, RoleGrant, RoleScope};
use litellm_domain::credential::CredentialKind;
use litellm_domain::identity::login::{
    ClaimStatus, IdentityChannel, OrgAuthPolicy, claim_expired, may_open_claim, verify_now_due,
};
use litellm_domain::identity::mapping::{MappingMatch, MappingTarget, RoleSync};
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::identity::{AuthSettings, validate_auth_settings};
use litellm_domain::ids::{
    ApiKeyId, CredentialId, EmailDomainClaimId, EventId, IdentityProviderId, JwtKeyMappingId,
    OrgId, ProjectId, RoleMappingId, TeamId, UserId, UserIdentityId,
};
use litellm_domain::license::limits::{LimitCounter, Limits};
use litellm_ports::clock::IdGen;
use litellm_ports::config::ConfigScope;
use litellm_ports::idempotency::{IdempotencyKey, RETENTION};
use litellm_ports::identity::{
    ClaimRow, CredentialRef, DirectoryRows, DomainError, DomainRepo, IdentityAlerts, IdentityRepo,
    IdentityRepoError, JwtKeyMappingPatch, JwtKeyMappingRow, MappedKey, MappingRow, MergeError,
    MergeParty, MergeReport, MergeRequest, NewClaim, NewProvider, OrgIdentityRow, PendingClaim,
    ProviderMode, ProviderPatch, ProviderRow, UserIdentityRepo, UserIdentityRow, VerifyActor,
};
use litellm_ports::jobs::{JobError, LeaderLease};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sqlx::{PgConnection, PgPool, Postgres, Transaction};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::jobs::fence;
use crate::license::{UsageChange, adjust_usage};
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, write_audit_details};

/// Identity configuration persistence through the admin pool.
#[derive(Debug, Clone)]
pub struct PgIdentityRepo {
    pool: PgPool,
}

impl PgIdentityRepo {
    pub fn new(pools: &PgPools) -> PgIdentityRepo {
        PgIdentityRepo {
            pool: pools.admin().clone(),
        }
    }
}

type Tx = Transaction<'static, Postgres>;

fn persistence(e: impl std::fmt::Display) -> IdentityRepoError {
    IdentityRepoError::Persistence(e.to_string())
}

/// Maps constraint violations to caller errors: unique -> `Duplicate`, foreign key and check ->
/// `Invalid`.
fn write_error(e: sqlx::Error) -> IdentityRepoError {
    let classified = e.as_database_error().and_then(|d| {
        let constraint = d.constraint().unwrap_or_default().to_owned();
        match d.code().as_deref() {
            Some("23505") => Some(IdentityRepoError::Duplicate(constraint)),
            Some("23503" | "23514") => Some(IdentityRepoError::Invalid(constraint)),
            _ => None,
        }
    });
    classified.unwrap_or_else(|| persistence(e))
}

async fn begin(pool: &PgPool) -> Result<Tx, IdentityRepoError> {
    pool.begin().await.map_err(persistence)
}

async fn commit(tx: Tx) -> Result<(), IdentityRepoError> {
    tx.commit().await.map_err(persistence)
}

fn scope(owner: Option<OrgId>) -> ConfigScope {
    owner.map_or(ConfigScope::Global, ConfigScope::Org)
}

async fn bump_scope(
    conn: &mut PgConnection,
    owner: Option<OrgId>,
) -> Result<(), IdentityRepoError> {
    bump(conn, &scope(owner))
        .await
        .map(|_| ())
        .map_err(persistence)
}

async fn record(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    action: &str,
    target_kind: &str,
    target_id: String,
    org: Option<OrgId>,
    details: &Value,
) -> Result<(), IdentityRepoError> {
    let what = Audited {
        action,
        target_kind,
        target_id,
        org,
        team: None,
    };
    write_audit_details(conn, audit, what, details)
        .await
        .map_err(persistence)
}

fn org_id(u: Uuid) -> OrgId {
    OrgId::new(from_uuid(u))
}

fn provider_id(u: Uuid) -> IdentityProviderId {
    IdentityProviderId::new(from_uuid(u))
}

fn opt_uuid<T>(id: Option<T>, ulid: impl Fn(&T) -> ulid::Ulid) -> Option<Uuid> {
    id.map(|id| to_uuid(ulid(&id)))
}

fn parse<T: FromStr>(column: &'static str, value: &str) -> Result<T, IdentityRepoError> {
    value
        .parse()
        .map_err(|_| persistence(format!("unreadable {column} value")))
}

fn version(raw: i64) -> Result<u64, IdentityRepoError> {
    u64::try_from(raw).map_err(|_| persistence("negative version"))
}

/// A live record of the idempotency key, or the slot taken for this transaction.
pub(crate) enum Slot {
    Taken,
    Replay(String),
}

/// Takes the caller's idempotency slot for `resource` as the transaction's first write (the P2
/// `take_slot` pattern): a live record of another request is `IdempotencyMismatch`, an expired
/// one is replaced, and a live record of the same request replays its resource id.
pub(crate) async fn take_slot(
    conn: &mut PgConnection,
    idem: &IdempotencyKey,
    resource: &str,
) -> Result<Slot, IdentityRepoError> {
    let retention = i64::try_from(RETENTION.as_micros()).map_err(persistence)?;
    let taken = sqlx::query_scalar!(
        r#"INSERT INTO idempotency_keys
                  (principal_id, key, request_sha256, completed, resource_id, expires_at)
           VALUES ($1, $2, encode($3, 'hex'), true, $4,
                   clock_timestamp() + $5::bigint * interval '1 microsecond')
           ON CONFLICT (principal_id, key) DO UPDATE
              SET request_sha256 = EXCLUDED.request_sha256, completed = true,
                  resource_id = EXCLUDED.resource_id, response = NULL,
                  created_at = clock_timestamp(), expires_at = EXCLUDED.expires_at
            WHERE idempotency_keys.expires_at <= clock_timestamp()
           RETURNING true AS "taken!""#,
        idem.principal_id,
        idem.key,
        &idem.request_sha256[..],
        resource,
        retention
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(persistence)?;
    if taken.is_some() {
        return Ok(Slot::Taken);
    }
    let live = sqlx::query!(
        r#"SELECT request_sha256 = encode($3, 'hex') AS "same!", resource_id
             FROM idempotency_keys WHERE principal_id = $1 AND key = $2"#,
        idem.principal_id,
        idem.key,
        &idem.request_sha256[..]
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(persistence)?
    .ok_or_else(|| persistence("idempotency record vanished while held"))?;
    if !live.same {
        return Err(IdentityRepoError::IdempotencyMismatch);
    }
    live.resource_id
        .map(Slot::Replay)
        .ok_or_else(|| persistence("idempotency record without a resource id"))
}

/// The owner organization of a live provider, locked so it cannot be deleted under the write.
async fn lock_provider(
    conn: &mut PgConnection,
    id: IdentityProviderId,
) -> Result<(Option<OrgId>, ProviderKind), IdentityRepoError> {
    let row = sqlx::query!(
        "SELECT owner_org, kind FROM identity_providers
          WHERE id = $1 AND deleted_at IS NULL FOR KEY SHARE",
        to_uuid(id.ulid())
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(persistence)?
    .ok_or(IdentityRepoError::NotFound)?;
    Ok((row.owner_org.map(org_id), parse("kind", &row.kind)?))
}

/// A mapped key must exist and, for an organization provider, belong to that organization.
async fn check_key_scope(
    conn: &mut PgConnection,
    owner: Option<OrgId>,
    key: ApiKeyId,
) -> Result<(), IdentityRepoError> {
    let key_org = sqlx::query_scalar!(
        "SELECT org_id FROM api_keys WHERE id = $1 AND deleted_at IS NULL FOR KEY SHARE",
        to_uuid(key.ulid())
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(persistence)?
    .map(org_id)
    .ok_or_else(|| IdentityRepoError::Invalid("the mapped key does not exist".to_owned()))?;
    match owner {
        Some(owner) if owner != key_org => Err(IdentityRepoError::Invalid(
            "the mapped key is outside the provider's organization".to_owned(),
        )),
        Some(_) | None => Ok(()),
    }
}

fn changed_fields(p: &ProviderPatch) -> Vec<&'static str> {
    [
        ("name", p.name.is_some()),
        ("enabled", p.enabled.is_some()),
        ("mode", p.mode.is_some()),
        ("config", p.config.is_some()),
        ("credential_id", p.credential_id.is_some()),
        ("aux_credential_id", p.aux_credential_id.is_some()),
        ("max_role", p.max_role.is_some()),
        ("role_sync", p.role_sync.is_some()),
        ("jit_enabled", p.jit_enabled.is_some()),
    ]
    .into_iter()
    .filter_map(|(name, set)| set.then_some(name))
    .collect()
}

async fn fetch_providers(
    conn: &mut PgConnection,
    id: Option<IdentityProviderId>,
    owner: Option<OrgId>,
    enabled_only: bool,
) -> Result<Vec<ProviderRow>, IdentityRepoError> {
    let rows = sqlx::query!(
        "SELECT id, owner_org, name, kind, enabled, mode, config, credential_id, aux_credential_id,
                max_role, role_sync, jit_enabled, created_by_role, version,
                (extract(epoch FROM jwks_refreshed_at) * 1000000)::bigint AS \"jwks_refreshed_us?\"
           FROM identity_providers
          WHERE deleted_at IS NULL
            AND ($1::uuid IS NULL OR id = $1)
            AND ($2::uuid IS NULL OR owner_org = $2)
            AND (NOT $3::boolean OR enabled)
          ORDER BY id",
        opt_uuid(id, |i| i.ulid()),
        opt_uuid(owner, |o| o.ulid()),
        enabled_only
    )
    .fetch_all(conn)
    .await
    .map_err(persistence)?;
    rows.into_iter()
        .map(|r| {
            Ok(ProviderRow {
                id: provider_id(r.id),
                owner_org: r.owner_org.map(org_id),
                name: r.name,
                kind: parse("kind", &r.kind)?,
                enabled: r.enabled,
                mode: parse::<ProviderMode>("mode", &r.mode)?,
                config: r.config,
                credential_id: r.credential_id.map(|c| CredentialId::new(from_uuid(c))),
                aux_credential_id: r.aux_credential_id.map(|c| CredentialId::new(from_uuid(c))),
                max_role: parse("max_role", &r.max_role)?,
                role_sync: parse::<RoleSync>("role_sync", &r.role_sync)?,
                jit_enabled: r.jit_enabled,
                created_by_role: r
                    .created_by_role
                    .as_deref()
                    .map(|role| parse("created_by_role", role))
                    .transpose()?,
                version: version(r.version)?,
                jwks_refreshed_at: r
                    .jwks_refreshed_us
                    .map(ts_from_micros)
                    .transpose()
                    .map_err(persistence)?,
            })
        })
        .collect()
}

async fn fetch_mappings(
    conn: &mut PgConnection,
    provider: Option<IdentityProviderId>,
    enabled_only: bool,
) -> Result<Vec<MappingRow>, IdentityRepoError> {
    let rows = sqlx::query!(
        "SELECT m.id, m.provider_id, m.match_kind, m.match_claim, m.match_value,
                m.target_platform_role, m.target_org_id, m.target_team_id,
                t.org_id AS \"team_org_id?\", m.target_role, m.confirm_platform_role,
                m.created_by_user_id
           FROM idp_role_mappings m
           JOIN identity_providers p ON p.id = m.provider_id
           LEFT JOIN teams t ON t.id = m.target_team_id
          WHERE p.deleted_at IS NULL
            AND ($1::uuid IS NULL OR m.provider_id = $1)
            AND (NOT $2::boolean OR p.enabled)
          ORDER BY m.id",
        opt_uuid(provider, |p| p.ulid()),
        enabled_only
    )
    .fetch_all(conn)
    .await
    .map_err(persistence)?;
    rows.into_iter()
        .map(|r| {
            let role: Option<Role> = r
                .target_role
                .as_deref()
                .map(|role| parse("target_role", role))
                .transpose()?;
            let target = match (
                r.target_platform_role,
                r.target_org_id,
                r.target_team_id,
                role,
            ) {
                (Some(platform), None, None, None) => {
                    MappingTarget::Platform(parse("target_platform_role", &platform)?)
                }
                (None, Some(org), None, Some(role)) => MappingTarget::Org(org_id(org), role),
                (None, None, Some(team), Some(role)) => {
                    let org = r
                        .team_org_id
                        .ok_or_else(|| persistence("mapping team without an organization"))?;
                    MappingTarget::Team(org_id(org), TeamId::new(from_uuid(team)), role)
                }
                _ => return Err(persistence("mapping target violates its check")),
            };
            let match_ = match (r.match_kind.as_str(), r.match_claim) {
                ("group", _) => MappingMatch::Group(r.match_value),
                ("scim_group", _) => MappingMatch::ScimGroup(r.match_value),
                ("claim_value", Some(claim)) => MappingMatch::ClaimValue {
                    claim,
                    value: r.match_value,
                },
                _ => return Err(persistence("mapping match violates its check")),
            };
            Ok(MappingRow {
                id: RoleMappingId::new(from_uuid(r.id)),
                provider_id: provider_id(r.provider_id),
                match_,
                target,
                confirm_platform_role: r.confirm_platform_role,
                created_by_user: r.created_by_user_id.map(|u| UserId::new(from_uuid(u))),
            })
        })
        .collect()
}

async fn fetch_jwt_mappings(
    conn: &mut PgConnection,
    provider: Option<IdentityProviderId>,
    id: Option<JwtKeyMappingId>,
) -> Result<Vec<JwtKeyMappingRow>, IdentityRepoError> {
    let rows = sqlx::query!(
        "SELECT m.id, m.provider_id, m.claim_name, m.claim_value, m.key_id, m.created_by, m.version
           FROM jwt_key_mappings m
           JOIN identity_providers p ON p.id = m.provider_id
          WHERE p.deleted_at IS NULL
            AND ($1::uuid IS NULL OR m.provider_id = $1)
            AND ($2::uuid IS NULL OR m.id = $2)
          ORDER BY m.id",
        opt_uuid(provider, |p| p.ulid()),
        opt_uuid(id, |i| i.ulid())
    )
    .fetch_all(conn)
    .await
    .map_err(persistence)?;
    rows.into_iter()
        .map(|r| {
            Ok(JwtKeyMappingRow {
                id: JwtKeyMappingId::new(from_uuid(r.id)),
                provider_id: provider_id(r.provider_id),
                claim_name: r.claim_name,
                claim_value: r.claim_value,
                key_id: ApiKeyId::new(from_uuid(r.key_id)),
                created_by: r.created_by,
                version: version(r.version)?,
            })
        })
        .collect()
}

async fn read_auth_settings(
    conn: &mut PgConnection,
) -> Result<(AuthSettings, u64), IdentityRepoError> {
    let row = sqlx::query!("SELECT auth, version FROM platform_settings WHERE id = 1")
        .fetch_one(conn)
        .await
        .map_err(persistence)?;
    let settings = validate_auth_settings(&row.auth)
        .map_err(|e| persistence(format!("stored auth settings are invalid: {e}")))?;
    Ok((settings, version(row.version)?))
}

async fn read_orgs(conn: &mut PgConnection) -> Result<Vec<OrgIdentityRow>, IdentityRepoError> {
    let rows = sqlx::query!(
        "SELECT id, auth_policy, allowed_cidrs::text[] AS \"allowed_cidrs?\"
           FROM organizations WHERE deleted_at IS NULL ORDER BY id"
    )
    .fetch_all(conn)
    .await
    .map_err(persistence)?;
    let orgs = rows
        .into_iter()
        .filter_map(|r| {
            let org = org_id(r.id);
            let policy = serde_json::from_value::<OrgAuthPolicy>(r.auth_policy);
            let cidrs: Option<Result<Vec<IpNet>, _>> = r
                .allowed_cidrs
                .map(|list| list.iter().map(|c| c.parse::<IpNet>()).collect());
            match (policy, cidrs.transpose()) {
                (Ok(auth_policy), Ok(allowed_cidrs)) => Some(OrgIdentityRow {
                    org,
                    auth_policy,
                    allowed_cidrs,
                }),
                (Err(_), _) | (_, Err(_)) => {
                    tracing::error!(%org, "an organization's identity settings are unreadable and omitted");
                    None
                }
            }
        })
        .collect();
    Ok(orgs)
}

fn mapping_columns(
    target: &MappingTarget,
) -> (
    Option<&'static str>,
    Option<OrgId>,
    Option<TeamId>,
    Option<&'static str>,
) {
    match target {
        MappingTarget::Platform(role) => (Some(role.name()), None, None, None),
        MappingTarget::Org(org, role) => (None, Some(*org), None, Some(role.name())),
        MappingTarget::Team(_, team, role) => (None, None, Some(*team), Some(role.name())),
    }
}

fn match_columns(m: &MappingMatch) -> (&'static str, Option<&str>, &str) {
    match m {
        MappingMatch::Group(value) => ("group", None, value),
        MappingMatch::ScimGroup(value) => ("scim_group", None, value),
        MappingMatch::ClaimValue { claim, value } => ("claim_value", Some(claim), value),
    }
}

impl IdentityRepo for PgIdentityRepo {
    async fn create_provider(
        &self,
        audit: &AuditEntry,
        p: &NewProvider,
        idem: Option<&IdempotencyKey>,
    ) -> Result<IdentityProviderId, IdentityRepoError> {
        let mut tx = begin(&self.pool).await?;
        if let Some(idem) = idem
            && let Slot::Replay(stored) = take_slot(&mut tx, idem, &p.id.to_string()).await?
        {
            return stored
                .parse()
                .map_err(|_| persistence("unreadable idempotent provider id"));
        }
        let d = &p.draft;
        sqlx::query!(
            "INSERT INTO identity_providers
               (id, owner_org, name, kind, enabled, mode, config, credential_id, aux_credential_id,
                max_role, role_sync, jit_enabled, jwt_issuer, jwt_audience,
                created_by_user_id, created_by_role)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12,
                     CASE WHEN $4 = 'jwt' THEN $7::jsonb->>'issuer' END,
                     CASE WHEN $4 = 'jwt' THEN $7::jsonb->>'audience' END, $13, $14)",
            to_uuid(p.id.ulid()),
            opt_uuid(d.owner_org, |o| o.ulid()),
            d.name,
            d.kind.name(),
            d.enabled,
            d.mode.name(),
            d.config,
            opt_uuid(d.credential_id, |c| c.ulid()),
            opt_uuid(d.aux_credential_id, |c| c.ulid()),
            d.max_role.name(),
            d.role_sync.name(),
            d.jit_enabled,
            opt_uuid(p.created_by_user, |u| u.ulid()),
            p.created_by_role.map(|r| r.name())
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        bump_scope(&mut tx, d.owner_org).await?;
        let details = json!({"kind": d.kind.name(), "name": d.name, "enabled": d.enabled});
        record(
            &mut tx,
            audit,
            "identity_provider.create",
            "identity_provider",
            p.id.to_string(),
            d.owner_org,
            &details,
        )
        .await?;
        commit(tx).await?;
        Ok(p.id)
    }

    async fn update_provider(
        &self,
        audit: &AuditEntry,
        id: IdentityProviderId,
        expected_version: u64,
        patch: &ProviderPatch,
    ) -> Result<u64, IdentityRepoError> {
        let expected = i64::try_from(expected_version).map_err(persistence)?;
        let mut tx = begin(&self.pool).await?;
        let updated = sqlx::query!(
            "UPDATE identity_providers SET
               name = COALESCE($3, name), enabled = COALESCE($4, enabled),
               mode = COALESCE($5, mode), config = COALESCE($6, config),
               credential_id = CASE WHEN $7 THEN $8 ELSE credential_id END,
               aux_credential_id = CASE WHEN $9 THEN $10 ELSE aux_credential_id END,
               max_role = COALESCE($11, max_role), role_sync = COALESCE($12, role_sync),
               jit_enabled = COALESCE($13, jit_enabled),
               jwt_issuer = CASE WHEN kind = 'jwt' THEN COALESCE($6::jsonb->>'issuer', jwt_issuer)
                                 ELSE jwt_issuer END,
               jwt_audience = CASE WHEN kind = 'jwt' THEN COALESCE($6::jsonb->>'audience', jwt_audience)
                                   ELSE jwt_audience END,
               updated_at = now(), version = version + 1
             WHERE id = $1 AND version = $2 AND deleted_at IS NULL
             RETURNING owner_org, version",
            to_uuid(id.ulid()),
            expected,
            patch.name,
            patch.enabled,
            patch.mode.map(|m| m.name()),
            patch.config,
            patch.credential_id.is_some(),
            patch.credential_id.flatten().map(|c| to_uuid(c.ulid())),
            patch.aux_credential_id.is_some(),
            patch.aux_credential_id.flatten().map(|c| to_uuid(c.ulid())),
            patch.max_role.map(|r| r.name()),
            patch.role_sync.map(|r| r.name()),
            patch.jit_enabled
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_error)?;
        let Some(updated) = updated else {
            let exists = sqlx::query_scalar!(
                "SELECT true AS \"exists!\" FROM identity_providers
                  WHERE id = $1 AND deleted_at IS NULL",
                to_uuid(id.ulid())
            )
            .fetch_optional(&mut *tx)
            .await
            .map_err(persistence)?;
            return Err(if exists.is_some() {
                IdentityRepoError::VersionConflict
            } else {
                IdentityRepoError::NotFound
            });
        };
        let owner = updated.owner_org.map(org_id);
        bump_scope(&mut tx, owner).await?;
        let details = json!({"changed": changed_fields(patch)});
        record(
            &mut tx,
            audit,
            "identity_provider.update",
            "identity_provider",
            id.to_string(),
            owner,
            &details,
        )
        .await?;
        commit(tx).await?;
        version(updated.version)
    }

    async fn mark_jwks_refreshed(
        &self,
        audit: &AuditEntry,
        id: IdentityProviderId,
        at: Timestamp,
    ) -> Result<(), IdentityRepoError> {
        let mut tx = begin(&self.pool).await?;
        let owner = sqlx::query!(
            "UPDATE identity_providers
                SET jwks_refreshed_at = GREATEST(
                        jwks_refreshed_at, 'epoch'::timestamptz + $2::bigint * interval '1 microsecond')
              WHERE id = $1 AND deleted_at IS NULL RETURNING owner_org",
            to_uuid(id.ulid()),
            ts_to_micros(at)
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(IdentityRepoError::NotFound)?
        .owner_org
        .map(org_id);
        bump_scope(&mut tx, owner).await?;
        record(
            &mut tx,
            audit,
            "identity_provider.jwks_refresh",
            "identity_provider",
            id.to_string(),
            owner,
            &json!({}),
        )
        .await?;
        commit(tx).await
    }

    async fn delete_provider(
        &self,
        audit: &AuditEntry,
        id: IdentityProviderId,
    ) -> Result<(), IdentityRepoError> {
        let mut tx = begin(&self.pool).await?;
        let owner = sqlx::query!(
            "UPDATE identity_providers
                SET deleted_at = now(), enabled = false, updated_at = now(), version = version + 1
              WHERE id = $1 AND deleted_at IS NULL RETURNING owner_org",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(IdentityRepoError::NotFound)?
        .owner_org
        .map(org_id);
        let tokens = sqlx::query!(
            "DELETE FROM scim_tokens WHERE provider_id = $1",
            to_uuid(id.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?
        .rows_affected();
        let mappings = sqlx::query!(
            "DELETE FROM jwt_key_mappings WHERE provider_id = $1",
            to_uuid(id.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?
        .rows_affected();
        bump_scope(&mut tx, owner).await?;
        let details = json!({"deleted_scim_tokens": tokens, "deleted_jwt_key_mappings": mappings});
        record(
            &mut tx,
            audit,
            "identity_provider.delete",
            "identity_provider",
            id.to_string(),
            owner,
            &details,
        )
        .await?;
        commit(tx).await
    }

    async fn list_providers(
        &self,
        owner: Option<OrgId>,
    ) -> Result<Vec<ProviderRow>, IdentityRepoError> {
        let mut conn = self.pool.acquire().await.map_err(persistence)?;
        fetch_providers(&mut conn, None, owner, false).await
    }

    async fn get_provider(&self, id: IdentityProviderId) -> Result<ProviderRow, IdentityRepoError> {
        let mut conn = self.pool.acquire().await.map_err(persistence)?;
        fetch_providers(&mut conn, Some(id), None, false)
            .await?
            .into_iter()
            .next()
            .ok_or(IdentityRepoError::NotFound)
    }

    async fn create_mapping(
        &self,
        audit: &AuditEntry,
        m: &MappingRow,
        idem: Option<&IdempotencyKey>,
    ) -> Result<RoleMappingId, IdentityRepoError> {
        let mut tx = begin(&self.pool).await?;
        if let Some(idem) = idem
            && let Slot::Replay(stored) = take_slot(&mut tx, idem, &m.id.to_string()).await?
        {
            return stored
                .parse()
                .map_err(|_| persistence("unreadable idempotent mapping id"));
        }
        let (owner, _) = lock_provider(&mut tx, m.provider_id).await?;
        let (kind, claim, value) = match_columns(&m.match_);
        let (platform_role, target_org, target_team, target_role) = mapping_columns(&m.target);
        sqlx::query!(
            "INSERT INTO idp_role_mappings
               (id, provider_id, match_kind, match_claim, match_value, target_platform_role,
                target_org_id, target_team_id, target_role, confirm_platform_role, created_by_user_id)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)",
            to_uuid(m.id.ulid()),
            to_uuid(m.provider_id.ulid()),
            kind,
            claim,
            value,
            platform_role,
            opt_uuid(target_org, |o| o.ulid()),
            opt_uuid(target_team, |t| t.ulid()),
            target_role,
            m.confirm_platform_role,
            opt_uuid(m.created_by_user, |u| u.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        bump_scope(&mut tx, owner).await?;
        let details = json!({
            "provider_id": m.provider_id.to_string(),
            "confirm_platform_role": m.confirm_platform_role,
            "target_role": m.target.role().name(),
        });
        record(
            &mut tx,
            audit,
            "idp_role_mapping.create",
            "idp_role_mapping",
            m.id.to_string(),
            owner,
            &details,
        )
        .await?;
        commit(tx).await?;
        Ok(m.id)
    }

    async fn delete_mapping(
        &self,
        audit: &AuditEntry,
        provider: IdentityProviderId,
        id: RoleMappingId,
    ) -> Result<(), IdentityRepoError> {
        let mut tx = begin(&self.pool).await?;
        let (owner, _) = lock_provider(&mut tx, provider).await?;
        let deleted = sqlx::query!(
            "DELETE FROM idp_role_mappings WHERE id = $1 AND provider_id = $2",
            to_uuid(id.ulid()),
            to_uuid(provider.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?
        .rows_affected();
        if deleted == 0 {
            return Err(IdentityRepoError::NotFound);
        }
        bump_scope(&mut tx, owner).await?;
        let details = json!({"provider_id": provider.to_string()});
        record(
            &mut tx,
            audit,
            "idp_role_mapping.delete",
            "idp_role_mapping",
            id.to_string(),
            owner,
            &details,
        )
        .await?;
        commit(tx).await
    }

    async fn list_mappings(
        &self,
        provider: IdentityProviderId,
    ) -> Result<Vec<MappingRow>, IdentityRepoError> {
        let mut conn = self.pool.acquire().await.map_err(persistence)?;
        fetch_mappings(&mut conn, Some(provider), false).await
    }

    async fn create_jwt_key_mapping(
        &self,
        audit: &AuditEntry,
        m: &JwtKeyMappingRow,
        idem: Option<&IdempotencyKey>,
    ) -> Result<JwtKeyMappingId, IdentityRepoError> {
        let mut tx = begin(&self.pool).await?;
        if let Some(idem) = idem
            && let Slot::Replay(stored) = take_slot(&mut tx, idem, &m.id.to_string()).await?
        {
            return stored
                .parse()
                .map_err(|_| persistence("unreadable idempotent mapping id"));
        }
        let (owner, kind) = lock_provider(&mut tx, m.provider_id).await?;
        if kind != ProviderKind::Jwt {
            return Err(IdentityRepoError::Invalid(
                "only a jwt provider maps claims to keys".to_owned(),
            ));
        }
        check_key_scope(&mut tx, owner, m.key_id).await?;
        sqlx::query!(
            "INSERT INTO jwt_key_mappings (id, provider_id, claim_name, claim_value, key_id, created_by)
             VALUES ($1, $2, $3, $4, $5, $6)",
            to_uuid(m.id.ulid()),
            to_uuid(m.provider_id.ulid()),
            m.claim_name,
            m.claim_value,
            to_uuid(m.key_id.ulid()),
            m.created_by
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        bump_scope(&mut tx, owner).await?;
        let details =
            json!({"provider_id": m.provider_id.to_string(), "key_id": m.key_id.to_string()});
        record(
            &mut tx,
            audit,
            "jwt_key_mapping.create",
            "jwt_key_mapping",
            m.id.to_string(),
            owner,
            &details,
        )
        .await?;
        commit(tx).await?;
        Ok(m.id)
    }

    async fn update_jwt_key_mapping(
        &self,
        audit: &AuditEntry,
        id: JwtKeyMappingId,
        expected_version: u64,
        patch: &JwtKeyMappingPatch,
    ) -> Result<u64, IdentityRepoError> {
        let expected = i64::try_from(expected_version).map_err(persistence)?;
        let mut tx = begin(&self.pool).await?;
        let current = sqlx::query!(
            "SELECT provider_id, version FROM jwt_key_mappings WHERE id = $1 FOR UPDATE",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(IdentityRepoError::NotFound)?;
        let provider = provider_id(current.provider_id);
        let (owner, _) = lock_provider(&mut tx, provider).await?;
        if current.version != expected {
            return Err(IdentityRepoError::VersionConflict);
        }
        if let Some(key) = patch.key_id {
            check_key_scope(&mut tx, owner, key).await?;
        }
        let new_version = sqlx::query_scalar!(
            "UPDATE jwt_key_mappings SET
               claim_name = COALESCE($2, claim_name), claim_value = COALESCE($3, claim_value),
               key_id = COALESCE($4, key_id), version = version + 1
             WHERE id = $1 RETURNING version",
            to_uuid(id.ulid()),
            patch.claim_name,
            patch.claim_value,
            opt_uuid(patch.key_id, |k| k.ulid())
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(write_error)?;
        bump_scope(&mut tx, owner).await?;
        let details = json!({"provider_id": provider.to_string()});
        record(
            &mut tx,
            audit,
            "jwt_key_mapping.update",
            "jwt_key_mapping",
            id.to_string(),
            owner,
            &details,
        )
        .await?;
        commit(tx).await?;
        version(new_version)
    }

    async fn delete_jwt_key_mapping(
        &self,
        audit: &AuditEntry,
        id: JwtKeyMappingId,
        key: ApiKeyId,
    ) -> Result<(), IdentityRepoError> {
        let mut tx = begin(&self.pool).await?;
        let deleted = sqlx::query_scalar!(
            "DELETE FROM jwt_key_mappings WHERE id = $1 AND key_id = $2 RETURNING provider_id",
            to_uuid(id.ulid()),
            to_uuid(key.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?;
        let Some(provider) = deleted.map(provider_id) else {
            let exists = sqlx::query_scalar!(
                "SELECT true AS \"exists!\" FROM jwt_key_mappings WHERE id = $1",
                to_uuid(id.ulid())
            )
            .fetch_optional(&mut *tx)
            .await
            .map_err(persistence)?;
            return Err(if exists.is_some() {
                IdentityRepoError::VersionConflict
            } else {
                IdentityRepoError::NotFound
            });
        };
        let owner = sqlx::query_scalar!(
            "SELECT owner_org FROM identity_providers WHERE id = $1",
            to_uuid(provider.ulid())
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(persistence)?
        .map(org_id);
        bump_scope(&mut tx, owner).await?;
        let details = json!({"provider_id": provider.to_string()});
        record(
            &mut tx,
            audit,
            "jwt_key_mapping.delete",
            "jwt_key_mapping",
            id.to_string(),
            owner,
            &details,
        )
        .await?;
        commit(tx).await
    }

    async fn list_jwt_key_mappings(
        &self,
        provider: IdentityProviderId,
    ) -> Result<Vec<JwtKeyMappingRow>, IdentityRepoError> {
        let mut conn = self.pool.acquire().await.map_err(persistence)?;
        fetch_jwt_mappings(&mut conn, Some(provider), None).await
    }

    async fn get_jwt_key_mapping(
        &self,
        id: JwtKeyMappingId,
    ) -> Result<JwtKeyMappingRow, IdentityRepoError> {
        let mut conn = self.pool.acquire().await.map_err(persistence)?;
        fetch_jwt_mappings(&mut conn, None, Some(id))
            .await?
            .into_iter()
            .next()
            .ok_or(IdentityRepoError::NotFound)
    }

    async fn get_auth_settings(&self) -> Result<(AuthSettings, u64), IdentityRepoError> {
        let mut conn = self.pool.acquire().await.map_err(persistence)?;
        read_auth_settings(&mut conn).await
    }

    async fn update_auth_settings(
        &self,
        audit: &AuditEntry,
        expected_version: u64,
        settings: &AuthSettings,
        confirmed_lockout: bool,
    ) -> Result<u64, IdentityRepoError> {
        let expected = i64::try_from(expected_version).map_err(persistence)?;
        let stored = serde_json::to_value(settings).map_err(persistence)?;
        let mut tx = begin(&self.pool).await?;
        let new_version = sqlx::query_scalar!(
            "UPDATE platform_settings SET auth = $2, version = version + 1, updated_at = now()
              WHERE id = 1 AND version = $1 RETURNING version",
            expected,
            stored
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(IdentityRepoError::VersionConflict)?;
        bump_scope(&mut tx, None).await?;
        record(
            &mut tx,
            audit,
            "platform_settings.auth_update",
            "platform_settings",
            "1".to_owned(),
            None,
            &if confirmed_lockout {
                json!({"confirmed_lockout": true})
            } else {
                json!({})
            },
        )
        .await?;
        commit(tx).await?;
        version(new_version)
    }

    async fn get_auth_policy(&self, org: OrgId) -> Result<OrgAuthPolicy, IdentityRepoError> {
        let raw = sqlx::query_scalar!(
            "SELECT auth_policy FROM organizations WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(org.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(IdentityRepoError::NotFound)?;
        serde_json::from_value(raw).map_err(|_| persistence("stored auth policy is unreadable"))
    }

    async fn put_auth_policy(
        &self,
        audit: &AuditEntry,
        org: OrgId,
        policy: &OrgAuthPolicy,
    ) -> Result<(), IdentityRepoError> {
        let stored = serde_json::to_value(policy).map_err(persistence)?;
        let mut tx = begin(&self.pool).await?;
        sqlx::query_scalar!(
            "UPDATE organizations SET auth_policy = $2, updated_at = now()
              WHERE id = $1 AND deleted_at IS NULL RETURNING id",
            to_uuid(org.ulid()),
            stored
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(IdentityRepoError::NotFound)?;
        bump_scope(&mut tx, Some(org)).await?;
        let details = json!({
            "sso_enforced": policy.sso_enforced,
            "allowed_providers": policy.allowed_providers.len(),
        });
        record(
            &mut tx,
            audit,
            "organization.auth_policy_update",
            "organization",
            org.to_string(),
            Some(org),
            &details,
        )
        .await?;
        commit(tx).await
    }

    async fn load_directory(&self) -> Result<DirectoryRows, IdentityRepoError> {
        let mut tx = begin(&self.pool).await?;
        sqlx::query!("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .execute(&mut *tx)
            .await
            .map_err(persistence)?;
        let providers = fetch_providers(&mut tx, None, None, true).await?;
        let mappings = fetch_mappings(&mut tx, None, true).await?;
        let (settings, _) = read_auth_settings(&mut tx).await?;
        let orgs = read_orgs(&mut tx).await?;
        commit(tx).await?;
        Ok(DirectoryRows {
            providers,
            mappings,
            settings,
            orgs,
        })
    }

    async fn team_orgs(
        &self,
        teams: &[TeamId],
    ) -> Result<BTreeMap<TeamId, OrgId>, IdentityRepoError> {
        let ids: Vec<Uuid> = teams.iter().map(|t| to_uuid(t.ulid())).collect();
        let rows = sqlx::query!(
            "SELECT id, org_id FROM teams WHERE id = ANY($1) AND deleted_at IS NULL",
            &ids
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(rows
            .into_iter()
            .map(|r| (TeamId::new(from_uuid(r.id)), org_id(r.org_id)))
            .collect())
    }

    async fn credential_ref(&self, id: CredentialId) -> Result<CredentialRef, IdentityRepoError> {
        let row = sqlx::query!(
            "SELECT owner_org, credential_kind FROM credentials WHERE id = $1",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(IdentityRepoError::NotFound)?;
        Ok(CredentialRef {
            owner_org: row.owner_org.map(org_id),
            kind: parse::<CredentialKind>("credential_kind", &row.credential_kind)?,
        })
    }

    async fn mapped_key(&self, key: ApiKeyId) -> Result<MappedKey, IdentityRepoError> {
        let mut conn = self.pool.acquire().await.map_err(persistence)?;
        let k = sqlx::query!(
            r#"SELECT org_id, team_id, project_id, owner_user_id, owner_service_account_id,
                      (state IN ('active', 'rotating')
                       AND (expires_at IS NULL OR expires_at > now())) AS "active!"
               FROM api_keys WHERE id = $1 AND deleted_at IS NULL"#,
            to_uuid(key.ulid())
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(persistence)?
        .ok_or(IdentityRepoError::NotFound)?;
        let org = org_id(k.org_id);
        let held = match (k.owner_user_id, k.owner_service_account_id) {
            (Some(user), _) => user_grants(&mut conn, user).await?,
            (None, Some(sa)) => {
                service_account_grants(&mut conn, sa, k.team_id, k.project_id, org).await?
            }
            (None, None) => Vec::new(),
        };
        Ok(MappedKey {
            org,
            team: TeamId::new(from_uuid(k.team_id)),
            active: k.active,
            owner_user: k.owner_user_id.map(|u| UserId::new(from_uuid(u))),
            held,
        })
    }
}

/// Every role row of `user`: the platform role and each membership with its organization.
pub(crate) async fn user_grants(
    conn: &mut PgConnection,
    user: Uuid,
) -> Result<Vec<(RoleGrant, Option<OrgId>)>, IdentityRepoError> {
    let platform = sqlx::query_scalar!("SELECT platform_role FROM users WHERE id = $1", user)
        .fetch_one(&mut *conn)
        .await
        .map_err(persistence)?;
    let memberships = sqlx::query!(
        "SELECT role, org_id, team_id, project_id FROM memberships WHERE user_id = $1",
        user
    )
    .fetch_all(&mut *conn)
    .await
    .map_err(persistence)?;
    let mut held = Vec::new();
    if let Some(name) = platform {
        held.push((
            RoleGrant {
                role: parse("platform_role", &name)?,
                scope: RoleScope::Platform,
            },
            None,
        ));
    }
    for m in memberships {
        let org = org_id(m.org_id);
        let scope = match (m.project_id, m.team_id) {
            (Some(p), _) => RoleScope::Project(ProjectId::new(from_uuid(p))),
            (None, Some(t)) => RoleScope::Team(TeamId::new(from_uuid(t))),
            (None, None) => RoleScope::Org(org),
        };
        held.push((
            RoleGrant {
                role: parse("role", &m.role)?,
                scope,
            },
            Some(org),
        ));
    }
    Ok(held)
}

/// The role row a ServiceAccount's key is bound to: its role at the key's project, else team.
async fn service_account_grants(
    conn: &mut PgConnection,
    service_account: Uuid,
    team: Uuid,
    project: Option<Uuid>,
    org: OrgId,
) -> Result<Vec<(RoleGrant, Option<OrgId>)>, IdentityRepoError> {
    let role = sqlx::query_scalar!(
        "SELECT role FROM service_accounts WHERE id = $1",
        service_account
    )
    .fetch_one(conn)
    .await
    .map_err(persistence)?;
    let scope = match project {
        Some(p) => RoleScope::Project(ProjectId::new(from_uuid(p))),
        None => RoleScope::Team(TeamId::new(from_uuid(team))),
    };
    Ok(vec![(
        RoleGrant {
            role: parse("role", &role)?,
            scope,
        },
        Some(org),
    )])
}

fn domain_db(e: impl std::fmt::Display) -> DomainError {
    DomainError::Persistence(e.to_string())
}

fn domain_fenced(e: JobError) -> DomainError {
    match e {
        fenced @ JobError::Fenced { .. } => DomainError::Fenced(fenced),
        other => domain_db(other),
    }
}

fn claim_status(name: &str) -> Result<ClaimStatus, DomainError> {
    name.parse()
        .map_err(|_| domain_db("unreadable org_email_domains status"))
}

fn claim_time(us: Option<i64>) -> Result<Option<Timestamp>, DomainError> {
    us.map(ts_from_micros).transpose().map_err(domain_db)
}

async fn bump_claim_org(conn: &mut PgConnection, org: Uuid) -> Result<(), DomainError> {
    bump(conn, &ConfigScope::Org(org_id(org)))
        .await
        .map(drop)
        .map_err(domain_db)
}

async fn audit_claim(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    action: &str,
    (id, org): (Uuid, Uuid),
    details: &Value,
) -> Result<(), DomainError> {
    let what = Audited {
        action,
        target_kind: "org_email_domain",
        target_id: EmailDomainClaimId::new(from_uuid(id)).to_string(),
        org: Some(org_id(org)),
        team: None,
    };
    write_audit_details(conn, audit, what, details)
        .await
        .map_err(domain_db)
}

/// Organization e-mail domain claims through the admin pool; the verification task's writes run
/// on the jobs pool and start with [`fence`].
#[derive(Clone)]
pub struct PgDomainRepo {
    admin: PgPool,
    jobs: PgPool,
    ids: Arc<dyn IdGen>,
}

impl PgDomainRepo {
    pub fn new(pools: &PgPools, ids: Arc<dyn IdGen>) -> PgDomainRepo {
        PgDomainRepo {
            admin: pools.admin().clone(),
            jobs: pools.jobs().clone(),
            ids,
        }
    }

    fn system_audit(&self, lease: &LeaderLease) -> AuditEntry {
        AuditEntry {
            id: EventId::new(self.ids.ulid()),
            actor_kind: AuditActorKind::System,
            actor_id: lease.job.0.to_owned(),
        }
    }

    async fn select(
        &self,
        id: Option<Uuid>,
        org: Option<Uuid>,
    ) -> Result<Vec<ClaimRow>, DomainError> {
        sqlx::query!(
            r#"SELECT id, domain, org_id, status, requested_by_user_id, challenge_token, verified_by,
                      (extract(epoch from verified_at) * 1000000)::bigint AS verified_us,
                      (extract(epoch from last_checked_at) * 1000000)::bigint AS checked_us
                 FROM org_email_domains
                WHERE ($1::uuid IS NULL OR id = $1) AND ($2::uuid IS NULL OR org_id = $2)
                ORDER BY created_at, id"#,
            id,
            org
        )
        .fetch_all(&self.admin)
        .await
        .map_err(domain_db)?
        .into_iter()
        .map(|r| {
            let status = claim_status(&r.status)?;
            Ok(ClaimRow {
                id: EmailDomainClaimId::new(from_uuid(r.id)),
                org: org_id(r.org_id),
                domain: r.domain,
                status,
                requested_by: r
                    .requested_by_user_id
                    .map(|u| UserId::new(from_uuid(u))),
                verified_at: claim_time(r.verified_us)?,
                verified_by: r.verified_by,
                last_checked_at: claim_time(r.checked_us)?,
                challenge_token: (status == ClaimStatus::Pending)
                    .then(|| SecretValue::new(r.challenge_token)),
            })
        })
        .collect()
    }
}

impl DomainRepo for PgDomainRepo {
    async fn claim(
        &self,
        audit: &AuditEntry,
        claim: &NewClaim,
    ) -> Result<EmailDomainClaimId, DomainError> {
        let mut tx = self.admin.begin().await.map_err(domain_db)?;
        let org = to_uuid(claim.org.ulid());
        sqlx::query_scalar!(
            "SELECT id FROM organizations WHERE id = $1 AND deleted_at IS NULL
               FOR NO KEY UPDATE",
            org
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(domain_db)?
        .ok_or(DomainError::NotFound)?;
        let pending = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM org_email_domains
                WHERE org_id = $1 AND status = 'pending'"#,
            org
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(domain_db)?;
        if !may_open_claim(u32::try_from(pending).unwrap_or(u32::MAX)) {
            return Err(DomainError::TooManyPending);
        }
        let inserted = sqlx::query!(
            "INSERT INTO org_email_domains
               (id, domain, org_id, status, challenge_token, requested_by_user_id)
             SELECT $1, $2, o.id, 'pending', $4, $5
               FROM organizations o WHERE o.id = $3 AND o.deleted_at IS NULL",
            to_uuid(claim.id.ulid()),
            claim.domain,
            to_uuid(claim.org.ulid()),
            claim.challenge_token.expose(),
            opt_uuid(claim.requested_by, |u| u.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(|e| match e.as_database_error() {
            Some(d) if d.code().as_deref() == Some("23505") => DomainError::AlreadyClaimed,
            Some(d) if d.code().as_deref() == Some("23514") => DomainError::Invalid,
            _ => domain_db(e),
        })?;
        if inserted.rows_affected() == 0 {
            return Err(DomainError::NotFound);
        }
        let details = json!({ "domain": claim.domain, "org": claim.org.to_string() });
        let ids = (to_uuid(claim.id.ulid()), to_uuid(claim.org.ulid()));
        audit_claim(&mut tx, audit, "email_domain.claim", ids, &details).await?;
        tx.commit().await.map_err(domain_db)?;
        Ok(claim.id)
    }

    async fn get(&self, id: EmailDomainClaimId) -> Result<ClaimRow, DomainError> {
        self.select(Some(to_uuid(id.ulid())), None)
            .await?
            .into_iter()
            .next()
            .ok_or(DomainError::NotFound)
    }

    async fn list(&self, org: Option<OrgId>) -> Result<Vec<ClaimRow>, DomainError> {
        self.select(None, opt_uuid(org, |o| o.ulid())).await
    }

    async fn pending(&self, limit: u32) -> Result<Vec<PendingClaim>, DomainError> {
        Ok(sqlx::query!(
            "SELECT id, org_id, domain, challenge_token FROM org_email_domains
              WHERE status = 'pending'
              ORDER BY COALESCE(last_checked_at, created_at), id LIMIT $1",
            i64::from(limit)
        )
        .fetch_all(&self.jobs)
        .await
        .map_err(domain_db)?
        .into_iter()
        .map(|r| PendingClaim {
            id: EmailDomainClaimId::new(from_uuid(r.id)),
            org: org_id(r.org_id),
            domain: r.domain,
            challenge_token: SecretValue::new(r.challenge_token),
        })
        .collect())
    }

    async fn mark_verified(
        &self,
        actor: VerifyActor<'_>,
        id: EmailDomainClaimId,
    ) -> Result<(), DomainError> {
        let (pool, verified_by, audit) = match actor {
            VerifyActor::Lease(lease) => (&self.jobs, "dns".to_owned(), self.system_audit(lease)),
            VerifyActor::Dns(audit) => (&self.admin, "dns".to_owned(), audit.clone()),
            VerifyActor::Manual(audit) => (
                &self.admin,
                format!("manual:{}", audit.actor_id),
                audit.clone(),
            ),
        };
        let mut tx = pool.begin().await.map_err(domain_db)?;
        if let VerifyActor::Lease(lease) = actor {
            fence(&mut tx, lease).await.map_err(domain_fenced)?;
        }
        let claim = to_uuid(id.ulid());
        let row = sqlx::query!(
            "UPDATE org_email_domains
                SET status = 'verified', verified_at = now(), verified_by = $2,
                    last_checked_at = now()
              WHERE id = $1 AND status = 'pending'
          RETURNING org_id, domain",
            claim,
            verified_by
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(domain_db)?
        .ok_or(DomainError::NotFound)?;
        bump_claim_org(&mut tx, row.org_id).await?;
        let details = json!({ "domain": row.domain, "verified_by": verified_by });
        audit_claim(
            &mut tx,
            &audit,
            "email_domain.verify",
            (claim, row.org_id),
            &details,
        )
        .await?;
        tx.commit().await.map_err(domain_db)
    }

    async fn mark_checked(
        &self,
        lease: &LeaderLease,
        id: EmailDomainClaimId,
    ) -> Result<(), DomainError> {
        let mut tx = self.jobs.begin().await.map_err(domain_db)?;
        fence(&mut tx, lease).await.map_err(domain_fenced)?;
        sqlx::query!(
            "UPDATE org_email_domains SET last_checked_at = now()
              WHERE id = $1 AND status = 'pending'",
            to_uuid(id.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(domain_db)?;
        tx.commit().await.map_err(domain_db)
    }

    async fn expire_pending(&self, lease: &LeaderLease) -> Result<u64, DomainError> {
        let mut tx = self.jobs.begin().await.map_err(domain_db)?;
        fence(&mut tx, lease).await.map_err(domain_fenced)?;
        let expired: Vec<_> = sqlx::query!(
            r#"SELECT id, org_id, domain,
                      (extract(epoch from (now() - created_at)) * 1000000)::bigint AS "age_us!"
                 FROM org_email_domains WHERE status = 'pending' ORDER BY id FOR UPDATE"#
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(domain_db)?
        .into_iter()
        .filter(|r| claim_expired(Duration::from_micros(u64::try_from(r.age_us).unwrap_or(0))))
        .collect();
        let mut orgs = BTreeSet::new();
        for claim in &expired {
            sqlx::query!(
                "UPDATE org_email_domains SET status = 'revoked' WHERE id = $1",
                claim.id
            )
            .execute(&mut *tx)
            .await
            .map_err(domain_db)?;
            orgs.insert(claim.org_id);
            let details = json!({ "domain": claim.domain, "reason": "pending_ttl" });
            audit_claim(
                &mut tx,
                &self.system_audit(lease),
                "email_domain.expire",
                (claim.id, claim.org_id),
                &details,
            )
            .await?;
        }
        for org in orgs {
            bump_claim_org(&mut tx, org).await?;
        }
        tx.commit().await.map_err(domain_db)?;
        u64::try_from(expired.len()).map_err(domain_db)
    }

    async fn reserve_check(&self, id: EmailDomainClaimId) -> Result<bool, DomainError> {
        let mut tx = self.admin.begin().await.map_err(domain_db)?;
        let claim = to_uuid(id.ulid());
        let Some(row) = sqlx::query!(
            r#"SELECT (extract(epoch from (now() - last_checked_at)) * 1000000)::bigint AS since_us
                 FROM org_email_domains WHERE id = $1 AND status = 'pending' FOR UPDATE"#,
            claim
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(domain_db)?
        else {
            return Ok(false);
        };
        let since = row
            .since_us
            .map(|us| Duration::from_micros(u64::try_from(us).unwrap_or(0)));
        if !verify_now_due(since) {
            return Ok(false);
        }
        sqlx::query!(
            "UPDATE org_email_domains SET last_checked_at = now() WHERE id = $1",
            claim
        )
        .execute(&mut *tx)
        .await
        .map_err(domain_db)?;
        tx.commit().await.map_err(domain_db)?;
        Ok(true)
    }

    async fn revoke(
        &self,
        audit: &AuditEntry,
        id: EmailDomainClaimId,
        judged: ClaimStatus,
    ) -> Result<(), DomainError> {
        let mut tx = self.admin.begin().await.map_err(domain_db)?;
        let claim = to_uuid(id.ulid());
        let row = sqlx::query!(
            "UPDATE org_email_domains SET status = 'revoked'
              WHERE id = $1 AND status = $2 AND status <> 'revoked' RETURNING org_id, domain",
            claim,
            judged.name()
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(domain_db)?
        .ok_or(DomainError::StatusChanged)?;
        bump_claim_org(&mut tx, row.org_id).await?;
        let details = json!({ "domain": row.domain });
        audit_claim(
            &mut tx,
            audit,
            "email_domain.revoke",
            (claim, row.org_id),
            &details,
        )
        .await?;
        tx.commit().await.map_err(domain_db)
    }
}

fn merge_db(e: impl std::fmt::Display) -> MergeError {
    MergeError::Persistence(e.to_string())
}

fn release_error(e: impl std::fmt::Display) -> IdentityRepoError {
    IdentityRepoError::Persistence(e.to_string())
}

/// Identity links and account merges through the admin pool.
#[derive(Debug, Clone)]
pub struct PgUserIdentityRepo {
    pool: PgPool,
}

impl PgUserIdentityRepo {
    pub fn new(pools: &PgPools) -> PgUserIdentityRepo {
        PgUserIdentityRepo {
            pool: pools.admin().clone(),
        }
    }

    async fn select(
        &self,
        id: Option<Uuid>,
        user: Option<Uuid>,
        org: Option<Uuid>,
    ) -> Result<Vec<UserIdentityRow>, IdentityRepoError> {
        let rows = sqlx::query!(
            r#"SELECT i.id, i.user_id, i.provider_id, p.owner_org, i.subject, i.channel, i.linked_by,
                      (extract(epoch from i.linked_at) * 1000000)::bigint AS "linked_us!",
                      (extract(epoch from i.last_login_at) * 1000000)::bigint AS last_us
                 FROM user_identities i JOIN identity_providers p ON p.id = i.provider_id
                WHERE ($1::uuid IS NULL OR i.id = $1) AND ($2::uuid IS NULL OR i.user_id = $2)
                  AND ($3::uuid IS NULL OR p.owner_org = $3)
                ORDER BY i.linked_at, i.id"#,
            id,
            user,
            org
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        let mut conn = self.pool.acquire().await.map_err(persistence)?;
        let mut grants = BTreeMap::new();
        for owner in rows.iter().map(|r| r.user_id) {
            if let Entry::Vacant(slot) = grants.entry(owner) {
                slot.insert(user_grants(&mut conn, owner).await?);
            }
        }
        rows.into_iter()
            .map(|r| {
                Ok(UserIdentityRow {
                    id: UserIdentityId::new(from_uuid(r.id)),
                    user: UserId::new(from_uuid(r.user_id)),
                    provider: provider_id(r.provider_id),
                    provider_owner_org: r.owner_org.map(org_id),
                    subject: r.subject,
                    channel: parse("channel", &r.channel)?,
                    linked_at: ts_from_micros(r.linked_us).map_err(persistence)?,
                    linked_by: r.linked_by,
                    last_login_at: r
                        .last_us
                        .map(ts_from_micros)
                        .transpose()
                        .map_err(persistence)?,
                    owner_grants: grants.get(&r.user_id).cloned().unwrap_or_default(),
                })
            })
            .collect()
    }
}

/// Whether `user` has a link on a controlled channel (they count as `idp_users`).
async fn has_controlled_link(conn: &mut PgConnection, user: Uuid) -> Result<bool, sqlx::Error> {
    sqlx::query_scalar!(
        r#"SELECT EXISTS (SELECT 1 FROM user_identities
                           WHERE user_id = $1
                             AND channel IN ('saml','org_idp','scim','jwt','custom_sso')) AS "controlled!""#,
        user
    )
    .fetch_one(conn)
    .await
}

impl UserIdentityRepo for PgUserIdentityRepo {
    async fn list(
        &self,
        user: Option<UserId>,
        org: Option<OrgId>,
    ) -> Result<Vec<UserIdentityRow>, IdentityRepoError> {
        self.select(
            None,
            opt_uuid(user, |u| u.ulid()),
            opt_uuid(org, |o| o.ulid()),
        )
        .await
    }

    async fn get(&self, id: UserIdentityId) -> Result<UserIdentityRow, IdentityRepoError> {
        self.select(Some(to_uuid(id.ulid())), None, None)
            .await?
            .into_iter()
            .next()
            .ok_or(IdentityRepoError::NotFound)
    }

    async fn unlink(
        &self,
        audit: &AuditEntry,
        id: UserIdentityId,
        user: UserId,
        limits: Option<&Limits>,
    ) -> Result<(), IdentityRepoError> {
        let mut tx = begin(&self.pool).await?;
        let owner = to_uuid(user.ulid());
        let status = sqlx::query_scalar!(
            "SELECT status FROM users WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            owner
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(IdentityRepoError::NotFound)?;
        let removed = sqlx::query!(
            "DELETE FROM user_identities WHERE id = $1 AND user_id = $2
         RETURNING provider_id, channel",
            to_uuid(id.ulid()),
            owner
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(IdentityRepoError::NotFound)?;
        sqlx::query!(
            "UPDATE users SET session_epoch = session_epoch + 1, version = version + 1,
                              updated_at = now()
              WHERE id = $1",
            owner
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?;
        let channel: IdentityChannel = parse("channel", &removed.channel)?;
        let counted = channel.controlled() && status == "active";
        if counted
            && !has_controlled_link(&mut tx, owner)
                .await
                .map_err(persistence)?
        {
            let change = UsageChange::Release {
                counters: &[LimitCounter::IdpUsers],
                limits,
            };
            adjust_usage(&mut tx, change).await.map_err(release_error)?;
        }
        let details = json!({
            "user": user.to_string(),
            "provider": provider_id(removed.provider_id).to_string(),
            "channel": removed.channel,
        });
        record(
            &mut tx,
            audit,
            "identity.unlink",
            "user_identity",
            id.to_string(),
            None,
            &details,
        )
        .await?;
        commit(tx).await
    }

    async fn merge_party(&self, user: UserId) -> Result<MergeParty, MergeError> {
        let id = to_uuid(user.ulid());
        let row = sqlx::query!(
            "SELECT status, home_org_id, platform_role FROM users
              WHERE id = $1 AND deleted_at IS NULL",
            id
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(merge_db)?
        .ok_or(MergeError::NotFound)?;
        let mut conn = self.pool.acquire().await.map_err(merge_db)?;
        let held = user_grants(&mut conn, id).await.map_err(merge_db)?;
        Ok(MergeParty {
            id: user,
            status: row.status.parse().map_err(merge_db)?,
            home_org: row.home_org_id.map(org_id),
            has_platform_role: row.platform_role.is_some(),
            held,
        })
    }

    async fn merge(
        &self,
        audit: &AuditEntry,
        req: &MergeRequest,
    ) -> Result<MergeReport, MergeError> {
        if req.from == req.into {
            return Err(MergeError::SameUser);
        }
        let mut tx = self.pool.begin().await.map_err(merge_db)?;
        let (from, into) = (to_uuid(req.from.ulid()), to_uuid(req.into.ulid()));
        lock_scim_groups(&mut tx, from).await?;
        let home = lock_parties(&mut tx, from, into, req.org, req.foreign_links_allowed).await?;
        let from_counted = has_controlled_link(&mut tx, from).await.map_err(merge_db)?;
        let into_counted = has_controlled_link(&mut tx, into).await.map_err(merge_db)?;
        let identities = sqlx::query!(
            "UPDATE user_identities SET user_id = $2 WHERE user_id = $1",
            from,
            into
        )
        .execute(&mut *tx)
        .await
        .map_err(merge_db)?
        .rows_affected();
        let invitations_voided = move_scim_and_invitations(&mut tx, from, into).await?;
        let (memberships_moved, memberships_dropped, mut touched) =
            move_memberships(&mut tx, from, into).await?;
        let key_orgs = sqlx::query_scalar!(
            "UPDATE api_keys SET owner_user_id = $2, version = version + 1, updated_at = now()
              WHERE owner_user_id = $1 RETURNING org_id",
            from,
            into
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(merge_db)?;
        touched.extend(key_orgs.iter().copied().map(org_id));
        touched.extend(home);
        sqlx::query!(
            "UPDATE users
                SET status = CASE WHEN id = $1 THEN 'disabled' ELSE status END,
                    session_epoch = session_epoch + 1, version = version + 1, updated_at = now()
              WHERE id = ANY($2)",
            from,
            &[from, into][..]
        )
        .execute(&mut *tx)
        .await
        .map_err(merge_db)?;
        let counters = if from_counted && into_counted {
            vec![LimitCounter::Users, LimitCounter::IdpUsers]
        } else {
            vec![LimitCounter::Users]
        };
        let release = UsageChange::Release {
            counters: &counters,
            limits: req.limits.as_ref(),
        };
        adjust_usage(&mut tx, release).await.map_err(merge_db)?;
        for org in &touched {
            bump(&mut tx, &ConfigScope::Org(*org))
                .await
                .map_err(merge_db)?;
        }
        let report = MergeReport {
            identities,
            invitations_voided,
            memberships_moved,
            memberships_dropped,
            keys: u64::try_from(key_orgs.len()).map_err(merge_db)?,
        };
        audit_merge(&mut tx, audit, req, home, &report).await?;
        tx.commit().await.map_err(merge_db)?;
        Ok(report)
    }
}

/// Takes, in the order every SCIM write uses (change guard, groups in id order; the users follow
/// in `lock_parties`), the locks of the SCIM groups the absorbed user is a member of, so the
/// merge cannot cross a concurrent group update.
async fn lock_scim_groups(conn: &mut PgConnection, from: Uuid) -> Result<(), MergeError> {
    let groups = sqlx::query!(
        "SELECT g.id, g.provider_id FROM scim_group_members m
           JOIN scim_groups g ON g.id = m.group_id
          WHERE m.user_id = $1 ORDER BY g.provider_id, g.id",
        from
    )
    .fetch_all(&mut *conn)
    .await
    .map_err(merge_db)?;
    let mut providers: Vec<Uuid> = groups.iter().map(|g| g.provider_id).collect();
    providers.dedup();
    for provider in providers {
        sqlx::query!(
            "INSERT INTO scim_change_guard (provider_id) VALUES ($1) ON CONFLICT DO NOTHING",
            provider
        )
        .execute(&mut *conn)
        .await
        .map_err(merge_db)?;
        sqlx::query_scalar!(
            "SELECT provider_id FROM scim_change_guard WHERE provider_id = $1 FOR UPDATE",
            provider
        )
        .fetch_one(&mut *conn)
        .await
        .map_err(merge_db)?;
    }
    let ids: Vec<Uuid> = groups.iter().map(|g| g.id).collect();
    sqlx::query_scalar!(
        "SELECT id FROM scim_groups WHERE id = ANY($1) ORDER BY id FOR UPDATE",
        &ids
    )
    .fetch_all(&mut *conn)
    .await
    .map_err(merge_db)?;
    Ok(())
}

/// Locks both users in id order and re-checks the merge rules on the locked rows. Returns the
/// organization both are homed in.
async fn lock_parties(
    conn: &mut PgConnection,
    from: Uuid,
    into: Uuid,
    authorized_org: Option<OrgId>,
    foreign_links_allowed: bool,
) -> Result<Option<OrgId>, MergeError> {
    let rows = sqlx::query!(
        "SELECT id, status, home_org_id, platform_role FROM users
          WHERE id = ANY($1) AND deleted_at IS NULL ORDER BY id FOR UPDATE",
        &[from, into][..]
    )
    .fetch_all(&mut *conn)
    .await
    .map_err(merge_db)?;
    let find = |id: Uuid| rows.iter().find(|r| r.id == id).ok_or(MergeError::NotFound);
    let (source, target) = (find(from)?, find(into)?);
    if source.platform_role.is_some() || target.platform_role.is_some() {
        return Err(MergeError::PlatformRole);
    }
    if source.status != "active" || target.status != "active" {
        return Err(MergeError::Inactive);
    }
    if source.home_org_id != target.home_org_id {
        return Err(MergeError::CrossOrg);
    }
    let home = source.home_org_id.map(org_id);
    if home != authorized_org {
        return Err(MergeError::Conflict);
    }
    if let Some(org) = source.home_org_id {
        let outside = sqlx::query_scalar!(
            r#"SELECT (EXISTS (SELECT 1 FROM memberships
                                WHERE user_id = ANY($1) AND org_id <> $2)
                    OR EXISTS (SELECT 1 FROM api_keys
                                WHERE owner_user_id = ANY($1) AND org_id <> $2)) AS "outside!""#,
            &[from, into][..],
            org
        )
        .fetch_one(&mut *conn)
        .await
        .map_err(merge_db)?;
        if outside {
            return Err(MergeError::CrossOrg);
        }
    }
    if !foreign_links_allowed {
        let foreign = sqlx::query_scalar!(
            r#"SELECT EXISTS (SELECT 1 FROM user_identities i
                                JOIN identity_providers p ON p.id = i.provider_id
                               WHERE i.user_id = $1
                                 AND ($2::uuid IS NULL OR p.owner_org IS DISTINCT FROM $2))
                      AS "foreign!""#,
            from,
            source.home_org_id
        )
        .fetch_one(&mut *conn)
        .await
        .map_err(merge_db)?;
        if foreign {
            return Err(MergeError::CrossOrg);
        }
    }
    Ok(home)
}

/// Moves the memberships of `from` to `into`. Where both hold the same membership the higher
/// role stays and the other row is deleted. Returns the rows moved, the rows dropped and the
/// organizations touched.
async fn move_memberships(
    conn: &mut PgConnection,
    from: Uuid,
    into: Uuid,
) -> Result<(u64, u64, BTreeSet<OrgId>), MergeError> {
    let rows = sqlx::query!(
        "SELECT id, user_id, org_id, team_id, project_id, role,
                (granted_by_provider_id IS NOT NULL) AS \"by_provider!\" FROM memberships
          WHERE user_id = ANY($1)",
        &[from, into][..]
    )
    .fetch_all(&mut *conn)
    .await
    .map_err(merge_db)?;
    let key = |m: &(Uuid, Uuid, Option<Uuid>, Option<Uuid>)| (m.1, m.2, m.3);
    let held_by = |user: Uuid| {
        rows.iter()
            .filter(move |r| r.user_id == user)
            .map(|r| {
                Ok((
                    (r.id, r.org_id, r.team_id, r.project_id),
                    Role::from_str(&r.role).map_err(merge_db)?,
                ))
            })
            .collect::<Result<Vec<_>, MergeError>>()
    };
    let (source, target) = (held_by(from)?, held_by(into)?);
    let mut keep = Vec::new();
    let mut drop_ids = Vec::new();
    let provider_granted: BTreeSet<Uuid> = rows
        .iter()
        .filter(|r| r.by_provider)
        .map(|r| r.id)
        .collect();
    for (row, role) in &source {
        if provider_granted.contains(&row.0) {
            drop_ids.push(row.0);
            continue;
        }
        match target.iter().find(|(other, _)| key(other) == key(row)) {
            Some((other, other_role)) if role_rank(*role) < role_rank(*other_role) => {
                drop_ids.push(other.0);
                keep.push(row.0);
            }
            Some(_) => drop_ids.push(row.0),
            None => keep.push(row.0),
        }
    }
    sqlx::query!("DELETE FROM memberships WHERE id = ANY($1)", &drop_ids)
        .execute(&mut *conn)
        .await
        .map_err(merge_db)?;
    sqlx::query!(
        "UPDATE memberships SET user_id = $2, version = version + 1, updated_at = now()
          WHERE id = ANY($1)",
        &keep,
        into
    )
    .execute(&mut *conn)
    .await
    .map_err(merge_db)?;
    let touched = rows.iter().map(|r| org_id(r.org_id)).collect();
    Ok((
        u64::try_from(keep.len()).map_err(merge_db)?,
        u64::try_from(drop_ids.len()).map_err(merge_db)?,
        touched,
    ))
}

/// One audit row for the surviving user and one for the absorbed one, each naming both.
async fn audit_merge(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    req: &MergeRequest,
    org: Option<OrgId>,
    report: &MergeReport,
) -> Result<(), MergeError> {
    let details = json!({
        "from": req.from.to_string(),
        "into": req.into.to_string(),
        "identities": report.identities,
        "invitations_voided": report.invitations_voided,
        "memberships_moved": report.memberships_moved,
        "memberships_dropped": report.memberships_dropped,
        "keys": report.keys,
    });
    let survivor = Audited {
        action: "identity.merge",
        target_kind: "user",
        target_id: req.into.to_string(),
        org,
        team: None,
    };
    write_audit_details(conn, audit, survivor, &details)
        .await
        .map_err(merge_db)?;
    let absorbed = Audited {
        action: "identity.merge_source",
        target_kind: "user",
        target_id: req.from.to_string(),
        org,
        team: None,
    };
    let source_audit = AuditEntry {
        id: req.source_audit,
        ..audit.clone()
    };
    write_audit_details(conn, &source_audit, absorbed, &details)
        .await
        .map_err(merge_db)
}

/// Hands the SCIM state of `from` to `into` so provisioning follows the surviving account, and
/// voids the invitations still open for the address of `from` and returns how many: re-pointing
/// them would let `into` accept memberships nobody offered it.
async fn move_scim_and_invitations(
    conn: &mut PgConnection,
    from: Uuid,
    into: Uuid,
) -> Result<u64, MergeError> {
    sqlx::query!(
        "UPDATE scim_external_ids e SET resource_id = $2
          WHERE e.resource_type = 'User' AND e.resource_id = $1
            AND EXISTS (SELECT 1 FROM users t
                         WHERE t.id = $2 AND t.managed_by_provider_id = e.provider_id)",
        from,
        into
    )
    .execute(&mut *conn)
    .await
    .map_err(merge_db)?;
    sqlx::query!(
        "DELETE FROM scim_external_ids WHERE resource_type = 'User' AND resource_id = $1",
        from
    )
    .execute(&mut *conn)
    .await
    .map_err(merge_db)?;
    sqlx::query!(
        "INSERT INTO scim_group_members (group_id, user_id)
         SELECT m.group_id, $2 FROM scim_group_members m
           JOIN scim_groups g ON g.id = m.group_id
           JOIN users t ON t.id = $2 AND t.managed_by_provider_id = g.provider_id
          WHERE m.user_id = $1
         ON CONFLICT DO NOTHING",
        from,
        into
    )
    .execute(&mut *conn)
    .await
    .map_err(merge_db)?;
    sqlx::query!("DELETE FROM scim_group_members WHERE user_id = $1", from)
        .execute(&mut *conn)
        .await
        .map_err(merge_db)?;
    sqlx::query!(
        "UPDATE invitations SET revoked_at = now()
          WHERE email = (SELECT lower(email) FROM users WHERE id = $1)
            AND accepted_at IS NULL AND revoked_at IS NULL",
        from
    )
    .execute(&mut *conn)
    .await
    .map(|voided| voided.rows_affected())
    .map_err(merge_db)
}

impl IdentityAlerts for PgIdentityRepo {
    async fn auth_webhook_circuit_opened(
        &self,
        event: EventId,
        provider: IdentityProviderId,
        failures: u32,
    ) -> Result<(), IdentityRepoError> {
        let metadata = json!({
            "alert_type": "auth_webhook_circuit_open",
            "provider": provider.to_string(),
            "consecutive_failures": failures,
        });
        sqlx::query!(
            "INSERT INTO event_outbox (event_id, kind, metadata, dedup_key)
             VALUES ($1, 'identity', $2,
                     'identity_auth_webhook_circuit:' || $3::text || ':'
                       || to_char(now() AT TIME ZONE 'utc', 'YYYY-MM-DD-HH24'))
             ON CONFLICT (dedup_key) WHERE dedup_key IS NOT NULL DO NOTHING",
            to_uuid(event.ulid()),
            metadata,
            provider.to_string()
        )
        .execute(&self.pool)
        .await
        .map(|_| ())
        .map_err(persistence)
    }
}
