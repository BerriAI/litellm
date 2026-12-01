//! Users, ServiceAccounts, tags and end users for the management API (design §6.1, §8.11.2; plan
//! P10 Task 9). Every write is one transaction: the version check, the change, the audit row and
//! the revision bump of each organization it reaches.

use std::collections::BTreeSet;

use litellm_domain::admin::VisibleScope;
use litellm_domain::authz::Role;
use litellm_domain::ids::{EndUserId, LimitTemplateId, OrgId, ServiceAccountId, TagId, UserId};
use litellm_ports::license::LimitContext;
use litellm_ports::tenancy::{
    AuditEntry, BulkFailure, BulkNewUser, BulkUserUpdate, CascadeEffects, EndUserAdminRepo,
    EndUserAdminRow, ServiceAccountPatch, ServiceAccountRow, ServiceAccountTagRepo, TagCleanup,
    TagRow, TenancyError, UserAdminRepo, UserFilter, UserPatch, UserRow,
};
use sqlx::{PgConnection, PgPool};

use crate::admin_tenancy::{
    check_violation, expected, nonneg, scope_arrays, stale_or_missing, version_of,
};
use crate::end_users::notify_end_user;
use crate::ids::{from_uuid, to_uuid};
use crate::license::{UsageChange, adjust_usage};
use crate::pools::PgPools;
use crate::tenancy::{
    Audited, apply_key_cascade, bump_org, clear_owner_disabled, commit, guard_last_platform_admin,
    insert_user, live_user_orgs, locked_key, org_id, persistence, record, role, stored_policy,
    team_id, write_audit_details, write_error,
};
use litellm_domain::state::api_key::KeyCascade;
use uuid::Uuid;

/// Users through the admin pool.
#[derive(Debug, Clone)]
pub struct PgUserAdminRepo {
    pool: PgPool,
}

impl PgUserAdminRepo {
    pub fn new(pools: &PgPools) -> PgUserAdminRepo {
        PgUserAdminRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn user_row(
    id: Uuid,
    email: String,
    status: String,
    platform_role: Option<String>,
    display_name: Option<String>,
    version: i64,
) -> Result<UserRow, TenancyError> {
    Ok(UserRow {
        id: UserId::new(from_uuid(id)),
        email,
        status,
        platform_role: platform_role.as_deref().map(role).transpose()?,
        display_name,
        version: nonneg(version)?,
    })
}

/// Bumps every live organization the user belongs to.
async fn bump_user_orgs(conn: &mut PgConnection, user: Uuid) -> Result<(), TenancyError> {
    let orgs = sqlx::query_scalar!(
        "SELECT DISTINCT m.org_id FROM memberships m
           JOIN organizations o ON o.id = m.org_id AND o.deleted_at IS NULL
          WHERE m.user_id = $1",
        user
    )
    .fetch_all(&mut *conn)
    .await
    .map_err(persistence)?;
    for org in orgs {
        bump_org(&mut *conn, org_id(org)).await?;
    }
    Ok(())
}

/// The organizations the use case authorized against must still be the user's once the row is
/// locked: a membership or key added since would otherwise escape that authorization.
async fn check_authorized(
    conn: &mut PgConnection,
    user: Uuid,
    authorized_orgs: Option<&BTreeSet<OrgId>>,
) -> Result<(), TenancyError> {
    match authorized_orgs {
        Some(authorized) if *authorized != live_user_orgs(&mut *conn, user).await? => {
            Err(TenancyError::Forbidden)
        }
        _ => Ok(()),
    }
}

async fn update_in_tx(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    id: UserId,
    expected_version: u64,
    patch: &UserPatch,
    authorized_orgs: Option<&BTreeSet<OrgId>>,
) -> Result<u64, TenancyError> {
    let version = expected(expected_version)?;
    let raw = to_uuid(id.ulid());
    // Demoting the only active platform administrator is refused; the guard locks the set of them
    // before the user row, so two administrators cannot demote each other at once.
    if patch
        .platform_role
        .is_some_and(|new| new != Some(Role::PlatformAdmin))
    {
        guard_last_platform_admin(&mut *conn, raw).await?;
    }
    let current = sqlx::query!(
        "SELECT version FROM users WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
        raw
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(persistence)?
    .ok_or(TenancyError::NotFound)?;
    check_authorized(&mut *conn, raw, authorized_orgs).await?;
    if current.version != version {
        return Err(stale_or_missing(true, expected_version));
    }
    let name_set = patch.display_name.is_some();
    let name = patch.display_name.clone().flatten();
    let role_set = patch.platform_role.is_some();
    let new_role = patch.platform_role.flatten().map(|r| r.name());
    let updated = sqlx::query_scalar!(
        r#"UPDATE users
              SET email = COALESCE($3, email),
                  display_name = CASE WHEN $4 THEN $5 ELSE display_name END,
                  platform_role = CASE WHEN $6 THEN $7 ELSE platform_role END,
                  version = version + 1, updated_at = now()
            WHERE id = $1 AND version = $2
        RETURNING version AS "version!""#,
        raw,
        version,
        patch.email,
        name_set,
        name,
        role_set,
        new_role
    )
    .fetch_one(&mut *conn)
    .await
    .map_err(write_error)?;
    record(
        &mut *conn,
        audit,
        Audited {
            action: "user.update",
            target_kind: "user",
            target_id: id.to_string(),
            org: None,
            team: None,
        },
    )
    .await?;
    bump_user_orgs(&mut *conn, raw).await?;
    version_of(updated)
}

impl UserAdminRepo for PgUserAdminRepo {
    async fn get_user(&self, scope: &VisibleScope, id: UserId) -> Result<UserRow, TenancyError> {
        let Some((platform, orgs, _teams, _projects)) = scope_arrays(scope) else {
            return Err(TenancyError::NotFound);
        };
        let r = sqlx::query!(
            "SELECT u.id, u.email, u.status, u.platform_role, u.display_name, u.version
               FROM users u
              WHERE u.id = $1 AND u.deleted_at IS NULL
                AND ($2 OR u.home_org_id = ANY($3)
                     OR EXISTS (SELECT 1 FROM memberships m
                                 WHERE m.user_id = u.id AND m.org_id = ANY($3)))",
            to_uuid(id.ulid()),
            platform,
            &orgs
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        user_row(
            r.id,
            r.email,
            r.status,
            r.platform_role,
            r.display_name,
            r.version,
        )
    }

    async fn list_users(
        &self,
        scope: &VisibleScope,
        filter: &UserFilter,
        after: Option<UserId>,
        limit: u32,
    ) -> Result<Vec<UserRow>, TenancyError> {
        let Some((platform, orgs, _teams, _projects)) = scope_arrays(scope) else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query!(
            r#"SELECT u.id, u.email, u.status, u.platform_role, u.display_name, u.version
                 FROM users u
                WHERE u.deleted_at IS NULL
                  AND ($1 OR u.home_org_id = ANY($2)
                       OR EXISTS (SELECT 1 FROM memberships m
                                   WHERE m.user_id = u.id AND m.org_id = ANY($2)))
                  AND ($3::text IS NULL OR strpos(lower(u.email), lower($3)) > 0)
                  AND ($4::text IS NULL OR u.platform_role = $4
                       OR EXISTS (SELECT 1 FROM memberships m
                                   WHERE m.user_id = u.id AND m.role = $4))
                  AND ($5::uuid IS NULL OR u.home_org_id = $5
                       OR EXISTS (SELECT 1 FROM memberships m
                                   WHERE m.user_id = u.id AND m.org_id = $5))
                  AND ($6::uuid IS NULL OR u.id > $6)
                ORDER BY u.id
                LIMIT $7"#,
            platform,
            &orgs,
            filter.q,
            filter.role.map(|r| r.name()),
            filter.org.map(|o| to_uuid(o.ulid())),
            after.map(|u| to_uuid(u.ulid())),
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        rows.into_iter()
            .map(|r| {
                user_row(
                    r.id,
                    r.email,
                    r.status,
                    r.platform_role,
                    r.display_name,
                    r.version,
                )
            })
            .collect()
    }

    async fn update_user(
        &self,
        audit: &AuditEntry,
        id: UserId,
        expected_version: u64,
        patch: &UserPatch,
        authorized_orgs: Option<&BTreeSet<OrgId>>,
    ) -> Result<u64, TenancyError> {
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let version =
            update_in_tx(&mut tx, audit, id, expected_version, patch, authorized_orgs).await?;
        commit(tx).await?;
        Ok(version)
    }

    async fn soft_delete_user(
        &self,
        audit: &AuditEntry,
        id: UserId,
        authorized_orgs: Option<&BTreeSet<OrgId>>,
    ) -> Result<(), TenancyError> {
        let raw = to_uuid(id.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        guard_last_platform_admin(&mut tx, raw).await?;
        let status = sqlx::query_scalar!(
            "SELECT status FROM users WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            raw
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        check_authorized(&mut tx, raw, authorized_orgs).await?;
        if status == "active" {
            return Err(TenancyError::Conflict(
                "the user must be disabled before it is deleted".to_owned(),
            ));
        }
        let orgs = sqlx::query_scalar!(
            "DELETE FROM memberships WHERE user_id = $1 RETURNING org_id",
            raw
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(persistence)?;
        sqlx::query!(
            "UPDATE users SET deleted_at = now(), version = version + 1, updated_at = now()
              WHERE id = $1",
            raw
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?;
        record(
            &mut tx,
            audit,
            Audited {
                action: "user.delete",
                target_kind: "user",
                target_id: id.to_string(),
                org: None,
                team: None,
            },
        )
        .await?;
        for org in orgs.into_iter().collect::<BTreeSet<_>>() {
            bump_org(&mut tx, org_id(org)).await?;
        }
        commit(tx).await
    }

    async fn unblock_user(
        &self,
        audit: &AuditEntry,
        id: UserId,
        authorized_orgs: Option<&BTreeSet<OrgId>>,
        limit: &LimitContext,
    ) -> Result<bool, TenancyError> {
        let raw = to_uuid(id.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let status = sqlx::query_scalar!(
            "SELECT status FROM users WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            raw
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        check_authorized(&mut tx, raw, authorized_orgs).await?;
        match status.as_str() {
            "active" => return Ok(false),
            "disabled" => {}
            _ => {
                return Err(TenancyError::Validation(
                    "the identity provider deactivated this user; it reactivates it".to_owned(),
                ));
            }
        }
        // The user counts against the license again (disabling released the count).
        adjust_usage(&mut tx, UsageChange::Add(limit, audit)).await?;
        sqlx::query!(
            "UPDATE users SET status = 'active', version = version + 1, updated_at = now()
              WHERE id = $1",
            raw
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?;
        let orgs = clear_owner_disabled(&mut tx, raw).await?;
        for org in &orgs {
            bump_org(&mut tx, *org).await?;
        }
        bump_user_orgs(&mut tx, raw).await?;
        record(
            &mut tx,
            audit,
            Audited {
                action: "user.unblock",
                target_kind: "user",
                target_id: id.to_string(),
                org: None,
                team: None,
            },
        )
        .await?;
        commit(tx).await?;
        Ok(true)
    }

    async fn create_users_bulk(&self, items: &[BulkNewUser]) -> Result<(), BulkFailure> {
        let mut tx = self.pool.begin().await.map_err(|e| BulkFailure {
            index: 0,
            error: persistence(e),
        })?;
        for (index, item) in items.iter().enumerate() {
            insert_user(&mut tx, &item.audit, &item.user, item.id, &item.limit)
                .await
                .map_err(|error| BulkFailure { index, error })?;
        }
        commit(tx).await.map_err(|error| BulkFailure {
            index: items.len().saturating_sub(1),
            error,
        })
    }

    async fn update_users_bulk(&self, items: &[BulkUserUpdate]) -> Result<Vec<u64>, BulkFailure> {
        let mut tx = self.pool.begin().await.map_err(|e| BulkFailure {
            index: 0,
            error: persistence(e),
        })?;
        let mut versions = Vec::with_capacity(items.len());
        for (index, item) in items.iter().enumerate() {
            let version = update_in_tx(
                &mut tx,
                &item.audit,
                item.id,
                item.expected_version,
                &item.patch,
                item.authorized_orgs.as_ref(),
            )
            .await
            .map_err(|error| BulkFailure { index, error })?;
            versions.push(version);
        }
        commit(tx).await.map_err(|error| BulkFailure {
            index: items.len().saturating_sub(1),
            error,
        })?;
        Ok(versions)
    }
}

/// ServiceAccounts and tags through the admin pool.
#[derive(Debug, Clone)]
pub struct PgServiceAccountTagRepo {
    pool: PgPool,
}

impl PgServiceAccountTagRepo {
    pub fn new(pools: &PgPools) -> PgServiceAccountTagRepo {
        PgServiceAccountTagRepo {
            pool: pools.admin().clone(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn service_account_row(
    id: Uuid,
    org: Uuid,
    team: Uuid,
    name: String,
    sa_role: &str,
    status: String,
    version: i64,
) -> Result<ServiceAccountRow, TenancyError> {
    Ok(ServiceAccountRow {
        id: ServiceAccountId::new(from_uuid(id)),
        org: org_id(org),
        team: team_id(team),
        name,
        role: role(sa_role)?,
        status,
        version: nonneg(version)?,
    })
}

impl ServiceAccountTagRepo for PgServiceAccountTagRepo {
    async fn get_service_account(
        &self,
        id: ServiceAccountId,
    ) -> Result<ServiceAccountRow, TenancyError> {
        let r = sqlx::query!(
            "SELECT id, org_id, team_id, name, role, status, version
               FROM service_accounts WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        service_account_row(
            r.id, r.org_id, r.team_id, r.name, &r.role, r.status, r.version,
        )
    }

    async fn list_service_accounts(
        &self,
        scope: &VisibleScope,
        after: Option<ServiceAccountId>,
        limit: u32,
    ) -> Result<Vec<ServiceAccountRow>, TenancyError> {
        let Some((platform, orgs, teams, _projects)) = scope_arrays(scope) else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query!(
            "SELECT id, org_id, team_id, name, role, status, version
               FROM service_accounts
              WHERE ($1 OR org_id = ANY($2) OR team_id = ANY($3)) AND deleted_at IS NULL
                AND ($4::uuid IS NULL OR id > $4)
              ORDER BY id LIMIT $5",
            platform,
            &orgs,
            &teams,
            after.map(|s| to_uuid(s.ulid())),
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        rows.into_iter()
            .map(|r| {
                service_account_row(
                    r.id, r.org_id, r.team_id, r.name, &r.role, r.status, r.version,
                )
            })
            .collect()
    }

    async fn update_service_account(
        &self,
        audit: &AuditEntry,
        id: ServiceAccountId,
        expected_version: u64,
        patch: &ServiceAccountPatch,
    ) -> Result<u64, TenancyError> {
        let version = expected(expected_version)?;
        let raw = to_uuid(id.ulid());
        let new_role = patch.role.map(|r| r.name());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let updated = sqlx::query!(
            r#"UPDATE service_accounts
                  SET name = COALESCE($3, name), role = COALESCE($4, role),
                      status = CASE WHEN $5::boolean IS NULL THEN status
                                    WHEN $5 THEN 'disabled' ELSE 'active' END,
                      version = version + 1, updated_at = now()
                WHERE id = $1 AND version = $2 AND deleted_at IS NULL
            RETURNING org_id, team_id, version"#,
            raw,
            version,
            patch.name,
            new_role,
            patch.disabled
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(check_violation)?;
        let Some(row) = updated else {
            let exists = sqlx::query_scalar!(
                r#"SELECT true AS "x!" FROM service_accounts WHERE id = $1 AND deleted_at IS NULL"#,
                raw
            )
            .fetch_optional(&mut *tx)
            .await
            .map_err(persistence)?
            .is_some();
            return Err(stale_or_missing(exists, expected_version));
        };
        if let Some(new_role) = new_role {
            // The role a key is bound to follows its ServiceAccount's.
            sqlx::query!(
                "UPDATE api_keys SET bound_role = $2, version = version + 1, updated_at = now()
                  WHERE owner_service_account_id = $1 AND deleted_at IS NULL",
                raw,
                new_role
            )
            .execute(&mut *tx)
            .await
            .map_err(persistence)?;
        }
        let org = org_id(row.org_id);
        record(
            &mut tx,
            audit,
            Audited {
                action: "service_account.update",
                target_kind: "service_account",
                target_id: id.to_string(),
                org: Some(org),
                team: Some(team_id(row.team_id)),
            },
        )
        .await?;
        bump_org(&mut tx, org).await?;
        commit(tx).await?;
        version_of(row.version)
    }

    async fn delete_service_account(
        &self,
        audit: &AuditEntry,
        id: ServiceAccountId,
    ) -> Result<CascadeEffects, TenancyError> {
        let raw = to_uuid(id.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let sa = sqlx::query!(
            "SELECT org_id, team_id FROM service_accounts
              WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            raw
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        let keys = sqlx::query!(
            "SELECT id, org_id, state, block_reasons FROM api_keys
              WHERE owner_service_account_id = $1 AND state NOT IN ('expired','revoked')
                AND deleted_at IS NULL
              ORDER BY id FOR UPDATE",
            raw
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(persistence)?
        .into_iter()
        .map(|k| locked_key(k.id, k.org_id, &k.state, &k.block_reasons))
        .collect::<Result<Vec<_>, _>>()?;
        let mut effects = CascadeEffects::default();
        let orgs = apply_key_cascade(&mut tx, &keys, KeyCascade::Revoke, &mut effects).await?;
        sqlx::query!(
            "UPDATE service_accounts SET status = 'disabled', deleted_at = now(), updated_at = now(),
                    version = version + 1
              WHERE id = $1",
            raw
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?;
        let org = org_id(sa.org_id);
        record(
            &mut tx,
            audit,
            Audited {
                action: "service_account.delete",
                target_kind: "service_account",
                target_id: id.to_string(),
                org: Some(org),
                team: Some(team_id(sa.team_id)),
            },
        )
        .await?;
        let mut bumped = orgs;
        bumped.insert(org);
        for o in &bumped {
            bump_org(&mut tx, *o).await?;
        }
        effects.bumped_orgs = bumped;
        commit(tx).await?;
        Ok(effects)
    }

    async fn get_tag(&self, id: TagId) -> Result<TagRow, TenancyError> {
        let r = sqlx::query!(
            "SELECT org_id, name, version FROM tags WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        Ok(TagRow {
            id,
            org: org_id(r.org_id),
            name: r.name,
            version: nonneg(r.version)?,
        })
    }

    async fn list_tags(
        &self,
        scope: &VisibleScope,
        after: Option<TagId>,
        limit: u32,
    ) -> Result<Vec<TagRow>, TenancyError> {
        let Some((platform, orgs, teams, _projects)) = scope_arrays(scope) else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query!(
            "SELECT id, org_id, name, version FROM tags
              WHERE ($1 OR org_id = ANY($2)
                     OR org_id IN (SELECT org_id FROM teams WHERE id = ANY($3)))
                AND deleted_at IS NULL AND ($4::uuid IS NULL OR id > $4)
              ORDER BY id LIMIT $5",
            platform,
            &orgs,
            &teams,
            after.map(|t| to_uuid(t.ulid())),
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        rows.into_iter()
            .map(|r| {
                Ok(TagRow {
                    id: TagId::new(from_uuid(r.id)),
                    org: org_id(r.org_id),
                    name: r.name,
                    version: nonneg(r.version)?,
                })
            })
            .collect()
    }

    async fn rename_tag(
        &self,
        audit: &AuditEntry,
        id: TagId,
        expected_version: u64,
        name: &str,
    ) -> Result<u64, TenancyError> {
        let version = expected(expected_version)?;
        let raw = to_uuid(id.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let old = sqlx::query!(
            "SELECT org_id, name, version FROM tags WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            raw
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        if old.version != version {
            return Err(stale_or_missing(true, expected_version));
        }
        let updated = sqlx::query_scalar!(
            r#"UPDATE tags SET name = $2, version = version + 1, updated_at = now()
                WHERE id = $1 RETURNING version AS "version!""#,
            raw,
            name
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(write_error)?;
        // The tag's name is what keys and teams carry, so the references follow the rename.
        for sql_target in [Rewrite::Keys, Rewrite::Teams] {
            rewrite_tag_references(&mut tx, old.org_id, &old.name, Some(name), sql_target).await?;
        }
        let org = org_id(old.org_id);
        record(
            &mut tx,
            audit,
            Audited {
                action: "tag.update",
                target_kind: "tag",
                target_id: id.to_string(),
                org: Some(org),
                team: None,
            },
        )
        .await?;
        bump_org(&mut tx, org).await?;
        commit(tx).await?;
        version_of(updated)
    }

    async fn delete_tag(&self, audit: &AuditEntry, id: TagId) -> Result<TagCleanup, TenancyError> {
        let raw = to_uuid(id.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let tag = sqlx::query!(
            "SELECT org_id, name FROM tags WHERE id = $1 AND deleted_at IS NULL FOR UPDATE",
            raw
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        let keys =
            rewrite_tag_references(&mut tx, tag.org_id, &tag.name, None, Rewrite::Keys).await?;
        let teams =
            rewrite_tag_references(&mut tx, tag.org_id, &tag.name, None, Rewrite::Teams).await?;
        sqlx::query!(
            "UPDATE tags SET deleted_at = now(), updated_at = now(), version = version + 1
              WHERE id = $1",
            raw
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?;
        let org = org_id(tag.org_id);
        write_audit_details(
            &mut tx,
            audit,
            Audited {
                action: "tag.delete",
                target_kind: "tag",
                target_id: id.to_string(),
                org: Some(org),
                team: None,
            },
            &serde_json::json!({"cleaned_keys": keys, "cleaned_teams": teams}),
        )
        .await
        .map_err(persistence)?;
        bump_org(&mut tx, org).await?;
        commit(tx).await?;
        Ok(TagCleanup { keys, teams })
    }
}

#[derive(Clone, Copy)]
enum Rewrite {
    Keys,
    Teams,
}

/// Replaces (`Some(new)`) or removes (`None`) the tag `old` in the `allowed_tags` and
/// `default_tags` of the organization's keys or teams; returns how many rows changed.
async fn rewrite_tag_references(
    conn: &mut PgConnection,
    org: Uuid,
    old: &str,
    new: Option<&str>,
    target: Rewrite,
) -> Result<u64, TenancyError> {
    let result = match (target, new) {
        (Rewrite::Keys, Some(new)) => {
            sqlx::query!(
                "UPDATE api_keys
                    SET allowed_tags = array_replace(allowed_tags, $2, $3),
                        default_tags = array_replace(default_tags, $2, $3),
                        version = version + 1, updated_at = now()
                  WHERE org_id = $1 AND ($2 = ANY(allowed_tags) OR $2 = ANY(default_tags))",
                org,
                old,
                new
            )
            .execute(conn)
            .await
        }
        (Rewrite::Keys, None) => {
            sqlx::query!(
                "UPDATE api_keys
                    SET allowed_tags = array_remove(allowed_tags, $2),
                        default_tags = array_remove(default_tags, $2),
                        version = version + 1, updated_at = now()
                  WHERE org_id = $1 AND ($2 = ANY(allowed_tags) OR $2 = ANY(default_tags))",
                org,
                old
            )
            .execute(conn)
            .await
        }
        (Rewrite::Teams, Some(new)) => {
            sqlx::query!(
                "UPDATE teams
                    SET allowed_tags = array_replace(allowed_tags, $2, $3),
                        default_tags = array_replace(default_tags, $2, $3),
                        version = version + 1, updated_at = now()
                  WHERE org_id = $1 AND ($2 = ANY(allowed_tags) OR $2 = ANY(default_tags))",
                org,
                old,
                new
            )
            .execute(conn)
            .await
        }
        (Rewrite::Teams, None) => {
            sqlx::query!(
                "UPDATE teams
                    SET allowed_tags = array_remove(allowed_tags, $2),
                        default_tags = array_remove(default_tags, $2),
                        version = version + 1, updated_at = now()
                  WHERE org_id = $1 AND ($2 = ANY(allowed_tags) OR $2 = ANY(default_tags))",
                org,
                old
            )
            .execute(conn)
            .await
        }
    };
    result.map(|r| r.rows_affected()).map_err(persistence)
}

/// End users through the admin pool.
#[derive(Debug, Clone)]
pub struct PgEndUserAdminRepo {
    pool: PgPool,
}

impl PgEndUserAdminRepo {
    pub fn new(pools: &PgPools) -> PgEndUserAdminRepo {
        PgEndUserAdminRepo {
            pool: pools.admin().clone(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn end_user_row(
    id: Uuid,
    org: Uuid,
    external_id: String,
    blocked: bool,
    policy: Option<serde_json::Value>,
    template: Option<Uuid>,
    version: i64,
) -> Result<EndUserAdminRow, TenancyError> {
    Ok(EndUserAdminRow {
        id: EndUserId::new(from_uuid(id)),
        org: org_id(org),
        external_id,
        blocked,
        policy: stored_policy(policy)?,
        template: template.map(|t| LimitTemplateId::new(from_uuid(t))),
        version: nonneg(version)?,
    })
}

impl EndUserAdminRepo for PgEndUserAdminRepo {
    async fn get_end_user(&self, id: EndUserId) -> Result<EndUserAdminRow, TenancyError> {
        let r = sqlx::query!(
            "SELECT id, org_id, external_id, blocked, limit_policy, limit_template_id, version
               FROM end_users WHERE id = $1",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        end_user_row(
            r.id,
            r.org_id,
            r.external_id,
            r.blocked,
            r.limit_policy,
            r.limit_template_id,
            r.version,
        )
    }

    async fn list_end_users(
        &self,
        scope: &VisibleScope,
        org: Option<OrgId>,
        after: Option<EndUserId>,
        limit: u32,
    ) -> Result<Vec<EndUserAdminRow>, TenancyError> {
        let Some((platform, orgs, teams, _projects)) = scope_arrays(scope) else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query!(
            "SELECT id, org_id, external_id, blocked, limit_policy, limit_template_id, version
               FROM end_users
              WHERE ($1 OR org_id = ANY($2)
                     OR org_id IN (SELECT org_id FROM teams WHERE id = ANY($3)))
                AND ($4::uuid IS NULL OR org_id = $4) AND ($5::uuid IS NULL OR id > $5)
              ORDER BY id LIMIT $6",
            platform,
            &orgs,
            &teams,
            org.map(|o| to_uuid(o.ulid())),
            after.map(|e| to_uuid(e.ulid())),
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(persistence)?;
        rows.into_iter()
            .map(|r| {
                end_user_row(
                    r.id,
                    r.org_id,
                    r.external_id,
                    r.blocked,
                    r.limit_policy,
                    r.limit_template_id,
                    r.version,
                )
            })
            .collect()
    }

    async fn create_end_user(
        &self,
        audit: &AuditEntry,
        id: EndUserId,
        org: OrgId,
        external_id: &str,
    ) -> Result<(), TenancyError> {
        let raw_org = to_uuid(org.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        // Lock order of admission (D15): the organization, then its quota row.
        let cap = sqlx::query_scalar!(
            "SELECT end_user_cap FROM organizations WHERE id = $1 AND deleted_at IS NULL
               FOR KEY SHARE",
            raw_org
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?
        .ok_or(TenancyError::NotFound)?;
        let used = sqlx::query_scalar!(
            "SELECT used FROM org_end_user_quota WHERE org_id = $1 FOR UPDATE",
            raw_org
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(persistence)?;
        if used >= cap {
            return Err(TenancyError::Conflict(
                "the organization is at its end user cap".to_owned(),
            ));
        }
        sqlx::query!(
            "INSERT INTO end_users (id, org_id, external_id) VALUES ($1, $2, $3)",
            to_uuid(id.ulid()),
            raw_org,
            external_id
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        sqlx::query!(
            "UPDATE org_end_user_quota SET used = used + 1 WHERE org_id = $1",
            raw_org
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?;
        record(
            &mut tx,
            audit,
            Audited {
                action: "end_user.create",
                target_kind: "end_user",
                target_id: id.to_string(),
                org: Some(org),
                team: None,
            },
        )
        .await?;
        notify_end_user(&mut tx, org, id)
            .await
            .map_err(persistence)?;
        commit(tx).await
    }

    async fn delete_end_user(&self, audit: &AuditEntry, id: EndUserId) -> Result<(), TenancyError> {
        let raw = to_uuid(id.ulid());
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let org = sqlx::query_scalar!("SELECT org_id FROM end_users WHERE id = $1", raw)
            .fetch_optional(&mut *tx)
            .await
            .map_err(persistence)?
            .ok_or(TenancyError::NotFound)?;
        // The organization, then its quota row, then the end user (the order admission takes).
        sqlx::query_scalar!(
            "SELECT id FROM organizations WHERE id = $1 FOR KEY SHARE",
            org
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?;
        sqlx::query!(
            "SELECT used FROM org_end_user_quota WHERE org_id = $1 FOR UPDATE",
            org
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(persistence)?;
        sqlx::query_scalar!("SELECT id FROM end_users WHERE id = $1 FOR UPDATE", raw)
            .fetch_optional(&mut *tx)
            .await
            .map_err(persistence)?
            .ok_or(TenancyError::NotFound)?;
        // Announced before the row goes: the notification reads the external id from it.
        let org_ref = org_id(org);
        notify_end_user(&mut tx, org_ref, id)
            .await
            .map_err(persistence)?;
        sqlx::query!("DELETE FROM end_users WHERE id = $1", raw)
            .execute(&mut *tx)
            .await
            .map_err(write_error)?;
        sqlx::query!(
            "UPDATE org_end_user_quota SET used = used - 1 WHERE org_id = $1 AND used > 0",
            org
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?;
        record(
            &mut tx,
            audit,
            Audited {
                action: "end_user.delete",
                target_kind: "end_user",
                target_id: id.to_string(),
                org: Some(org_ref),
                team: None,
            },
        )
        .await?;
        commit(tx).await
    }
}
