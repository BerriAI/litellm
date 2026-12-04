//! SCIM provisioning persistence (design §8.21.7, §8.17.9; plan Task 26): users, groups, tokens
//! and the change guard of one provider. Every query is filtered by the calling provider (and,
//! for an organization provider, its home organization), so a resource of another provider is
//! indistinguishable from a missing one. Each write is one transaction with its audit row.

use std::collections::BTreeSet;
use std::str::FromStr;
use std::sync::Arc;

use ipnet::IpNet;
use jiff::Timestamp;
use litellm_domain::authz::Role;
use litellm_domain::identity::login::{UserStatus, email_domain_of};
use litellm_domain::identity::mapping::{GrantTarget, RoleSync, sync_diff};
use litellm_domain::identity::provider::GuardConfig;
use litellm_domain::identity::scim::{
    GroupChange, GroupFacts, GuardDecision, GuardWindow, LAST_USED_THROTTLE_S, MAX_ACTIVE_TOKENS,
    ScimChange, ScimFilter, ScimUserChange, destructive_count, guard_admit, guard_threshold,
    scim_desired_grants,
};
use litellm_domain::ids::{
    IdentityProviderId, MembershipId, OrgId, ScimGroupId, ScimTokenId, TeamId, UserId,
};
use litellm_domain::state::api_key::{
    ApiKeyEvent, ApiKeyState, BlockReason, KeyCascade, transition,
};
use litellm_ports::clock::IdGen;
use litellm_ports::config::ConfigScope;
use litellm_ports::identity::{
    GroupLinkError, GuardRequest, GuardState, IdentityRepoError, LoginRepoError, NewScimGroup,
    NewScimToken, NewScimUser, ScimContext, ScimGroupLink, ScimGroupRow, ScimRepo, ScimRepoError,
    ScimTokenError, ScimTokenMeta, ScimTokenRow, ScimUserRow, scope_of,
};
use litellm_ports::license::LimitContext;
use litellm_ports::tenancy::{AuditActorKind, AuditEntry, CascadeEffects, TenancyError};
use serde_json::{Value, json};
use sqlx::{PgConnection, PgPool, Postgres, Transaction};
use uuid::Uuid;

use crate::identity::{Slot, take_slot};
use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::license::{UsageChange, adjust_usage};
use crate::logins::{add_grant, remove_grant};
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{
    Audited, LockedKey, apply_key_cascade, key_state, locked_key, purge_user_mcp_state,
    release_usage, user_counters, write_audit_details,
};

/// SCIM persistence through the admin pool.
#[derive(Clone)]
pub struct PgScimRepo {
    pool: PgPool,
    ids: Arc<dyn IdGen>,
}

impl std::fmt::Debug for PgScimRepo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PgScimRepo").finish_non_exhaustive()
    }
}

impl PgScimRepo {
    pub fn new(pools: &PgPools, ids: Arc<dyn IdGen>) -> PgScimRepo {
        PgScimRepo {
            pool: pools.admin().clone(),
            ids,
        }
    }
}

type Tx = Transaction<'static, Postgres>;

fn db(e: impl std::fmt::Display) -> ScimRepoError {
    ScimRepoError::Persistence(e.to_string())
}

fn token_db(e: impl std::fmt::Display) -> ScimTokenError {
    ScimTokenError::Persistence(e.to_string())
}

fn link_db(e: impl std::fmt::Display) -> GroupLinkError {
    GroupLinkError::Persistence(e.to_string())
}

fn link_scim(e: ScimRepoError) -> GroupLinkError {
    match e {
        ScimRepoError::NotFound => GroupLinkError::NotFound,
        other => GroupLinkError::Persistence(other.to_string()),
    }
}

/// `team` must be a live non-system team, of `owner`'s organization when the provider has one.
async fn linkable_team(
    conn: &mut PgConnection,
    team: TeamId,
    owner: Option<Uuid>,
) -> Result<(), GroupLinkError> {
    sqlx::query_scalar!(
        "SELECT id FROM teams
          WHERE id = $1 AND deleted_at IS NULL AND NOT is_system
            AND ($2::uuid IS NULL OR org_id = $2)",
        to_uuid(team.ulid()),
        owner
    )
    .fetch_optional(conn)
    .await
    .map_err(link_db)?
    .map(drop)
    .ok_or(GroupLinkError::TeamNotLinkable)
}

struct LinkChange<'a> {
    action: &'static str,
    provider: IdentityProviderId,
    external_group: &'a str,
    team: TeamId,
    owner: Option<Uuid>,
}

async fn audit_link(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    change: &LinkChange<'_>,
) -> Result<(), GroupLinkError> {
    let details = json!({
        "provider": change.provider.to_string(),
        "external_group": change.external_group,
        "team": change.team.to_string(),
    });
    audit_scim(
        conn,
        audit,
        change.action,
        "scim_group_link",
        format!("{}:{}", change.provider, change.external_group),
        change.owner.map(org_id),
        &details,
    )
    .await
    .map_err(link_scim)
}

/// Unique violations are `Uniqueness`; everything else is a persistence failure.
fn write_error(e: sqlx::Error) -> ScimRepoError {
    match e.as_database_error().and_then(|d| d.code()).as_deref() {
        Some("23505") => ScimRepoError::Uniqueness,
        _ => db(e),
    }
}

fn limit_error(e: TenancyError) -> ScimRepoError {
    match e {
        TenancyError::LicenseLimit(rejected) => ScimRepoError::LicenseLimit(rejected),
        other => db(other),
    }
}

fn grant_error(e: LoginRepoError) -> ScimRepoError {
    match e {
        LoginRepoError::LastPlatformAdmin => ScimRepoError::LastPlatformAdmin,
        other => db(other),
    }
}

fn org_uuid(org: Option<OrgId>) -> Option<Uuid> {
    org.map(|o| to_uuid(o.ulid()))
}

fn user_id(u: Uuid) -> UserId {
    UserId::new(from_uuid(u))
}

fn org_id(u: Uuid) -> OrgId {
    OrgId::new(from_uuid(u))
}

fn team_id(u: Uuid) -> TeamId {
    TeamId::new(from_uuid(u))
}

fn micros(us: i64) -> Result<Timestamp, ScimRepoError> {
    ts_from_micros(us).map_err(db)
}

fn cidrs(raw: Option<Vec<String>>) -> Result<Option<Vec<IpNet>>, String> {
    raw.map(|list| {
        list.iter()
            .map(|c| c.parse::<IpNet>().map_err(|e| e.to_string()))
            .collect()
    })
    .transpose()
}

fn system_audit(id: litellm_domain::ids::EventId, provider: IdentityProviderId) -> AuditEntry {
    AuditEntry {
        id,
        actor_kind: AuditActorKind::System,
        actor_id: format!("scim:{provider}"),
    }
}

async fn audit_scim(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    action: &str,
    target_kind: &str,
    target_id: String,
    org: Option<OrgId>,
    details: &Value,
) -> Result<(), ScimRepoError> {
    let what = Audited {
        action,
        target_kind,
        target_id,
        org,
        team: None,
    };
    write_audit_details(conn, audit, what, details)
        .await
        .map_err(db)
}

async fn bump_orgs(conn: &mut PgConnection, orgs: &BTreeSet<OrgId>) -> Result<(), ScimRepoError> {
    for org in orgs {
        bump(conn, &ConfigScope::Org(*org)).await.map_err(db)?;
    }
    Ok(())
}

async fn require_verified_domain(
    conn: &mut PgConnection,
    ctx: &ScimContext,
    email: &str,
) -> Result<(), ScimRepoError> {
    let Some(org) = ctx.owner_org else {
        return Ok(());
    };
    let domain = email_domain_of(email).ok_or(ScimRepoError::DomainNotVerified)?;
    sqlx::query_scalar!(
        "SELECT id FROM org_email_domains
          WHERE domain = $1 AND org_id = $2 AND status = 'verified' FOR SHARE",
        domain,
        to_uuid(org.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?
    .map(drop)
    .ok_or(ScimRepoError::DomainNotVerified)
}

/// Holds the provider row so it cannot be deleted under a write that does not serialize with
/// other writers of the provider.
async fn share_provider(conn: &mut PgConnection, provider: Uuid) -> Result<(), ScimRepoError> {
    sqlx::query_scalar!(
        "SELECT id FROM identity_providers
          WHERE id = $1 AND kind = 'scim' AND deleted_at IS NULL FOR SHARE",
        provider
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?
    .map(drop)
    .ok_or(ScimRepoError::NotFound)
}

async fn lock_provider(
    conn: &mut PgConnection,
    provider: Uuid,
) -> Result<Option<Uuid>, ScimRepoError> {
    let row = sqlx::query!(
        "SELECT owner_org FROM identity_providers
          WHERE id = $1 AND kind = 'scim' AND deleted_at IS NULL FOR UPDATE",
        provider
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?
    .ok_or(ScimRepoError::NotFound)?;
    Ok(row.owner_org)
}

async fn member_ids(
    conn: &mut PgConnection,
    ctx: &ScimContext,
    group: Uuid,
) -> Result<BTreeSet<UserId>, ScimRepoError> {
    Ok(sqlx::query_scalar!(
        "SELECT m.user_id FROM scim_group_members m
           JOIN users u ON u.id = m.user_id AND u.managed_by_provider_id = $2
                       AND u.deleted_at IS NULL
          WHERE m.group_id = $1",
        group,
        to_uuid(ctx.provider.ulid())
    )
    .fetch_all(conn)
    .await
    .map_err(db)?
    .into_iter()
    .map(user_id)
    .collect())
}

/// Takes the row of a user of the calling provider `FOR UPDATE`.
async fn lock_user(
    conn: &mut PgConnection,
    ctx: &ScimContext,
    id: Uuid,
) -> Result<(), ScimRepoError> {
    sqlx::query_scalar!(
        "SELECT id FROM users
          WHERE id = $1 AND managed_by_provider_id = $2 AND deleted_at IS NULL
            AND home_org_id IS NOT DISTINCT FROM $3 FOR UPDATE",
        id,
        to_uuid(ctx.provider.ulid()),
        org_uuid(ctx.owner_org)
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?
    .map(drop)
    .ok_or(ScimRepoError::NotFound)
}

async fn fetch_user(
    conn: &mut PgConnection,
    ctx: &ScimContext,
    id: Uuid,
) -> Result<Option<ScimUserRow>, ScimRepoError> {
    let row = sqlx::query!(
        r#"SELECT u.id, u.email, u.display_name, u.status,
                  (extract(epoch from u.created_at) * 1000000)::bigint AS "created_us!",
                  (extract(epoch from u.updated_at) * 1000000)::bigint AS "updated_us!",
                  (SELECT min(e.external_id) FROM scim_external_ids e
                    WHERE e.provider_id = $1 AND e.resource_type = 'User'
                      AND e.resource_id = u.id) AS "external_id?"
             FROM users u
            WHERE u.id = $2 AND u.managed_by_provider_id = $1 AND u.deleted_at IS NULL
              AND u.home_org_id IS NOT DISTINCT FROM $3"#,
        to_uuid(ctx.provider.ulid()),
        id,
        org_uuid(ctx.owner_org)
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?;
    row.map(|r| {
        Ok(ScimUserRow {
            id: user_id(r.id),
            user_name: r.email,
            external_id: r.external_id,
            display_name: r.display_name,
            status: UserStatus::from_str(&r.status).map_err(db)?,
            created_at: micros(r.created_us)?,
            updated_at: micros(r.updated_us)?,
        })
    })
    .transpose()
}

async fn lock_group(
    conn: &mut PgConnection,
    ctx: &ScimContext,
    id: Uuid,
) -> Result<(), ScimRepoError> {
    sqlx::query_scalar!(
        "SELECT id FROM scim_groups
          WHERE id = $1 AND provider_id = $2 AND deleted_at IS NULL FOR UPDATE",
        id,
        to_uuid(ctx.provider.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?
    .map(drop)
    .ok_or(ScimRepoError::NotFound)
}

async fn fetch_group(
    conn: &mut PgConnection,
    ctx: &ScimContext,
    id: Uuid,
) -> Result<Option<ScimGroupRow>, ScimRepoError> {
    let row = sqlx::query!(
        r#"SELECT g.id, g.display_name, g.team_id,
                  (extract(epoch from g.created_at) * 1000000)::bigint AS "created_us!",
                  (extract(epoch from g.updated_at) * 1000000)::bigint AS "updated_us!",
                  (SELECT min(e.external_id) FROM scim_external_ids e
                    WHERE e.provider_id = $1 AND e.resource_type = 'Group'
                      AND e.resource_id = g.id) AS "external_id?"
             FROM scim_groups g
            WHERE g.id = $2 AND g.provider_id = $1 AND g.deleted_at IS NULL"#,
        to_uuid(ctx.provider.ulid()),
        id
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(db)?;
    let Some(r) = row else {
        return Ok(None);
    };
    Ok(Some(ScimGroupRow {
        id: ScimGroupId::new(from_uuid(r.id)),
        display_name: r.display_name,
        external_id: r.external_id,
        members: member_ids(conn, ctx, r.id).await?,
        team: r.team_id.map(team_id),
        created_at: micros(r.created_us)?,
        updated_at: micros(r.updated_us)?,
    }))
}

/// Takes the provider's change-guard row `FOR UPDATE`, creating it first. Every write that can
/// touch the guard takes it before any user or group row, and users in id order, so concurrent
/// writes cannot deadlock.
async fn lock_guard(conn: &mut PgConnection, provider: Uuid) -> Result<(), ScimRepoError> {
    sqlx::query!(
        "INSERT INTO scim_change_guard (provider_id) VALUES ($1) ON CONFLICT DO NOTHING",
        provider
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    sqlx::query_scalar!(
        "SELECT provider_id FROM scim_change_guard WHERE provider_id = $1 FOR UPDATE",
        provider
    )
    .fetch_one(conn)
    .await
    .map_err(db)
    .map(drop)
}

/// Locks the users in id order.
async fn lock_users(
    conn: &mut PgConnection,
    users: &BTreeSet<UserId>,
) -> Result<(), ScimRepoError> {
    let ids: Vec<Uuid> = users.iter().map(|u| to_uuid(u.ulid())).collect();
    sqlx::query_scalar!(
        "SELECT id FROM users WHERE id = ANY($1) ORDER BY id FOR UPDATE",
        &ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)
    .map(drop)
}

/// Admits `affected` destructive operations through the provider's change guard. A trip is
/// recorded (`tripped_at`, one `identity` alert per provider and UTC hour) and returned as
/// `GuardTripped`; the caller commits so the trip survives, having written nothing else yet.
async fn admit(
    conn: &mut PgConnection,
    ctx: &ScimContext,
    req: &GuardRequest,
    affected: u64,
) -> Result<(), ScimRepoError> {
    if affected == 0 {
        return Ok(());
    }
    let provider = to_uuid(ctx.provider.ulid());
    lock_guard(conn, provider).await?;
    let row = sqlx::query!(
        r#"SELECT buckets,
                  (extract(epoch from approved_until) * 1000000)::bigint AS "approved_us?"
             FROM scim_change_guard WHERE provider_id = $1 FOR UPDATE"#,
        provider
    )
    .fetch_one(&mut *conn)
    .await
    .map_err(db)?;
    let active = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM users
            WHERE managed_by_provider_id = $1 AND status = 'active' AND deleted_at IS NULL"#,
        provider
    )
    .fetch_one(&mut *conn)
    .await
    .map_err(db)?;
    let active = u64::try_from(active).map_err(db)?;
    let mut window: GuardWindow = serde_json::from_value(row.buckets).map_err(db)?;
    let approved = row.approved_us.map(micros).transpose()?;
    let decision = guard_admit(
        &mut window,
        req.now.as_second().div_euclid(60),
        affected,
        active,
        &ctx.guard,
        approved,
        req.now,
    );
    let tripped = matches!(decision, GuardDecision::Trip { .. });
    sqlx::query!(
        "UPDATE scim_change_guard
            SET buckets = $2, tripped_at = CASE WHEN $3 THEN now() ELSE tripped_at END
          WHERE provider_id = $1",
        provider,
        serde_json::to_value(&window).map_err(db)?,
        tripped
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    let GuardDecision::Trip { retry_after_s } = decision else {
        return Ok(());
    };
    let metadata = json!({
        "alert_type": "scim_change_guard_tripped",
        "provider": ctx.provider.to_string(),
        "affected": affected,
        "threshold": guard_threshold(&ctx.guard, active),
    });
    sqlx::query!(
        "INSERT INTO event_outbox (event_id, kind, org_id, metadata, dedup_key)
         VALUES ($1, 'identity', $2, $3,
                 'identity_scim_guard:' || $4::text || ':'
                   || to_char(now() AT TIME ZONE 'utc', 'YYYY-MM-DD-HH24'))
         ON CONFLICT (dedup_key) WHERE dedup_key IS NOT NULL DO NOTHING",
        to_uuid(req.alert.ulid()),
        org_uuid(ctx.owner_org),
        metadata,
        ctx.provider.to_string()
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    Err(ScimRepoError::GuardTripped { retry_after_s })
}

/// Commits on success and on the two refusals that record themselves (a guard trip and the
/// audited refusal to reactivate a disabled user, each the only thing the transaction wrote);
/// any other failure rolls back.
async fn settle<T>(tx: Tx, outcome: Result<T, ScimRepoError>) -> Result<T, ScimRepoError> {
    match outcome {
        Ok(_) | Err(ScimRepoError::GuardTripped { .. } | ScimRepoError::Disabled) => {
            tx.commit().await.map_err(db)?;
            outcome
        }
        Err(_) => outcome,
    }
}

async fn insert_external_id(
    conn: &mut PgConnection,
    provider: Uuid,
    resource_type: &str,
    external_id: &str,
    resource: Uuid,
) -> Result<(), ScimRepoError> {
    sqlx::query!(
        "INSERT INTO scim_external_ids (provider_id, resource_type, external_id, resource_id)
         VALUES ($1, $2, $3, $4)",
        provider,
        resource_type,
        external_id,
        resource
    )
    .execute(conn)
    .await
    .map(drop)
    .map_err(write_error)
}

/// Deactivates `user` like a disabling (`session_epoch`, `owner_disabled` blocks, license
/// release), but into `scim_deactivated`.
async fn deactivate(
    conn: &mut PgConnection,
    user: Uuid,
    limits: Option<&litellm_domain::license::limits::Limits>,
) -> Result<BTreeSet<OrgId>, ScimRepoError> {
    sqlx::query!(
        "UPDATE users SET status = 'scim_deactivated', session_epoch = session_epoch + 1,
                          version = version + 1, updated_at = now()
          WHERE id = $1",
        user
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    purge_user_mcp_state(conn, user).await.map_err(db)?;
    let keys: Vec<LockedKey> = sqlx::query!(
        "SELECT id, org_id, state, block_reasons FROM api_keys
          WHERE owner_user_id = $1 AND state NOT IN ('expired','revoked') AND deleted_at IS NULL
          ORDER BY id FOR UPDATE",
        user
    )
    .fetch_all(&mut *conn)
    .await
    .map_err(db)?
    .into_iter()
    .map(|k| locked_key(k.id, k.org_id, &k.state, &k.block_reasons).map_err(db))
    .collect::<Result<_, _>>()?;
    let mut effects = CascadeEffects::default();
    let mut orgs = apply_key_cascade(conn, &keys, KeyCascade::OwnerDisabled, &mut effects)
        .await
        .map_err(db)?;
    let member_orgs = sqlx::query_scalar!(
        "SELECT DISTINCT m.org_id FROM memberships m
           JOIN organizations o ON o.id = m.org_id AND o.deleted_at IS NULL
          WHERE m.user_id = $1",
        user
    )
    .fetch_all(&mut *conn)
    .await
    .map_err(db)?;
    orgs.extend(member_orgs.into_iter().map(org_id));
    let counters = user_counters(conn, user).await.map_err(db)?;
    release_usage(conn, &counters, limits).await.map_err(db)?;
    Ok(orgs)
}

/// Lifts the `owner_disabled` block of the user's keys; a key blocked for another reason stays
/// blocked.
async fn unblock_keys(
    conn: &mut PgConnection,
    user: Uuid,
) -> Result<BTreeSet<OrgId>, ScimRepoError> {
    let keys = sqlx::query!(
        "SELECT id, org_id, state, block_reasons FROM api_keys
          WHERE owner_user_id = $1 AND state = 'blocked' AND deleted_at IS NULL
          ORDER BY id FOR UPDATE",
        user
    )
    .fetch_all(&mut *conn)
    .await
    .map_err(db)?;
    let mut orgs = BTreeSet::new();
    for key in keys {
        let from = key_state(&key.state, &key.block_reasons).map_err(db)?;
        let to =
            transition(&from, &ApiKeyEvent::Unblock(BlockReason::OwnerDisabled)).map_err(db)?;
        if to == from || to == ApiKeyState::Revoked {
            continue;
        }
        let (status, reasons) = to.to_parts();
        let reasons: Vec<String> = reasons.iter().map(|r| r.name().to_owned()).collect();
        sqlx::query!(
            "UPDATE api_keys SET state = $2, block_reasons = $3, version = version + 1,
                                 updated_at = now()
              WHERE id = $1",
            key.id,
            status.name(),
            &reasons
        )
        .execute(&mut *conn)
        .await
        .map_err(db)?;
        orgs.insert(org_id(key.org_id));
    }
    Ok(orgs)
}

impl PgScimRepo {
    async fn begin(&self) -> Result<Tx, ScimRepoError> {
        self.pool.begin().await.map_err(db)
    }

    /// Recomputes what the provider grants `user` from the user's SCIM groups and writes the
    /// difference to the grants the provider made. Users the provider does not manage are never
    /// touched, so a merge cannot turn a SCIM push into a grant for a foreign account.
    async fn sync_grants(
        &self,
        conn: &mut PgConnection,
        ctx: &ScimContext,
        user: UserId,
        mode: RoleSync,
        touched: &mut BTreeSet<OrgId>,
    ) -> Result<(), ScimRepoError> {
        let provider = to_uuid(ctx.provider.ulid());
        let managed = sqlx::query_scalar!(
            "SELECT id FROM users WHERE id = $1 AND managed_by_provider_id = $2 AND deleted_at IS NULL",
            to_uuid(user.ulid()),
            provider
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)?;
        if managed.is_none() {
            return Ok(());
        }
        let groups = sqlx::query!(
            r#"SELECT g.display_name, t.org_id AS "org_id?", t.id AS "team_id?"
                 FROM scim_group_members m
                 JOIN scim_groups g ON g.id = m.group_id AND g.provider_id = $2
                                   AND g.deleted_at IS NULL
                 LEFT JOIN teams t ON t.id = g.team_id AND t.deleted_at IS NULL AND NOT t.is_system
                WHERE m.user_id = $1"#,
            to_uuid(user.ulid()),
            provider
        )
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?
        .into_iter()
        .map(|r| GroupFacts {
            name: r.display_name,
            team: r
                .org_id
                .zip(r.team_id)
                .map(|(o, t)| (org_id(o), team_id(t))),
        })
        .collect::<Vec<_>>();
        let desired = scim_desired_grants(
            ctx.provider,
            scope_of(ctx.owner_org),
            ctx.max_role,
            &ctx.mappings,
            &groups,
        );
        let current = granted_by(conn, ctx.provider, user).await?;
        let diff = sync_diff(&current, &desired, mode, false);
        if diff.add.is_empty() && diff.remove.is_empty() {
            return Ok(());
        }
        let mut removed = false;
        for target in &diff.remove {
            removed |= remove_grant(conn, ctx.provider, user, target)
                .await
                .map_err(grant_error)?;
            touched.extend(target.org());
        }
        for target in &diff.add {
            let id = MembershipId::new(self.ids.ulid());
            add_grant(conn, ctx.provider, user, id, target)
                .await
                .map_err(grant_error)?;
            touched.extend(target.org());
        }
        if removed {
            sqlx::query!(
                "UPDATE users SET session_epoch = session_epoch + 1, updated_at = now(),
                                  version = version + 1
                  WHERE id = $1",
                to_uuid(user.ulid())
            )
            .execute(&mut *conn)
            .await
            .map_err(db)?;
        }
        let label = |t: &GrantTarget| {
            format!(
                "{}:{}",
                t.role().name(),
                t.org().map_or_else(String::new, |o| o.to_string())
            )
        };
        let details = json!({
            "provider": ctx.provider.to_string(),
            "added": diff.add.iter().map(label).collect::<Vec<_>>(),
            "removed": diff.remove.iter().map(label).collect::<Vec<_>>(),
        });
        let audit = system_audit(
            litellm_domain::ids::EventId::new(self.ids.ulid()),
            ctx.provider,
        );
        audit_scim(
            conn,
            &audit,
            "scim.role_sync",
            "user",
            user.to_string(),
            ctx.owner_org,
            &details,
        )
        .await
    }

    async fn resolve_team(
        &self,
        conn: &mut PgConnection,
        ctx: &ScimContext,
        new: &NewScimGroup,
        limit: &LimitContext,
        touched: &mut BTreeSet<OrgId>,
    ) -> Result<Option<TeamId>, ScimRepoError> {
        let provider = to_uuid(ctx.provider.ulid());
        let linked = sqlx::query!(
            "SELECT t.id, t.org_id FROM scim_group_links l
               JOIN teams t ON t.id = l.team_id AND t.deleted_at IS NULL AND NOT t.is_system
              WHERE l.provider_id = $1 AND l.external_group = $2",
            provider,
            new.group.display_name
        )
        .fetch_optional(&mut *conn)
        .await
        .map_err(db)?;
        if let Some(link) = linked {
            let own_org = ctx.owner_org.is_none_or(|o| o == org_id(link.org_id));
            if own_org {
                return Ok(Some(team_id(link.id)));
            }
            tracing::warn!(provider = %ctx.provider, "a scim group link points outside the provider's organization and is ignored");
        }
        let Some(org) = ctx.owner_org.or(ctx.auto_create_team_org) else {
            return Ok(None);
        };
        let inserted = sqlx::query!(
            "INSERT INTO teams (id, org_id, name, managed_by_provider_id)
             SELECT $1, id, $3, $4 FROM organizations WHERE id = $2 AND deleted_at IS NULL
                FOR KEY SHARE",
            to_uuid(new.team.ulid()),
            to_uuid(org.ulid()),
            new.group.display_name,
            provider
        )
        .execute(&mut *conn)
        .await
        .map_err(write_error)?;
        if inserted.rows_affected() == 0 {
            return Err(ScimRepoError::NotFound);
        }
        touched.insert(org);
        let audit = system_audit(limit.audit_id, ctx.provider);
        adjust_usage(conn, UsageChange::Add(limit, &audit))
            .await
            .map_err(limit_error)?;
        Ok(Some(new.team))
    }
}

/// What `provider` granted `user`: memberships it made and a platform role it granted.
async fn granted_by(
    conn: &mut PgConnection,
    provider: IdentityProviderId,
    user: UserId,
) -> Result<BTreeSet<GrantTarget>, ScimRepoError> {
    let (provider, user) = (to_uuid(provider.ulid()), to_uuid(user.ulid()));
    let mut granted = BTreeSet::new();
    for row in sqlx::query!(
        "SELECT org_id, team_id, role FROM memberships
          WHERE user_id = $1 AND granted_by_provider_id = $2 AND project_id IS NULL",
        user,
        provider
    )
    .fetch_all(&mut *conn)
    .await
    .map_err(db)?
    {
        let role = Role::from_str(&row.role).map_err(db)?;
        granted.insert(match row.team_id {
            Some(team) => GrantTarget::Team(org_id(row.org_id), team_id(team), role),
            None => GrantTarget::Org(org_id(row.org_id), role),
        });
    }
    let platform = sqlx::query_scalar!(
        "SELECT platform_role FROM users
          WHERE id = $1 AND platform_role_granted_by_provider_id = $2",
        user,
        provider
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(db)?
    .flatten();
    if let Some(role) = platform {
        granted.insert(GrantTarget::Platform(Role::from_str(&role).map_err(db)?));
    }
    Ok(granted)
}

async fn check_members(
    conn: &mut PgConnection,
    ctx: &ScimContext,
    members: &BTreeSet<UserId>,
) -> Result<(), ScimRepoError> {
    if members.is_empty() {
        return Ok(());
    }
    let ids: Vec<Uuid> = members.iter().map(|m| to_uuid(m.ulid())).collect();
    let found = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM users
            WHERE id = ANY($1) AND managed_by_provider_id = $2 AND deleted_at IS NULL
              AND home_org_id IS NOT DISTINCT FROM $3"#,
        &ids,
        to_uuid(ctx.provider.ulid()),
        org_uuid(ctx.owner_org)
    )
    .fetch_one(conn)
    .await
    .map_err(db)?;
    if usize::try_from(found).map_err(db)? == ids.len() {
        Ok(())
    } else {
        Err(ScimRepoError::UnknownMember)
    }
}

async fn group_name_taken(
    conn: &mut PgConnection,
    provider: Uuid,
    name: &str,
    except: Option<Uuid>,
) -> Result<bool, ScimRepoError> {
    sqlx::query_scalar!(
        r#"SELECT EXISTS (SELECT 1 FROM scim_groups
                           WHERE provider_id = $1 AND display_name = $2 AND deleted_at IS NULL
                             AND id IS DISTINCT FROM $3) AS "taken!""#,
        provider,
        name,
        except
    )
    .fetch_one(conn)
    .await
    .map_err(db)
}

fn filter_params(filter: Option<&ScimFilter>) -> (Option<&str>, Option<&str>, Option<&str>) {
    match filter {
        Some(ScimFilter::UserNameEq(v)) => (Some(v), None, None),
        Some(ScimFilter::ExternalIdEq(v)) => (None, Some(v), None),
        Some(ScimFilter::DisplayNameEq(v)) => (None, None, Some(v)),
        None => (None, None, None),
    }
}

fn window(offset: u64, count: u64) -> Result<(i64, i64), ScimRepoError> {
    Ok((
        i64::try_from(offset).map_err(db)?,
        i64::try_from(count).map_err(db)?,
    ))
}

async fn update_user_in(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    ctx: &ScimContext,
    id: UserId,
    change: &ScimUserChange,
    limit: &LimitContext,
    guard: &GuardRequest,
) -> Result<ScimUserRow, ScimRepoError> {
    let uuid = to_uuid(id.ulid());
    if change.active == Some(false) {
        lock_guard(conn, to_uuid(ctx.provider.ulid())).await?;
    }
    lock_user(conn, ctx, uuid).await?;
    let current = fetch_user(conn, ctx, uuid)
        .await?
        .ok_or(ScimRepoError::NotFound)?;
    if change.active == Some(true) && current.status == UserStatus::Disabled {
        let recent = sqlx::query_scalar!(
            r#"SELECT EXISTS (SELECT 1 FROM audit_log
                               WHERE action = 'scim.user.reactivate_denied' AND target_id = $1
                                 AND at > now() - $2::bigint * interval '1 second') AS "recent!""#,
            id.to_string(),
            i64::from(ctx.guard.window_s)
        )
        .fetch_one(&mut *conn)
        .await
        .map_err(db)?;
        if !recent {
            let details =
                json!({"provider": ctx.provider.to_string(), "refused": "reactivate_disabled"});
            audit_scim(
                conn,
                audit,
                "scim.user.reactivate_denied",
                "user",
                id.to_string(),
                ctx.owner_org,
                &details,
            )
            .await?;
        }
        return Err(ScimRepoError::Disabled);
    }
    let deactivating = change.active == Some(false) && current.status == UserStatus::Active;
    let reactivating = change.active == Some(true) && current.status == UserStatus::ScimDeactivated;
    if deactivating {
        admit(
            conn,
            ctx,
            guard,
            destructive_count(ScimChange::User(change)),
        )
        .await?;
    }
    if let Some(email) = &change.user_name {
        require_verified_domain(conn, ctx, email).await?;
    }
    let (set_display, display) = match &change.display_name {
        Some(name) => (true, name.as_deref()),
        None => (false, None),
    };
    sqlx::query!(
        "UPDATE users SET email = COALESCE($2, email),
                          display_name = CASE WHEN $3 THEN $4 ELSE display_name END,
                          updated_at = now(), version = version + 1
          WHERE id = $1",
        uuid,
        change.user_name,
        set_display,
        display
    )
    .execute(&mut *conn)
    .await
    .map_err(write_error)?;
    if let Some(external) = &change.external_id {
        let provider = to_uuid(ctx.provider.ulid());
        sqlx::query!(
            "DELETE FROM scim_external_ids
              WHERE provider_id = $1 AND resource_type = 'User' AND resource_id = $2",
            provider,
            uuid
        )
        .execute(&mut *conn)
        .await
        .map_err(db)?;
        if let Some(external) = external {
            insert_external_id(conn, provider, "User", external, uuid).await?;
        }
    }
    let mut orgs = BTreeSet::new();
    if deactivating {
        orgs = deactivate(conn, uuid, limit.limits.as_ref()).await?;
    }
    if reactivating {
        adjust_usage(conn, UsageChange::Add(limit, audit))
            .await
            .map_err(limit_error)?;
        sqlx::query!(
            "UPDATE users SET status = 'active', updated_at = now(), version = version + 1
              WHERE id = $1",
            uuid
        )
        .execute(&mut *conn)
        .await
        .map_err(db)?;
        orgs = unblock_keys(conn, uuid).await?;
    }
    bump_orgs(conn, &orgs).await?;
    let details = json!({
        "provider": ctx.provider.to_string(),
        "deactivated": deactivating,
        "reactivated": reactivating,
    });
    audit_scim(
        conn,
        audit,
        "scim.user.update",
        "user",
        id.to_string(),
        ctx.owner_org,
        &details,
    )
    .await?;
    fetch_user(conn, ctx, uuid)
        .await?
        .ok_or(ScimRepoError::NotFound)
}

async fn deactivate_user_in(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    ctx: &ScimContext,
    id: UserId,
    limit: &LimitContext,
    guard: &GuardRequest,
) -> Result<(), ScimRepoError> {
    let uuid = to_uuid(id.ulid());
    lock_guard(conn, to_uuid(ctx.provider.ulid())).await?;
    lock_user(conn, ctx, uuid).await?;
    let current = fetch_user(conn, ctx, uuid)
        .await?
        .ok_or(ScimRepoError::NotFound)?;
    if current.status != UserStatus::Active {
        return Ok(());
    }
    admit(conn, ctx, guard, 1).await?;
    let orgs = deactivate(conn, uuid, limit.limits.as_ref()).await?;
    bump_orgs(conn, &orgs).await?;
    let details = json!({"provider": ctx.provider.to_string(), "via": "delete"});
    audit_scim(
        conn,
        audit,
        "scim.user.deactivate",
        "user",
        id.to_string(),
        ctx.owner_org,
        &details,
    )
    .await
}

impl PgScimRepo {
    async fn update_group_in(
        &self,
        conn: &mut PgConnection,
        audit: &AuditEntry,
        ctx: &ScimContext,
        id: ScimGroupId,
        change: &GroupChange,
        guard: &GuardRequest,
    ) -> Result<ScimGroupRow, ScimRepoError> {
        let uuid = to_uuid(id.ulid());
        let provider = to_uuid(ctx.provider.ulid());
        lock_guard(conn, provider).await?;
        lock_group(conn, ctx, uuid).await?;
        let current = fetch_group(conn, ctx, uuid)
            .await?
            .ok_or(ScimRepoError::NotFound)?;
        let effective = GroupChange {
            add: change.add.difference(&current.members).copied().collect(),
            remove: change
                .remove
                .intersection(&current.members)
                .copied()
                .collect(),
            display_name: change
                .display_name
                .clone()
                .filter(|name| *name != current.display_name),
        };
        check_members(conn, ctx, &effective.add).await?;
        let touched_users: BTreeSet<UserId> = effective
            .add
            .iter()
            .chain(&effective.remove)
            .copied()
            .collect();
        lock_users(conn, &touched_users).await?;
        admit(
            conn,
            ctx,
            guard,
            destructive_count(ScimChange::Group(&effective)),
        )
        .await?;
        if let Some(name) = &effective.display_name {
            if group_name_taken(conn, provider, name, Some(uuid)).await? {
                return Err(ScimRepoError::Uniqueness);
            }
            sqlx::query!(
                "UPDATE scim_groups SET display_name = $2 WHERE id = $1",
                uuid,
                name
            )
            .execute(&mut *conn)
            .await
            .map_err(db)?;
            sqlx::query!(
                "UPDATE teams SET name = $2, updated_at = now(), version = version + 1
                  WHERE id = $1 AND managed_by_provider_id = $3 AND deleted_at IS NULL",
                current.team.map(|t| to_uuid(t.ulid())),
                name,
                provider
            )
            .execute(&mut *conn)
            .await
            .map_err(write_error)?;
        }
        for member in &effective.add {
            sqlx::query!(
                "INSERT INTO scim_group_members (group_id, user_id) VALUES ($1, $2)
                 ON CONFLICT DO NOTHING",
                uuid,
                to_uuid(member.ulid())
            )
            .execute(&mut *conn)
            .await
            .map_err(db)?;
        }
        for member in &effective.remove {
            sqlx::query!(
                "DELETE FROM scim_group_members WHERE group_id = $1 AND user_id = $2",
                uuid,
                to_uuid(member.ulid())
            )
            .execute(&mut *conn)
            .await
            .map_err(db)?;
        }
        sqlx::query!(
            "UPDATE scim_groups SET updated_at = now(), version = version + 1 WHERE id = $1",
            uuid
        )
        .execute(&mut *conn)
        .await
        .map_err(db)?;
        let mut touched = BTreeSet::new();
        for member in effective.add.iter().chain(&effective.remove) {
            self.sync_grants(conn, ctx, *member, ctx.role_sync, &mut touched)
                .await?;
        }
        bump_orgs(conn, &touched).await?;
        let details = json!({
            "provider": ctx.provider.to_string(),
            "added": effective.add.len(),
            "removed": effective.remove.len(),
            "renamed": effective.display_name.is_some(),
        });
        audit_scim(
            conn,
            audit,
            "scim.group.update",
            "scim_group",
            id.to_string(),
            ctx.owner_org,
            &details,
        )
        .await?;
        fetch_group(conn, ctx, uuid)
            .await?
            .ok_or(ScimRepoError::NotFound)
    }

    async fn delete_group_in(
        &self,
        conn: &mut PgConnection,
        audit: &AuditEntry,
        ctx: &ScimContext,
        id: ScimGroupId,
        guard: &GuardRequest,
    ) -> Result<(), ScimRepoError> {
        let uuid = to_uuid(id.ulid());
        lock_guard(conn, to_uuid(ctx.provider.ulid())).await?;
        lock_group(conn, ctx, uuid).await?;
        let current = fetch_group(conn, ctx, uuid)
            .await?
            .ok_or(ScimRepoError::NotFound)?;
        lock_users(conn, &current.members).await?;
        let removed = GroupChange {
            remove: current.members.clone(),
            ..GroupChange::default()
        };
        admit(
            conn,
            ctx,
            guard,
            destructive_count(ScimChange::Group(&removed)),
        )
        .await?;
        sqlx::query!("DELETE FROM scim_group_members WHERE group_id = $1", uuid)
            .execute(&mut *conn)
            .await
            .map_err(db)?;
        sqlx::query!(
            "UPDATE scim_groups SET deleted_at = now(), updated_at = now(), version = version + 1
              WHERE id = $1",
            uuid
        )
        .execute(&mut *conn)
        .await
        .map_err(db)?;
        let mut touched = BTreeSet::new();
        if let Some(team) = current.team {
            let org = sqlx::query_scalar!(
                "UPDATE teams
                    SET scim_detached_at = now(), updated_at = now(), version = version + 1
                  WHERE id = $1 AND deleted_at IS NULL RETURNING org_id",
                to_uuid(team.ulid())
            )
            .fetch_optional(&mut *conn)
            .await
            .map_err(db)?;
            touched.extend(org.map(org_id));
        }
        for member in &current.members {
            self.sync_grants(conn, ctx, *member, RoleSync::Sync, &mut touched)
                .await?;
        }
        bump_orgs(conn, &touched).await?;
        let details = json!({
            "provider": ctx.provider.to_string(),
            "members": current.members.len(),
            "team": current.team.map(|t| t.to_string()),
        });
        audit_scim(
            conn,
            audit,
            "scim.group.delete",
            "scim_group",
            id.to_string(),
            ctx.owner_org,
            &details,
        )
        .await
    }
}

impl ScimRepo for PgScimRepo {
    async fn token_lookup(&self, hash: &[u8; 32]) -> Result<Option<ScimTokenRow>, ScimRepoError> {
        let row = sqlx::query!(
            r#"SELECT t.id, t.provider_id,
                      (extract(epoch from t.expires_at) * 1000000)::bigint AS "expires_us!",
                      t.revoked_at IS NOT NULL AS "revoked!",
                      t.allowed_cidrs::text[] AS "allowed_cidrs?"
                 FROM scim_tokens t
                 JOIN identity_providers p ON p.id = t.provider_id AND p.deleted_at IS NULL
                WHERE t.token_hash = $1"#,
            &hash[..]
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        let Some(row) = row else {
            return Ok(None);
        };
        let found = ScimTokenRow {
            id: ScimTokenId::new(from_uuid(row.id)),
            provider: IdentityProviderId::new(from_uuid(row.provider_id)),
            expires_at: micros(row.expires_us)?,
            revoked: row.revoked,
            allowed_cidrs: cidrs(row.allowed_cidrs).map_err(db)?,
        };
        if !found.revoked {
            sqlx::query!(
                "UPDATE scim_tokens SET last_used_at = now()
                  WHERE id = $1 AND expires_at > now()
                    AND (last_used_at IS NULL
                         OR last_used_at < now() - $2::bigint * interval '1 second')",
                row.id,
                LAST_USED_THROTTLE_S
            )
            .execute(&self.pool)
            .await
            .map_err(db)?;
        }
        Ok(Some(found))
    }

    async fn create_token(
        &self,
        audit: &AuditEntry,
        provider: IdentityProviderId,
        row: &NewScimToken,
    ) -> Result<(), ScimTokenError> {
        let mut tx = self.pool.begin().await.map_err(token_db)?;
        if let Some(idem) = &row.idempotency {
            match take_slot(&mut tx, idem, &row.id.to_string()).await {
                Ok(Slot::Taken) => {}
                Ok(Slot::Replay(stored)) => {
                    return Err(ScimTokenError::AlreadyIssued(
                        ScimTokenId::from_str(&stored).map_err(token_db)?,
                    ));
                }
                Err(IdentityRepoError::IdempotencyMismatch) => {
                    return Err(ScimTokenError::IdempotencyMismatch);
                }
                Err(other) => return Err(token_db(other)),
            }
        }
        let provider_id = to_uuid(provider.ulid());
        let owner = lock_provider(&mut tx, provider_id)
            .await
            .map_err(|e| match e {
                ScimRepoError::NotFound => ScimTokenError::NotFound,
                other => token_db(other),
            })?;
        let valid = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM scim_tokens
                WHERE provider_id = $1 AND revoked_at IS NULL AND expires_at > now()"#,
            provider_id
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(token_db)?;
        if u64::try_from(valid).map_err(token_db)? >= MAX_ACTIVE_TOKENS {
            return Err(ScimTokenError::TooMany);
        }
        let cidr_text: Option<Vec<String>> = row
            .allowed_cidrs
            .as_ref()
            .map(|list| list.iter().map(ToString::to_string).collect());
        sqlx::query!(
            "INSERT INTO scim_tokens
               (id, provider_id, token_hash, token_prefix, expires_at, allowed_cidrs, created_by)
             VALUES ($1, $2, $3, $4,
                     timestamptz 'epoch' + $5::bigint * interval '1 microsecond',
                     $6::text[]::cidr[], $7)",
            to_uuid(row.id.ulid()),
            provider_id,
            &row.token_hash[..],
            row.prefix,
            ts_to_micros(row.expires_at),
            cidr_text.as_deref(),
            audit.actor_id
        )
        .execute(&mut *tx)
        .await
        .map_err(token_db)?;
        let details = json!({"provider": provider.to_string(), "prefix": row.prefix});
        audit_scim(
            &mut tx,
            audit,
            "scim.token.create",
            "scim_token",
            row.id.to_string(),
            owner.map(org_id),
            &details,
        )
        .await
        .map_err(token_db)?;
        tx.commit().await.map_err(token_db)
    }

    async fn revoke_token(
        &self,
        audit: &AuditEntry,
        provider: IdentityProviderId,
        id: ScimTokenId,
    ) -> Result<(), ScimTokenError> {
        let mut tx = self.pool.begin().await.map_err(token_db)?;
        let revoked = sqlx::query_scalar!(
            "UPDATE scim_tokens SET revoked_at = now()
              WHERE id = $1 AND provider_id = $2 AND revoked_at IS NULL
          RETURNING id",
            to_uuid(id.ulid()),
            to_uuid(provider.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(token_db)?;
        if revoked.is_none() {
            return Err(ScimTokenError::NotFound);
        }
        let owner = sqlx::query_scalar!(
            "SELECT owner_org FROM identity_providers WHERE id = $1",
            to_uuid(provider.ulid())
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(token_db)?;
        let details = json!({"provider": provider.to_string()});
        audit_scim(
            &mut tx,
            audit,
            "scim.token.revoke",
            "scim_token",
            id.to_string(),
            owner.map(org_id),
            &details,
        )
        .await
        .map_err(token_db)?;
        tx.commit().await.map_err(token_db)
    }

    async fn list_tokens(
        &self,
        provider: IdentityProviderId,
    ) -> Result<Vec<ScimTokenMeta>, ScimRepoError> {
        sqlx::query!(
            r#"SELECT id, token_prefix, allowed_cidrs::text[] AS "allowed_cidrs?", created_by,
                      (extract(epoch from expires_at) * 1000000)::bigint AS "expires_us!",
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from revoked_at) * 1000000)::bigint AS "revoked_us?",
                      (extract(epoch from last_used_at) * 1000000)::bigint AS "used_us?"
                 FROM scim_tokens WHERE provider_id = $1 ORDER BY created_at, id"#,
            to_uuid(provider.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?
        .into_iter()
        .map(|r| {
            Ok(ScimTokenMeta {
                id: ScimTokenId::new(from_uuid(r.id)),
                prefix: r.token_prefix,
                expires_at: micros(r.expires_us)?,
                allowed_cidrs: cidrs(r.allowed_cidrs).map_err(db)?,
                revoked_at: r.revoked_us.map(micros).transpose()?,
                last_used_at: r.used_us.map(micros).transpose()?,
                created_by: r.created_by,
                created_at: micros(r.created_us)?,
            })
        })
        .collect()
    }

    async fn list_group_links(
        &self,
        provider: IdentityProviderId,
    ) -> Result<Vec<ScimGroupLink>, ScimRepoError> {
        sqlx::query!(
            r#"SELECT external_group, team_id, created_by,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!"
                 FROM scim_group_links WHERE provider_id = $1 ORDER BY external_group"#,
            to_uuid(provider.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?
        .into_iter()
        .map(|r| {
            Ok(ScimGroupLink {
                external_group: r.external_group,
                team: team_id(r.team_id),
                created_by: r.created_by,
                created_at: micros(r.created_us)?,
            })
        })
        .collect()
    }

    async fn create_group_link(
        &self,
        audit: &AuditEntry,
        provider: IdentityProviderId,
        external_group: &str,
        team: TeamId,
    ) -> Result<ScimGroupLink, GroupLinkError> {
        let mut tx = self.pool.begin().await.map_err(link_db)?;
        let owner = lock_provider(&mut tx, to_uuid(provider.ulid()))
            .await
            .map_err(link_scim)?;
        linkable_team(&mut tx, team, owner).await?;
        let created = sqlx::query_scalar!(
            r#"INSERT INTO scim_group_links (provider_id, external_group, team_id, created_by)
               VALUES ($1, $2, $3, $4)
               ON CONFLICT DO NOTHING
               RETURNING (extract(epoch from created_at) * 1000000)::bigint AS "created_us!""#,
            to_uuid(provider.ulid()),
            external_group,
            to_uuid(team.ulid()),
            audit.actor_id
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(link_db)?
        .ok_or(GroupLinkError::Duplicate)?;
        let change = LinkChange {
            action: "scim.group_link.create",
            provider,
            external_group,
            team,
            owner,
        };
        audit_link(&mut tx, audit, &change).await?;
        tx.commit().await.map_err(link_db)?;
        Ok(ScimGroupLink {
            external_group: external_group.to_owned(),
            team,
            created_by: audit.actor_id.clone(),
            created_at: micros(created).map_err(link_scim)?,
        })
    }

    async fn update_group_link(
        &self,
        audit: &AuditEntry,
        provider: IdentityProviderId,
        external_group: &str,
        team: TeamId,
    ) -> Result<ScimGroupLink, GroupLinkError> {
        let mut tx = self.pool.begin().await.map_err(link_db)?;
        let owner = lock_provider(&mut tx, to_uuid(provider.ulid()))
            .await
            .map_err(link_scim)?;
        linkable_team(&mut tx, team, owner).await?;
        let row = sqlx::query!(
            r#"UPDATE scim_group_links SET team_id = $3
                WHERE provider_id = $1 AND external_group = $2
            RETURNING created_by, (extract(epoch from created_at) * 1000000)::bigint AS "created_us!""#,
            to_uuid(provider.ulid()),
            external_group,
            to_uuid(team.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(link_db)?
        .ok_or(GroupLinkError::NotFound)?;
        let change = LinkChange {
            action: "scim.group_link.update",
            provider,
            external_group,
            team,
            owner,
        };
        audit_link(&mut tx, audit, &change).await?;
        tx.commit().await.map_err(link_db)?;
        Ok(ScimGroupLink {
            external_group: external_group.to_owned(),
            team,
            created_by: row.created_by,
            created_at: micros(row.created_us).map_err(link_scim)?,
        })
    }

    async fn delete_group_link(
        &self,
        audit: &AuditEntry,
        provider: IdentityProviderId,
        external_group: &str,
    ) -> Result<(), GroupLinkError> {
        let mut tx = self.pool.begin().await.map_err(link_db)?;
        let owner = lock_provider(&mut tx, to_uuid(provider.ulid()))
            .await
            .map_err(link_scim)?;
        let team = sqlx::query_scalar!(
            "DELETE FROM scim_group_links WHERE provider_id = $1 AND external_group = $2
          RETURNING team_id",
            to_uuid(provider.ulid()),
            external_group
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(link_db)?
        .ok_or(GroupLinkError::NotFound)?;
        let change = LinkChange {
            action: "scim.group_link.delete",
            provider,
            external_group,
            team: team_id(team),
            owner,
        };
        audit_link(&mut tx, audit, &change).await?;
        tx.commit().await.map_err(link_db)
    }

    async fn create_user(
        &self,
        audit: &AuditEntry,
        ctx: &ScimContext,
        new: &NewScimUser,
        limit: &LimitContext,
    ) -> Result<ScimUserRow, ScimRepoError> {
        let mut tx = self.begin().await?;
        let provider = to_uuid(ctx.provider.ulid());
        share_provider(&mut tx, provider).await?;
        require_verified_domain(&mut tx, ctx, &new.user.user_name).await?;
        let id = to_uuid(new.id.ulid());
        let status = if new.user.active {
            UserStatus::Active
        } else {
            UserStatus::ScimDeactivated
        };
        sqlx::query!(
            "INSERT INTO users (id, email, status, home_org_id, managed_by_provider_id, display_name)
             VALUES ($1, $2, $3, $4, $5, $6)",
            id,
            new.user.user_name,
            status.name(),
            org_uuid(ctx.owner_org),
            provider,
            new.user.display_name
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        sqlx::query!(
            "INSERT INTO user_identities (id, user_id, provider_id, subject, channel, linked_by)
             VALUES ($1, $2, $3, $4, 'scim', 'scim')",
            to_uuid(new.identity.ulid()),
            id,
            provider,
            new.id.to_string()
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        if let Some(external) = &new.user.external_id {
            insert_external_id(&mut tx, provider, "User", external, id).await?;
        }
        let details = json!({"provider": ctx.provider.to_string(), "active": new.user.active});
        audit_scim(
            &mut tx,
            audit,
            "scim.user.create",
            "user",
            new.id.to_string(),
            ctx.owner_org,
            &details,
        )
        .await?;
        if new.user.active {
            adjust_usage(&mut tx, UsageChange::Add(limit, audit))
                .await
                .map_err(limit_error)?;
        }
        let row = fetch_user(&mut tx, ctx, id)
            .await?
            .ok_or(ScimRepoError::NotFound)?;
        tx.commit().await.map_err(db)?;
        Ok(row)
    }

    async fn get_user(&self, ctx: &ScimContext, id: UserId) -> Result<ScimUserRow, ScimRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_user(&mut conn, ctx, to_uuid(id.ulid()))
            .await?
            .ok_or(ScimRepoError::NotFound)
    }

    async fn list_users(
        &self,
        ctx: &ScimContext,
        filter: Option<&ScimFilter>,
        offset: u64,
        count: u64,
    ) -> Result<(Vec<ScimUserRow>, u64), ScimRepoError> {
        let (name, external, display) = filter_params(filter);
        let (provider, org) = (to_uuid(ctx.provider.ulid()), org_uuid(ctx.owner_org));
        let (offset, count) = window(offset, count)?;
        let mut conn = self.pool.acquire().await.map_err(db)?;
        let total = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM users u
                WHERE u.managed_by_provider_id = $1 AND u.deleted_at IS NULL
                  AND u.home_org_id IS NOT DISTINCT FROM $2
                  AND ($3::text IS NULL OR lower(u.email) = lower($3))
                  AND ($5::text IS NULL OR u.display_name = $5)
                  AND ($4::text IS NULL OR EXISTS (
                        SELECT 1 FROM scim_external_ids e
                         WHERE e.provider_id = $1 AND e.resource_type = 'User'
                           AND e.resource_id = u.id AND e.external_id = $4))"#,
            provider,
            org,
            name,
            external,
            display
        )
        .fetch_one(&mut *conn)
        .await
        .map_err(db)?;
        let ids = sqlx::query_scalar!(
            r#"SELECT u.id FROM users u
                WHERE u.managed_by_provider_id = $1 AND u.deleted_at IS NULL
                  AND u.home_org_id IS NOT DISTINCT FROM $2
                  AND ($3::text IS NULL OR lower(u.email) = lower($3))
                  AND ($5::text IS NULL OR u.display_name = $5)
                  AND ($4::text IS NULL OR EXISTS (
                        SELECT 1 FROM scim_external_ids e
                         WHERE e.provider_id = $1 AND e.resource_type = 'User'
                           AND e.resource_id = u.id AND e.external_id = $4))
                ORDER BY u.id OFFSET $6 LIMIT $7"#,
            provider,
            org,
            name,
            external,
            display,
            offset,
            count
        )
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        let mut rows = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(row) = fetch_user(&mut conn, ctx, id).await? {
                rows.push(row);
            }
        }
        Ok((rows, u64::try_from(total).map_err(db)?))
    }

    async fn update_user(
        &self,
        audit: &AuditEntry,
        ctx: &ScimContext,
        id: UserId,
        change: &ScimUserChange,
        limit: &LimitContext,
        guard: &GuardRequest,
    ) -> Result<ScimUserRow, ScimRepoError> {
        let mut tx = self.begin().await?;
        let outcome = update_user_in(&mut tx, audit, ctx, id, change, limit, guard).await;
        settle(tx, outcome).await
    }

    async fn deactivate_user(
        &self,
        audit: &AuditEntry,
        ctx: &ScimContext,
        id: UserId,
        limit: &LimitContext,
        guard: &GuardRequest,
    ) -> Result<(), ScimRepoError> {
        let mut tx = self.begin().await?;
        let outcome = deactivate_user_in(&mut tx, audit, ctx, id, limit, guard).await;
        settle(tx, outcome).await
    }

    async fn create_group(
        &self,
        audit: &AuditEntry,
        ctx: &ScimContext,
        new: &NewScimGroup,
        limit: &LimitContext,
    ) -> Result<ScimGroupRow, ScimRepoError> {
        let mut tx = self.begin().await?;
        let provider = to_uuid(ctx.provider.ulid());
        lock_provider(&mut tx, provider).await?;
        if group_name_taken(&mut tx, provider, &new.group.display_name, None).await? {
            return Err(ScimRepoError::Uniqueness);
        }
        check_members(&mut tx, ctx, &new.group.members).await?;
        let mut touched = BTreeSet::new();
        let team = self
            .resolve_team(&mut tx, ctx, new, limit, &mut touched)
            .await?;
        let id = to_uuid(new.id.ulid());
        sqlx::query!(
            "INSERT INTO scim_groups (id, provider_id, display_name, team_id)
             VALUES ($1, $2, $3, $4)",
            id,
            provider,
            new.group.display_name,
            team.map(|t| to_uuid(t.ulid()))
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        if let Some(external) = &new.group.external_id {
            insert_external_id(&mut tx, provider, "Group", external, id).await?;
        }
        for member in &new.group.members {
            sqlx::query!(
                "INSERT INTO scim_group_members (group_id, user_id) VALUES ($1, $2)",
                id,
                to_uuid(member.ulid())
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        }
        for member in &new.group.members {
            self.sync_grants(&mut tx, ctx, *member, ctx.role_sync, &mut touched)
                .await?;
        }
        bump_orgs(&mut tx, &touched).await?;
        let details = json!({
            "provider": ctx.provider.to_string(),
            "members": new.group.members.len(),
            "team": team.map(|t| t.to_string()),
        });
        audit_scim(
            &mut tx,
            audit,
            "scim.group.create",
            "scim_group",
            new.id.to_string(),
            ctx.owner_org,
            &details,
        )
        .await?;
        let row = fetch_group(&mut tx, ctx, id)
            .await?
            .ok_or(ScimRepoError::NotFound)?;
        tx.commit().await.map_err(db)?;
        Ok(row)
    }

    async fn get_group(
        &self,
        ctx: &ScimContext,
        id: ScimGroupId,
    ) -> Result<ScimGroupRow, ScimRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_group(&mut conn, ctx, to_uuid(id.ulid()))
            .await?
            .ok_or(ScimRepoError::NotFound)
    }

    async fn list_groups(
        &self,
        ctx: &ScimContext,
        filter: Option<&ScimFilter>,
        offset: u64,
        count: u64,
    ) -> Result<(Vec<ScimGroupRow>, u64), ScimRepoError> {
        let (_, external, display) = filter_params(filter);
        let provider = to_uuid(ctx.provider.ulid());
        let (offset, count) = window(offset, count)?;
        let mut conn = self.pool.acquire().await.map_err(db)?;
        let total = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM scim_groups g
                WHERE g.provider_id = $1 AND g.deleted_at IS NULL
                  AND ($2::text IS NULL OR g.display_name = $2)
                  AND ($3::text IS NULL OR EXISTS (
                        SELECT 1 FROM scim_external_ids e
                         WHERE e.provider_id = $1 AND e.resource_type = 'Group'
                           AND e.resource_id = g.id AND e.external_id = $3))"#,
            provider,
            display,
            external
        )
        .fetch_one(&mut *conn)
        .await
        .map_err(db)?;
        let ids = sqlx::query_scalar!(
            r#"SELECT g.id FROM scim_groups g
                WHERE g.provider_id = $1 AND g.deleted_at IS NULL
                  AND ($2::text IS NULL OR g.display_name = $2)
                  AND ($3::text IS NULL OR EXISTS (
                        SELECT 1 FROM scim_external_ids e
                         WHERE e.provider_id = $1 AND e.resource_type = 'Group'
                           AND e.resource_id = g.id AND e.external_id = $3))
                ORDER BY g.id OFFSET $4 LIMIT $5"#,
            provider,
            display,
            external,
            offset,
            count
        )
        .fetch_all(&mut *conn)
        .await
        .map_err(db)?;
        let mut rows = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(row) = fetch_group(&mut conn, ctx, id).await? {
                rows.push(row);
            }
        }
        Ok((rows, u64::try_from(total).map_err(db)?))
    }

    async fn update_group(
        &self,
        audit: &AuditEntry,
        ctx: &ScimContext,
        id: ScimGroupId,
        change: &GroupChange,
        guard: &GuardRequest,
    ) -> Result<ScimGroupRow, ScimRepoError> {
        let mut tx = self.begin().await?;
        let outcome = self
            .update_group_in(&mut tx, audit, ctx, id, change, guard)
            .await;
        settle(tx, outcome).await
    }

    async fn delete_group(
        &self,
        audit: &AuditEntry,
        ctx: &ScimContext,
        id: ScimGroupId,
        guard: &GuardRequest,
    ) -> Result<(), ScimRepoError> {
        let mut tx = self.begin().await?;
        let outcome = self.delete_group_in(&mut tx, audit, ctx, id, guard).await;
        settle(tx, outcome).await
    }

    async fn record_shadow(
        &self,
        audit: &AuditEntry,
        ctx: &ScimContext,
        details: &Value,
    ) -> Result<(), ScimRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        let target = ctx.provider.to_string();
        audit_scim(
            &mut conn,
            audit,
            "scim.shadow_diff",
            "identity_provider",
            target,
            ctx.owner_org,
            details,
        )
        .await
    }

    async fn approve_guard(
        &self,
        audit: &AuditEntry,
        provider: IdentityProviderId,
        until: Timestamp,
    ) -> Result<(), ScimRepoError> {
        let mut tx = self.begin().await?;
        let id = to_uuid(provider.ulid());
        let owner = lock_provider(&mut tx, id).await?;
        sqlx::query!(
            "INSERT INTO scim_change_guard (provider_id, approved_until)
             VALUES ($1, timestamptz 'epoch' + $2::bigint * interval '1 microsecond')
             ON CONFLICT (provider_id) DO UPDATE
               SET approved_until = excluded.approved_until, tripped_at = NULL",
            id,
            ts_to_micros(until)
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        let details = json!({"provider": provider.to_string(), "until": until.to_string()});
        audit_scim(
            &mut tx,
            audit,
            "scim.guard.approve",
            "identity_provider",
            provider.to_string(),
            owner.map(org_id),
            &details,
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn reset_guard(
        &self,
        audit: &AuditEntry,
        provider: IdentityProviderId,
    ) -> Result<(), ScimRepoError> {
        let mut tx = self.begin().await?;
        let id = to_uuid(provider.ulid());
        let owner = lock_provider(&mut tx, id).await?;
        sqlx::query!(
            "INSERT INTO scim_change_guard (provider_id) VALUES ($1)
             ON CONFLICT (provider_id) DO UPDATE
               SET buckets = '{}', tripped_at = NULL, approved_until = NULL",
            id
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        let details = json!({"provider": provider.to_string()});
        audit_scim(
            &mut tx,
            audit,
            "scim.guard.reset",
            "identity_provider",
            provider.to_string(),
            owner.map(org_id),
            &details,
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn guard_state(
        &self,
        provider: IdentityProviderId,
        guard: &GuardConfig,
        now: Timestamp,
    ) -> Result<GuardState, ScimRepoError> {
        let row = sqlx::query!(
            r#"SELECT buckets,
                      (extract(epoch from tripped_at) * 1000000)::bigint AS "tripped_us?",
                      (extract(epoch from approved_until) * 1000000)::bigint AS "approved_us?"
                 FROM scim_change_guard WHERE provider_id = $1"#,
            to_uuid(provider.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        let Some(row) = row else {
            return Ok(GuardState {
                tripped_at: None,
                approved_until: None,
                in_window: 0,
            });
        };
        let buckets: GuardWindow = serde_json::from_value(row.buckets).map_err(db)?;
        let floor = now.as_second().div_euclid(60) - i64::from(guard.window_s / 60).max(1);
        let in_window = buckets
            .buckets
            .iter()
            .filter(|(minute, _)| **minute > floor)
            .fold(0_u64, |a, (_, n)| a.saturating_add(*n));
        Ok(GuardState {
            tripped_at: row.tripped_us.map(micros).transpose()?,
            approved_until: row.approved_us.map(micros).transpose()?,
            in_window,
        })
    }
}
