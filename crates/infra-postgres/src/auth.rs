//! Virtual-key lookup, bootstrap and break-glass audit (design §8.1; plan Task 19, D18, D29,
//! D30).
//!
//! `by_hash` reads through the auth pool: one statement finds the key by its unique `key_hash`
//! index together with its parents' liveness and its owner, and a user owner's memberships in
//! the key's organization follow in a second one. The bootstrap and break-glass writes go
//! through the admin pool, each in one transaction.

use std::collections::BTreeSet;
use std::str::FromStr;

use ipnet::IpNet;
use litellm_domain::admission::end_user::EndUserSource;
use litellm_domain::authz::{KeyScope, Role};
use litellm_domain::ids::{
    AgentId, ApiKeyId, MembershipId, OrgId, ProjectId, ServiceAccountId, TeamId, UserId,
};
use litellm_domain::integrations::policy::LoggingPolicy;
use litellm_domain::keys::KeyHash;
use litellm_domain::license::limits::LimitPoint;
use litellm_domain::limits::LimitPolicy;
use litellm_ports::auth::{
    AuthRepoError, BootstrapState, ExternalServiceAccount, ExternalUser, KeyRecord,
    MembershipRecord, OwnerRecord, PrincipalRecord, PrincipalRepo,
};
use litellm_ports::config::ConfigScope;
use litellm_ports::license::LimitContext;
use litellm_ports::tenancy::AuditEntry;
use sqlx::{PgConnection, PgPool};
use tracing::Instrument;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::jobs::job_lock_key;
use crate::license::{UsageChange, adjust_usage};
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, key_state, write_audit};

/// Name of the platform system organization and of its system team (D30).
pub const PLATFORM_SYSTEM: &str = "platform-system";

/// The advisory lock name that serializes bootstraps (D29).
const BOOTSTRAP_LOCK: &str = "bootstrap";

/// Authentication reads (auth pool) and bootstrap writes (admin pool).
#[derive(Debug, Clone)]
pub struct PgPrincipalRepo {
    auth: PgPool,
    admin: PgPool,
}

impl PgPrincipalRepo {
    pub fn new(pools: &PgPools) -> PgPrincipalRepo {
        PgPrincipalRepo {
            auth: pools.auth().clone(),
            admin: pools.admin().clone(),
        }
    }
}

fn persistence(e: impl std::fmt::Display) -> AuthRepoError {
    AuthRepoError::Persistence(e.to_string())
}

/// A taken email is the caller's input; any other uniqueness violation is a concurrent
/// bootstrap (`Conflict`).
fn bootstrap_error(e: sqlx::Error) -> AuthRepoError {
    let classified =
        e.as_database_error()
            .and_then(|d| match (d.code().as_deref(), d.constraint()) {
                (Some("23505"), Some("users_email_live")) => Some(AuthRepoError::Validation(
                    "email is already in use".to_owned(),
                )),
                (Some("23505"), _) => Some(AuthRepoError::Conflict),
                _ => None,
            });
    classified.unwrap_or_else(|| persistence(e))
}

fn unsigned(column: &str, v: i64) -> Result<u64, AuthRepoError> {
    u64::try_from(v).map_err(|_| persistence(format!("negative {column} {v}")))
}

fn policy(v: Option<serde_json::Value>) -> Result<Option<LimitPolicy>, AuthRepoError> {
    v.map(serde_json::from_value::<LimitPolicy>)
        .transpose()
        .map_err(persistence)
}

/// A key's `end_user_sources`; NULL (not configured) is empty: the team's sources apply.
fn end_user_sources(names: Option<&[String]>) -> Result<Vec<EndUserSource>, AuthRepoError> {
    names
        .unwrap_or_default()
        .iter()
        .map(|n| n.parse::<EndUserSource>().map_err(persistence))
        .collect()
}

/// A key's `allowed_cidrs` as PostgreSQL prints a `cidr[]`; NULL (not configured) stays `None`.
fn cidrs(list: Option<Vec<String>>) -> Result<Option<Vec<IpNet>>, AuthRepoError> {
    list.map(|nets| {
        nets.iter()
            .map(|n| n.parse::<IpNet>().map_err(persistence))
            .collect()
    })
    .transpose()
}

fn role(name: &str) -> Result<Role, AuthRepoError> {
    Role::from_str(name).map_err(persistence)
}

fn ts(us: Option<i64>) -> Result<Option<jiff::Timestamp>, AuthRepoError> {
    us.map(ts_from_micros).transpose().map_err(persistence)
}

async fn memberships(
    conn: &mut PgConnection,
    user: Uuid,
    org: Uuid,
) -> Result<Vec<MembershipRecord>, AuthRepoError> {
    sqlx::query!(
        "SELECT id, team_id, project_id, role, limit_policy, version
           FROM memberships WHERE user_id = $1 AND org_id = $2 ORDER BY id",
        user,
        org
    )
    .fetch_all(conn)
    .await
    .map_err(persistence)?
    .into_iter()
    .map(|r| {
        Ok(MembershipRecord {
            id: MembershipId::new(from_uuid(r.id)),
            team: r.team_id.map(|t| TeamId::new(from_uuid(t))),
            project: r.project_id.map(|p| ProjectId::new(from_uuid(p))),
            role: role(&r.role)?,
            limit_policy: policy(r.limit_policy)?,
            version: unsigned("memberships.version", r.version)?,
        })
    })
    .collect()
}

/// Fetches one key row with `$sql` bound to `$bind` and assembles its record. The two lookups
/// (by hash, by id) select the same columns and differ only in the `WHERE` clause.
macro_rules! key_record {
    ($conn:expr, $sql:literal, $bind:expr) => {{
        let conn: &mut PgConnection = $conn;
        let Some(r) = sqlx::query!($sql, $bind)
            .fetch_optional(&mut *conn)
            .await
            .map_err(persistence)?
        else {
            return Ok(None);
        };
        let hash: [u8; 32] = r
            .key_hash
            .as_slice()
            .try_into()
            .map_err(|_| persistence("stored key hash is not 32 bytes"))?;
        let scopes = r
            .scopes
            .iter()
            .map(|s| KeyScope::from_str(s))
            .collect::<Result<BTreeSet<_>, _>>()
            .map_err(persistence)?;
        let owner = match (r.owner_user_id, r.owner_service_account_id) {
            (Some(user), None) => OwnerRecord::User {
                id: UserId::new(from_uuid(user)),
                active: r.user_status.as_deref() == Some("active"),
                platform_role: r.user_role.as_deref().map(role).transpose()?,
                memberships: memberships(conn, user, r.org_id).await?,
                policies: r.user_policies.unwrap_or_default(),
                allowed_search_tools: r.user_allowed_search_tools.unwrap_or_default(),
            },
            (None, Some(sa)) => OwnerRecord::ServiceAccount {
                id: ServiceAccountId::new(from_uuid(sa)),
                active: r.sa_status.as_deref() == Some("active"),
                role: r
                    .bound_role
                    .as_deref()
                    .ok_or_else(|| persistence("ServiceAccount key without bound role"))
                    .and_then(role)?,
            },
            _ => return Err(persistence("key row without exactly one owner")),
        };
        Ok(Some(PrincipalRecord {
            key: KeyRecord {
                id: ApiKeyId::new(from_uuid(r.id)),
                agent: r.agent_id.map(|a| AgentId::new(from_uuid(a))),
                lineage_root: ApiKeyId::new(from_uuid(r.lineage_root_id)),
                org: OrgId::new(from_uuid(r.org_id)),
                team: TeamId::new(from_uuid(r.team_id)),
                project: r.project_id.map(|p| ProjectId::new(from_uuid(p))),
                hash: KeyHash(hash),
                state: key_state(&r.state, &r.block_reasons).map_err(persistence)?,
                scopes,
                allowed_models: r.allowed_models,
                allowed_prompts: r.allowed_prompts,
                allowed_search_tools: r.allowed_search_tools,
                policies: r.policies,
                name: r.key_name,
                allowed_tags: r.allowed_tags,
                default_tags: r.default_tags,
                end_user_sources: end_user_sources(r.end_user_sources.as_deref())?,
                priority_class: r.priority_class,
                limit_policy: policy(r.limit_policy)?,
                limit_version: unsigned("api_keys.limit_version", r.limit_version)?,
                logging_policy: r
                    .logging_policy
                    .map(serde_json::from_value::<LoggingPolicy>)
                    .transpose()
                    .map_err(|_| persistence("stored logging policy is invalid"))?,
                disable_global_guardrails: r.disable_global_guardrails,
                expires_at: ts(r.expires_us)?,
                grace_until: ts(r.grace_us)?,
                allowed_cidrs: cidrs(r.allowed_cidrs)?,
                allowed_routes: r.allowed_routes,
                allowed_cache_controls: r.allowed_cache_controls,
                session_key: r.session_key,
            },
            scope_live: r.scope_live,
            team_blocked: r.team_blocked,
            owner,
        }))
    }};
}

async fn lookup(
    conn: &mut PgConnection,
    h: &KeyHash,
) -> Result<Option<PrincipalRecord>, AuthRepoError> {
    key_record!(
        conn,
        r#"SELECT k.id, k.lineage_root_id, k.org_id, k.team_id, k.project_id,
                  k.key_hash AS "key_hash!", k.state,
                  k.block_reasons, k.scopes, k.allowed_models, k.allowed_prompts, k.allowed_search_tools, k.policies,
                  k.name AS "key_name?", k.agent_id, k.allowed_tags, k.default_tags,
                  k.end_user_sources, k.priority_class, COALESCE(r.limit_policy, rt.policy) AS limit_policy, r.limit_version,
                  r.logging_policy,
                  k.disable_global_guardrails,
                  k.bound_role, k.owner_user_id, k.owner_service_account_id,
                  k.allowed_cidrs::text[] AS "allowed_cidrs?", k.allowed_routes AS "allowed_routes?", k.allowed_cache_controls AS "allowed_cache_controls?",
                  (k.kind = 'sandbox_session') AS "session_key!",
                  (extract(epoch from k.expires_at) * 1000000)::bigint AS "expires_us",
                  (extract(epoch from k.grace_until) * 1000000)::bigint AS "grace_us",
                  (o.deleted_at IS NULL AND t.deleted_at IS NULL AND p.deleted_at IS NULL)
                      AS "scope_live!",
                  t.blocked AS "team_blocked!",
                  u.status AS "user_status?", u.platform_role AS "user_role?", u.policies AS "user_policies?", u.allowed_search_tools AS "user_allowed_search_tools?",
                  sa.status AS "sa_status?"
             FROM api_keys k
             JOIN api_keys r ON r.id = k.lineage_root_id
             LEFT JOIN limit_policy_templates rt ON rt.id = r.limit_template_id AND rt.deleted_at IS NULL
             JOIN organizations o ON o.id = k.org_id
             JOIN teams t ON t.id = k.team_id
             LEFT JOIN projects p ON p.id = k.project_id
             LEFT JOIN users u ON u.id = k.owner_user_id AND u.deleted_at IS NULL
             LEFT JOIN service_accounts sa
                    ON sa.id = k.owner_service_account_id AND sa.deleted_at IS NULL
            WHERE k.key_hash = $1 AND k.deleted_at IS NULL"#,
        &h.0[..]
    )
}

async fn lookup_id(
    conn: &mut PgConnection,
    id: ApiKeyId,
) -> Result<Option<PrincipalRecord>, AuthRepoError> {
    key_record!(
        conn,
        r#"SELECT k.id, k.lineage_root_id, k.org_id, k.team_id, k.project_id,
                  k.key_hash AS "key_hash!", k.state,
                  k.block_reasons, k.scopes, k.allowed_models, k.allowed_prompts, k.allowed_search_tools, k.policies,
                  k.name AS "key_name?", k.agent_id, k.allowed_tags, k.default_tags,
                  k.end_user_sources, k.priority_class, COALESCE(r.limit_policy, rt.policy) AS limit_policy, r.limit_version,
                  r.logging_policy,
                  k.disable_global_guardrails,
                  k.bound_role, k.owner_user_id, k.owner_service_account_id,
                  k.allowed_cidrs::text[] AS "allowed_cidrs?", k.allowed_routes AS "allowed_routes?", k.allowed_cache_controls AS "allowed_cache_controls?",
                  (k.kind = 'sandbox_session') AS "session_key!",
                  (extract(epoch from k.expires_at) * 1000000)::bigint AS "expires_us",
                  (extract(epoch from k.grace_until) * 1000000)::bigint AS "grace_us",
                  (o.deleted_at IS NULL AND t.deleted_at IS NULL AND p.deleted_at IS NULL)
                      AS "scope_live!",
                  t.blocked AS "team_blocked!",
                  u.status AS "user_status?", u.platform_role AS "user_role?", u.policies AS "user_policies?", u.allowed_search_tools AS "user_allowed_search_tools?",
                  sa.status AS "sa_status?"
             FROM api_keys k
             JOIN api_keys r ON r.id = k.lineage_root_id
             LEFT JOIN limit_policy_templates rt ON rt.id = r.limit_template_id AND rt.deleted_at IS NULL
             JOIN organizations o ON o.id = k.org_id
             JOIN teams t ON t.id = k.team_id
             LEFT JOIN projects p ON p.id = k.project_id
             LEFT JOIN users u ON u.id = k.owner_user_id AND u.deleted_at IS NULL
             LEFT JOIN service_accounts sa
                    ON sa.id = k.owner_service_account_id AND sa.deleted_at IS NULL
            WHERE k.id = $1 AND k.key_hash IS NOT NULL AND k.deleted_at IS NULL"#,
        to_uuid(id.ulid())
    )
}

async fn external_user(
    conn: &mut PgConnection,
    id: UserId,
) -> Result<Option<ExternalUser>, AuthRepoError> {
    let user = to_uuid(id.ulid());
    let Some(u) = sqlx::query!(
        "SELECT email, status, platform_role, policies, allowed_search_tools FROM users WHERE id = $1 AND deleted_at IS NULL",
        user
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(persistence)?
    else {
        return Ok(None);
    };
    let memberships = sqlx::query!(
        "SELECT id, org_id, team_id, project_id, role, limit_policy, version
           FROM memberships WHERE user_id = $1 ORDER BY id",
        user
    )
    .fetch_all(conn)
    .await
    .map_err(persistence)?
    .into_iter()
    .map(|r| {
        Ok((
            OrgId::new(from_uuid(r.org_id)),
            MembershipRecord {
                id: MembershipId::new(from_uuid(r.id)),
                team: r.team_id.map(|t| TeamId::new(from_uuid(t))),
                project: r.project_id.map(|p| ProjectId::new(from_uuid(p))),
                role: role(&r.role)?,
                limit_policy: policy(r.limit_policy)?,
                version: unsigned("memberships.version", r.version)?,
            },
        ))
    })
    .collect::<Result<Vec<_>, AuthRepoError>>()?;
    Ok(Some(ExternalUser {
        id,
        email: u.email,
        active: u.status == "active",
        platform_role: u.platform_role.as_deref().map(role).transpose()?,
        policies: u.policies,
        allowed_search_tools: u.allowed_search_tools,
        memberships,
    }))
}

async fn external_service_account(
    conn: &mut PgConnection,
    id: ServiceAccountId,
) -> Result<Option<ExternalServiceAccount>, AuthRepoError> {
    let Some(r) = sqlx::query!(
        "SELECT org_id, team_id, role, status
           FROM service_accounts WHERE id = $1 AND deleted_at IS NULL",
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(persistence)?
    else {
        return Ok(None);
    };
    Ok(Some(ExternalServiceAccount {
        id,
        org: OrgId::new(from_uuid(r.org_id)),
        team: TeamId::new(from_uuid(r.team_id)),
        active: r.status == "active",
        role: role(&r.role)?,
    }))
}

async fn initialized(conn: &mut PgConnection) -> Result<BootstrapState, AuthRepoError> {
    let exists = sqlx::query_scalar!(
        r#"SELECT EXISTS (SELECT 1 FROM bootstrap_state WHERE id = 1) AS "exists!""#
    )
    .fetch_one(conn)
    .await
    .map_err(persistence)?;
    Ok(if exists {
        BootstrapState::Initialized
    } else {
        BootstrapState::Uninitialized
    })
}

impl PrincipalRepo for PgPrincipalRepo {
    async fn by_hash(&self, h: &KeyHash) -> Result<Option<PrincipalRecord>, AuthRepoError> {
        let span = tracing::info_span!("auth.by_hash");
        async {
            let mut conn = self.auth.acquire().await.map_err(persistence)?;
            lookup(&mut conn, h).await
        }
        .instrument(span)
        .await
    }

    async fn by_key_id(&self, id: ApiKeyId) -> Result<Option<PrincipalRecord>, AuthRepoError> {
        let span = tracing::info_span!("auth.by_key_id");
        async {
            let mut conn = self.auth.acquire().await.map_err(persistence)?;
            lookup_id(&mut conn, id).await
        }
        .instrument(span)
        .await
    }

    async fn external_user(&self, id: UserId) -> Result<Option<ExternalUser>, AuthRepoError> {
        let mut conn = self.auth.acquire().await.map_err(persistence)?;
        external_user(&mut conn, id).await
    }

    async fn external_service_account(
        &self,
        id: ServiceAccountId,
    ) -> Result<Option<ExternalServiceAccount>, AuthRepoError> {
        let mut conn = self.auth.acquire().await.map_err(persistence)?;
        external_service_account(&mut conn, id).await
    }

    async fn bootstrap_state(&self) -> Result<BootstrapState, AuthRepoError> {
        let mut conn = self.admin.acquire().await.map_err(persistence)?;
        initialized(&mut conn).await
    }

    async fn bootstrap(
        &self,
        audit: &AuditEntry,
        user: UserId,
        email: &str,
        password_hash: &str,
        platform_org: OrgId,
        platform_team: TeamId,
    ) -> Result<(), AuthRepoError> {
        let mut tx = self.admin.begin().await.map_err(persistence)?;
        // Concurrent bootstraps queue on this lock; each then sees the committed row of the
        // winner and conflicts, before any insert can collide on the email or the org name.
        sqlx::query!(
            "SELECT pg_advisory_xact_lock($1)",
            job_lock_key(BOOTSTRAP_LOCK)
        )
        .execute(&mut *tx)
        .await
        .map_err(persistence)?;
        if initialized(&mut tx).await? == BootstrapState::Initialized {
            return Err(AuthRepoError::Conflict);
        }
        let org = to_uuid(platform_org.ulid());
        sqlx::query!(
            "INSERT INTO users (id, email, platform_role, password_hash, password_changed_at)
             VALUES ($1, $2, 'platform_admin', $3, now())",
            to_uuid(user.ulid()),
            email,
            password_hash
        )
        .execute(&mut *tx)
        .await
        .map_err(bootstrap_error)?;
        sqlx::query!(
            "INSERT INTO organizations (id, name, is_system) VALUES ($1, $2, true)",
            org,
            PLATFORM_SYSTEM
        )
        .execute(&mut *tx)
        .await
        .map_err(bootstrap_error)?;
        sqlx::query!(
            "INSERT INTO teams (id, org_id, name, is_system) VALUES ($1, $2, $3, true)",
            to_uuid(platform_team.ulid()),
            org,
            PLATFORM_SYSTEM
        )
        .execute(&mut *tx)
        .await
        .map_err(bootstrap_error)?;
        sqlx::query!(
            "INSERT INTO bootstrap_state (id, initialized_by_user_id) VALUES (1, $1)",
            to_uuid(user.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(bootstrap_error)?;
        bump(&mut tx, &ConfigScope::Org(platform_org))
            .await
            .map_err(persistence)?;
        let what = Audited {
            action: "platform.bootstrap",
            target_kind: "user",
            target_id: user.to_string(),
            org: Some(platform_org),
            team: None,
        };
        write_audit(&mut tx, audit, what)
            .await
            .map_err(persistence)?;
        let platform_admin = LimitContext {
            point: LimitPoint::AdminCreateUser,
            limits: None,
            auto_router_entitled: false,
            audit_id: audit.id,
            alert_id: audit.id,
        };
        adjust_usage(&mut tx, UsageChange::Add(&platform_admin, audit))
            .await
            .map_err(persistence)?;
        tx.commit().await.map_err(persistence)
    }

    async fn record_break_glass(
        &self,
        audit: &AuditEntry,
    ) -> Result<BootstrapState, AuthRepoError> {
        let mut tx = self.admin.begin().await.map_err(persistence)?;
        let state = initialized(&mut tx).await?;
        if state == BootstrapState::Initialized {
            let what = Audited {
                action: "master_key.break_glass",
                target_kind: "platform",
                target_id: PLATFORM_SYSTEM.to_owned(),
                org: None,
                team: None,
            };
            write_audit(&mut tx, audit, what)
                .await
                .map_err(persistence)?;
            tx.commit().await.map_err(persistence)?;
        }
        Ok(state)
    }
}
