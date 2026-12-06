//! Minimal tenant rows for the ledger tests (plan D37). They are inserted directly with
//! `query!`: this is test data setup, not a second implementation of the tenancy use cases,
//! which later tests use instead.

use litellm_domain::admission::models::{ModelGroupKind, WildcardPolicy};
use litellm_domain::admission::priority::GroupAdmission;
use litellm_domain::cache::CachePolicy;
use litellm_domain::ids::{
    DeploymentId, GuardrailId, ModelGroupId, OrgId, PolicyId, RouterProfileId,
};
use litellm_domain::keys::parse_key;
use litellm_domain::router::policy::{DeploymentParams, Endpoint, RoutingPolicy};
use litellm_infra_postgres::ids::to_uuid;
use sqlx::PgPool;
use ulid::Ulid;

use crate::SupportError;

/// Identifiers of one organization, one of its teams, the user owning the key and one active,
/// issued key of that team.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixtureIds {
    pub org: Ulid,
    pub team: Ulid,
    pub user: Ulid,
    pub key: Ulid,
}

/// A 32-byte stand-in for the sha256 of a key: unique per call, never a real key's hash.
pub fn fixture_key_hash(key: Ulid) -> Vec<u8> {
    [key.to_bytes(), Ulid::new().to_bytes()].concat()
}

/// An 8-character `key_prefix` (the last 8 Crockford characters of `key`).
pub fn fixture_key_prefix(key: Ulid) -> String {
    key.to_string().chars().skip(18).collect()
}

/// One organization of a bulk fixture, with its teams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixtureOrg {
    pub id: Ulid,
    pub name: String,
    pub teams: Vec<FixtureTeam>,
}

/// One team of a bulk fixture, with the ids of its active keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixtureTeam {
    pub id: Ulid,
    pub name: String,
    pub keys: Vec<Ulid>,
}

/// Inserts tenant rows for tests.
#[derive(Debug)]
pub struct TenantFixture;

impl TenantFixture {
    /// Inserts a fresh organization, a team in it, a user and an active key of that team owned
    /// by the user (with the issuance columns `key_hash`, `key_prefix` and `issued_at`, D35) in
    /// one transaction. Names derive from the new ids, so repeated calls never collide.
    pub async fn insert_org_team_key(pool: &PgPool) -> Result<FixtureIds, SupportError> {
        let (org, team, key) = (Ulid::new(), Ulid::new(), Ulid::new());
        let tenant = FixtureOrg {
            id: org,
            name: format!("fixture-org-{org}"),
            teams: vec![FixtureTeam {
                id: team,
                name: format!("fixture-team-{team}"),
                keys: vec![key],
            }],
        };
        let users = TenantFixture::insert_tenants(pool, std::slice::from_ref(&tenant)).await?;
        let user = users
            .first()
            .copied()
            .ok_or_else(|| SupportError::Fixture("no owner user was inserted".to_owned()))?;
        Ok(FixtureIds {
            org,
            team,
            user,
            key,
        })
    }

    /// As [`TenantFixture::insert_org_team_key`], with the key row carrying the hash and prefix
    /// of `secret`, a well-formed key string, so that a server started over the database accepts
    /// it as a bearer token.
    pub async fn insert_org_team_key_with_secret(
        pool: &PgPool,
        secret: &str,
    ) -> Result<FixtureIds, SupportError> {
        let ids = TenantFixture::insert_org_team_key(pool).await?;
        let parsed = parse_key(secret)
            .map_err(|error| SupportError::Fixture(format!("test key: {error:?}")))?;
        sqlx::query!(
            "UPDATE api_keys SET key_hash = $2, key_prefix = $3 WHERE id = $1",
            to_uuid(ids.key),
            parsed.hash.0.as_slice(),
            parsed.prefix.to_string()
        )
        .execute(pool)
        .await?;
        sqlx::query!(
            "INSERT INTO memberships (id, user_id, org_id, team_id, role, project_id) \
                 VALUES ($1, $2, $3, $4, $5, $6)",
            to_uuid(Ulid::new()),
            to_uuid(ids.user),
            to_uuid(ids.org),
            Some(to_uuid(ids.team)),
            "member",
            None::<uuid::Uuid>
        )
        .execute(pool)
        .await?;
        Ok(ids)
    }

    /// Inserts `orgs` with their teams, one owner user per organization (homed there) and every
    /// key as an active, issued key (D35) owned by that user, in one transaction with one
    /// statement per table. Returns the owner user of each organization, in order.
    pub async fn insert_tenants(
        pool: &PgPool,
        orgs: &[FixtureOrg],
    ) -> Result<Vec<Ulid>, SupportError> {
        let users: Vec<Ulid> = orgs.iter().map(|_| Ulid::new()).collect();
        let mut org_rows = (Vec::new(), Vec::new());
        let mut user_rows = (Vec::new(), Vec::new(), Vec::new());
        let mut team_rows = (Vec::new(), Vec::new(), Vec::new());
        let mut key_rows = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut key_issue = (Vec::new(), Vec::new());
        for (org, user) in orgs.iter().zip(&users) {
            org_rows.0.push(to_uuid(org.id));
            org_rows.1.push(org.name.clone());
            user_rows.0.push(to_uuid(*user));
            user_rows
                .1
                .push(format!("fixture-user-{user}@example.test"));
            user_rows.2.push(to_uuid(org.id));
            for team in &org.teams {
                team_rows.0.push(to_uuid(team.id));
                team_rows.1.push(to_uuid(org.id));
                team_rows.2.push(team.name.clone());
                for key in &team.keys {
                    key_rows.0.push(to_uuid(*key));
                    key_rows.1.push(to_uuid(org.id));
                    key_rows.2.push(to_uuid(team.id));
                    key_rows.3.push(to_uuid(*user));
                    key_issue.0.push(fixture_key_hash(*key));
                    key_issue.1.push(fixture_key_prefix(*key));
                }
            }
        }
        let mut tx = pool.begin().await?;
        sqlx::query!(
            "INSERT INTO organizations (id, name)
             SELECT o.id, o.name FROM unnest($1::uuid[], $2::text[]) AS o(id, name)",
            &org_rows.0,
            &org_rows.1
        )
        .execute(&mut *tx)
        .await?;
        sqlx::query!(
            "INSERT INTO teams (id, org_id, name)
             SELECT t.id, t.org_id, t.name
               FROM unnest($1::uuid[], $2::uuid[], $3::text[]) AS t(id, org_id, name)",
            &team_rows.0,
            &team_rows.1,
            &team_rows.2
        )
        .execute(&mut *tx)
        .await?;
        sqlx::query!(
            "INSERT INTO users (id, email, home_org_id)
             SELECT u.id, u.email, u.home_org_id
               FROM unnest($1::uuid[], $2::text[], $3::uuid[]) AS u(id, email, home_org_id)",
            &user_rows.0,
            &user_rows.1,
            &user_rows.2
        )
        .execute(&mut *tx)
        .await?;
        sqlx::query!(
            "INSERT INTO api_keys (id, lineage_root_id, org_id, team_id, state, owner_user_id,
                                   key_hash, key_prefix, issued_at)
             SELECT k.id, k.id, k.org_id, k.team_id, 'active', k.owner, k.hash, k.prefix, now()
               FROM unnest($1::uuid[], $2::uuid[], $3::uuid[], $4::uuid[], $5::bytea[], $6::text[])
                    AS k(id, org_id, team_id, owner, hash, prefix)",
            &key_rows.0,
            &key_rows.1,
            &key_rows.2,
            &key_rows.3,
            &key_issue.0,
            &key_issue.1
        )
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(users)
    }
}

/// The stored policies of a model group fixture; `wildcard` must be `Some` exactly for a
/// wildcard group (the table's CHECK).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GroupPolicy {
    pub admission: GroupAdmission,
    pub routing: RoutingPolicy,
    pub cache: CachePolicy,
    pub wildcard: Option<WildcardPolicy>,
}

/// Inserts model groups and deployments for tests with their P3 routing columns (plan D27:
/// fixture rows are written with `query!`, the admin API arrives in P10).
#[derive(Debug)]
pub struct ModelFixture;

impl ModelFixture {
    /// A live model group of `org` (`None` = gateway-wide).
    pub async fn group(
        pool: &PgPool,
        org: Option<OrgId>,
        name: &str,
        kind: ModelGroupKind,
        policy: &GroupPolicy,
    ) -> Result<ModelGroupId, SupportError> {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO model_groups (id, owner_org, name, kind, admission, routing_policy, \
             cache_policy, wildcard) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
            to_uuid(id),
            org.map(|o| to_uuid(o.ulid())),
            name,
            kind.name(),
            serde_json::to_value(&policy.admission)?,
            serde_json::to_value(&policy.routing)?,
            serde_json::to_value(&policy.cache)?,
            policy
                .wildcard
                .as_ref()
                .map(serde_json::to_value)
                .transpose()?
        )
        .execute(pool)
        .await?;
        Ok(ModelGroupId::new(id))
    }

    /// A live router profile of `org` (`None` = gateway-wide) with the stored `config`.
    pub async fn router_profile(
        pool: &PgPool,
        org: Option<OrgId>,
        name: &str,
        kind: &str,
        config: serde_json::Value,
    ) -> Result<RouterProfileId, SupportError> {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO router_profiles (id, owner_org, name, kind, config) \
             VALUES ($1, $2, $3, $4, $5)",
            to_uuid(id),
            org.map(|o| to_uuid(o.ulid())),
            name,
            kind,
            config
        )
        .execute(pool)
        .await?;
        Ok(RouterProfileId::new(id))
    }

    /// A smart router group of `org` (`None` = gateway-wide) over `profile`.
    pub async fn smart_router_group(
        pool: &PgPool,
        org: Option<OrgId>,
        name: &str,
        profile: RouterProfileId,
    ) -> Result<ModelGroupId, SupportError> {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO model_groups (id, owner_org, name, kind, router_profile_id) \
             VALUES ($1, $2, $3, 'smart_router', $4)",
            to_uuid(id),
            org.map(|o| to_uuid(o.ulid())),
            name,
            to_uuid(profile.ulid())
        )
        .execute(pool)
        .await?;
        Ok(ModelGroupId::new(id))
    }

    /// An enabled deployment of `group`, owned by the group's owner.
    pub async fn deployment(
        pool: &PgPool,
        group: ModelGroupId,
        provider: &str,
        endpoint: &Endpoint,
        upstream_model: &str,
        params: &DeploymentParams,
    ) -> Result<DeploymentId, SupportError> {
        let id = Ulid::new();
        let inserted = sqlx::query!(
            "INSERT INTO deployments (id, model_group_id, owner_org, provider, endpoint, \
             upstream_model, params) \
             SELECT $1, mg.id, mg.owner_org, $3, $4, $5, $6 FROM model_groups mg WHERE mg.id = $2",
            to_uuid(id),
            to_uuid(group.ulid()),
            provider,
            serde_json::to_value(endpoint)?,
            upstream_model,
            serde_json::to_value(params)?
        )
        .execute(pool)
        .await?
        .rows_affected();
        if inserted != 1 {
            return Err(SupportError::Fixture(format!(
                "model group {group} does not exist"
            )));
        }
        Ok(DeploymentId::new(id))
    }
}

/// The columns of a guardrail instance a test sets; the rest keep the table defaults.
#[derive(Debug, Clone)]
pub struct InstanceSpec {
    pub name: String,
    pub driver: String,
    pub owner_org: Option<OrgId>,
    pub group_name: Option<String>,
    pub default_on: bool,
    pub enforced: bool,
    pub priority: i32,
    pub weight: i32,
    pub status: String,
    pub modes: Vec<String>,
}

impl InstanceSpec {
    pub fn new(name: &str, driver: &str, owner_org: Option<OrgId>) -> InstanceSpec {
        InstanceSpec {
            name: name.to_owned(),
            driver: driver.to_owned(),
            owner_org,
            group_name: None,
            default_on: false,
            enforced: false,
            priority: 0,
            weight: 1,
            status: "active".to_owned(),
            modes: vec!["pre_call".to_owned()],
        }
    }
}

/// Inserts guardrail instances, mounts and consents, and projects, for tests.
#[derive(Debug)]
pub struct GuardrailFixture;

impl GuardrailFixture {
    pub async fn project(
        pool: &PgPool,
        org: OrgId,
        team: Ulid,
        name: &str,
    ) -> Result<Ulid, SupportError> {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO projects (id, org_id, team_id, name) VALUES ($1, $2, $3, $4)",
            to_uuid(id),
            to_uuid(org.ulid()),
            to_uuid(team),
            name
        )
        .execute(pool)
        .await?;
        Ok(id)
    }

    pub async fn set_params(
        pool: &PgPool,
        id: GuardrailId,
        params: &serde_json::Value,
    ) -> Result<(), SupportError> {
        sqlx::query!(
            "UPDATE guardrail_configs SET params = $1 WHERE id = $2",
            params,
            to_uuid(id.ulid())
        )
        .execute(pool)
        .await?;
        Ok(())
    }

    pub async fn set_logging_columns(
        pool: &PgPool,
        id: GuardrailId,
        logging_only: bool,
        in_spend: Option<bool>,
    ) -> Result<(), SupportError> {
        sqlx::query!(
            "UPDATE guardrail_configs SET logging_only = $1, in_spend = $2 WHERE id = $3",
            logging_only,
            in_spend,
            to_uuid(id.ulid())
        )
        .execute(pool)
        .await?;
        Ok(())
    }

    pub async fn set_stream_policy(
        pool: &PgPool,
        id: GuardrailId,
        policy: &str,
    ) -> Result<(), SupportError> {
        sqlx::query!(
            "UPDATE guardrail_configs SET stream_policy = $1 WHERE id = $2",
            policy,
            to_uuid(id.ulid())
        )
        .execute(pool)
        .await?;
        Ok(())
    }

    pub async fn instance(pool: &PgPool, spec: &InstanceSpec) -> Result<GuardrailId, SupportError> {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO guardrail_configs (id, name, driver, group_name, modes, default_on, \
             enforced, priority, weight, owner_org, status) \
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)",
            to_uuid(id),
            spec.name,
            spec.driver,
            spec.group_name,
            &spec.modes,
            spec.default_on,
            spec.enforced,
            spec.priority,
            spec.weight,
            spec.owner_org.map(|o| to_uuid(o.ulid())),
            spec.status
        )
        .execute(pool)
        .await?;
        Ok(GuardrailId::new(id))
    }

    pub async fn mount(
        pool: &PgPool,
        scope_kind: &str,
        scope_id: Ulid,
        guardrail: GuardrailId,
    ) -> Result<(), SupportError> {
        sqlx::query!(
            "INSERT INTO guardrail_mounts (scope_kind, scope_id, guardrail_id) VALUES ($1, $2, $3)",
            scope_kind,
            to_uuid(scope_id),
            to_uuid(guardrail.ulid())
        )
        .execute(pool)
        .await?;
        Ok(())
    }

    pub async fn unmount(
        pool: &PgPool,
        scope_kind: &str,
        scope_id: Ulid,
        guardrail: GuardrailId,
    ) -> Result<(), SupportError> {
        sqlx::query!(
            "DELETE FROM guardrail_mounts WHERE scope_kind = $1 AND scope_id = $2 AND guardrail_id = $3",
            scope_kind,
            to_uuid(scope_id),
            to_uuid(guardrail.ulid())
        )
        .execute(pool)
        .await?;
        Ok(())
    }

    pub async fn consent(
        pool: &PgPool,
        org: OrgId,
        guardrail: GuardrailId,
        categories: &[&str],
    ) -> Result<(), SupportError> {
        let categories: Vec<String> = categories.iter().map(|c| (*c).to_owned()).collect();
        sqlx::query!(
            "INSERT INTO plugin_consents (org_id, target_kind, target_id, data_categories, consented_by) \
             VALUES ($1, 'guardrail', $2, $3, 'test')",
            to_uuid(org.ulid()),
            to_uuid(guardrail.ulid()),
            &categories
        )
        .execute(pool)
        .await?;
        Ok(())
    }

    pub async fn set_status(
        pool: &PgPool,
        guardrail: GuardrailId,
        status: &str,
    ) -> Result<(), SupportError> {
        sqlx::query!(
            "UPDATE guardrail_configs SET status = $2 WHERE id = $1",
            to_uuid(guardrail.ulid()),
            status
        )
        .execute(pool)
        .await?;
        Ok(())
    }
}

/// The columns of a policy version a test sets; the rest keep the table defaults.
#[derive(Debug, Clone)]
pub struct PolicySpec {
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub version_no: i32,
    pub status: String,
    pub inherit: Option<String>,
    pub add: Vec<String>,
    pub remove: Vec<String>,
    pub condition: Option<serde_json::Value>,
    pub pipeline: Option<serde_json::Value>,
}

impl PolicySpec {
    /// The production version of the policy `name` that adds `add`.
    pub fn production(name: &str, owner_org: Option<OrgId>, add: &[&str]) -> PolicySpec {
        PolicySpec {
            owner_org,
            name: name.to_owned(),
            version_no: 1,
            status: "production".to_owned(),
            inherit: None,
            add: add.iter().map(|g| (*g).to_owned()).collect(),
            remove: Vec::new(),
            condition: None,
            pipeline: None,
        }
    }
}

/// The columns of a policy attachment a test sets.
#[derive(Debug, Clone)]
pub struct AttachmentSpec {
    pub owner_org: Option<OrgId>,
    pub policy: String,
    pub global: bool,
    pub teams: Vec<String>,
    pub keys: Vec<String>,
    pub models: Vec<String>,
    pub tags: Vec<String>,
    pub priority: Option<i32>,
    pub is_default: bool,
    pub scope_orgs: Vec<OrgId>,
}

impl AttachmentSpec {
    /// An attachment of `policy` that names nothing: it matches every request it can see.
    pub fn new(policy: &str, owner_org: Option<OrgId>) -> AttachmentSpec {
        AttachmentSpec {
            owner_org,
            policy: policy.to_owned(),
            global: false,
            teams: Vec::new(),
            keys: Vec::new(),
            models: Vec::new(),
            tags: Vec::new(),
            priority: None,
            is_default: false,
            scope_orgs: Vec::new(),
        }
    }
}

/// Inserts policy versions and attachments, and the policies attached to entities, for tests.
#[derive(Debug)]
pub struct PolicyFixture;

impl PolicyFixture {
    pub async fn policy(pool: &PgPool, spec: &PolicySpec) -> Result<PolicyId, SupportError> {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO policies (id, owner_org, name, version_no, status, inherit_policy_name, \
             guardrails_add, guardrails_remove, condition, pipeline) \
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)",
            to_uuid(id),
            spec.owner_org.map(|o| to_uuid(o.ulid())),
            spec.name,
            spec.version_no,
            spec.status,
            spec.inherit,
            &spec.add,
            &spec.remove,
            spec.condition,
            spec.pipeline
        )
        .execute(pool)
        .await?;
        Ok(PolicyId::new(id))
    }

    pub async fn attach(pool: &PgPool, spec: &AttachmentSpec) -> Result<(), SupportError> {
        let scope_orgs: Vec<_> = spec.scope_orgs.iter().map(|o| to_uuid(o.ulid())).collect();
        sqlx::query!(
            "INSERT INTO policy_attachments (id, owner_org, policy_name, is_global, team_patterns, \
             key_patterns, model_patterns, tags, priority, is_default, scope_orgs) \
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)",
            to_uuid(Ulid::new()),
            spec.owner_org.map(|o| to_uuid(o.ulid())),
            spec.policy,
            spec.global,
            &spec.teams,
            &spec.keys,
            &spec.models,
            &spec.tags,
            spec.priority,
            spec.is_default,
            &scope_orgs
        )
        .execute(pool)
        .await?;
        Ok(())
    }

    pub async fn set_team(pool: &PgPool, team: Ulid, names: &[String]) -> Result<(), SupportError> {
        sqlx::query!(
            "UPDATE teams SET policies = $2 WHERE id = $1",
            to_uuid(team),
            names
        )
        .execute(pool)
        .await?;
        Ok(())
    }

    pub async fn set_project(
        pool: &PgPool,
        project: Ulid,
        names: &[String],
    ) -> Result<(), SupportError> {
        sqlx::query!(
            "UPDATE projects SET policies = $2 WHERE id = $1",
            to_uuid(project),
            names
        )
        .execute(pool)
        .await?;
        Ok(())
    }

    pub async fn set_key(pool: &PgPool, key: Ulid, names: &[String]) -> Result<(), SupportError> {
        sqlx::query!(
            "UPDATE api_keys SET policies = $2 WHERE id = $1",
            to_uuid(key),
            names
        )
        .execute(pool)
        .await?;
        Ok(())
    }

    pub async fn set_user(pool: &PgPool, user: Ulid, names: &[String]) -> Result<(), SupportError> {
        sqlx::query!(
            "UPDATE users SET policies = $2 WHERE id = $1",
            to_uuid(user),
            names
        )
        .execute(pool)
        .await?;
        Ok(())
    }
}
