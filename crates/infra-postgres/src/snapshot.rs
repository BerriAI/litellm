//! Consistent configuration snapshots (design §8.12, ADR-006).
//!
//! Every `load_*` reads the revision vector and the entities inside one
//! `REPEATABLE READ READ ONLY` transaction, so the vector describes exactly the data returned.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Display;
use std::sync::Arc;

use litellm_domain::admission::end_user::EndUserSource;
use litellm_domain::admission::models::{
    ModelGroupKind, WildcardPolicy, names_wildcard_group, validate_group_name,
};
use litellm_domain::admission::priority::GroupAdmission;
use litellm_domain::admission::tags::validate_tag_name;
use litellm_domain::cache::CachePolicy;
use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{
    CredentialId, DeploymentId, GrantId, GuardrailId, ModelGroupId, OrgId, ProjectId,
    RouterProfileId, SubscriptionAccountId, TagId, TeamId, UserId,
};
use litellm_domain::integrations::policy::LoggingPolicy;
use litellm_domain::limits::LimitPolicy;
use litellm_domain::router::policy::{
    DeploymentParams, Endpoint, RoutingPolicy, validate_deployment_tags, validate_upstream_model,
};
use litellm_domain::smart_routing::profile::{
    RouterKind, RouterProfileConfig, ValidateCtx, validate as validate_profile,
};
use litellm_domain::smart_routing::quality::GroupPreferences;
use litellm_ports::catalog::DocKind;
use litellm_ports::config::{
    ConfigScope, ConfigSnapshotData, CredentialRow, DeploymentRow, GlobalConfig, GrantRow, Grantee,
    GroupSettings, ModelGroupRow, OrgConfig, OrgRow, PartialSnapshotData, ProjectRow,
    RevisionVector, RouterProfileRow, SnapshotError, SnapshotSource, TagRow, TeamRow,
};
use litellm_ports::secrets::{KekId, KekState, SealedRecord};
use litellm_ports::telemetry::{NoopPlatformMetrics, PlatformMetrics};
use litellm_util::error::value_free_de_message;
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde::de::DeserializeOwned;
use sqlx::{PgConnection, PgPool, Postgres, Transaction};
use uuid::Uuid;

use crate::catalog::fetch_active_meta;
use crate::guardrails::fetch_guardrails;
use crate::ids::{from_uuid, to_uuid};
use crate::kek::kek_state;
use crate::listener::PgConfigSubscription;
use crate::policies::fetch_policies;
use crate::pool_auth::PgCredential;
use crate::pools::PgPools;
use crate::revision;

/// Reads configuration through the admin pool and listens on a dedicated direct connection.
#[derive(Clone)]
pub struct PgSnapshotSource {
    pool: PgPool,
    listen_url: SecretValue,
    /// How the `LISTEN` connection authenticates: as the pools do.
    credential: PgCredential,
    application_name: String,
    metrics: Arc<dyn PlatformMetrics>,
}

impl std::fmt::Debug for PgSnapshotSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PgSnapshotSource")
            .field("application_name", &self.application_name)
            .finish_non_exhaustive()
    }
}

impl PgSnapshotSource {
    /// Performs no I/O; `application_name` names the `LISTEN` connection.
    pub fn new(
        pools: &PgPools,
        listen_url: SecretValue,
        application_name: String,
    ) -> PgSnapshotSource {
        PgSnapshotSource {
            pool: pools.admin().clone(),
            listen_url,
            credential: pools.credential().clone(),
            application_name,
            metrics: Arc::new(NoopPlatformMetrics),
        }
    }

    /// Reports the latency of each configuration notification this source's subscriptions
    /// receive to `metrics`.
    pub fn with_metrics(mut self, metrics: Arc<dyn PlatformMetrics>) -> PgSnapshotSource {
        self.metrics = metrics;
        self
    }

    async fn begin(&self) -> Result<Transaction<'static, Postgres>, SnapshotError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query!("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        Ok(tx)
    }
}

impl SnapshotSource for PgSnapshotSource {
    type Subscription = PgConfigSubscription;

    async fn subscribe(&self) -> Result<PgConfigSubscription, SnapshotError> {
        PgConfigSubscription::connect(
            &self.listen_url,
            &self.credential,
            &self.application_name,
            self.pool.clone(),
            Arc::clone(&self.metrics),
        )
        .await
    }

    async fn load_full(&self) -> Result<ConfigSnapshotData, SnapshotError> {
        let mut tx = self.begin().await?;
        let revisions = read_revisions(&mut tx).await?;
        let live = sqlx::query_scalar!("SELECT id FROM organizations WHERE deleted_at IS NULL")
            .fetch_all(&mut *tx)
            .await
            .map_err(db)?;
        let ids: Vec<OrgId> = live.into_iter().map(org_id).collect();
        let loaded = load_entities(&mut tx, true, &ids).await?;
        tx.commit().await.map_err(db)?;
        let global = loaded.global.ok_or_else(|| {
            SnapshotError::Db("global configuration missing from a full load".to_owned())
        })?;
        let orgs = loaded
            .orgs
            .into_iter()
            .filter_map(|(id, config)| config.map(|c| (id, c)))
            .collect();
        Ok(ConfigSnapshotData {
            revisions,
            global,
            orgs,
        })
    }

    async fn load_scopes(
        &self,
        scopes: &BTreeSet<ConfigScope>,
    ) -> Result<PartialSnapshotData, SnapshotError> {
        let want_global = scopes.contains(&ConfigScope::Global);
        let ids: Vec<OrgId> = scopes
            .iter()
            .filter_map(|s| match s {
                ConfigScope::Org(id) => Some(*id),
                ConfigScope::Global => None,
            })
            .collect();
        let mut tx = self.begin().await?;
        let revisions = read_revisions(&mut tx).await?;
        let loaded = load_entities(&mut tx, want_global, &ids).await?;
        tx.commit().await.map_err(db)?;
        Ok(PartialSnapshotData {
            revisions,
            global: loaded.global,
            orgs: loaded.orgs,
        })
    }

    async fn read_revisions(&self) -> Result<RevisionVector, SnapshotError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        revision::read_all(&mut conn).await.map_err(db)
    }
}

pub(crate) fn db(error: impl Display) -> SnapshotError {
    SnapshotError::Db(error.to_string())
}

pub(crate) fn decode(table: &'static str, id: impl Display, reason: impl Display) -> SnapshotError {
    SnapshotError::Decode {
        table,
        id: id.to_string(),
        reason: reason.to_string(),
    }
}

pub(crate) fn org_id(id: Uuid) -> OrgId {
    OrgId::new(from_uuid(id))
}

pub(crate) fn version(table: &'static str, id: Uuid, value: i64) -> Result<u64, SnapshotError> {
    u64::try_from(value).map_err(|_| decode(table, from_uuid(id), format!("version {value}")))
}

fn json<T: DeserializeOwned>(
    table: &'static str,
    id: Uuid,
    field: &str,
    value: serde_json::Value,
) -> Result<T, SnapshotError> {
    serde_json::from_value(value).map_err(|e| decode(table, from_uuid(id), format!("{field}: {e}")))
}

/// Like [`json`], but the reason never quotes the stored value: a malformed `base_url` may carry
/// userinfo, and deployment params are free text.
fn json_value_free<T: DeserializeOwned>(
    table: &'static str,
    id: Uuid,
    field: &str,
    value: serde_json::Value,
) -> Result<T, SnapshotError> {
    serde_json::from_value(value).map_err(|e| {
        let reason = value_free_de_message(&e.to_string());
        decode(table, from_uuid(id), format!("{field}: {reason}"))
    })
}

fn policy(
    table: &'static str,
    id: Uuid,
    field: &str,
    value: Option<serde_json::Value>,
) -> Result<Option<LimitPolicy>, SnapshotError> {
    value.map(|v| json(table, id, field, v)).transpose()
}

fn logging_policy(
    table: &'static str,
    id: Uuid,
    value: Option<serde_json::Value>,
) -> Result<Option<LoggingPolicy>, SnapshotError> {
    value
        .map(|v| json_value_free(table, id, "logging_policy", v))
        .transpose()
}

/// An integer column whose CHECK keeps it non-negative, converted to its unsigned type.
pub(crate) fn unsigned<S: Copy + Display, T: TryFrom<S>>(
    table: &'static str,
    id: Uuid,
    field: &str,
    value: S,
) -> Result<T, SnapshotError> {
    T::try_from(value).map_err(|_| decode(table, from_uuid(id), format!("{field} {value}")))
}

pub(crate) fn unsigned_opt<S: Copy + Display, T: TryFrom<S>>(
    table: &'static str,
    id: Uuid,
    field: &str,
    value: Option<S>,
) -> Result<Option<T>, SnapshotError> {
    value.map(|v| unsigned(table, id, field, v)).transpose()
}

async fn read_revisions(conn: &mut PgConnection) -> Result<RevisionVector, SnapshotError> {
    revision::read_all(conn).await.map_err(db)
}

struct Loaded {
    global: Option<GlobalConfig>,
    orgs: BTreeMap<OrgId, Option<OrgConfig>>,
}

/// Splits rows into gateway-wide ones and per-organization groups.
fn partition<T>(
    rows: Vec<T>,
    owner: impl Fn(&T) -> Option<OrgId>,
) -> (Vec<T>, BTreeMap<OrgId, Vec<T>>) {
    let mut global = Vec::new();
    let mut by_org: BTreeMap<OrgId, Vec<T>> = BTreeMap::new();
    for row in rows {
        match owner(&row) {
            None => global.push(row),
            Some(id) => by_org.entry(id).or_default().push(row),
        }
    }
    (global, by_org)
}

async fn load_entities(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[OrgId],
) -> Result<Loaded, SnapshotError> {
    let uuids: Vec<Uuid> = org_ids.iter().map(|o| to_uuid(o.ulid())).collect();
    let orgs = fetch_orgs(conn, &uuids).await?;
    let mut teams = fetch_teams(conn, &uuids).await?;
    let mut projects = fetch_projects(conn, &uuids).await?;
    let mut tags = fetch_tags(conn, &uuids).await?;
    let mut grants = fetch_grants(conn, &uuids).await?;
    let mut mcp = crate::mcp::fetch_mcp(conn, want_global, org_ids).await?;
    let mut guardrails = fetch_guardrails(conn, want_global, &uuids).await?;
    let mut policies = fetch_policies(conn, want_global, &uuids).await?;
    let (g_profiles, mut o_profiles) = partition(
        fetch_router_profiles(conn, want_global, &uuids).await?,
        |r| r.owner_org,
    );
    let (g_groups, mut o_groups) = partition(fetch_groups(conn, want_global, &uuids).await?, |r| {
        r.owner_org
    });
    let (g_deps, mut o_deps) =
        partition(fetch_deployments(conn, want_global, &uuids).await?, |r| {
            r.owner_org
        });
    let (g_creds, mut o_creds) =
        partition(fetch_credentials(conn, want_global, &uuids).await?, |r| {
            r.owner_org
        });
    let global = if want_global {
        let (overrides_revision, price_overrides) = fetch_overrides(conn).await?;
        Some(GlobalConfig {
            model_groups: g_groups,
            deployments: g_deps,
            credentials: g_creds,
            active_catalog: fetch_active_meta(conn, DocKind::PriceCatalog).await?,
            active_beta_headers: fetch_active_meta(conn, DocKind::BetaHeaders).await?,
            kek: fetch_kek(conn).await?,
            overrides_revision,
            price_overrides,
            mcp: mcp.global,
            guardrails: guardrails.global,
            policies: policies.global,
            router_profiles: g_profiles,
        })
    } else {
        None
    };
    let mut out = BTreeMap::new();
    for id in org_ids {
        let config = orgs.get(id).map(|org| OrgConfig {
            org: org.clone(),
            teams: teams.remove(id).unwrap_or_default(),
            model_groups: o_groups.remove(id).unwrap_or_default(),
            deployments: o_deps.remove(id).unwrap_or_default(),
            credentials: o_creds.remove(id).unwrap_or_default(),
            projects: projects.remove(id).unwrap_or_default(),
            tags: tags.remove(id).unwrap_or_default(),
            grants: grants.remove(id).unwrap_or_default(),
            mcp: mcp.orgs.remove(id).unwrap_or_default(),
            guardrails: guardrails.orgs.remove(id).unwrap_or_default(),
            policies: policies.orgs.remove(id).unwrap_or_default(),
            router_profiles: o_profiles.remove(id).unwrap_or_default(),
        });
        out.insert(*id, config);
    }
    Ok(Loaded { global, orgs: out })
}

async fn fetch_orgs(
    conn: &mut PgConnection,
    ids: &[Uuid],
) -> Result<BTreeMap<OrgId, OrgRow>, SnapshotError> {
    let rows = sqlx::query!(
        "SELECT id, name, limit_policy, version, allowed_models, end_user_auto_create, \
         end_user_cap, end_user_default_policy, blocked_end_users, logging_policy, \
         request_log_retention_days, search_tool_deny_by_default, is_system FROM organizations \
         WHERE deleted_at IS NULL AND id = ANY($1) ORDER BY id",
        ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    let mut out = BTreeMap::new();
    for r in rows {
        let row = OrgRow {
            id: org_id(r.id),
            name: r.name,
            limit_policy: policy("organizations", r.id, "limit_policy", r.limit_policy)?,
            version: version("organizations", r.id, r.version)?,
            allowed_models: r.allowed_models,
            end_user_auto_create: r.end_user_auto_create,
            end_user_cap: unsigned("organizations", r.id, "end_user_cap", r.end_user_cap)?,
            end_user_default_policy: policy(
                "organizations",
                r.id,
                "end_user_default_policy",
                r.end_user_default_policy,
            )?,
            blocked_end_users: r.blocked_end_users.into_iter().collect(),
            logging_policy: logging_policy("organizations", r.id, r.logging_policy)?,
            request_log_retention_days: r
                .request_log_retention_days
                .map(|days| unsigned("organizations", r.id, "request_log_retention_days", days))
                .transpose()?,
            search_tool_deny_by_default: r.search_tool_deny_by_default,
            is_system: r.is_system,
        };
        out.insert(row.id, row);
    }
    Ok(out)
}

/// A tag name containing the account-id joiner would alias budget accounts, so it never loads.
fn tag_name(
    table: &'static str,
    id: Uuid,
    field: &str,
    name: String,
) -> Result<String, SnapshotError> {
    validate_tag_name(&name)
        .map_err(|e| decode(table, from_uuid(id), format!("{field} `{name}`: {e}")))?;
    Ok(name)
}

fn tag_names(
    table: &'static str,
    id: Uuid,
    field: &str,
    names: Vec<String>,
) -> Result<Vec<String>, SnapshotError> {
    names
        .into_iter()
        .map(|name| tag_name(table, id, field, name))
        .collect()
}

/// A team alias must name an exact model group (E-T7-1 ⑥), so a team with an alias to a
/// wildcard group fails to decode like any other invalid team.
fn team_aliases(
    id: Uuid,
    value: serde_json::Value,
) -> Result<BTreeMap<String, String>, SnapshotError> {
    let aliases: BTreeMap<String, String> = json("teams", id, "model_aliases", value)?;
    match aliases
        .iter()
        .find(|(_, target)| names_wildcard_group(target))
    {
        Some((alias, target)) => Err(decode(
            "teams",
            from_uuid(id),
            format!("model_aliases `{alias}` targets wildcard group `{target}`"),
        )),
        None => Ok(aliases),
    }
}

fn end_user_sources(id: Uuid, names: &[String]) -> Result<Vec<EndUserSource>, SnapshotError> {
    names
        .iter()
        .map(|n| {
            n.parse::<EndUserSource>()
                .map_err(|e| decode("teams", from_uuid(id), format!("end_user_sources: {e}")))
        })
        .collect()
}

async fn fetch_teams(
    conn: &mut PgConnection,
    org_ids: &[Uuid],
) -> Result<BTreeMap<OrgId, Vec<TeamRow>>, SnapshotError> {
    let rows = sqlx::query!(
        "SELECT id, org_id, name, COALESCE(limit_policy, (SELECT p.policy FROM limit_policy_templates p WHERE p.id = teams.limit_template_id AND p.deleted_at IS NULL)) AS limit_policy, version, allowed_models, allowed_prompts, allowed_search_tools, policies, \
         model_aliases, blocked, allowed_tags, default_tags, end_user_sources, priority_class, ptu_share, logging_policy, \
         store_policy, body_retention_days, is_system, allow_request_modification, disable_global_guardrails, opted_out_global_guardrails FROM teams WHERE org_id = ANY($1) AND deleted_at IS NULL ORDER BY id",
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    let mut out: BTreeMap<OrgId, Vec<TeamRow>> = BTreeMap::new();
    for r in rows {
        let org = org_id(r.org_id);
        out.entry(org).or_default().push(TeamRow {
            id: TeamId::new(from_uuid(r.id)),
            org_id: org,
            name: r.name,
            limit_policy: policy("teams", r.id, "limit_policy", r.limit_policy)?,
            version: version("teams", r.id, r.version)?,
            allowed_models: r.allowed_models,
            allowed_prompts: r.allowed_prompts,
            allowed_search_tools: r.allowed_search_tools,
            policies: r.policies,
            model_aliases: team_aliases(r.id, r.model_aliases)?,
            blocked: r.blocked,
            allowed_tags: tag_names("teams", r.id, "allowed_tags", r.allowed_tags)?,
            default_tags: tag_names("teams", r.id, "default_tags", r.default_tags)?,
            end_user_sources: end_user_sources(r.id, &r.end_user_sources)?,
            priority_class: r.priority_class,
            ptu_share: r.ptu_share,
            logging_policy: logging_policy("teams", r.id, r.logging_policy)?,
            store_policy: r
                .store_policy
                .map(|value| json("teams", r.id, "store_policy", value))
                .transpose()?
                .unwrap_or_default(),
            body_retention_days: r
                .body_retention_days
                .map(|days| unsigned("teams", r.id, "body_retention_days", days))
                .transpose()?,
            is_system: r.is_system,
            allow_request_modification: r.allow_request_modification,
            disable_global_guardrails: r.disable_global_guardrails,
            opted_out_global_guardrails: r
                .opted_out_global_guardrails
                .into_iter()
                .map(|id| GuardrailId::new(from_uuid(id)))
                .collect(),
        });
    }
    Ok(out)
}

async fn fetch_projects(
    conn: &mut PgConnection,
    org_ids: &[Uuid],
) -> Result<BTreeMap<OrgId, Vec<ProjectRow>>, SnapshotError> {
    let rows = sqlx::query!(
        "SELECT id, org_id, team_id, name, limit_policy, allowed_models, allowed_prompts, allowed_search_tools, policies, \
         priority_class, version \
         FROM projects WHERE org_id = ANY($1) AND deleted_at IS NULL ORDER BY id",
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    let mut out: BTreeMap<OrgId, Vec<ProjectRow>> = BTreeMap::new();
    for r in rows {
        out.entry(org_id(r.org_id)).or_default().push(ProjectRow {
            id: ProjectId::new(from_uuid(r.id)),
            team_id: TeamId::new(from_uuid(r.team_id)),
            name: r.name,
            limit_policy: policy("projects", r.id, "limit_policy", r.limit_policy)?,
            allowed_models: r.allowed_models,
            allowed_prompts: r.allowed_prompts,
            allowed_search_tools: r.allowed_search_tools,
            policies: r.policies,
            priority_class: r.priority_class,
            version: version("projects", r.id, r.version)?,
        });
    }
    Ok(out)
}

async fn fetch_tags(
    conn: &mut PgConnection,
    org_ids: &[Uuid],
) -> Result<BTreeMap<OrgId, Vec<TagRow>>, SnapshotError> {
    let rows = sqlx::query!(
        "SELECT id, org_id, name, limit_policy, version FROM tags \
         WHERE org_id = ANY($1) AND deleted_at IS NULL ORDER BY id",
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    let mut out: BTreeMap<OrgId, Vec<TagRow>> = BTreeMap::new();
    for r in rows {
        out.entry(org_id(r.org_id)).or_default().push(TagRow {
            id: TagId::new(from_uuid(r.id)),
            name: tag_name("tags", r.id, "name", r.name)?,
            limit_policy: policy("tags", r.id, "limit_policy", r.limit_policy)?,
            version: version("tags", r.id, r.version)?,
        });
    }
    Ok(out)
}

fn grantee(
    id: Uuid,
    org: Option<Uuid>,
    team: Option<Uuid>,
    project: Option<Uuid>,
) -> Result<Grantee, SnapshotError> {
    match (org, team, project) {
        (Some(o), None, None) => Ok(Grantee::Org(org_id(o))),
        (None, Some(t), None) => Ok(Grantee::Team(TeamId::new(from_uuid(t)))),
        (None, None, Some(p)) => Ok(Grantee::Project(ProjectId::new(from_uuid(p)))),
        _ => Err(decode("grants", from_uuid(id), "not exactly one grantee")),
    }
}

/// Grants keyed by the organization the grantee belongs to (§6.3). Grants of deleted model
/// groups, teams or projects are not effective and are left out.
async fn fetch_grants(
    conn: &mut PgConnection,
    org_ids: &[Uuid],
) -> Result<BTreeMap<OrgId, Vec<GrantRow>>, SnapshotError> {
    let rows = sqlx::query!(
        r#"SELECT g.id, mg.id AS model_group_id, g.org_id, g.team_id, g.project_id,
                  COALESCE(g.org_id, t.org_id, p.org_id) AS "grantee_org!"
           FROM grants g
           JOIN model_groups mg ON mg.id = g.model_group_id AND mg.deleted_at IS NULL
           LEFT JOIN teams t ON t.id = g.team_id
           LEFT JOIN projects p ON p.id = g.project_id
           WHERE COALESCE(g.org_id, t.org_id, p.org_id) = ANY($1)
             AND t.deleted_at IS NULL AND p.deleted_at IS NULL
           ORDER BY g.id"#,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    let mut out: BTreeMap<OrgId, Vec<GrantRow>> = BTreeMap::new();
    for r in rows {
        out.entry(org_id(r.grantee_org))
            .or_default()
            .push(GrantRow {
                id: GrantId::new(from_uuid(r.id)),
                model_group_id: ModelGroupId::new(from_uuid(r.model_group_id)),
                grantee: grantee(r.id, r.org_id, r.team_id, r.project_id)?,
            });
    }
    Ok(out)
}

async fn fetch_groups(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<Vec<ModelGroupRow>, SnapshotError> {
    let rows = sqlx::query_as!(
        GroupRecord,
        "SELECT id, owner_org, name, version, aliases, admission, kind, router_profile_id, \
         routing_policy, cache_policy, wildcard, routing_preferences FROM model_groups \
         WHERE deleted_at IS NULL AND ((owner_org IS NULL AND $1::boolean) OR owner_org = ANY($2)) \
         ORDER BY id",
        want_global,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.into_iter().map(group_row).collect()
}

struct GroupRecord {
    id: Uuid,
    owner_org: Option<Uuid>,
    name: String,
    version: i64,
    aliases: Vec<String>,
    admission: serde_json::Value,
    kind: String,
    router_profile_id: Option<Uuid>,
    routing_policy: serde_json::Value,
    cache_policy: serde_json::Value,
    wildcard: Option<serde_json::Value>,
    routing_preferences: Option<serde_json::Value>,
}

const GROUPS: &str = "model_groups";

/// A group whose settings do not decode stays as an unavailable placeholder under its name
/// (E-T9-1); the table's CHECK keeps `kind` valid, the name decides it otherwise.
fn group_row(r: GroupRecord) -> Result<ModelGroupRow, SnapshotError> {
    let settings = isolate_failed("model_group", group_settings(&r));
    let routing_preferences = r.routing_preferences.clone().and_then(|raw| {
        isolate_failed(
            "model_group_preferences",
            json::<GroupPreferences>(GROUPS, r.id, "routing_preferences", raw),
        )
    });
    let kind = r.kind.parse::<ModelGroupKind>().unwrap_or_else(|_| {
        if names_wildcard_group(&r.name) {
            ModelGroupKind::Wildcard
        } else {
            ModelGroupKind::Exact
        }
    });
    Ok(ModelGroupRow {
        id: ModelGroupId::new(from_uuid(r.id)),
        owner_org: r.owner_org.map(org_id),
        version: version(GROUPS, r.id, r.version)?,
        name: r.name,
        aliases: r.aliases,
        kind,
        router_profile_id: r
            .router_profile_id
            .map(|id| RouterProfileId::new(from_uuid(id))),
        routing_preferences,
        settings,
    })
}

fn group_settings(r: &GroupRecord) -> Result<GroupSettings, SnapshotError> {
    let invalid =
        |field: &str, e: &dyn Display| decode(GROUPS, from_uuid(r.id), format!("{field}: {e}"));
    let kind = group_kind(GROUPS, r.id, &r.kind)?;
    validate_group_name(kind, &r.name).map_err(|e| invalid("name", &e))?;
    let routing = json::<RoutingPolicy>(GROUPS, r.id, "routing_policy", r.routing_policy.clone())?;
    routing
        .validate()
        .map_err(|e| invalid("routing_policy", &e))?;
    let wildcard = r
        .wildcard
        .clone()
        .map(|w| json::<WildcardPolicy>(GROUPS, r.id, "wildcard", w))
        .transpose()?;
    if let Some(policy) = &wildcard {
        policy.validate().map_err(|e| invalid("wildcard", &e))?;
    }
    Ok(GroupSettings {
        admission: json::<GroupAdmission>(GROUPS, r.id, "admission", r.admission.clone())?,
        cache: json::<CachePolicy>(GROUPS, r.id, "cache_policy", r.cache_policy.clone())?,
        routing,
        wildcard,
    })
}

fn group_kind(table: &'static str, id: Uuid, kind: &str) -> Result<ModelGroupKind, SnapshotError> {
    kind.parse::<ModelGroupKind>()
        .map_err(|e| decode(table, from_uuid(id), format!("kind: {e}")))
}

async fn fetch_router_profiles(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<Vec<RouterProfileRow>, SnapshotError> {
    let rows = sqlx::query!(
        "SELECT id, owner_org, name, kind, config, default_target, tags, version \
         FROM router_profiles \
         WHERE deleted_at IS NULL AND ((owner_org IS NULL AND $1::boolean) OR owner_org = ANY($2)) \
         ORDER BY id",
        want_global,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.into_iter()
        .map(|r| {
            let kind = r
                .kind
                .parse::<RouterKind>()
                .map_err(|e| decode(PROFILES, from_uuid(r.id), format!("kind: {e}")))?;
            let config = isolate_failed(
                "router_profile",
                profile_config(r.id, kind, r.config, r.default_target.as_deref()),
            );
            Ok(RouterProfileRow {
                id: RouterProfileId::new(from_uuid(r.id)),
                owner_org: r.owner_org.map(org_id),
                name: r.name,
                kind,
                config,
                default_target: r.default_target,
                tags: r.tags,
                version: version(PROFILES, r.id, r.version)?,
            })
        })
        .collect()
}

const PROFILES: &str = "router_profiles";

fn profile_config(
    id: Uuid,
    kind: RouterKind,
    config: serde_json::Value,
    default_target: Option<&str>,
) -> Result<RouterProfileConfig, SnapshotError> {
    let config = RouterProfileConfig::from_stored(kind, config).map_err(|issue| {
        decode(
            PROFILES,
            from_uuid(id),
            format!("config.{}: {}", issue.path, issue.code.name()),
        )
    })?;
    let ctx = ValidateCtx {
        default_target,
        groups: None,
    };
    validate_profile(&config, &ctx).map_err(|issues| {
        let listed: Vec<String> = issues
            .iter()
            .map(|issue| format!("{}: {}", issue.path, issue.code.name()))
            .collect();
        decode(
            PROFILES,
            from_uuid(id),
            format!("config: {}", listed.join(", ")),
        )
    })?;
    Ok(config)
}

/// Entry failure isolation (E-T9-1): ERROR `config_entry_isolated` with the entry `kind`. A
/// deployment is left out; a group keeps an unavailable placeholder. P3 has no metrics facility
/// yet, so `config_entry_isolated_total{kind}` is not emitted.
fn isolate_failed<T>(kind: &'static str, entry: Result<T, SnapshotError>) -> Option<T> {
    entry
        .inspect_err(|error| tracing::error!(%error, kind, "config_entry_isolated"))
        .ok()
}

/// Live deployments of live model groups: a deployment whose group alone is soft-deleted is not
/// effective either (Task 13 review M1).
async fn fetch_deployments(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<Vec<DeploymentRow>, SnapshotError> {
    let rows = sqlx::query_as!(
        DeploymentRecord,
        "SELECT d.id, d.model_group_id, d.owner_org, d.provider, d.endpoint, d.credential_id, \
         d.admin_state, d.version, d.rpm, d.tpm, d.ptu_count, d.cost_per_ptu_per_hour, \
         d.subscription_account_id, d.upstream_model, d.protocol, d.weight, d.region, d.tags, d.params, \
         d.lar1_type, \
         mg.kind AS group_kind \
         FROM deployments d \
         JOIN model_groups mg ON mg.id = d.model_group_id AND mg.deleted_at IS NULL \
         WHERE d.deleted_at IS NULL \
           AND ((d.owner_org IS NULL AND $1::boolean) OR d.owner_org = ANY($2)) \
         ORDER BY d.id",
        want_global,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    Ok(rows
        .into_iter()
        .filter_map(|r| isolate_failed("deployment", deployment_row(r)))
        .collect())
}

pub(crate) struct DeploymentRecord {
    pub(crate) id: Uuid,
    pub(crate) model_group_id: Uuid,
    pub(crate) owner_org: Option<Uuid>,
    pub(crate) provider: String,
    pub(crate) endpoint: serde_json::Value,
    pub(crate) credential_id: Option<Uuid>,
    pub(crate) admin_state: String,
    pub(crate) version: i64,
    pub(crate) rpm: Option<i64>,
    pub(crate) tpm: Option<i64>,
    pub(crate) ptu_count: Option<i32>,
    pub(crate) cost_per_ptu_per_hour: Option<Decimal>,
    pub(crate) subscription_account_id: Option<Uuid>,

    pub(crate) lar1_type: Option<String>,
    pub(crate) upstream_model: String,
    pub(crate) protocol: Option<String>,
    pub(crate) weight: i32,
    pub(crate) region: Option<String>,
    pub(crate) tags: Vec<String>,
    pub(crate) params: serde_json::Value,
    pub(crate) group_kind: String,
}

pub(crate) fn deployment_row(r: DeploymentRecord) -> Result<DeploymentRow, SnapshotError> {
    const TABLE: &str = "deployments";
    let invalid =
        |field: &str, e: &dyn Display| decode(TABLE, from_uuid(r.id), format!("{field}: {e}"));
    let enabled = match r.admin_state.as_str() {
        "enabled" => true,
        "disabled" => false,
        other => return Err(invalid("admin_state", &other)),
    };
    let endpoint = json_value_free::<Endpoint>(TABLE, r.id, "endpoint", r.endpoint)?;
    endpoint
        .validate(r.owner_org.is_none())
        .map_err(|e| invalid("endpoint", &e))?;
    let params = json_value_free::<DeploymentParams>(TABLE, r.id, "params", r.params)?;
    params.validate().map_err(|e| invalid("params", &e))?;
    let kind = group_kind(TABLE, r.id, &r.group_kind)?;
    validate_upstream_model(kind, &r.upstream_model).map_err(|e| invalid("upstream_model", &e))?;
    validate_deployment_tags(&r.tags).map_err(|e| invalid("tags", &e))?;
    Ok(DeploymentRow {
        id: DeploymentId::new(from_uuid(r.id)),
        model_group_id: ModelGroupId::new(from_uuid(r.model_group_id)),
        owner_org: r.owner_org.map(org_id),
        provider: r.provider,
        endpoint,
        upstream_model: r.upstream_model,
        protocol: r.protocol,
        weight: unsigned(TABLE, r.id, "weight", r.weight)?,
        region: r.region,
        tags: r.tags,
        params,
        credential_id: r.credential_id.map(|c| CredentialId::new(from_uuid(c))),
        enabled,
        version: version(TABLE, r.id, r.version)?,
        rpm: unsigned_opt(TABLE, r.id, "rpm", r.rpm)?,
        tpm: unsigned_opt(TABLE, r.id, "tpm", r.tpm)?,
        ptu_count: unsigned_opt(TABLE, r.id, "ptu_count", r.ptu_count)?,
        cost_per_ptu_per_hour: r.cost_per_ptu_per_hour,
        subscription_account: r
            .subscription_account_id
            .map(|a| SubscriptionAccountId::new(from_uuid(a))),

        lar1_type: r.lar1_type,
    })
}

async fn fetch_credentials(
    conn: &mut PgConnection,
    want_global: bool,
    org_ids: &[Uuid],
) -> Result<Vec<CredentialRow>, SnapshotError> {
    let rows = sqlx::query!(
        "SELECT id, owner_org, owner_user_id, name, credential_kind, allowed_provider, \
         allowed_origins, ciphertext, wrapped_dek, kek_id, version FROM credentials \
         WHERE (owner_org IS NULL AND $1::boolean) OR owner_org = ANY($2) ORDER BY id",
        want_global,
        org_ids
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.into_iter()
        .map(|r| {
            let kind = r
                .credential_kind
                .parse::<CredentialKind>()
                .map_err(|e| decode("credentials", from_uuid(r.id), e))?;
            Ok(CredentialRow {
                id: CredentialId::new(from_uuid(r.id)),
                owner_org: r.owner_org.map(org_id),
                owner_user_id: r.owner_user_id.map(|u| UserId::new(from_uuid(u))),
                name: r.name,
                kind,
                allowed_provider: r.allowed_provider,
                allowed_origins: r.allowed_origins,
                sealed: SealedRecord {
                    kek_id: KekId(r.kek_id),
                    wrapped_dek: r.wrapped_dek,
                    ciphertext: r.ciphertext,
                },
                version: version("credentials", r.id, r.version)?,
            })
        })
        .collect()
}

async fn fetch_kek(conn: &mut PgConnection) -> Result<Option<KekState>, SnapshotError> {
    let row =
        sqlx::query!("SELECT active_kek_id, target_kek_id, phase FROM kek_state WHERE id = 1")
            .fetch_optional(conn)
            .await
            .map_err(db)?;
    row.map(|r| {
        kek_state(r.active_kek_id, r.target_kek_id, &r.phase)
            .map_err(|reason| decode("kek_state", 1, reason))
    })
    .transpose()
}

/// The newest price-override revision (the one the pricing of a new operation uses) with its
/// content; revision 0 is the empty one and has none. Read on the snapshot's connection, so the
/// content is that of the revision the snapshot names.
async fn fetch_overrides(
    conn: &mut PgConnection,
) -> Result<(u64, Option<serde_json::Value>), SnapshotError> {
    let row = sqlx::query!(
        "SELECT revision, content FROM price_override_versions ORDER BY revision DESC LIMIT 1"
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?;
    let Some(row) = row else {
        return Ok((0, None));
    };
    let revision = u64::try_from(row.revision)
        .map_err(|_| decode("price_override_versions", 0, "negative revision".to_owned()))?;
    Ok((revision, Some(row.content)))
}
