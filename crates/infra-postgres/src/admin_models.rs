//! Model groups, deployments and credential metadata for the management API (design §8.11.4; plan
//! P10 Task 16): every write is one transaction with the owning scope's configuration revision
//! bump and its audit row. Stored documents are read and written only through their domain types.

use litellm_domain::admission::models::{ModelGroupKind, WildcardPolicy};
use litellm_domain::admission::priority::GroupAdmission;
use litellm_domain::cache::CachePolicy;
use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{
    AgentId, CredentialId, DeploymentId, ModelGroupId, OrgId, RouterProfileId,
    SubscriptionAccountId,
};
use litellm_domain::platform::agent::record::CardVersion;
use litellm_domain::router::fallback::FallbackPolicy;
use litellm_domain::router::policy::RoutingPolicy;
use litellm_ports::admin::{
    CredentialAdminRepo, CredentialBinding, CredentialMeta, DeploymentRef, GroupRecord, ListScope,
    ModelAdminRepo, ModelRepoError, PublicAgent, PublicAgents, PublicGroupHealth, PublicModelGroup,
    PublicModelGroups,
};
use litellm_ports::config::{ConfigScope, DeploymentRow};
use litellm_ports::tenancy::AuditEntry;
use serde::Serialize;
use serde::de::DeserializeOwned;
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::pools::PgPools;
use crate::revision::bump;
use crate::snapshot::{DeploymentRecord, deployment_row};
use crate::tenancy::{Audited, write_audit_details};

/// Model, deployment and credential metadata through the admin pool.
#[derive(Debug, Clone)]
pub struct PgModelAdminRepo {
    pool: PgPool,
}

impl PgModelAdminRepo {
    pub fn new(pools: &PgPools) -> PgModelAdminRepo {
        PgModelAdminRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(e: impl std::fmt::Display) -> ModelRepoError {
    ModelRepoError::Persistence(e.to_string())
}

/// Unique violation on the group name index is `NameTaken`, other constraint violations are
/// `Invalid`, everything else is a persistence failure.
fn write_error(e: sqlx::Error) -> ModelRepoError {
    let classified =
        e.as_database_error()
            .and_then(|d| match (d.code().as_deref(), d.constraint()) {
                (Some("23505"), Some(c))
                    if c == "model_groups_owner_name" || c == "credentials_owner_name" =>
                {
                    Some(ModelRepoError::NameTaken)
                }
                (Some("23505" | "23503" | "23514"), _) => Some(ModelRepoError::Invalid),
                _ => None,
            });
    classified.unwrap_or_else(|| db(e))
}

fn org_id(u: Uuid) -> OrgId {
    OrgId::new(from_uuid(u))
}

fn org_uuid(org: Option<OrgId>) -> Option<Uuid> {
    org.map(|o| to_uuid(o.ulid()))
}

fn scope_of(org: Option<OrgId>) -> ConfigScope {
    org.map_or(ConfigScope::Global, ConfigScope::Org)
}

/// `(all, orgs)` as the list queries take them.
fn scope_args(scope: &ListScope) -> (bool, Vec<Uuid>) {
    match scope {
        ListScope::All => (true, Vec::new()),
        ListScope::Orgs(orgs) => (false, orgs.iter().map(|o| to_uuid(o.ulid())).collect()),
    }
}

fn corrupt(what: &str, e: impl std::fmt::Display) -> ModelRepoError {
    ModelRepoError::Corrupt(format!("{what}: {e}"))
}

fn decode<T: DeserializeOwned>(what: &str, value: serde_json::Value) -> Result<T, ModelRepoError> {
    serde_json::from_value(value).map_err(|e| corrupt(what, e))
}

fn encode<T: Serialize>(what: &str, value: &T) -> Result<serde_json::Value, ModelRepoError> {
    serde_json::to_value(value).map_err(|e| corrupt(what, e))
}

fn unsigned(version: i64) -> Result<u64, ModelRepoError> {
    u64::try_from(version).map_err(|_| db("negative version"))
}

fn signed(value: u64) -> Result<i64, ModelRepoError> {
    i64::try_from(value).map_err(|_| ModelRepoError::Invalid)
}

struct GroupColumns {
    id: Uuid,
    owner_org: Option<Uuid>,
    name: String,
    aliases: Vec<String>,
    admission: serde_json::Value,
    kind: String,
    router_profile_id: Option<Uuid>,
    routing_policy: serde_json::Value,
    cache_policy: serde_json::Value,
    wildcard: Option<serde_json::Value>,
    public: bool,
    version: i64,
}

fn group_record(c: GroupColumns) -> Result<GroupRecord, ModelRepoError> {
    Ok(GroupRecord {
        id: ModelGroupId::new(from_uuid(c.id)),
        owner_org: c.owner_org.map(org_id),
        name: c.name,
        aliases: c.aliases,
        kind: c
            .kind
            .parse::<ModelGroupKind>()
            .map_err(|e| corrupt("kind", e))?,
        router_profile_id: c
            .router_profile_id
            .map(|id| RouterProfileId::new(from_uuid(id))),
        admission: decode::<GroupAdmission>("admission", c.admission)?,
        routing: decode::<RoutingPolicy>("routing_policy", c.routing_policy)?,
        cache: decode::<CachePolicy>("cache_policy", c.cache_policy)?,
        wildcard: c
            .wildcard
            .map(|w| decode::<WildcardPolicy>("wildcard", w))
            .transpose()?,
        public: c.public,
        version: unsigned(c.version)?,
    })
}

/// Bumps the revision of the group's scope and writes its audit row.
async fn finish(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    owner: Option<OrgId>,
    action: &str,
    target_kind: &str,
    target_id: String,
) -> Result<(), ModelRepoError> {
    bump(conn, &scope_of(owner)).await.map_err(db)?;
    write_audit_details(
        conn,
        audit,
        Audited {
            action,
            target_kind,
            target_id,
            org: owner,
            team: None,
        },
        &serde_json::json!({}),
    )
    .await
    .map_err(db)
}

impl ModelAdminRepo for PgModelAdminRepo {
    async fn group(&self, id: ModelGroupId) -> Result<Option<GroupRecord>, ModelRepoError> {
        sqlx::query_as!(
            GroupColumns,
            "SELECT id, owner_org, name, aliases, admission, kind, router_profile_id, \
             routing_policy, cache_policy, wildcard, public, version \
             FROM model_groups WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?
        .map(group_record)
        .transpose()
    }

    async fn groups(
        &self,
        scope: &ListScope,
        after: Option<ModelGroupId>,
        limit: u32,
    ) -> Result<Vec<GroupRecord>, ModelRepoError> {
        let (all, orgs) = scope_args(scope);
        sqlx::query_as!(
            GroupColumns,
            "SELECT id, owner_org, name, aliases, admission, kind, router_profile_id, \
             routing_policy, cache_policy, wildcard, public, version \
             FROM model_groups WHERE deleted_at IS NULL \
               AND ($1::boolean OR owner_org = ANY($2)) \
               AND ($3::uuid IS NULL OR id > $3) \
             ORDER BY id LIMIT $4",
            all,
            &orgs,
            after.map(|a| to_uuid(a.ulid())),
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?
        .into_iter()
        .map(group_record)
        .collect()
    }

    async fn fallback_chains(
        &self,
    ) -> Result<Vec<(ModelGroupId, Option<OrgId>, FallbackPolicy)>, ModelRepoError> {
        let rows = sqlx::query!(
            r#"SELECT id, owner_org, routing_policy -> 'fallbacks' AS "fallbacks"
                 FROM model_groups WHERE deleted_at IS NULL ORDER BY id"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|r| {
                let chains = r
                    .fallbacks
                    .and_then(|v| serde_json::from_value::<FallbackPolicy>(v).ok())
                    .unwrap_or_default();
                (
                    ModelGroupId::new(from_uuid(r.id)),
                    r.owner_org.map(org_id),
                    chains,
                )
            })
            .collect())
    }

    async fn group_by_name(
        &self,
        owner: Option<OrgId>,
        name: &str,
    ) -> Result<Option<ModelGroupId>, ModelRepoError> {
        let id = sqlx::query_scalar!(
            "SELECT id FROM model_groups
              WHERE deleted_at IS NULL AND owner_org IS NOT DISTINCT FROM $1
                AND (name = $2 OR $2 = ANY(aliases))
              ORDER BY id LIMIT 1",
            org_uuid(owner),
            name
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        Ok(id.map(|id| ModelGroupId::new(from_uuid(id))))
    }

    async fn wildcard_names(
        &self,
        owner: Option<OrgId>,
    ) -> Result<Vec<(ModelGroupId, String)>, ModelRepoError> {
        let rows = sqlx::query!(
            "SELECT id, name FROM model_groups
              WHERE deleted_at IS NULL AND kind = 'wildcard' AND owner_org IS NOT DISTINCT FROM $1
              ORDER BY id",
            org_uuid(owner)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|r| (ModelGroupId::new(from_uuid(r.id)), r.name))
            .collect())
    }

    async fn name_taken(
        &self,
        owner: Option<OrgId>,
        names: &[String],
        except: Option<ModelGroupId>,
    ) -> Result<bool, ModelRepoError> {
        sqlx::query_scalar!(
            r#"SELECT EXISTS (
                 SELECT 1 FROM model_groups
                  WHERE deleted_at IS NULL AND owner_org IS NOT DISTINCT FROM $1
                    AND ($3::uuid IS NULL OR id <> $3)
                    AND (name = ANY($2) OR aliases && $2)) AS "taken!""#,
            org_uuid(owner),
            names,
            except.map(|e| to_uuid(e.ulid()))
        )
        .fetch_one(&self.pool)
        .await
        .map_err(db)
    }

    async fn fallback_referrers(
        &self,
        group: ModelGroupId,
    ) -> Result<Vec<ModelGroupId>, ModelRepoError> {
        let rows = sqlx::query_scalar!(
            "SELECT id FROM model_groups
              WHERE deleted_at IS NULL AND id <> $1
                AND (routing_policy #> '{fallbacks,generic}' ? $2
                  OR routing_policy #> '{fallbacks,context_window}' ? $2
                  OR routing_policy #> '{fallbacks,content_policy}' ? $2
                  OR routing_policy #> '{fallbacks,budget}' ? $2)
              ORDER BY id",
            to_uuid(group.ulid()),
            group.to_string()
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|id| ModelGroupId::new(from_uuid(id)))
            .collect())
    }

    async fn granted_to(&self, group: ModelGroupId, org: OrgId) -> Result<bool, ModelRepoError> {
        sqlx::query_scalar!(
            r#"SELECT EXISTS (
                 SELECT 1 FROM grants g
                   LEFT JOIN teams t ON t.id = g.team_id
                   LEFT JOIN projects p ON p.id = g.project_id
                   LEFT JOIN teams pt ON pt.id = p.team_id
                  WHERE g.model_group_id = $1
                    AND (g.org_id = $2 OR t.org_id = $2 OR pt.org_id = $2)) AS "granted!""#,
            to_uuid(group.ulid()),
            to_uuid(org.ulid())
        )
        .fetch_one(&self.pool)
        .await
        .map_err(db)
    }

    async fn insert_group(
        &self,
        audit: &AuditEntry,
        group: &GroupRecord,
    ) -> Result<(), ModelRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query!(
            "INSERT INTO model_groups (id, owner_org, name, aliases, admission, kind, \
             router_profile_id, routing_policy, cache_policy, wildcard, public) \
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)",
            to_uuid(group.id.ulid()),
            org_uuid(group.owner_org),
            group.name,
            &group.aliases,
            encode("admission", &group.admission)?,
            group.kind.name(),
            group.router_profile_id.map(|p| to_uuid(p.ulid())),
            encode("routing_policy", &group.routing)?,
            encode("cache_policy", &group.cache)?,
            group
                .wildcard
                .as_ref()
                .map(|w| encode("wildcard", w))
                .transpose()?,
            group.public
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        finish(
            &mut tx,
            audit,
            group.owner_org,
            "model_group.create",
            "model_group",
            group.id.to_string(),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn update_group(
        &self,
        audit: &AuditEntry,
        group: &GroupRecord,
        expected_version: u64,
        action: &'static str,
    ) -> Result<u64, ModelRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let id = to_uuid(group.id.ulid());
        let updated = sqlx::query_scalar!(
            "UPDATE model_groups SET name = $3, aliases = $4, admission = $5, kind = $6, \
             router_profile_id = $7, routing_policy = $8, cache_policy = $9, wildcard = $10, \
             public = $11, version = version + 1, updated_at = now() \
             WHERE id = $1 AND version = $2 AND deleted_at IS NULL RETURNING version",
            id,
            signed(expected_version)?,
            group.name,
            &group.aliases,
            encode("admission", &group.admission)?,
            group.kind.name(),
            group.router_profile_id.map(|p| to_uuid(p.ulid())),
            encode("routing_policy", &group.routing)?,
            encode("cache_policy", &group.cache)?,
            group
                .wildcard
                .as_ref()
                .map(|w| encode("wildcard", w))
                .transpose()?,
            group.public
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_error)?;
        let Some(version) = updated else {
            let live = sqlx::query_scalar!(
                r#"SELECT EXISTS (SELECT 1 FROM model_groups WHERE id = $1 AND deleted_at IS NULL) AS "live!""#,
                id
            )
            .fetch_one(&mut *tx)
            .await
            .map_err(db)?;
            return Err(if live {
                ModelRepoError::VersionConflict
            } else {
                ModelRepoError::NotFound
            });
        };
        finish(
            &mut tx,
            audit,
            group.owner_org,
            action,
            "model_group",
            group.id.to_string(),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        unsigned(version)
    }

    async fn deployment(&self, id: DeploymentId) -> Result<Option<DeploymentRow>, ModelRepoError> {
        sqlx::query_as!(
            DeploymentRecord,
            "SELECT d.id, d.model_group_id, d.owner_org, d.provider, d.endpoint, d.credential_id, \
             d.admin_state, d.version, d.rpm, d.tpm, d.ptu_count, d.cost_per_ptu_per_hour, \
             d.subscription_account_id, d.upstream_model, d.protocol, d.weight, d.region, d.tags, d.params, \
             d.lar1_type, \
             mg.kind AS group_kind \
             FROM deployments d \
             JOIN model_groups mg ON mg.id = d.model_group_id AND mg.deleted_at IS NULL \
             WHERE d.id = $1 AND d.deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?
        .map(|r| deployment_row(r).map_err(|e| corrupt("deployment", e)))
        .transpose()
    }

    async fn deployments(
        &self,
        scope: &ListScope,
        group: Option<ModelGroupId>,
        after: Option<DeploymentId>,
        limit: u32,
    ) -> Result<Vec<DeploymentRow>, ModelRepoError> {
        let (all, orgs) = scope_args(scope);
        sqlx::query_as!(
            DeploymentRecord,
            "SELECT d.id, d.model_group_id, d.owner_org, d.provider, d.endpoint, d.credential_id, \
             d.admin_state, d.version, d.rpm, d.tpm, d.ptu_count, d.cost_per_ptu_per_hour, \
             d.subscription_account_id, d.upstream_model, d.protocol, d.weight, d.region, d.tags, d.params, \
             d.lar1_type, \
             mg.kind AS group_kind \
             FROM deployments d \
             JOIN model_groups mg ON mg.id = d.model_group_id AND mg.deleted_at IS NULL \
             WHERE d.deleted_at IS NULL \
               AND ($1::boolean OR d.owner_org = ANY($2)) \
               AND ($3::uuid IS NULL OR d.model_group_id = $3) \
               AND ($4::uuid IS NULL OR d.id > $4) \
             ORDER BY d.id LIMIT $5",
            all,
            &orgs,
            group.map(|g| to_uuid(g.ulid())),
            after.map(|a| to_uuid(a.ulid())),
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?
        .into_iter()
        .map(|r| deployment_row(r).map_err(|e| corrupt("deployment", e)))
        .collect()
    }

    async fn insert_deployment(
        &self,
        audit: &AuditEntry,
        d: &DeploymentRow,
    ) -> Result<(), ModelRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query!(
            "INSERT INTO deployments (id, model_group_id, owner_org, provider, endpoint, \
             credential_id, admin_state, rpm, tpm, ptu_count, cost_per_ptu_per_hour, \
             upstream_model, protocol, weight, region, tags, params, lar1_type) \
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18)",
            to_uuid(d.id.ulid()),
            to_uuid(d.model_group_id.ulid()),
            org_uuid(d.owner_org),
            d.provider,
            encode("endpoint", &d.endpoint)?,
            d.credential_id.map(|c| to_uuid(c.ulid())),
            admin_state(d.enabled),
            d.rpm.map(signed).transpose()?,
            d.tpm.map(signed).transpose()?,
            d.ptu_count
                .map(i32::try_from)
                .transpose()
                .map_err(|_| ModelRepoError::Invalid)?,
            d.cost_per_ptu_per_hour,
            d.upstream_model,
            d.protocol,
            i32::try_from(d.weight).map_err(|_| ModelRepoError::Invalid)?,
            d.region,
            &d.tags,
            encode("params", &d.params)?,
            d.lar1_type
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        finish(
            &mut tx,
            audit,
            d.owner_org,
            "deployment.create",
            "deployment",
            d.id.to_string(),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn update_deployment(
        &self,
        audit: &AuditEntry,
        d: &DeploymentRow,
        expected_version: u64,
        action: &'static str,
    ) -> Result<u64, ModelRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let id = to_uuid(d.id.ulid());
        let updated = sqlx::query_scalar!(
            "UPDATE deployments SET provider = $3, endpoint = $4, credential_id = $5, \
             admin_state = $6, rpm = $7, tpm = $8, ptu_count = $9, cost_per_ptu_per_hour = $10, \
             upstream_model = $11, protocol = $12, weight = $13, region = $14, tags = $15, \
             params = $16, subscription_account_id = $17, lar1_type = $18, version = version + 1, \
             updated_at = now() \
             WHERE id = $1 AND version = $2 AND deleted_at IS NULL RETURNING version",
            id,
            signed(expected_version)?,
            d.provider,
            encode("endpoint", &d.endpoint)?,
            d.credential_id.map(|c| to_uuid(c.ulid())),
            admin_state(d.enabled),
            d.rpm.map(signed).transpose()?,
            d.tpm.map(signed).transpose()?,
            d.ptu_count
                .map(i32::try_from)
                .transpose()
                .map_err(|_| ModelRepoError::Invalid)?,
            d.cost_per_ptu_per_hour,
            d.upstream_model,
            d.protocol,
            i32::try_from(d.weight).map_err(|_| ModelRepoError::Invalid)?,
            d.region,
            &d.tags,
            encode("params", &d.params)?,
            d.subscription_account.map(|a| to_uuid(a.ulid())),
            d.lar1_type
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_error)?;
        let Some(version) = updated else {
            let live = sqlx::query_scalar!(
                r#"SELECT EXISTS (SELECT 1 FROM deployments WHERE id = $1 AND deleted_at IS NULL) AS "live!""#,
                id
            )
            .fetch_one(&mut *tx)
            .await
            .map_err(db)?;
            return Err(if live {
                ModelRepoError::VersionConflict
            } else {
                ModelRepoError::NotFound
            });
        };
        finish(
            &mut tx,
            audit,
            d.owner_org,
            action,
            "deployment",
            d.id.to_string(),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        unsigned(version)
    }

    async fn delete_deployment(
        &self,
        audit: &AuditEntry,
        id: DeploymentId,
        expected_version: u64,
    ) -> Result<(), ModelRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let raw = to_uuid(id.ulid());
        let owner = sqlx::query!(
            "UPDATE deployments SET deleted_at = now(), updated_at = now(), version = version + 1, \
             credential_id = NULL \
             WHERE id = $1 AND version = $2 AND deleted_at IS NULL RETURNING owner_org",
            raw,
            signed(expected_version)?
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let Some(owner) = owner else {
            let live = sqlx::query_scalar!(
                r#"SELECT EXISTS (SELECT 1 FROM deployments WHERE id = $1 AND deleted_at IS NULL) AS "live!""#,
                raw
            )
            .fetch_one(&mut *tx)
            .await
            .map_err(db)?;
            return Err(if live {
                ModelRepoError::VersionConflict
            } else {
                ModelRepoError::NotFound
            });
        };
        finish(
            &mut tx,
            audit,
            owner.owner_org.map(org_id),
            "deployment.delete",
            "deployment",
            id.to_string(),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn subscription_account_owner(
        &self,
        id: SubscriptionAccountId,
    ) -> Result<Option<Option<OrgId>>, ModelRepoError> {
        let row = sqlx::query!(
            "SELECT owner_org FROM subscription_accounts WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        Ok(row.map(|r| r.owner_org.map(org_id)))
    }

    async fn credential_binding(
        &self,
        id: CredentialId,
    ) -> Result<Option<CredentialBinding>, ModelRepoError> {
        let row = sqlx::query!(
            "SELECT owner_org, allowed_provider, allowed_origins FROM credentials WHERE id = $1",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        Ok(row.map(|r| CredentialBinding {
            owner_org: r.owner_org.map(org_id),
            allowed_provider: r.allowed_provider,
            allowed_origins: r.allowed_origins,
        }))
    }
}

fn admin_state(enabled: bool) -> &'static str {
    if enabled { "enabled" } else { "disabled" }
}

struct MetaColumns {
    id: Uuid,
    owner_org: Option<Uuid>,
    name: String,
    credential_kind: String,
    allowed_provider: Option<String>,
    allowed_origins: Vec<String>,
    version: i64,
    created_us: i64,
    updated_us: i64,
}

fn meta(c: MetaColumns) -> Result<CredentialMeta, ModelRepoError> {
    Ok(CredentialMeta {
        id: CredentialId::new(from_uuid(c.id)),
        owner_org: c.owner_org.map(org_id),
        name: c.name,
        kind: c
            .credential_kind
            .parse::<CredentialKind>()
            .map_err(|e| corrupt("credential_kind", e))?,
        allowed_provider: c.allowed_provider,
        allowed_origins: c.allowed_origins,
        version: unsigned(c.version)?,
        created_at: ts_from_micros(c.created_us).map_err(db)?,
        updated_at: ts_from_micros(c.updated_us).map_err(db)?,
    })
}

impl CredentialAdminRepo for PgModelAdminRepo {
    async fn credential(&self, id: CredentialId) -> Result<Option<CredentialMeta>, ModelRepoError> {
        sqlx::query_as!(
            MetaColumns,
            r#"SELECT id, owner_org, name, credential_kind, allowed_provider, allowed_origins, version,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!"
                 FROM credentials WHERE id = $1 AND owner_user_id IS NULL"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?
        .map(meta)
        .transpose()
    }

    async fn credentials(
        &self,
        scope: &ListScope,
        after: Option<CredentialId>,
        limit: u32,
    ) -> Result<Vec<CredentialMeta>, ModelRepoError> {
        let (all, orgs) = scope_args(scope);
        sqlx::query_as!(
            MetaColumns,
            r#"SELECT id, owner_org, name, credential_kind, allowed_provider, allowed_origins, version,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!"
                 FROM credentials
                WHERE owner_user_id IS NULL
                  AND ($1::boolean OR owner_org = ANY($2))
                  AND ($3::uuid IS NULL OR id > $3)
                ORDER BY id LIMIT $4"#,
            all,
            &orgs,
            after.map(|a| to_uuid(a.ulid())),
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?
        .into_iter()
        .map(meta)
        .collect()
    }

    async fn rename(
        &self,
        audit: &AuditEntry,
        id: CredentialId,
        expected_version: u64,
        name: &str,
    ) -> Result<u64, ModelRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let row = sqlx::query!(
            "UPDATE credentials SET name = $3, version = version + 1, updated_at = now() \
             WHERE id = $1 AND version = $2 AND owner_user_id IS NULL RETURNING owner_org, version",
            to_uuid(id.ulid()),
            signed(expected_version)?,
            name
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_error)?
        .ok_or(ModelRepoError::VersionConflict)?;
        finish(
            &mut tx,
            audit,
            row.owner_org.map(org_id),
            "credential.rename",
            "credential",
            id.to_string(),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        unsigned(row.version)
    }

    async fn usage(
        &self,
        id: CredentialId,
        scope: &ListScope,
    ) -> Result<Vec<DeploymentRef>, ModelRepoError> {
        let (all, orgs) = scope_args(scope);
        let rows = sqlx::query!(
            "SELECT d.id, d.model_group_id, d.owner_org FROM deployments d \
              WHERE d.credential_id = $1 AND d.deleted_at IS NULL \
                AND ($2::boolean OR d.owner_org = ANY($3)) \
              ORDER BY d.id",
            to_uuid(id.ulid()),
            all,
            &orgs
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        Ok(rows
            .into_iter()
            .map(|r| DeploymentRef {
                deployment: DeploymentId::new(from_uuid(r.id)),
                group: ModelGroupId::new(from_uuid(r.model_group_id)),
                owner_org: r.owner_org.map(org_id),
            })
            .collect())
    }
}

impl litellm_ports::admin::GlobalGroups for PgModelAdminRepo {
    fn ids(
        &self,
    ) -> futures_util::future::BoxFuture<
        '_,
        Result<std::collections::BTreeSet<ModelGroupId>, ModelRepoError>,
    > {
        Box::pin(async move {
            let rows = sqlx::query_scalar!(
                "SELECT id FROM model_groups WHERE deleted_at IS NULL AND owner_org IS NULL"
            )
            .fetch_all(&self.pool)
            .await
            .map_err(db)?;
            Ok(rows
                .into_iter()
                .map(|id| ModelGroupId::new(from_uuid(id)))
                .collect())
        })
    }
}

/// The public catalog's groups through the admin pool.
#[derive(Debug, Clone)]
pub struct PgPublicModelGroups {
    pool: PgPool,
}

impl PgPublicModelGroups {
    pub fn new(pools: &PgPools) -> PgPublicModelGroups {
        PgPublicModelGroups {
            pool: pools.admin().clone(),
        }
    }
}

impl PublicModelGroups for PgPublicModelGroups {
    async fn list(&self) -> Result<Vec<PublicModelGroup>, ModelRepoError> {
        let rows = sqlx::query!(
            r#"SELECT g.name AS "name!",
                      COALESCE((SELECT array_agg(DISTINCT d.provider ORDER BY d.provider)
                                  FROM deployments d
                                 WHERE d.model_group_id = g.id AND d.owner_org IS NULL
                                   AND d.deleted_at IS NULL AND d.admin_state = 'enabled'),
                               '{}') AS "providers!: Vec<String>",
                      COALESCE((SELECT jsonb_agg(DISTINCT jsonb_build_array(d.provider, d.upstream_model))
                                  FROM deployments d
                                 WHERE d.model_group_id = g.id AND d.owner_org IS NULL
                                   AND d.deleted_at IS NULL AND d.admin_state = 'enabled'),
                               '[]'::jsonb) AS "upstream!: serde_json::Value",
                      h.status AS "health_status?",
                      (extract(epoch from h.checked_at) * 1000000)::bigint AS "health_checked_us?"
                 FROM model_groups g
                 LEFT JOIN LATERAL (
                      SELECT c.status, c.checked_at
                        FROM deployment_health_checks c
                        JOIN deployments d ON d.id = c.deployment_id
                       WHERE d.model_group_id = g.id AND d.owner_org IS NULL AND d.deleted_at IS NULL
                       ORDER BY c.checked_at DESC
                       LIMIT 1) h ON true
                WHERE g.deleted_at IS NULL AND g.owner_org IS NULL AND g.public
                ORDER BY g.name"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|row| -> Result<PublicModelGroup, ModelRepoError> {
                let health = match (row.health_status, row.health_checked_us) {
                    (Some(status), Some(us)) => Some(PublicGroupHealth {
                        status,
                        checked_at: ts_from_micros(us).map_err(db)?,
                    }),
                    _ => None,
                };
                let upstream =
                    serde_json::from_value::<Vec<(String, String)>>(row.upstream).map_err(db)?;
                Ok(PublicModelGroup {
                    name: row.name,
                    providers: row.providers,
                    upstream,
                    health,
                })
            })
            .collect()
    }
}

/// The public agent catalog through the admin pool.
#[derive(Debug, Clone)]
pub struct PgPublicAgents {
    pool: PgPool,
}

impl PgPublicAgents {
    pub fn new(pools: &PgPools) -> PgPublicAgents {
        PgPublicAgents {
            pool: pools.admin().clone(),
        }
    }
}

impl PublicAgents for PgPublicAgents {
    async fn list(&self) -> Result<Vec<PublicAgent>, ModelRepoError> {
        let rows = sqlx::query!(
            "SELECT id, card, card_version FROM agents
              WHERE owner_org IS NULL AND public AND enabled AND NOT identity_managed
                AND deleted_at IS NULL
              ORDER BY name, id"
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|row| {
                let card_version = row.card_version.parse::<CardVersion>().map_err(db)?;
                Ok(PublicAgent {
                    id: AgentId::new(from_uuid(row.id)),
                    card: row.card,
                    card_version,
                })
            })
            .collect()
    }
}
