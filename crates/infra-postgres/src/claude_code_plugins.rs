//! Claude Code marketplace plugins in PostgreSQL (design §8.23.16): metadata and a source
//! reference, unique per owner and name among live rows.

use litellm_domain::ids::{ClaudeCodePluginId, OrgId};
use litellm_ports::platform::{
    AdminReach, AllowedPluginLists, ClaudeCodePlugin, ClaudeCodePluginRepo,
    ClaudeCodePluginRepoError, ClaudeCodePluginSpec, MarketplaceReader, MarketplaceRepo,
};
use litellm_ports::tenancy::AuditEntry;
use serde_json::json;
use sqlx::PgPool;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

const NAME_INDEX: &str = "claude_code_plugins_owner_name_live";

#[derive(Debug, Clone)]
pub struct PgClaudeCodePluginRepo {
    pool: PgPool,
}

impl PgClaudeCodePluginRepo {
    pub fn new(pools: &PgPools) -> PgClaudeCodePluginRepo {
        PgClaudeCodePluginRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> ClaudeCodePluginRepoError {
    ClaudeCodePluginRepoError::Db(error.to_string())
}

struct PluginDbRow {
    id: Uuid,
    owner_org: Option<Uuid>,
    name: String,
    plugin_version: Option<String>,
    description: Option<String>,
    manifest: serde_json::Value,
    enabled: bool,
    created_us: i64,
    updated_us: i64,
    version: i64,
}

impl PluginDbRow {
    fn into_plugin(self) -> Result<ClaudeCodePlugin, ClaudeCodePluginRepoError> {
        Ok(ClaudeCodePlugin {
            id: ClaudeCodePluginId::new(from_uuid(self.id)),
            owner_org: self.owner_org.map(|org| OrgId::new(from_uuid(org))),
            name: self.name,
            plugin_version: self.plugin_version,
            description: self.description,
            manifest: self.manifest,
            enabled: self.enabled,
            created_at: ts_from_micros(self.created_us).map_err(db)?,
            updated_at: ts_from_micros(self.updated_us).map_err(db)?,
            version: u64::try_from(self.version).map_err(db)?,
        })
    }
}

async fn audit(
    tx: &mut sqlx::PgConnection,
    entry: &AuditEntry,
    action: &str,
    plugin: (ClaudeCodePluginId, Option<OrgId>),
) -> Result<(), ClaudeCodePluginRepoError> {
    let what = Audited {
        action,
        target_kind: "claude_code_plugin",
        target_id: plugin.0.to_string(),
        org: plugin.1,
        team: None,
    };
    write_audit_details(tx, entry, what, &json!({}))
        .await
        .map_err(db)
}

impl ClaudeCodePluginRepo for PgClaudeCodePluginRepo {
    async fn create(
        &self,
        entry: &AuditEntry,
        id: ClaudeCodePluginId,
        owner_org: Option<OrgId>,
        name: &str,
        spec: &ClaudeCodePluginSpec,
    ) -> Result<ClaudeCodePlugin, ClaudeCodePluginRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let row = sqlx::query_as!(
            PluginDbRow,
            r#"INSERT INTO claude_code_plugins (id, owner_org, name, plugin_version, description,
                                                manifest, enabled)
               VALUES ($1, $2, $3, $4, $5, $6, $7)
               RETURNING id, owner_org, name, plugin_version, description, manifest, enabled,
                         (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                         (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                         version"#,
            to_uuid(id.ulid()),
            owner_org.map(|org| to_uuid(org.ulid())),
            name,
            spec.plugin_version,
            spec.description,
            spec.manifest,
            spec.enabled
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(|error| {
            let duplicate = error
                .as_database_error()
                .is_some_and(|d| d.constraint() == Some(NAME_INDEX));
            if duplicate {
                ClaudeCodePluginRepoError::DuplicateName
            } else {
                db(error)
            }
        })?;
        audit(&mut tx, entry, "claude_code_plugin.create", (id, owner_org)).await?;
        tx.commit().await.map_err(db)?;
        row.into_plugin()
    }

    async fn get(
        &self,
        id: ClaudeCodePluginId,
    ) -> Result<Option<ClaudeCodePlugin>, ClaudeCodePluginRepoError> {
        let row = sqlx::query_as!(
            PluginDbRow,
            r#"SELECT id, owner_org, name, plugin_version, description, manifest, enabled,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version
                 FROM claude_code_plugins WHERE id = $1 AND deleted_at IS NULL"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(PluginDbRow::into_plugin).transpose()
    }

    async fn list_in(
        &self,
        reach: &AdminReach,
    ) -> Result<Vec<ClaudeCodePlugin>, ClaudeCodePluginRepoError> {
        let (all, orgs): (bool, Vec<Uuid>) = match reach {
            AdminReach::All => (true, Vec::new()),
            AdminReach::Orgs(orgs) => (false, orgs.iter().map(|org| to_uuid(org.ulid())).collect()),
        };
        let rows = sqlx::query_as!(
            PluginDbRow,
            r#"SELECT id, owner_org, name, plugin_version, description, manifest, enabled,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version
                 FROM claude_code_plugins
                WHERE deleted_at IS NULL AND ($1::bool OR owner_org = ANY($2::uuid[]))
                ORDER BY id"#,
            all,
            &orgs
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(PluginDbRow::into_plugin).collect()
    }

    async fn replace(
        &self,
        entry: &AuditEntry,
        id: ClaudeCodePluginId,
        expected: u64,
        spec: &ClaudeCodePluginSpec,
    ) -> Result<ClaudeCodePlugin, ClaudeCodePluginRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let row = sqlx::query_as!(
            PluginDbRow,
            r#"UPDATE claude_code_plugins
                  SET plugin_version = $3, description = $4, manifest = $5, enabled = $6,
                      updated_at = now(), version = version + 1
                WHERE id = $1 AND version = $2 AND deleted_at IS NULL
            RETURNING id, owner_org, name, plugin_version, description, manifest, enabled,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version"#,
            to_uuid(id.ulid()),
            i64::try_from(expected).map_err(db)?,
            spec.plugin_version,
            spec.description,
            spec.manifest,
            spec.enabled
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let Some(row) = row else {
            return Err(self.missing_or_stale(id).await);
        };
        let owner = row.owner_org.map(|org| OrgId::new(from_uuid(org)));
        audit(&mut tx, entry, "claude_code_plugin.update", (id, owner)).await?;
        tx.commit().await.map_err(db)?;
        row.into_plugin()
    }

    async fn set_enabled(
        &self,
        entry: &AuditEntry,
        id: ClaudeCodePluginId,
        expected: u64,
        enabled: bool,
    ) -> Result<ClaudeCodePlugin, ClaudeCodePluginRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let row = sqlx::query_as!(
            PluginDbRow,
            r#"UPDATE claude_code_plugins
                  SET enabled = $3, updated_at = now(), version = version + 1
                WHERE id = $1 AND version = $2 AND deleted_at IS NULL
            RETURNING id, owner_org, name, plugin_version, description, manifest, enabled,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version"#,
            to_uuid(id.ulid()),
            i64::try_from(expected).map_err(db)?,
            enabled
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let Some(row) = row else {
            return Err(self.missing_or_stale(id).await);
        };
        let owner = row.owner_org.map(|org| OrgId::new(from_uuid(org)));
        let action = if enabled {
            "claude_code_plugin.enable"
        } else {
            "claude_code_plugin.disable"
        };
        audit(&mut tx, entry, action, (id, owner)).await?;
        tx.commit().await.map_err(db)?;
        row.into_plugin()
    }

    async fn delete(
        &self,
        entry: &AuditEntry,
        id: ClaudeCodePluginId,
    ) -> Result<(), ClaudeCodePluginRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let gone = sqlx::query!(
            "UPDATE claude_code_plugins SET deleted_at = now(), updated_at = now(),
                    version = version + 1
              WHERE id = $1 AND deleted_at IS NULL RETURNING owner_org",
            to_uuid(id.ulid())
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(ClaudeCodePluginRepoError::NotFound)?;
        let owner = gone.owner_org.map(|org| OrgId::new(from_uuid(org)));
        audit(&mut tx, entry, "claude_code_plugin.delete", (id, owner)).await?;
        tx.commit().await.map_err(db)
    }

    async fn enabled_global(&self) -> Result<Vec<ClaudeCodePlugin>, ClaudeCodePluginRepoError> {
        let rows = sqlx::query_as!(
            PluginDbRow,
            r#"SELECT id, owner_org, name, plugin_version, description, manifest, enabled,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version
                 FROM claude_code_plugins
                WHERE deleted_at IS NULL AND owner_org IS NULL AND enabled
                ORDER BY name"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(PluginDbRow::into_plugin).collect()
    }
}

impl PgClaudeCodePluginRepo {
    /// Why an update touched no row: the plugin is gone, or it changed since it was read.
    async fn missing_or_stale(&self, id: ClaudeCodePluginId) -> ClaudeCodePluginRepoError {
        match ClaudeCodePluginRepo::get(self, id).await {
            Ok(Some(_)) => ClaudeCodePluginRepoError::VersionConflict,
            Ok(None) => ClaudeCodePluginRepoError::NotFound,
            Err(error) => error,
        }
    }
}

impl MarketplaceRepo for PgClaudeCodePluginRepo {
    async fn candidates(
        &self,
        reader: &MarketplaceReader,
    ) -> Result<Vec<ClaudeCodePlugin>, ClaudeCodePluginRepoError> {
        let rows = sqlx::query_as!(
            PluginDbRow,
            r#"SELECT p.id, p.owner_org, p.name, p.plugin_version, p.description, p.manifest,
                      p.enabled,
                      (extract(epoch from p.created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from p.updated_at) * 1000000)::bigint AS "updated_us!",
                      p.version
                 FROM claude_code_plugins p
                WHERE p.deleted_at IS NULL
                  AND (p.owner_org IS NULL OR p.owner_org = $1)
                  AND (p.enabled
                       OR EXISTS (SELECT 1 FROM grants g
                                   WHERE g.claude_code_plugin_id = p.id
                                     AND (g.org_id = $1 OR g.team_id = $2 OR g.project_id = $3))
                       OR EXISTS (SELECT 1 FROM grants g
                                    JOIN access_groups ag ON ag.id = g.access_group_id
                                    JOIN access_group_members m ON m.access_group_id = ag.id
                                   WHERE m.claude_code_plugin_id = p.id
                                     AND (ag.owner_org IS NULL OR ag.owner_org = $1)
                                     AND (g.org_id = $1 OR g.team_id = $2 OR g.project_id = $3)))
                ORDER BY p.name, p.id"#,
            to_uuid(reader.org.ulid()),
            to_uuid(reader.team.ulid()),
            reader.project.map(|project| to_uuid(project.ulid()))
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(PluginDbRow::into_plugin).collect()
    }

    async fn allowed_lists(
        &self,
        reader: &MarketplaceReader,
    ) -> Result<Option<AllowedPluginLists>, ClaudeCodePluginRepoError> {
        let row = sqlx::query!(
            r#"SELECT COALESCE(k.allowed_plugins, '{}'::text[]) AS "key_list!",
                      COALESCE(pr.allowed_plugins, '{}'::text[]) AS "project_list!",
                      t.allowed_plugins AS "team_list!"
                 FROM teams t
                 LEFT JOIN api_keys k ON k.id = $3 AND k.team_id = t.id AND k.org_id = t.org_id
                 LEFT JOIN projects pr ON pr.id = $4 AND pr.team_id = t.id
                WHERE t.id = $1 AND t.org_id = $2 AND t.deleted_at IS NULL
                  AND ($3::uuid IS NULL OR k.id IS NOT NULL)
                  AND ($4::uuid IS NULL OR pr.id IS NOT NULL)"#,
            to_uuid(reader.team.ulid()),
            to_uuid(reader.org.ulid()),
            reader.key.map(|key| to_uuid(key.ulid())),
            reader.project.map(|project| to_uuid(project.ulid()))
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        Ok(row.map(|row| AllowedPluginLists {
            key: row.key_list,
            project: row.project_list,
            team: row.team_list,
        }))
    }
}
