//! Management reads and writes of plugin instances (design §8.6, §8.11.4): every write records
//! its audit row and bumps the owner scope's configuration revision in the same transaction. The
//! audit details name the kind and the order, never the parameters.

use litellm_domain::ids::{CredentialId, OrgId, PluginId};
use litellm_ports::config::ConfigScope;
use litellm_ports::plugin::{
    PluginAdminRepo, PluginDraft, PluginRow, PluginStoreError, PluginVisibility,
};
use litellm_ports::tenancy::AuditEntry;
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, write_audit_details};

/// Plugin instances through the admin pool.
#[derive(Debug, Clone)]
pub struct PgPluginAdminRepo {
    pool: PgPool,
}

impl PgPluginAdminRepo {
    pub fn new(pools: &PgPools) -> PgPluginAdminRepo {
        PgPluginAdminRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(e: impl std::fmt::Display) -> PluginStoreError {
    PluginStoreError::Db(e.to_string())
}

fn corrupt(column: &str) -> PluginStoreError {
    PluginStoreError::Db(format!("stored column {column} is out of range"))
}

fn write_error(e: sqlx::Error) -> PluginStoreError {
    match e.as_database_error().and_then(|d| d.code()).as_deref() {
        Some("23514" | "23503") => PluginStoreError::Invalid,
        _ => db(e),
    }
}

struct Raw {
    id: Uuid,
    owner_org: Option<Uuid>,
    kind: String,
    enabled: bool,
    position: i32,
    params: serde_json::Value,
    credential_id: Option<Uuid>,
    version: i64,
}

impl Raw {
    fn into_row(self) -> Result<PluginRow, PluginStoreError> {
        Ok(PluginRow {
            id: PluginId::new(from_uuid(self.id)),
            version: u64::try_from(self.version).map_err(|_| corrupt("version"))?,
            draft: PluginDraft {
                owner_org: self.owner_org.map(|o| OrgId::new(from_uuid(o))),
                kind: self.kind,
                enabled: self.enabled,
                position: u32::try_from(self.position).map_err(|_| corrupt("position"))?,
                params: self.params,
                credential: self.credential_id.map(|c| CredentialId::new(from_uuid(c))),
            },
        })
    }
}

fn scope_of(org: Option<OrgId>) -> ConfigScope {
    org.map_or(ConfigScope::Global, ConfigScope::Org)
}

async fn audit_and_bump(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    action: &'static str,
    id: PluginId,
    draft_org: Option<OrgId>,
    details: serde_json::Value,
) -> Result<(), PluginStoreError> {
    write_audit_details(
        conn,
        audit,
        Audited {
            action,
            target_kind: "plugin",
            target_id: id.to_string(),
            org: draft_org,
            team: None,
        },
        &details,
    )
    .await
    .map_err(db)?;
    bump(conn, &scope_of(draft_org)).await.map_err(db)?;
    Ok(())
}

impl PluginAdminRepo for PgPluginAdminRepo {
    async fn get(&self, id: PluginId) -> Result<PluginRow, PluginStoreError> {
        let r = sqlx::query!(
            "SELECT id, owner_org, kind, enabled, position, params, credential_id, version
             FROM plugins WHERE id = $1",
            to_uuid(id.ulid()),
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?
        .ok_or(PluginStoreError::NotFound)?;
        Raw {
            id: r.id,
            owner_org: r.owner_org,
            kind: r.kind,
            enabled: r.enabled,
            position: r.position,
            params: r.params,
            credential_id: r.credential_id,
            version: r.version,
        }
        .into_row()
    }

    async fn list(
        &self,
        visible: &PluginVisibility,
        after: Option<PluginId>,
        limit: u32,
    ) -> Result<Vec<PluginRow>, PluginStoreError> {
        let (all, orgs): (bool, Vec<Uuid>) = match visible {
            PluginVisibility::All => (true, Vec::new()),
            PluginVisibility::Orgs(orgs) => {
                (false, orgs.iter().map(|o| to_uuid(o.ulid())).collect())
            }
        };
        let raw = sqlx::query!(
            r#"SELECT id, owner_org, kind, enabled, position, params, credential_id, version
               FROM plugins
               WHERE ($1::boolean OR owner_org = ANY($2::uuid[]))
                 AND ($3::uuid IS NULL OR id > $3)
               ORDER BY id
               LIMIT $4"#,
            all,
            &orgs,
            after.map(|a| to_uuid(a.ulid())),
            i64::from(limit),
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        raw.into_iter()
            .map(|r| {
                Raw {
                    id: r.id,
                    owner_org: r.owner_org,
                    kind: r.kind,
                    enabled: r.enabled,
                    position: r.position,
                    params: r.params,
                    credential_id: r.credential_id,
                    version: r.version,
                }
                .into_row()
            })
            .collect()
    }

    async fn create(
        &self,
        audit: &AuditEntry,
        id: PluginId,
        d: &PluginDraft,
    ) -> Result<PluginRow, PluginStoreError> {
        let position = i32::try_from(d.position).map_err(|_| PluginStoreError::Invalid)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let version = sqlx::query_scalar!(
            r#"INSERT INTO plugins (id, owner_org, kind, enabled, position, params, credential_id)
               VALUES ($1, $2, $3, $4, $5, $6, $7)
               RETURNING version AS "version!""#,
            to_uuid(id.ulid()),
            d.owner_org.map(|o| to_uuid(o.ulid())),
            d.kind,
            d.enabled,
            position,
            d.params,
            d.credential.map(|c| to_uuid(c.ulid())),
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(write_error)?;
        audit_and_bump(
            &mut tx,
            audit,
            "plugin.create",
            id,
            d.owner_org,
            serde_json::json!({"kind": d.kind, "position": d.position, "enabled": d.enabled}),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(PluginRow {
            id,
            version: u64::try_from(version).map_err(|_| corrupt("version"))?,
            draft: d.clone(),
        })
    }

    async fn update(
        &self,
        audit: &AuditEntry,
        id: PluginId,
        expected_version: u64,
        d: &PluginDraft,
    ) -> Result<PluginRow, PluginStoreError> {
        let position = i32::try_from(d.position).map_err(|_| PluginStoreError::Invalid)?;
        let expected = i64::try_from(expected_version).map_err(|_| corrupt("version"))?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let updated = sqlx::query_scalar!(
            r#"UPDATE plugins
               SET kind = $3, enabled = $4, position = $5, params = $6, credential_id = $7,
                   version = version + 1, updated_at = now()
               WHERE id = $1 AND version = $2 AND owner_org IS NOT DISTINCT FROM $8
               RETURNING version AS "version!""#,
            to_uuid(id.ulid()),
            expected,
            d.kind,
            d.enabled,
            position,
            d.params,
            d.credential.map(|c| to_uuid(c.ulid())),
            d.owner_org.map(|o| to_uuid(o.ulid())),
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_error)?;
        let Some(version) = updated else {
            let present = sqlx::query_scalar!(
                "SELECT version FROM plugins WHERE id = $1 AND owner_org IS NOT DISTINCT FROM $2",
                to_uuid(id.ulid()),
                d.owner_org.map(|o| to_uuid(o.ulid())),
            )
            .fetch_optional(&mut *tx)
            .await
            .map_err(db)?;
            return Err(match present {
                Some(_) => PluginStoreError::Conflict,
                None => PluginStoreError::NotFound,
            });
        };
        audit_and_bump(
            &mut tx,
            audit,
            "plugin.update",
            id,
            d.owner_org,
            serde_json::json!({"kind": d.kind, "position": d.position, "enabled": d.enabled}),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(PluginRow {
            id,
            version: u64::try_from(version).map_err(|_| corrupt("version"))?,
            draft: d.clone(),
        })
    }

    async fn delete(
        &self,
        audit: &AuditEntry,
        id: PluginId,
        expected_version: u64,
    ) -> Result<(), PluginStoreError> {
        let expected = i64::try_from(expected_version).map_err(|_| corrupt("version"))?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let deleted = sqlx::query!(
            "DELETE FROM plugins WHERE id = $1 AND version = $2 RETURNING owner_org, kind",
            to_uuid(id.ulid()),
            expected,
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_error)?;
        let Some(deleted) = deleted else {
            let present = sqlx::query_scalar!(
                "SELECT version FROM plugins WHERE id = $1",
                to_uuid(id.ulid())
            )
            .fetch_optional(&mut *tx)
            .await
            .map_err(db)?;
            return Err(match present {
                Some(_) => PluginStoreError::Conflict,
                None => PluginStoreError::NotFound,
            });
        };
        sqlx::query!(
            "DELETE FROM plugin_consents WHERE target_kind = 'plugin' AND target_id = $1",
            to_uuid(id.ulid()),
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        audit_and_bump(
            &mut tx,
            audit,
            "plugin.delete",
            id,
            deleted.owner_org.map(|o| OrgId::new(from_uuid(o))),
            serde_json::json!({"kind": deleted.kind}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn credential_owner(
        &self,
        id: CredentialId,
    ) -> Result<Option<Option<OrgId>>, PluginStoreError> {
        let row = sqlx::query!(
            "SELECT owner_org FROM credentials WHERE id = $1",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        Ok(row.map(|r| r.owner_org.map(|o| OrgId::new(from_uuid(o)))))
    }
}
