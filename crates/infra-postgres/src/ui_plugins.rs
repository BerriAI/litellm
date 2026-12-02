//! The registry of UI plugins (design §8.23.21) through the admin pool. Only gateway-wide plugins
//! exist: every read and write names `owner_org IS NULL`, so a row of an organization (which the
//! feature never writes) is invisible. Deleting is soft and frees the name. Every write records
//! its audit row in its transaction; the audit details name the plugin and its flags, never the
//! credential's value.

use litellm_domain::ids::{CredentialId, OrgId, UiPluginId};
use litellm_ports::tenancy::AuditEntry;
use litellm_ports::ui_plugins::{UiPluginDraft, UiPluginRepo, UiPluginRow, UiPluginStoreError};
use sqlx::{PgConnection, PgPool};
use url::Url;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

#[derive(Debug, Clone)]
pub struct PgUiPluginRepo {
    pool: PgPool,
}

impl PgUiPluginRepo {
    pub fn new(pools: &PgPools) -> PgUiPluginRepo {
        PgUiPluginRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(e: impl std::fmt::Display) -> UiPluginStoreError {
    UiPluginStoreError::Db(e.to_string())
}

fn corrupt(column: &str) -> UiPluginStoreError {
    UiPluginStoreError::Db(format!("stored column {column} is out of range"))
}

fn write_error(e: sqlx::Error) -> UiPluginStoreError {
    match e.as_database_error().and_then(|d| d.code()).as_deref() {
        Some("23505") => UiPluginStoreError::NameTaken,
        Some("23514" | "23503") => UiPluginStoreError::Invalid,
        _ => db(e),
    }
}

struct Raw {
    id: Uuid,
    name: String,
    display_name: Option<String>,
    url: String,
    credential_id: Option<Uuid>,
    enabled: bool,
    version: i64,
}

impl Raw {
    fn into_row(self) -> Result<UiPluginRow, UiPluginStoreError> {
        Ok(UiPluginRow {
            id: UiPluginId::new(from_uuid(self.id)),
            version: u64::try_from(self.version).map_err(|_| corrupt("version"))?,
            draft: UiPluginDraft {
                name: self.name,
                display_name: self.display_name,
                url: Url::parse(&self.url).map_err(|_| corrupt("url"))?,
                credential: self.credential_id.map(|c| CredentialId::new(from_uuid(c))),
                enabled: self.enabled,
            },
        })
    }
}

async fn audit(
    conn: &mut PgConnection,
    entry: &AuditEntry,
    action: &'static str,
    id: UiPluginId,
    details: serde_json::Value,
) -> Result<(), UiPluginStoreError> {
    write_audit_details(
        conn,
        entry,
        Audited {
            action,
            target_kind: "ui_plugin",
            target_id: id.to_string(),
            org: None,
            team: None,
        },
        &details,
    )
    .await
    .map_err(db)
}

fn details(d: &UiPluginDraft) -> serde_json::Value {
    serde_json::json!({
        "name": d.name,
        "enabled": d.enabled,
        "has_credential": d.credential.is_some(),
    })
}

impl UiPluginRepo for PgUiPluginRepo {
    async fn get(&self, id: UiPluginId) -> Result<UiPluginRow, UiPluginStoreError> {
        let r = sqlx::query!(
            "SELECT id, name, display_name, url, credential_id, enabled, version
             FROM ui_plugins
             WHERE id = $1 AND owner_org IS NULL AND deleted_at IS NULL",
            to_uuid(id.ulid()),
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?
        .ok_or(UiPluginStoreError::NotFound)?;
        Raw {
            id: r.id,
            name: r.name,
            display_name: r.display_name,
            url: r.url,
            credential_id: r.credential_id,
            enabled: r.enabled,
            version: r.version,
        }
        .into_row()
    }

    async fn by_name(&self, name: &str) -> Result<Option<UiPluginRow>, UiPluginStoreError> {
        let r = sqlx::query!(
            "SELECT id, name, display_name, url, credential_id, enabled, version
             FROM ui_plugins
             WHERE name = $1 AND owner_org IS NULL AND deleted_at IS NULL",
            name,
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        r.map(|r| {
            Raw {
                id: r.id,
                name: r.name,
                display_name: r.display_name,
                url: r.url,
                credential_id: r.credential_id,
                enabled: r.enabled,
                version: r.version,
            }
            .into_row()
        })
        .transpose()
    }

    async fn list(
        &self,
        after: Option<UiPluginId>,
        limit: u32,
    ) -> Result<Vec<UiPluginRow>, UiPluginStoreError> {
        let raw = sqlx::query!(
            "SELECT id, name, display_name, url, credential_id, enabled, version
             FROM ui_plugins
             WHERE owner_org IS NULL AND deleted_at IS NULL
               AND ($1::uuid IS NULL OR id > $1)
             ORDER BY id
             LIMIT $2",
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
                    name: r.name,
                    display_name: r.display_name,
                    url: r.url,
                    credential_id: r.credential_id,
                    enabled: r.enabled,
                    version: r.version,
                }
                .into_row()
            })
            .collect()
    }

    async fn create(
        &self,
        entry: &AuditEntry,
        id: UiPluginId,
        d: &UiPluginDraft,
    ) -> Result<UiPluginRow, UiPluginStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let version = sqlx::query_scalar!(
            r#"INSERT INTO ui_plugins (id, owner_org, name, display_name, url, credential_id, enabled)
               VALUES ($1, NULL, $2, $3, $4, $5, $6)
               RETURNING version AS "version!""#,
            to_uuid(id.ulid()),
            d.name,
            d.display_name,
            d.url.as_str(),
            d.credential.map(|c| to_uuid(c.ulid())),
            d.enabled,
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(write_error)?;
        audit(&mut tx, entry, "ui_plugin.create", id, details(d)).await?;
        tx.commit().await.map_err(db)?;
        Ok(UiPluginRow {
            id,
            version: u64::try_from(version).map_err(|_| corrupt("version"))?,
            draft: d.clone(),
        })
    }

    async fn update(
        &self,
        entry: &AuditEntry,
        id: UiPluginId,
        expected_version: u64,
        d: &UiPluginDraft,
    ) -> Result<UiPluginRow, UiPluginStoreError> {
        let expected = i64::try_from(expected_version).map_err(|_| corrupt("version"))?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let updated = sqlx::query_scalar!(
            r#"UPDATE ui_plugins
               SET name = $3, display_name = $4, url = $5, credential_id = $6, enabled = $7,
                   version = version + 1, updated_at = now()
               WHERE id = $1 AND version = $2 AND owner_org IS NULL AND deleted_at IS NULL
               RETURNING version AS "version!""#,
            to_uuid(id.ulid()),
            expected,
            d.name,
            d.display_name,
            d.url.as_str(),
            d.credential.map(|c| to_uuid(c.ulid())),
            d.enabled,
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_error)?;
        let Some(version) = updated else {
            let present = sqlx::query_scalar!(
                "SELECT version FROM ui_plugins
                 WHERE id = $1 AND owner_org IS NULL AND deleted_at IS NULL",
                to_uuid(id.ulid()),
            )
            .fetch_optional(&mut *tx)
            .await
            .map_err(db)?;
            return Err(match present {
                Some(_) => UiPluginStoreError::Conflict,
                None => UiPluginStoreError::NotFound,
            });
        };
        audit(&mut tx, entry, "ui_plugin.update", id, details(d)).await?;
        tx.commit().await.map_err(db)?;
        Ok(UiPluginRow {
            id,
            version: u64::try_from(version).map_err(|_| corrupt("version"))?,
            draft: d.clone(),
        })
    }

    async fn delete(
        &self,
        entry: &AuditEntry,
        id: UiPluginId,
        expected_version: u64,
    ) -> Result<(), UiPluginStoreError> {
        let expected = i64::try_from(expected_version).map_err(|_| corrupt("version"))?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let deleted = sqlx::query!(
            "UPDATE ui_plugins SET deleted_at = now(), updated_at = now(), version = version + 1
             WHERE id = $1 AND version = $2 AND owner_org IS NULL AND deleted_at IS NULL
             RETURNING name, enabled",
            to_uuid(id.ulid()),
            expected,
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_error)?;
        let Some(deleted) = deleted else {
            let present = sqlx::query_scalar!(
                "SELECT version FROM ui_plugins
                 WHERE id = $1 AND owner_org IS NULL AND deleted_at IS NULL",
                to_uuid(id.ulid()),
            )
            .fetch_optional(&mut *tx)
            .await
            .map_err(db)?;
            return Err(match present {
                Some(_) => UiPluginStoreError::Conflict,
                None => UiPluginStoreError::NotFound,
            });
        };
        audit(
            &mut tx,
            entry,
            "ui_plugin.delete",
            id,
            serde_json::json!({"name": deleted.name, "enabled": deleted.enabled}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn audit_failure(
        &self,
        entry: &AuditEntry,
        id: UiPluginId,
        reason: &'static str,
    ) -> Result<(), UiPluginStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        audit(
            &mut tx,
            entry,
            "ui_plugin.proxy_failed",
            id,
            serde_json::json!({"reason": reason}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn credential_owner(
        &self,
        id: CredentialId,
    ) -> Result<Option<Option<OrgId>>, UiPluginStoreError> {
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
