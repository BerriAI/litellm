//! The `mcp_settings` documents: one for the platform and at most one per organization.

use litellm_domain::ids::OrgId;
use litellm_ports::config::ConfigScope;
use litellm_ports::mcp::{McpSettingsRepo, McpSettingsRepoError, StoredMcpSettings};
use litellm_ports::tenancy::AuditEntry;
use serde_json::{Value, json};
use sqlx::{PgConnection, PgPool};
use ulid::Ulid;
use uuid::Uuid;

use crate::ids::to_uuid;
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, write_audit_details};

#[derive(Debug, Clone)]
pub struct PgMcpSettingsRepo {
    pool: PgPool,
}

impl PgMcpSettingsRepo {
    pub fn new(pools: &PgPools) -> PgMcpSettingsRepo {
        PgMcpSettingsRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> McpSettingsRepoError {
    McpSettingsRepoError::Db(error.to_string())
}

fn org_uuid(owner: Option<OrgId>) -> Option<Uuid> {
    owner.map(|org| to_uuid(org.ulid()))
}

fn stored(value: Value, version: i64) -> Result<StoredMcpSettings, McpSettingsRepoError> {
    Ok(StoredMcpSettings {
        value,
        version: u64::try_from(version).map_err(db)?,
    })
}

async fn fetch(
    conn: &mut PgConnection,
    owner: Option<OrgId>,
    lock: bool,
) -> Result<Option<StoredMcpSettings>, McpSettingsRepoError> {
    let row = if lock {
        sqlx::query!(
            r#"SELECT value AS "value!", version AS "version!"
                 FROM mcp_settings WHERE owner_org IS NOT DISTINCT FROM $1 FOR UPDATE"#,
            org_uuid(owner)
        )
        .fetch_optional(&mut *conn)
        .await
        .map(|r| r.map(|r| (r.value, r.version)))
    } else {
        sqlx::query!(
            r#"SELECT value AS "value!", version AS "version!"
                 FROM mcp_settings WHERE owner_org IS NOT DISTINCT FROM $1"#,
            org_uuid(owner)
        )
        .fetch_optional(&mut *conn)
        .await
        .map(|r| r.map(|r| (r.value, r.version)))
    }
    .map_err(db)?;
    row.map(|(value, version)| stored(value, version))
        .transpose()
}

impl McpSettingsRepo for PgMcpSettingsRepo {
    async fn get(
        &self,
        owner: Option<OrgId>,
    ) -> Result<Option<StoredMcpSettings>, McpSettingsRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch(&mut conn, owner, false).await
    }

    async fn put(
        &self,
        audit: &AuditEntry,
        owner: Option<OrgId>,
        value: &Value,
        expected: Option<u64>,
    ) -> Result<StoredMcpSettings, McpSettingsRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let current = fetch(&mut tx, owner, true).await?;
        let version = match (current, expected) {
            (None, None) => {
                sqlx::query!(
                    "INSERT INTO mcp_settings (id, owner_org, value) VALUES ($1, $2, $3)",
                    to_uuid(Ulid::new()),
                    org_uuid(owner),
                    value
                )
                .execute(&mut *tx)
                .await
                .map_err(|error| {
                    match error
                        .as_database_error()
                        .and_then(|d| d.code().map(|c| c.into_owned()))
                        .as_deref()
                    {
                        Some("23503") => McpSettingsRepoError::UnknownOrg,
                        _ => db(error),
                    }
                })?;
                1
            }
            (Some(found), Some(expected)) if found.version == expected => {
                sqlx::query!(
                    "UPDATE mcp_settings SET value = $2, version = version + 1, updated_at = now()
                      WHERE owner_org IS NOT DISTINCT FROM $1",
                    org_uuid(owner),
                    value
                )
                .execute(&mut *tx)
                .await
                .map_err(db)?;
                i64::try_from(found.version).map_err(db)? + 1
            }
            _ => return Err(McpSettingsRepoError::VersionConflict),
        };
        let scope = owner.map_or(ConfigScope::Global, ConfigScope::Org);
        bump(&mut tx, &scope).await.map_err(db)?;
        write_audit_details(
            &mut tx,
            audit,
            Audited {
                action: "mcp_settings.put",
                target_kind: "mcp_settings",
                target_id: owner.map_or_else(|| "global".to_owned(), |org| org.to_string()),
                org: owner,
                team: None,
            },
            &json!({"version": version}),
        )
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        stored(value.clone(), version)
    }
}
