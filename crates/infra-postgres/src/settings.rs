//! Typed settings rows and branding images (design §8.11.9; plan P10 Task 33, D18).

use litellm_domain::admin::settings::OrgBounds;
use litellm_domain::ids::{OrgId, TeamId};
use litellm_ports::config::ConfigScope;
use litellm_ports::settings::{AssetKind, SettingsRepo, StoredAsset, StoredSetting};
use litellm_ports::tenancy::{AuditEntry, TenancyError};
use sqlx::PgPool;

use crate::ids::to_uuid;
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, persistence, record, stored_policy};

/// Settings and assets through the admin pool.
#[derive(Debug, Clone)]
pub struct PgSettingsRepo {
    pool: PgPool,
}

impl PgSettingsRepo {
    pub fn new(pools: &PgPools) -> PgSettingsRepo {
        PgSettingsRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn check_error(e: sqlx::Error) -> TenancyError {
    match e.as_database_error().and_then(|d| d.code()).as_deref() {
        Some("23514") => TenancyError::Validation("the value violates a constraint".to_owned()),
        Some("23503") => TenancyError::NotFound,
        Some("23505") => TenancyError::Conflict("the row already exists".to_owned()),
        _ => persistence(e),
    }
}

/// The row of `(namespace, org, team)`, if any.
pub(crate) async fn read_setting(
    pool: &PgPool,
    namespace: &str,
    org: Option<OrgId>,
    team: Option<TeamId>,
) -> Result<Option<StoredSetting>, TenancyError> {
    let row = sqlx::query!(
        r#"SELECT value, version FROM settings
            WHERE namespace = $1 AND owner_org IS NOT DISTINCT FROM $2
              AND owner_team IS NOT DISTINCT FROM $3"#,
        namespace,
        org.map(|o| to_uuid(o.ulid())),
        team.map(|t| to_uuid(t.ulid()))
    )
    .fetch_optional(pool)
    .await
    .map_err(persistence)?;
    row.map(|r| {
        Ok(StoredSetting {
            value: r.value,
            version: u64::try_from(r.version).map_err(persistence)?,
        })
    })
    .transpose()
}

/// The ceilings of a live organization: its limit policy and model allowlist.
pub(crate) async fn read_org_bounds(pool: &PgPool, org: OrgId) -> Result<OrgBounds, TenancyError> {
    let row = sqlx::query!(
        "SELECT limit_policy, allowed_models FROM organizations
          WHERE id = $1 AND deleted_at IS NULL",
        to_uuid(org.ulid())
    )
    .fetch_optional(pool)
    .await
    .map_err(persistence)?
    .ok_or(TenancyError::NotFound)?;
    Ok(OrgBounds {
        limit_policy: stored_policy(row.limit_policy)?,
        allowed_models: row.allowed_models,
    })
}

impl SettingsRepo for PgSettingsRepo {
    async fn team_org(&self, team: TeamId) -> Result<Option<OrgId>, TenancyError> {
        let org = sqlx::query_scalar!(
            "SELECT org_id FROM teams WHERE id = $1 AND deleted_at IS NULL",
            to_uuid(team.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(org.map(|o| OrgId::new(crate::ids::from_uuid(o))))
    }

    async fn get(
        &self,
        namespace: &str,
        org: Option<OrgId>,
        team: Option<TeamId>,
    ) -> Result<Option<StoredSetting>, TenancyError> {
        read_setting(&self.pool, namespace, org, team).await
    }

    async fn org_bounds(&self, org: OrgId) -> Result<OrgBounds, TenancyError> {
        read_org_bounds(&self.pool, org).await
    }

    async fn put(
        &self,
        audit: &AuditEntry,
        namespace: &str,
        org: Option<OrgId>,
        team: Option<TeamId>,
        value: &serde_json::Value,
        expected_version: Option<u64>,
        affects_requests: bool,
    ) -> Result<u64, TenancyError> {
        let (org_raw, team_raw) = (
            org.map(|o| to_uuid(o.ulid())),
            team.map(|t| to_uuid(t.ulid())),
        );
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        let version = match expected_version {
            None => sqlx::query_scalar!(
                r#"INSERT INTO settings (namespace, owner_org, owner_team, value)
                   VALUES ($1, $2, $3, $4) RETURNING version AS "version!""#,
                namespace,
                org_raw,
                team_raw,
                value
            )
            .fetch_one(&mut *tx)
            .await
            .map_err(check_error)?,
            Some(expected) => {
                let expected = i64::try_from(expected)
                    .map_err(|_| TenancyError::Validation("version is out of range".to_owned()))?;
                sqlx::query_scalar!(
                    r#"UPDATE settings SET value = $5, version = version + 1, updated_at = now()
                        WHERE namespace = $1 AND owner_org IS NOT DISTINCT FROM $2
                          AND owner_team IS NOT DISTINCT FROM $3 AND version = $4
                    RETURNING version AS "version!""#,
                    namespace,
                    org_raw,
                    team_raw,
                    expected,
                    value
                )
                .fetch_optional(&mut *tx)
                .await
                .map_err(check_error)?
                .ok_or_else(|| {
                    TenancyError::Conflict("the setting is not at that version".to_owned())
                })?
            }
        };
        record(
            &mut tx,
            audit,
            Audited {
                action: "settings.update",
                target_kind: "settings",
                target_id: namespace.to_owned(),
                org,
                team,
            },
        )
        .await?;
        if affects_requests {
            let scope = org.map_or(ConfigScope::Global, ConfigScope::Org);
            bump(&mut tx, &scope).await.map_err(persistence)?;
        }
        tx.commit().await.map_err(persistence)?;
        u64::try_from(version).map_err(persistence)
    }

    async fn asset(&self, kind: AssetKind) -> Result<Option<StoredAsset>, TenancyError> {
        let row = sqlx::query!(
            "SELECT content_type, bytes, etag FROM ui_assets WHERE kind = $1",
            kind.name()
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(persistence)?;
        Ok(row.map(|r| StoredAsset {
            content_type: r.content_type,
            bytes: r.bytes,
            etag: r.etag,
        }))
    }

    async fn put_asset(
        &self,
        audit: &AuditEntry,
        kind: AssetKind,
        asset: &StoredAsset,
    ) -> Result<(), TenancyError> {
        let mut tx = self.pool.begin().await.map_err(persistence)?;
        sqlx::query!(
            "INSERT INTO ui_assets (kind, content_type, bytes, etag, updated_by)
             VALUES ($1, $2, $3, $4, $5)
             ON CONFLICT (kind) DO UPDATE
                SET content_type = EXCLUDED.content_type, bytes = EXCLUDED.bytes,
                    etag = EXCLUDED.etag, updated_by = EXCLUDED.updated_by, updated_at = now()",
            kind.name(),
            asset.content_type,
            asset.bytes,
            asset.etag,
            audit.actor_id
        )
        .execute(&mut *tx)
        .await
        .map_err(check_error)?;
        record(
            &mut tx,
            audit,
            Audited {
                action: "ui_settings.update",
                target_kind: "ui_asset",
                target_id: kind.name().to_owned(),
                org: None,
                team: None,
            },
        )
        .await?;
        tx.commit().await.map_err(persistence)
    }
}
