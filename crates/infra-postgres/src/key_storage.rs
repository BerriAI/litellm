//! Storage targets of issued virtual keys and the organizations' opt-in (plan Task 71).

use litellm_domain::ids::{CredentialId, KeyStorageTargetId, OrgId};
use litellm_domain::key_storage::{BackendSettings, PathTemplate};
use litellm_ports::key_storage::{KeyStorageRepo, KeyStorageRepoError, TargetRow};
use sqlx::PgPool;
use url::Url;

use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;

const NAME_INDEX: &str = "key_storage_targets_name";

#[derive(Debug, Clone)]
pub struct PgKeyStorageRepo {
    pool: PgPool,
}

impl PgKeyStorageRepo {
    pub fn new(pools: &PgPools) -> PgKeyStorageRepo {
        PgKeyStorageRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> KeyStorageRepoError {
    KeyStorageRepoError::Db(error.to_string())
}

fn corrupt(column: &'static str) -> KeyStorageRepoError {
    KeyStorageRepoError::Corrupt(format!("column {column}"))
}

fn write_error(error: sqlx::Error) -> KeyStorageRepoError {
    match &error {
        sqlx::Error::Database(d) if d.constraint() == Some(NAME_INDEX) => {
            KeyStorageRepoError::Conflict
        }
        sqlx::Error::Database(d) if d.is_foreign_key_violation() => KeyStorageRepoError::NotFound,
        _ => db(error),
    }
}

impl KeyStorageRepo for PgKeyStorageRepo {
    async fn target_of_org(&self, org: OrgId) -> Result<Option<TargetRow>, KeyStorageRepoError> {
        let row = sqlx::query!(
            "SELECT t.id, t.name, t.settings, t.endpoint, t.credential_id, t.path_template, t.enabled
             FROM key_storage_orgs o JOIN key_storage_targets t ON t.id = o.target_id
             WHERE o.org_id = $1",
            to_uuid(org.ulid()),
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(|r| {
            Ok(TargetRow {
                id: KeyStorageTargetId::new(from_uuid(r.id)),
                name: r.name,
                settings: BackendSettings::parse(&r.settings).map_err(|_| corrupt("settings"))?,
                endpoint: Url::parse(&r.endpoint).map_err(|_| corrupt("endpoint"))?,
                credential: CredentialId::new(from_uuid(r.credential_id)),
                path_template: PathTemplate::parse(&r.path_template)
                    .map_err(|_| corrupt("path_template"))?,
                enabled: r.enabled,
            })
        })
        .transpose()
    }

    async fn upsert_target(&self, row: &TargetRow) -> Result<(), KeyStorageRepoError> {
        let settings = serde_json::to_value(&row.settings).map_err(db)?;
        sqlx::query!(
            "INSERT INTO key_storage_targets
               (id, name, backend, settings, endpoint, credential_id, path_template, enabled)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
             ON CONFLICT (id) DO UPDATE SET
               name = EXCLUDED.name, backend = EXCLUDED.backend, settings = EXCLUDED.settings,
               endpoint = EXCLUDED.endpoint, credential_id = EXCLUDED.credential_id,
               path_template = EXCLUDED.path_template, enabled = EXCLUDED.enabled,
               updated_at = now(), version = key_storage_targets.version + 1",
            to_uuid(row.id.ulid()),
            row.name,
            row.settings.name(),
            settings,
            row.endpoint.as_str(),
            to_uuid(row.credential.ulid()),
            row.path_template.as_str(),
            row.enabled,
        )
        .execute(&self.pool)
        .await
        .map(|_| ())
        .map_err(write_error)
    }

    async fn enable_org(
        &self,
        org: OrgId,
        target: KeyStorageTargetId,
        by: &str,
    ) -> Result<(), KeyStorageRepoError> {
        let done = sqlx::query!(
            "INSERT INTO key_storage_orgs (org_id, target_id, enabled_by)
             SELECT $1, id, $3 FROM key_storage_targets WHERE id = $2 AND enabled
             ON CONFLICT (org_id) DO UPDATE SET
               target_id = EXCLUDED.target_id, enabled_by = EXCLUDED.enabled_by, enabled_at = now()",
            to_uuid(org.ulid()),
            to_uuid(target.ulid()),
            by,
        )
        .execute(&self.pool)
        .await
        .map_err(write_error)?;
        if done.rows_affected() == 0 {
            return Err(KeyStorageRepoError::NotFound);
        }
        Ok(())
    }

    async fn disable_org(&self, org: OrgId) -> Result<bool, KeyStorageRepoError> {
        let done = sqlx::query!(
            "DELETE FROM key_storage_orgs WHERE org_id = $1",
            to_uuid(org.ulid()),
        )
        .execute(&self.pool)
        .await
        .map_err(db)?;
        Ok(done.rows_affected() > 0)
    }
}
