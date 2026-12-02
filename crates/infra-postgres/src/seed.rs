//! One-time seed import under an advisory lock (design §8.12, plan D27).

use litellm_domain::ids::InstanceId;
use litellm_ports::config::{
    ConfigScope, DeploymentRow, ModelGroupRow, SeedOutcome, SeedRepo, SeedRepoError, SeedRows,
};
use litellm_ports::credentials::CredentialRepoError;
use sqlx::{PgConnection, PgPool};

use crate::credentials::{insert_row, require_active_kek};
use crate::ids::to_uuid;
use crate::jobs::job_lock_key;
use crate::pools::PgPools;
use crate::revision::bump;

/// The job name whose advisory lock serializes seed imports.
const SEED_JOB: &str = "seed_import";

const GROUP_NAME_INDEX: &str = "model_groups_owner_name";

/// Imports seed rows through the admin pool.
#[derive(Debug, Clone)]
pub struct PgSeedRepo {
    pool: PgPool,
}

impl PgSeedRepo {
    pub fn new(pools: &PgPools) -> PgSeedRepo {
        PgSeedRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(e: impl std::fmt::Display) -> SeedRepoError {
    SeedRepoError::Db(e.to_string())
}

fn credential_error(e: CredentialRepoError, name: &str) -> SeedRepoError {
    match e {
        CredentialRepoError::StaleKek => SeedRepoError::StaleKek,
        CredentialRepoError::DuplicateName => SeedRepoError::NameConflict {
            kind: "credential",
            name: name.to_owned(),
        },
        other => db(other),
    }
}

async fn insert_model_group(
    conn: &mut PgConnection,
    row: &ModelGroupRow,
) -> Result<(), SeedRepoError> {
    let settings = row
        .settings
        .as_ref()
        .ok_or_else(|| db(format!("seed model group `{}` has no settings", row.name)))?;
    let admission = serde_json::to_value(&settings.admission).map_err(db)?;
    let routing = serde_json::to_value(&settings.routing).map_err(db)?;
    let cache = serde_json::to_value(&settings.cache).map_err(db)?;
    let wildcard = settings
        .wildcard
        .as_ref()
        .map(serde_json::to_value)
        .transpose()
        .map_err(db)?;
    sqlx::query!(
        "INSERT INTO model_groups (id, owner_org, name, aliases, admission, kind, routing_policy, \
         cache_policy, wildcard) VALUES ($1, NULL, $2, $3, $4, $5, $6, $7, $8)",
        to_uuid(row.id.ulid()),
        row.name,
        &row.aliases,
        admission,
        row.kind.name(),
        routing,
        cache,
        wildcard
    )
    .execute(conn)
    .await
    .map_err(|e| {
        let duplicate = e
            .as_database_error()
            .and_then(|d| d.constraint())
            .is_some_and(|c| c == GROUP_NAME_INDEX);
        if duplicate {
            SeedRepoError::NameConflict {
                kind: "model_group",
                name: row.name.clone(),
            }
        } else {
            db(e)
        }
    })?;
    Ok(())
}

async fn insert_deployment(
    conn: &mut PgConnection,
    row: &DeploymentRow,
) -> Result<(), SeedRepoError> {
    let admin_state = if row.enabled { "enabled" } else { "disabled" };
    let rpm = row.rpm.map(i64::try_from).transpose().map_err(db)?;
    let tpm = row.tpm.map(i64::try_from).transpose().map_err(db)?;
    let ptu_count = row.ptu_count.map(i32::try_from).transpose().map_err(db)?;
    let weight = i32::try_from(row.weight).map_err(db)?;
    let endpoint = serde_json::to_value(&row.endpoint).map_err(db)?;
    let params = serde_json::to_value(&row.params).map_err(db)?;
    sqlx::query!(
        "INSERT INTO deployments (id, model_group_id, owner_org, provider, endpoint, \
         credential_id, admin_state, rpm, tpm, ptu_count, cost_per_ptu_per_hour, upstream_model, \
         protocol, weight, region, tags, params, lar1_type) \
         VALUES ($1, $2, NULL, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17)",
        to_uuid(row.id.ulid()),
        to_uuid(row.model_group_id.ulid()),
        row.provider,
        endpoint,
        row.credential_id.map(|c| to_uuid(c.ulid())),
        admin_state,
        rpm,
        tpm,
        ptu_count,
        row.cost_per_ptu_per_hour,
        row.upstream_model,
        row.protocol,
        weight,
        row.region,
        &row.tags,
        params,
        row.lar1_type
    )
    .execute(conn)
    .await
    .map_err(db)?;
    Ok(())
}

async fn write_rows(
    conn: &mut PgConnection,
    sha256: &str,
    instance: InstanceId,
    rows: &SeedRows,
) -> Result<(), SeedRepoError> {
    for credential in &rows.credentials {
        require_active_kek(conn, &credential.sealed)
            .await
            .map_err(|e| credential_error(e, &credential.name))?;
        insert_row(conn, credential)
            .await
            .map_err(|e| credential_error(e, &credential.name))?;
    }
    for group in &rows.model_groups {
        insert_model_group(conn, group).await?;
    }
    for deployment in &rows.deployments {
        insert_deployment(conn, deployment).await?;
    }
    sqlx::query!(
        "INSERT INTO seed_imports (seed_sha256, instance_id) VALUES ($1, $2)",
        sha256,
        to_uuid(instance.ulid())
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    bump(conn, &ConfigScope::Global).await.map_err(db)?;
    Ok(())
}

impl SeedRepo for PgSeedRepo {
    async fn import_once(
        &self,
        sha256: &str,
        instance: InstanceId,
        rows: &SeedRows,
    ) -> Result<SeedOutcome, SeedRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query!("SELECT pg_advisory_xact_lock($1)", job_lock_key(SEED_JOB))
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        let existing = sqlx::query_scalar!(
            "SELECT seed_sha256 FROM seed_imports ORDER BY imported_at, seed_sha256 LIMIT 1"
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let outcome = match existing {
            Some(existing) if existing == sha256 => SeedOutcome::AlreadyImported,
            Some(existing) => SeedOutcome::IgnoredDbInitialized { existing },
            None => {
                write_rows(&mut tx, sha256, instance, rows).await?;
                SeedOutcome::Imported
            }
        };
        tx.commit().await.map_err(db)?;
        Ok(outcome)
    }
}
