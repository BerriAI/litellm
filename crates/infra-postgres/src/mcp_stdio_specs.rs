//! Immutable versions of stdio specs (design §8.10.4, §8.10.15). A version is written once and
//! only ever marked deprecated.

use litellm_domain::ids::{McpStdioSpecId, UserId};
use litellm_domain::sandbox::wire::WireSpec;
use litellm_ports::mcp::{NewStdioSpec, StdioSpecRepo, StdioSpecRepoError, StoredStdioSpec};
use litellm_ports::tenancy::AuditEntry;
use serde_json::json;
use sqlx::PgPool;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

const NAME_VERSION_UNIQUE: &str = "mcp_stdio_specs_name_version_key";

#[derive(Debug, Clone)]
pub struct PgStdioSpecRepo {
    pool: PgPool,
}

impl PgStdioSpecRepo {
    pub fn new(pools: &PgPools) -> PgStdioSpecRepo {
        PgStdioSpecRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> StdioSpecRepoError {
    StdioSpecRepoError::Db(error.to_string())
}

fn write_error(error: sqlx::Error) -> StdioSpecRepoError {
    match error
        .as_database_error()
        .and_then(|d| Some((d.code()?.into_owned(), d.constraint()?.to_owned())))
    {
        Some((code, constraint)) if code == "23505" && constraint == NAME_VERSION_UNIQUE => {
            StdioSpecRepoError::Conflict
        }
        _ => db(error),
    }
}

struct SpecRow {
    id: Uuid,
    version: i32,
    spec: serde_json::Value,
    created_by: Uuid,
    created_us: i64,
    deprecated_us: Option<i64>,
}

fn stored(row: SpecRow) -> Result<StoredStdioSpec, StdioSpecRepoError> {
    let spec: WireSpec = serde_json::from_value(row.spec).map_err(db)?;
    Ok(StoredStdioSpec {
        id: McpStdioSpecId::new(from_uuid(row.id)),
        version: u32::try_from(row.version).map_err(db)?,
        spec,
        created_by: UserId::new(from_uuid(row.created_by)),
        created_at: ts_from_micros(row.created_us).map_err(db)?,
        deprecated_at: row
            .deprecated_us
            .map(ts_from_micros)
            .transpose()
            .map_err(db)?,
    })
}

async fn fetch(
    conn: &mut sqlx::PgConnection,
    id: McpStdioSpecId,
) -> Result<Option<StoredStdioSpec>, StdioSpecRepoError> {
    let row = sqlx::query!(
        r#"SELECT id AS "id!", version AS "version!", spec AS "spec!",
                  created_by_user_id AS "created_by!",
                  (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                  (extract(epoch from deprecated_at) * 1000000)::bigint AS deprecated_us
             FROM mcp_stdio_specs WHERE id = $1"#,
        to_uuid(id.ulid())
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(db)?;
    row.map(|r| {
        stored(SpecRow {
            id: r.id,
            version: r.version,
            spec: r.spec,
            created_by: r.created_by,
            created_us: r.created_us,
            deprecated_us: r.deprecated_us,
        })
    })
    .transpose()
}

impl StdioSpecRepo for PgStdioSpecRepo {
    async fn create(
        &self,
        audit: &AuditEntry,
        new: &NewStdioSpec,
    ) -> Result<StoredStdioSpec, StdioSpecRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let id = to_uuid(new.id.ulid());
        let spec = serde_json::to_value(&new.spec).map_err(db)?;
        sqlx::query!(
            "WITH next AS (
               SELECT COALESCE(MAX(version), 0) + 1 AS v FROM mcp_stdio_specs WHERE name = $2)
             INSERT INTO mcp_stdio_specs (id, name, version, spec, created_by_user_id)
             SELECT $1, $2, next.v, jsonb_set($3::jsonb, '{version}', to_jsonb(next.v)), $4
               FROM next",
            id,
            new.spec.name,
            spec,
            to_uuid(new.created_by.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        let created = fetch(&mut tx, new.id)
            .await?
            .ok_or(StdioSpecRepoError::NotFound)?;
        write_audit_details(
            &mut tx,
            audit,
            Audited {
                action: "mcp_stdio_spec.create",
                target_kind: "mcp_stdio_spec",
                target_id: new.id.to_string(),
                org: None,
                team: None,
            },
            &json!({"name": created.spec.name, "version": created.version}),
        )
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(created)
    }

    async fn get(&self, id: McpStdioSpecId) -> Result<Option<StoredStdioSpec>, StdioSpecRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch(&mut conn, id).await
    }

    async fn list(&self) -> Result<Vec<StoredStdioSpec>, StdioSpecRepoError> {
        let rows = sqlx::query!(
            r#"SELECT id AS "id!", version AS "version!", spec AS "spec!",
                      created_by_user_id AS "created_by!",
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from deprecated_at) * 1000000)::bigint AS deprecated_us
                 FROM mcp_stdio_specs ORDER BY name, version"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|r| {
                stored(SpecRow {
                    id: r.id,
                    version: r.version,
                    spec: r.spec,
                    created_by: r.created_by,
                    created_us: r.created_us,
                    deprecated_us: r.deprecated_us,
                })
            })
            .collect()
    }

    async fn deprecate(
        &self,
        audit: &AuditEntry,
        id: McpStdioSpecId,
    ) -> Result<StoredStdioSpec, StdioSpecRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let updated = sqlx::query!(
            "UPDATE mcp_stdio_specs SET deprecated_at = COALESCE(deprecated_at, now())
              WHERE id = $1",
            to_uuid(id.ulid())
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if updated.rows_affected() == 0 {
            return Err(StdioSpecRepoError::NotFound);
        }
        let found = fetch(&mut tx, id)
            .await?
            .ok_or(StdioSpecRepoError::NotFound)?;
        write_audit_details(
            &mut tx,
            audit,
            Audited {
                action: "mcp_stdio_spec.deprecate",
                target_kind: "mcp_stdio_spec",
                target_id: id.to_string(),
                org: None,
                team: None,
            },
            &json!({"name": found.spec.name, "version": found.version}),
        )
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)?;
        Ok(found)
    }
}
