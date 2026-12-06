//! OpenAPI spec rows (design §8.10.14, §8.10.15): the document a spec-backed server derives its
//! tools from, with the address it was fetched from and the digest of what was fetched.

use litellm_domain::ids::{McpOpenapiSpecId, OrgId};
use litellm_ports::mcp_server_ops::{OpenApiSpecRepo, OpenApiSpecRepoError, StoredOpenApiSpec};
use litellm_ports::platform::AdminReach;
use litellm_ports::tenancy::AuditEntry;
use serde_json::json;
use sqlx::{PgConnection, PgPool};

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::memories::reach_params;
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

const NAME_UNIQUE: &str = "mcp_openapi_specs_owner_org_name_key";

#[derive(Debug, Clone)]
pub struct PgOpenApiSpecRepo {
    pool: PgPool,
}

impl PgOpenApiSpecRepo {
    pub fn new(pools: &PgPools) -> PgOpenApiSpecRepo {
        PgOpenApiSpecRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> OpenApiSpecRepoError {
    OpenApiSpecRepoError::Db(error.to_string())
}

fn write_error(error: sqlx::Error) -> OpenApiSpecRepoError {
    let unique_name = error.as_database_error().is_some_and(|d| {
        d.code().as_deref() == Some("23505") && d.constraint() == Some(NAME_UNIQUE)
    });
    if unique_name {
        OpenApiSpecRepoError::NameTaken
    } else {
        db(error)
    }
}

pub(crate) async fn fetch(
    conn: &mut PgConnection,
    id: McpOpenapiSpecId,
) -> Result<Option<StoredOpenApiSpec>, OpenApiSpecRepoError> {
    let row = sqlx::query!(
        r#"SELECT id AS "id!", owner_org, name AS "name!", source_url, content AS "content!",
                  content_sha256 AS "sha!",
                  (extract(epoch from fetched_at) * 1000000)::bigint AS fetched_us,
                  version AS "version!"
             FROM mcp_openapi_specs WHERE id = $1"#,
        to_uuid(id.ulid())
    )
    .fetch_optional(&mut *conn)
    .await
    .map_err(db)?;
    row.map(|r| {
        Ok::<StoredOpenApiSpec, OpenApiSpecRepoError>(StoredOpenApiSpec {
            id: McpOpenapiSpecId::new(from_uuid(r.id)),
            owner_org: r.owner_org.map(|org| OrgId::new(from_uuid(org))),
            name: r.name,
            source_url: r.source_url,
            content: r.content,
            content_sha256: r.sha.as_slice().try_into().map_err(db)?,
            fetched_at: r.fetched_us.map(ts_from_micros).transpose().map_err(db)?,
            version: u64::try_from(r.version).map_err(db)?,
        })
    })
    .transpose()
}

async fn audit(
    tx: &mut PgConnection,
    entry: &AuditEntry,
    action: &'static str,
    spec: &StoredOpenApiSpec,
) -> Result<(), OpenApiSpecRepoError> {
    write_audit_details(
        tx,
        entry,
        Audited {
            action,
            target_kind: "mcp_openapi_spec",
            target_id: spec.id.to_string(),
            org: spec.owner_org,
            team: None,
        },
        &json!({"name": spec.name, "sha256": hex::encode(spec.content_sha256)}),
    )
    .await
    .map_err(db)
}

impl OpenApiSpecRepo for PgOpenApiSpecRepo {
    async fn create(
        &self,
        entry: &AuditEntry,
        spec: &StoredOpenApiSpec,
    ) -> Result<StoredOpenApiSpec, OpenApiSpecRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let fetched_micros = spec.fetched_at.map(|at| at.as_microsecond());
        sqlx::query!(
            "INSERT INTO mcp_openapi_specs
               (id, owner_org, name, source_url, content, content_sha256, fetched_at)
             VALUES ($1, $2, $3, $4, $5, $6, to_timestamp($7::bigint::double precision / 1000000.0))",
            to_uuid(spec.id.ulid()),
            spec.owner_org.map(|org| to_uuid(org.ulid())),
            spec.name,
            spec.source_url.as_deref(),
            spec.content,
            &spec.content_sha256[..],
            fetched_micros
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        let created = fetch(&mut tx, spec.id)
            .await?
            .ok_or(OpenApiSpecRepoError::NotFound)?;
        audit(&mut tx, entry, "mcp_openapi_spec.create", &created).await?;
        tx.commit().await.map_err(db)?;
        Ok(created)
    }

    async fn get(
        &self,
        id: McpOpenapiSpecId,
    ) -> Result<Option<StoredOpenApiSpec>, OpenApiSpecRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch(&mut conn, id).await
    }

    async fn list(
        &self,
        reach: &AdminReach,
        org: Option<OrgId>,
    ) -> Result<Vec<StoredOpenApiSpec>, OpenApiSpecRepoError> {
        let (all, orgs) = reach_params(reach);
        let ids = sqlx::query!(
            r#"SELECT id AS "id!" FROM mcp_openapi_specs
                WHERE ($1 OR owner_org = ANY($2)) AND ($3::uuid IS NULL OR owner_org = $3)
                ORDER BY name, id"#,
            all,
            &orgs,
            org.map(|org| to_uuid(org.ulid()))
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        let mut conn = self.pool.acquire().await.map_err(db)?;
        let mut specs = Vec::with_capacity(ids.len());
        for row in ids {
            if let Some(spec) = fetch(&mut conn, McpOpenapiSpecId::new(from_uuid(row.id))).await? {
                specs.push(spec);
            }
        }
        Ok(specs)
    }

    async fn refresh(
        &self,
        entry: &AuditEntry,
        id: McpOpenapiSpecId,
        content: &str,
        content_sha256: [u8; 32],
        fetched_at: jiff::Timestamp,
        expected_version: u64,
    ) -> Result<StoredOpenApiSpec, OpenApiSpecRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let expected = i64::try_from(expected_version).map_err(db)?;
        let updated = sqlx::query!(
            "UPDATE mcp_openapi_specs
                SET content = $3, content_sha256 = $4,
                    fetched_at = to_timestamp($5::bigint::double precision / 1000000.0),
                    version = version + 1, updated_at = now()
              WHERE id = $1 AND version = $2",
            to_uuid(id.ulid()),
            expected,
            content,
            &content_sha256[..],
            fetched_at.as_microsecond()
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        if updated.rows_affected() == 0 {
            return Err(match fetch(&mut tx, id).await? {
                Some(_) => OpenApiSpecRepoError::VersionConflict,
                None => OpenApiSpecRepoError::NotFound,
            });
        }
        let refreshed = fetch(&mut tx, id)
            .await?
            .ok_or(OpenApiSpecRepoError::NotFound)?;
        audit(&mut tx, entry, "mcp_openapi_spec.refresh", &refreshed).await?;
        tx.commit().await.map_err(db)?;
        Ok(refreshed)
    }
}
