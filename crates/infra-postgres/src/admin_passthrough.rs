//! Management reads and writes of the passthrough registry (design §8.11.4, §8.18.9): every write
//! records its audit row and bumps the owner scope's configuration revision in the transaction
//! that changes the endpoint.

use litellm_domain::ids::{CredentialId, OrgId, PassthroughEndpointId};
use litellm_ports::config::ConfigScope;
use litellm_ports::passthrough::{
    EndpointAuth, EndpointDraft, EndpointRow, EndpointVisibility, PassthroughAdminRepo,
    PassthroughStoreError,
};
use litellm_ports::tenancy::AuditEntry;
use rust_decimal::Decimal;
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};
use crate::passthrough::{bytes_of, corrupt, db, methods_of, stated_cost, write_error};
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, write_audit_details};

/// The registry through the admin pool.
#[derive(Debug, Clone)]
pub struct PgPassthroughAdminRepo {
    pool: PgPool,
}

impl PgPassthroughAdminRepo {
    pub fn new(pools: &PgPools) -> PgPassthroughAdminRepo {
        PgPassthroughAdminRepo {
            pool: pools.admin().clone(),
        }
    }
}

/// The columns of one stored endpoint.
struct Raw {
    id: Uuid,
    org_id: Option<Uuid>,
    path: String,
    target: String,
    inject_credential_id: Option<Uuid>,
    auth: String,
    cost_per_request: Option<Decimal>,
    max_cost_per_request: Option<Decimal>,
    usage_parser: Option<serde_json::Value>,
    body_limit_bytes: Option<i64>,
    allow_streaming: bool,
    methods: Vec<String>,
    include_subpath: bool,
    allowed_headers: Vec<String>,
    version: i64,
}

impl Raw {
    fn into_row(self) -> Result<EndpointRow, PassthroughStoreError> {
        let id = PassthroughEndpointId::new(from_uuid(self.id));
        let (cost_per_request, price_unstated) = stated_cost(id, self.cost_per_request);
        Ok(EndpointRow {
            id,
            version: u64::try_from(self.version).map_err(|_| corrupt("version"))?,
            draft: EndpointDraft {
                org: self.org_id.map(|o| OrgId::new(from_uuid(o))),
                path: self.path,
                target: self.target,
                credential: self
                    .inject_credential_id
                    .map(|c| CredentialId::new(from_uuid(c))),
                auth: EndpointAuth::parse(&self.auth).ok_or_else(|| corrupt("auth"))?,
                cost_per_request,
                max_cost_per_request: self.max_cost_per_request,
                usage_parser: self.usage_parser,
                body_limit_bytes: self
                    .body_limit_bytes
                    .map(|n| u64::try_from(n).map_err(|_| corrupt("body_limit_bytes")))
                    .transpose()?,
                allow_streaming: self.allow_streaming,
                methods: methods_of(&self.methods)?,
                include_subpath: self.include_subpath,
                allowed_headers: self.allowed_headers,
            },
            price_unstated,
        })
    }
}

fn scope_of(org: Option<OrgId>) -> ConfigScope {
    org.map_or(ConfigScope::Global, ConfigScope::Org)
}

fn method_names(draft: &EndpointDraft) -> Vec<String> {
    if draft.methods.is_empty() {
        litellm_domain::passthrough::route::HttpMethod::DEFAULT
            .iter()
            .map(|m| m.name().to_owned())
            .collect()
    } else {
        draft.methods.iter().map(|m| m.name().to_owned()).collect()
    }
}

async fn audit_and_bump(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    action: &'static str,
    id: PassthroughEndpointId,
    org: Option<OrgId>,
    path: &str,
) -> Result<(), PassthroughStoreError> {
    write_audit_details(
        conn,
        audit,
        Audited {
            action,
            target_kind: "passthrough_endpoint",
            target_id: id.to_string(),
            org,
            team: None,
        },
        &serde_json::json!({ "path": path }),
    )
    .await
    .map_err(db)?;
    bump(conn, &scope_of(org)).await.map_err(db)?;
    Ok(())
}

impl PgPassthroughAdminRepo {
    /// Why a write of `id` in owner scope `scope` changed nothing: `Conflict` when the endpoint is
    /// there at another version, `NotFound` otherwise.
    async fn miss(
        &self,
        conn: &mut PgConnection,
        id: PassthroughEndpointId,
        scope: Option<OrgId>,
    ) -> PassthroughStoreError {
        let found = sqlx::query_scalar!(
            "SELECT version FROM passthrough_endpoints
             WHERE id = $1 AND org_id IS NOT DISTINCT FROM $2 AND deleted_at IS NULL",
            to_uuid(id.ulid()),
            scope.map(|o| to_uuid(o.ulid())),
        )
        .fetch_optional(conn)
        .await;
        match found {
            Ok(Some(_)) => PassthroughStoreError::Conflict,
            Ok(None) => PassthroughStoreError::NotFound,
            Err(error) => db(error),
        }
    }
}

impl PassthroughAdminRepo for PgPassthroughAdminRepo {
    async fn get(&self, id: PassthroughEndpointId) -> Result<EndpointRow, PassthroughStoreError> {
        let r = sqlx::query!(
            r#"SELECT id, org_id, path, target, inject_credential_id, auth, cost_per_request,
                      max_cost_per_request, usage_parser, body_limit_bytes, allow_streaming,
                      methods AS "methods!", include_subpath,
                      allowed_headers AS "allowed_headers!", version
               FROM passthrough_endpoints
               WHERE id = $1 AND deleted_at IS NULL"#,
            to_uuid(id.ulid()),
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?
        .ok_or(PassthroughStoreError::NotFound)?;
        Raw {
            id: r.id,
            org_id: r.org_id,
            path: r.path,
            target: r.target,
            inject_credential_id: r.inject_credential_id,
            auth: r.auth,
            cost_per_request: r.cost_per_request,
            max_cost_per_request: r.max_cost_per_request,
            usage_parser: r.usage_parser,
            body_limit_bytes: r.body_limit_bytes,
            allow_streaming: r.allow_streaming,
            methods: r.methods,
            include_subpath: r.include_subpath,
            allowed_headers: r.allowed_headers,
            version: r.version,
        }
        .into_row()
    }

    async fn list(
        &self,
        visible: &EndpointVisibility,
        after: Option<PassthroughEndpointId>,
        limit: u32,
    ) -> Result<Vec<EndpointRow>, PassthroughStoreError> {
        let (all, orgs): (bool, Vec<Uuid>) = match visible {
            EndpointVisibility::All => (true, Vec::new()),
            EndpointVisibility::Orgs(orgs) => {
                (false, orgs.iter().map(|o| to_uuid(o.ulid())).collect())
            }
        };
        let raw = sqlx::query!(
            r#"SELECT id, org_id, path, target, inject_credential_id, auth, cost_per_request,
                      max_cost_per_request, usage_parser, body_limit_bytes, allow_streaming,
                      methods AS "methods!", include_subpath,
                      allowed_headers AS "allowed_headers!", version
               FROM passthrough_endpoints
               WHERE deleted_at IS NULL
                 AND ($1::boolean OR org_id = ANY($2::uuid[]))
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
                    org_id: r.org_id,
                    path: r.path,
                    target: r.target,
                    inject_credential_id: r.inject_credential_id,
                    auth: r.auth,
                    cost_per_request: r.cost_per_request,
                    max_cost_per_request: r.max_cost_per_request,
                    usage_parser: r.usage_parser,
                    body_limit_bytes: r.body_limit_bytes,
                    allow_streaming: r.allow_streaming,
                    methods: r.methods,
                    include_subpath: r.include_subpath,
                    allowed_headers: r.allowed_headers,
                    version: r.version,
                }
                .into_row()
            })
            .collect()
    }

    async fn create(
        &self,
        audit: &AuditEntry,
        id: PassthroughEndpointId,
        d: &EndpointDraft,
    ) -> Result<EndpointRow, PassthroughStoreError> {
        let methods = method_names(d);
        let limit = bytes_of(d.body_limit_bytes)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let version = sqlx::query_scalar!(
            r#"INSERT INTO passthrough_endpoints
                 (id, org_id, path, target, inject_credential_id, auth, cost_per_request,
                  max_cost_per_request, usage_parser, body_limit_bytes, allow_streaming,
                  methods, include_subpath, allowed_headers)
               VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
               RETURNING version AS "version!""#,
            to_uuid(id.ulid()),
            d.org.map(|o| to_uuid(o.ulid())),
            d.path,
            d.target,
            d.credential.map(|c| to_uuid(c.ulid())),
            d.auth.name(),
            d.cost_per_request,
            d.max_cost_per_request,
            d.usage_parser,
            limit,
            d.allow_streaming,
            &methods,
            d.include_subpath,
            &d.allowed_headers,
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(write_error)?;
        audit_and_bump(
            &mut tx,
            audit,
            "passthrough_endpoint.create",
            id,
            d.org,
            &d.path,
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(EndpointRow {
            id,
            version: u64::try_from(version).map_err(|_| corrupt("version"))?,
            draft: d.clone(),
            price_unstated: false,
        })
    }

    async fn update(
        &self,
        audit: &AuditEntry,
        id: PassthroughEndpointId,
        expected_version: u64,
        d: &EndpointDraft,
    ) -> Result<EndpointRow, PassthroughStoreError> {
        let methods = method_names(d);
        let limit = bytes_of(d.body_limit_bytes)?;
        let expected = i64::try_from(expected_version).map_err(|_| corrupt("version"))?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let updated = sqlx::query_scalar!(
            r#"UPDATE passthrough_endpoints
               SET path = $3, target = $4, inject_credential_id = $5, auth = $6,
                   cost_per_request = $7, max_cost_per_request = $8,
                   usage_parser = $9, body_limit_bytes = $10, allow_streaming = $11,
                   methods = $12, include_subpath = $13, allowed_headers = $14,
                   version = version + 1, updated_at = now()
               WHERE id = $1 AND version = $2 AND deleted_at IS NULL
                 AND org_id IS NOT DISTINCT FROM $15
               RETURNING version AS "version!""#,
            to_uuid(id.ulid()),
            expected,
            d.path,
            d.target,
            d.credential.map(|c| to_uuid(c.ulid())),
            d.auth.name(),
            d.cost_per_request,
            d.max_cost_per_request,
            d.usage_parser,
            limit,
            d.allow_streaming,
            &methods,
            d.include_subpath,
            &d.allowed_headers,
            d.org.map(|o| to_uuid(o.ulid())),
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_error)?;
        let Some(version) = updated else {
            return Err(self.miss(&mut tx, id, d.org).await);
        };
        audit_and_bump(
            &mut tx,
            audit,
            "passthrough_endpoint.update",
            id,
            d.org,
            &d.path,
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(EndpointRow {
            id,
            version: u64::try_from(version).map_err(|_| corrupt("version"))?,
            draft: d.clone(),
            price_unstated: false,
        })
    }

    async fn delete(
        &self,
        audit: &AuditEntry,
        id: PassthroughEndpointId,
        scope: Option<OrgId>,
        expected_version: u64,
    ) -> Result<(), PassthroughStoreError> {
        let expected = i64::try_from(expected_version).map_err(|_| corrupt("version"))?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let path = sqlx::query_scalar!(
            "UPDATE passthrough_endpoints
             SET deleted_at = now(), version = version + 1, updated_at = now()
             WHERE id = $1 AND version = $2 AND deleted_at IS NULL
               AND org_id IS NOT DISTINCT FROM $3
             RETURNING path",
            to_uuid(id.ulid()),
            expected,
            scope.map(|o| to_uuid(o.ulid())),
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let Some(path) = path else {
            return Err(self.miss(&mut tx, id, scope).await);
        };
        audit_and_bump(
            &mut tx,
            audit,
            "passthrough_endpoint.delete",
            id,
            scope,
            &path,
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn credential_owner(
        &self,
        id: CredentialId,
    ) -> Result<Option<Option<OrgId>>, PassthroughStoreError> {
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
