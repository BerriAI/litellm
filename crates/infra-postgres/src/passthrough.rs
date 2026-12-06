//! The registry of configured passthrough endpoints and the route lists of API keys (design
//! §8.18.9).

use futures_util::future::BoxFuture;
use litellm_domain::ids::{ApiKeyId, CredentialId, OrgId, PassthroughEndpointId};
use litellm_domain::passthrough::acl::PassthroughRouteAcl;
use litellm_domain::passthrough::route::HttpMethod;
use litellm_ports::passthrough::{
    EndpointAuth, EndpointDraft, EndpointRow, PassthroughRepo, PassthroughStoreError,
};
use rust_decimal::Decimal;
use sqlx::PgPool;
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;

const PATH_INDEX: &str = "passthrough_endpoints_path_live";

#[derive(Debug, Clone)]
pub struct PgPassthroughRepo {
    pool: PgPool,
    hot: PgPool,
}

impl PgPassthroughRepo {
    pub fn new(pools: &PgPools) -> PgPassthroughRepo {
        PgPassthroughRepo {
            pool: pools.admin().clone(),
            hot: pools.admission().clone(),
        }
    }
}

pub(crate) fn db(e: impl std::fmt::Display) -> PassthroughStoreError {
    PassthroughStoreError::Db(e.to_string())
}

pub(crate) fn corrupt(column: &'static str) -> PassthroughStoreError {
    PassthroughStoreError::Corrupt(format!("column {column}"))
}

pub(crate) fn write_error(e: sqlx::Error) -> PassthroughStoreError {
    match &e {
        sqlx::Error::Database(d) if d.constraint() == Some(PATH_INDEX) => {
            PassthroughStoreError::PathTaken
        }
        _ => db(e),
    }
}

pub(crate) fn methods_of(names: &[String]) -> Result<Vec<HttpMethod>, PassthroughStoreError> {
    names
        .iter()
        .map(|name| name.parse().map_err(|_| corrupt("methods")))
        .collect()
}

/// The price of the stored endpoint `id` and whether it is unstated: a NULL `cost_per_request` was
/// written before the price was required (ruling 107) and served at 0, so it reads 0 and says so.
pub(crate) fn stated_cost(id: PassthroughEndpointId, cost: Option<Decimal>) -> (Decimal, bool) {
    match cost {
        Some(cost) => (cost, false),
        None => {
            tracing::warn!(
                event = "passthrough_endpoint_price_unstated",
                endpoint = %id,
                "the passthrough endpoint was written without cost_per_request and bills 0; set an explicit price"
            );
            (Decimal::ZERO, true)
        }
    }
}

pub(crate) fn bytes_of(limit: Option<u64>) -> Result<Option<i64>, PassthroughStoreError> {
    limit
        .map(|n| i64::try_from(n).map_err(|_| corrupt("body_limit_bytes")))
        .transpose()
}

impl PgPassthroughRepo {
    /// Why a write of `id` in owner scope `scope` changed nothing: `Conflict` when the endpoint is
    /// there at another version, `NotFound` for a missing endpoint and another owner's alike.
    async fn miss(&self, id: PassthroughEndpointId, scope: Option<OrgId>) -> PassthroughStoreError {
        let found = sqlx::query_scalar!(
            "SELECT version FROM passthrough_endpoints
             WHERE id = $1 AND org_id IS NOT DISTINCT FROM $2 AND deleted_at IS NULL",
            to_uuid(id.ulid()),
            scope.map(|o| to_uuid(o.ulid())),
        )
        .fetch_optional(&self.pool)
        .await;
        match found {
            Ok(Some(_)) => PassthroughStoreError::Conflict,
            Ok(None) => PassthroughStoreError::NotFound,
            Err(error) => db(error),
        }
    }
}

impl PassthroughRepo for PgPassthroughRepo {
    fn live(&self) -> BoxFuture<'_, Result<Vec<EndpointRow>, PassthroughStoreError>> {
        Box::pin(async move {
            let raw = sqlx::query!(
                r#"SELECT id, org_id, path, target, inject_credential_id, auth, cost_per_request,
                          max_cost_per_request, usage_parser, body_limit_bytes, allow_streaming,
                          methods AS "methods!", include_subpath,
                          allowed_headers AS "allowed_headers!", version
                   FROM passthrough_endpoints
                   WHERE deleted_at IS NULL
                   ORDER BY created_at, id"#
            )
            .fetch_all(&self.pool)
            .await
            .map_err(db)?;
            raw.into_iter()
                .map(|r| {
                    let id = PassthroughEndpointId::new(from_uuid(r.id));
                    let (cost_per_request, price_unstated) = stated_cost(id, r.cost_per_request);
                    Ok(EndpointRow {
                        id,
                        version: u64::try_from(r.version).map_err(|_| corrupt("version"))?,
                        draft: EndpointDraft {
                            org: r.org_id.map(|o| OrgId::new(from_uuid(o))),
                            path: r.path,
                            target: r.target,
                            credential: r
                                .inject_credential_id
                                .map(|c| CredentialId::new(from_uuid(c))),
                            auth: EndpointAuth::parse(&r.auth).ok_or_else(|| corrupt("auth"))?,
                            cost_per_request,
                            max_cost_per_request: r.max_cost_per_request,
                            usage_parser: r.usage_parser,
                            body_limit_bytes: r
                                .body_limit_bytes
                                .map(|n| u64::try_from(n).map_err(|_| corrupt("body_limit_bytes")))
                                .transpose()?,
                            allow_streaming: r.allow_streaming,
                            methods: methods_of(&r.methods)?,
                            include_subpath: r.include_subpath,
                            allowed_headers: r.allowed_headers,
                        },
                        price_unstated,
                    })
                })
                .collect()
        })
    }

    fn write<'a>(
        &'a self,
        id: PassthroughEndpointId,
        expected_version: Option<u64>,
        d: &'a EndpointDraft,
    ) -> BoxFuture<'a, Result<EndpointRow, PassthroughStoreError>> {
        Box::pin(async move {
            let methods: Vec<String> = if d.methods.is_empty() {
                HttpMethod::DEFAULT
                    .iter()
                    .map(|m| m.name().to_owned())
                    .collect()
            } else {
                d.methods.iter().map(|m| m.name().to_owned()).collect()
            };
            let limit = bytes_of(d.body_limit_bytes)?;
            let org: Option<Uuid> = d.org.map(|o| to_uuid(o.ulid()));
            let credential: Option<Uuid> = d.credential.map(|c| to_uuid(c.ulid()));
            let version = match expected_version {
                None => sqlx::query_scalar!(
                    r#"INSERT INTO passthrough_endpoints
                         (id, org_id, path, target, inject_credential_id, auth, cost_per_request,
                          max_cost_per_request, usage_parser, body_limit_bytes, allow_streaming,
                          methods, include_subpath, allowed_headers)
                       VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
                       RETURNING version AS "version!""#,
                    to_uuid(id.ulid()),
                    org,
                    d.path,
                    d.target,
                    credential,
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
                .fetch_one(&self.pool)
                .await
                .map_err(write_error)?,
                Some(expected) => {
                    let expected = i64::try_from(expected).map_err(|_| corrupt("version"))?;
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
                        credential,
                        d.auth.name(),
                        d.cost_per_request,
                        d.max_cost_per_request,
                        d.usage_parser,
                        limit,
                        d.allow_streaming,
                        &methods,
                        d.include_subpath,
                        &d.allowed_headers,
                        org,
                    )
                    .fetch_optional(&self.pool)
                    .await
                    .map_err(write_error)?;
                    match updated {
                        Some(version) => version,
                        None => return Err(self.miss(id, d.org).await),
                    }
                }
            };
            Ok(EndpointRow {
                id,
                version: u64::try_from(version).map_err(|_| corrupt("version"))?,
                draft: d.clone(),
                price_unstated: false,
            })
        })
    }

    fn delete(
        &self,
        id: PassthroughEndpointId,
        scope: Option<OrgId>,
        expected_version: u64,
    ) -> BoxFuture<'_, Result<(), PassthroughStoreError>> {
        Box::pin(async move {
            let expected = i64::try_from(expected_version).map_err(|_| corrupt("version"))?;
            let done = sqlx::query!(
                "UPDATE passthrough_endpoints
                 SET deleted_at = now(), version = version + 1, updated_at = now()
                 WHERE id = $1 AND version = $2 AND deleted_at IS NULL
                   AND org_id IS NOT DISTINCT FROM $3",
                to_uuid(id.ulid()),
                expected,
                scope.map(|o| to_uuid(o.ulid())),
            )
            .execute(&self.pool)
            .await
            .map_err(db)?;
            if done.rows_affected() == 1 {
                Ok(())
            } else {
                Err(self.miss(id, scope).await)
            }
        })
    }

    fn credential_owner(
        &self,
        id: CredentialId,
    ) -> BoxFuture<'_, Result<Option<Option<OrgId>>, PassthroughStoreError>> {
        Box::pin(async move {
            let row = sqlx::query!(
                "SELECT owner_org FROM credentials WHERE id = $1",
                to_uuid(id.ulid())
            )
            .fetch_optional(&self.pool)
            .await
            .map_err(db)?;
            Ok(row.map(|r| r.owner_org.map(|o| OrgId::new(from_uuid(o)))))
        })
    }

    fn key_acl(
        &self,
        key: ApiKeyId,
    ) -> BoxFuture<'_, Result<Option<PassthroughRouteAcl>, PassthroughStoreError>> {
        Box::pin(async move {
            let row = sqlx::query!(
                "SELECT allowed_passthrough_routes, denied_passthrough_routes
                 FROM api_keys WHERE id = $1 AND deleted_at IS NULL",
                to_uuid(key.ulid())
            )
            .fetch_optional(&self.hot)
            .await
            .map_err(db)?;
            Ok(row.map(|r| {
                PassthroughRouteAcl::from_columns(
                    r.allowed_passthrough_routes,
                    r.denied_passthrough_routes,
                )
            }))
        })
    }
}
