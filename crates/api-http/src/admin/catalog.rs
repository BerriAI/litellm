//! `/admin/v1/catalog-versions` (design §8.11.4, §8.8): the stored catalog versions, switching the
//! active one of a kind, and the on-demand refresh. Platform only.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, RawQuery, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use litellm_app::admin::catalog::{
    CatalogFlows, CatalogOrigin, CatalogVersionInfo, DocKind, RefreshOutcome,
};
use litellm_domain::ids::CatalogVersionId;
use serde::Deserialize;
use serde_json::{Value, json};

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, Page, json_body};
use super::{ok, parsed, path_id, query_param};
use crate::session::PublicEdge;

pub fn router<Au, C>(auth: Au, service: Arc<C>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    C: CatalogFlows,
{
    Router::new()
        .route("/admin/v1/catalog-versions", get(list::<Au, C>))
        .route("/admin/v1/catalog-versions:refresh", post(refresh::<Au, C>))
        .route("/admin/v1/catalog-versions/{id}", get(read::<Au, C>))
        .route(
            "/admin/v1/catalog-versions/{id}/activate",
            post(activate::<Au, C>),
        )
        .route(
            "/admin/v1/catalog-versions/{id}/rollback",
            post(rollback::<Au, C>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

fn kind_name(kind: DocKind) -> &'static str {
    match kind {
        DocKind::PriceCatalog => "price_catalog",
        DocKind::BetaHeaders => "beta_headers",
    }
}

fn kind_of(raw: &str) -> Result<DocKind, AdminError> {
    match raw {
        "price_catalog" => Ok(DocKind::PriceCatalog),
        "beta_headers" => Ok(DocKind::BetaHeaders),
        _ => Err(AdminError::bad_request(
            "`doc_kind` is `price_catalog` or `beta_headers`",
        )),
    }
}

fn version_json(info: &CatalogVersionInfo) -> Value {
    let (source, source_url) = match &info.source {
        CatalogOrigin::Embedded => ("embedded", None),
        CatalogOrigin::Remote { url } => ("remote", Some(url.clone())),
    };
    json!({
        "id": info.id.to_string(),
        "doc_kind": kind_name(info.doc_kind),
        "content_sha256": info.content_sha256,
        "specs_sha256": info.specs_sha256,
        "entry_count": info.entry_count,
        "source": source,
        "source_url": source_url,
        "is_active": info.is_active,
        "created_at": info.created_at.to_string(),
        "activated_at": info.activated_at.map(|at| at.to_string()),
    })
}

#[utoipa::path(get, path = "/admin/v1/catalog-versions", tag = "catalog", operation_id = "catalog_versions_list", params(("doc_kind" = Option<String>, Query, description = "price_catalog or beta_headers"), ("cursor" = Option<String>, Query), ("limit" = Option<u32>, Query)), responses((status = 200, description = "`{items, next_cursor}`", body = Object), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn list<Au: AdminAuthority, C: CatalogFlows>(
    State(st): State<Group<Au, C>>,
    caller: AdminCaller,
    page: Page,
    RawQuery(query): RawQuery,
) -> Result<Response, AdminError> {
    let kind = query_param::<String>(&query, "doc_kind")?
        .as_deref()
        .map(kind_of)
        .transpose()?;
    let after: Option<CatalogVersionId> = page
        .cursor
        .as_deref()
        .map(|cursor| parsed::<CatalogVersionId>(cursor, "cursor"))
        .transpose()?;
    let limit = u32::try_from(page.limit + 1).unwrap_or(u32::MAX);
    let mut rows = st.service.list(&caller.actor, kind, after, limit).await?;
    let more = rows.len() > page.limit;
    rows.truncate(page.limit);
    let next_cursor = if more {
        rows.last().map(|row| row.id.to_string())
    } else {
        None
    };
    Ok(ok(&json!({
        "items": rows.iter().map(version_json).collect::<Vec<_>>(),
        "next_cursor": next_cursor,
    })))
}

#[utoipa::path(get, path = "/admin/v1/catalog-versions/{id}", tag = "catalog", operation_id = "catalog_versions_read", params(("id" = String, Path)), responses((status = 200, body = Object), (status = 404, body = crate::admin::openapi::ErrorEnvelope)))]
async fn read<Au: AdminAuthority, C: CatalogFlows>(
    State(st): State<Group<Au, C>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let info = st.service.get(&caller.actor, path_id(&id)?).await?;
    Ok(ok(&version_json(&info)))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct KindBody {
    /// The kind of document the version must be: `price_catalog` or `beta_headers`.
    doc_kind: String,
}

#[utoipa::path(post, path = "/admin/v1/catalog-versions/{id}/activate", tag = "catalog", operation_id = "catalog_versions_activate", request_body = KindBody, params(("id" = String, Path)), responses((status = 200, description = "`{id, doc_kind}` of the active version", body = Object), (status = 404, body = crate::admin::openapi::ErrorEnvelope), (status = 422, description = "the version is of another kind or does not load", body = crate::admin::openapi::ErrorEnvelope)))]
async fn activate<Au: AdminAuthority, C: CatalogFlows>(
    State(st): State<Group<Au, C>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let id: CatalogVersionId = path_id(&id)?;
    let (parts, body) = req.into_parts();
    let body: KindBody = json_body(&parts.headers, body).await?;
    let kind = kind_of(&body.doc_kind)?;
    st.service.activate(&caller.actor, id, kind).await?;
    Ok(ok(
        &json!({"id": id.to_string(), "doc_kind": kind_name(kind)}),
    ))
}

#[utoipa::path(post, path = "/admin/v1/catalog-versions/{id}/rollback", tag = "catalog", operation_id = "catalog_versions_rollback", request_body = KindBody, params(("id" = String, Path)), responses((status = 200, description = "`{id, doc_kind}` of the version active now", body = Object), (status = 409, description = "the version is not the active one, or none was active before it", body = crate::admin::openapi::ErrorEnvelope)))]
async fn rollback<Au: AdminAuthority, C: CatalogFlows>(
    State(st): State<Group<Au, C>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let id: CatalogVersionId = path_id(&id)?;
    let (parts, body) = req.into_parts();
    let body: KindBody = json_body(&parts.headers, body).await?;
    let kind = kind_of(&body.doc_kind)?;
    let restored = st.service.rollback(&caller.actor, id, kind).await?;
    Ok(ok(
        &json!({"id": restored.to_string(), "doc_kind": kind_name(kind)}),
    ))
}

#[utoipa::path(post, path = "/admin/v1/catalog-versions:refresh", tag = "catalog", operation_id = "catalog_versions_refresh", responses((status = 200, description = "`{outcome: unchanged|activated, id}`", body = Object), (status = 400, description = "no source is configured or the fetch failed; the active version is kept", body = crate::admin::openapi::ErrorEnvelope), (status = 403, body = crate::admin::openapi::ErrorEnvelope)))]
async fn refresh<Au: AdminAuthority, C: CatalogFlows>(
    State(st): State<Group<Au, C>>,
    caller: AdminCaller,
) -> Result<Response, AdminError> {
    Ok(match st.service.refresh(&caller.actor).await? {
        RefreshOutcome::Unchanged => ok(&json!({"outcome": "unchanged", "id": null})),
        RefreshOutcome::Activated(id) => ok(&json!({"outcome": "activated", "id": id.to_string()})),
    })
}
