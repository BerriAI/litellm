//! `/admin/v1/vector-stores` (design §8.11.7): the managed vector stores of the caller's visible
//! scope, one store's metadata, and deletion, plus the ingest into and the search of a store run as
//! its owner. A store shows its gateway row only; file contents, provider ids and credentials never
//! appear. Registering an external index has no route.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use litellm_app::resources::vector_store_admin::{
    IngestDocument, VectorStoreAdminFlows, VectorStoreAdminView, VectorStoreOwnerFlows,
};
use litellm_protocol::vector_stores::SearchRequest;
use serde::Deserialize;
use serde_json::Value;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, Page, json_body};
use super::{no_content, ok, page_reply, shape};
use crate::session::PublicEdge;

pub fn router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: VectorStoreAdminFlows,
{
    Router::new()
        .route("/admin/v1/vector-stores", get(list::<Au, S>))
        .route(
            "/admin/v1/vector-stores/{id}",
            get(read::<Au, S>).delete(remove::<Au, S>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

/// A managed vector store as the management API shows it.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct VectorStoreView {
    pub id: String,
    pub name: Option<String>,
    pub state: String,
    pub org_id: String,
    pub team_id: String,
    pub owner_user_id: Option<String>,
    pub owner_service_account_id: Option<String>,
    pub placement: Vec<String>,
    pub bytes: Option<u64>,
    pub created_at: String,
    pub expires_at: Option<String>,
    pub version: u64,
}

fn store_view(store: &VectorStoreAdminView) -> VectorStoreView {
    VectorStoreView {
        id: store.id.clone(),
        name: store.name.clone(),
        state: store.state.to_owned(),
        org_id: store.org.to_string(),
        team_id: store.team.to_string(),
        owner_user_id: store.owner_user.map(|user| user.to_string()),
        owner_service_account_id: store
            .owner_service_account
            .map(|account| account.to_string()),
        placement: store.placement.iter().map(ToString::to_string).collect(),
        bytes: store.bytes,
        created_at: store.created_at.to_string(),
        expires_at: store.expires_at.map(|at| at.to_string()),
        version: store.version,
    }
}

async fn list<Au: AdminAuthority, S: VectorStoreAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    page: Page,
) -> Result<Response, AdminError> {
    let limit = u32::try_from(page.limit).unwrap_or(u32::MAX);
    let stores = st
        .service
        .list(&caller.actor, page.cursor.as_deref(), limit)
        .await?;
    let items = stores
        .items
        .iter()
        .map(|store| shape(&store_view(store)))
        .collect();
    Ok(ok(&page_reply(items, stores.next)))
}

async fn read<Au: AdminAuthority, S: VectorStoreAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let store = st.service.get(&caller.actor, &id).await?;
    Ok(ok(&shape(&store_view(&store))))
}

async fn remove<Au: AdminAuthority, S: VectorStoreAdminFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    st.service.delete(&caller.actor, &id).await?;
    Ok(no_content())
}

/// The calls that run as a store's owner: ingest and search (design §8.11.7). They are authorized
/// with `vector_stores:write` at the owner's scope and admitted and billed to the owner.
pub fn owner_router<Au, S>(auth: Au, service: Arc<S>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    S: VectorStoreOwnerFlows,
{
    Router::new()
        .route("/admin/v1/vector-stores/{id}/ingest", post(ingest::<Au, S>))
        .route("/admin/v1/vector-stores/{id}/search", post(search::<Au, S>))
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct VectorStoreIngestBody {
    /// `{filename, content (base64), content_type}`; exactly one of `file`, `file_url` and
    /// `file_id` names the document.
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    file: Option<Value>,
    #[serde(default)]
    file_url: Option<String>,
    #[serde(default)]
    file_id: Option<String>,
    /// The OCR model that reads a PDF into text.
    #[serde(default)]
    ocr_model: Option<String>,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    chunking_strategy: Option<Value>,
}

/// What an ingest stored and attached.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct VectorStoreIngestReply {
    pub vector_store_id: String,
    pub file_id: String,
}

#[utoipa::path(post, path = "/admin/v1/vector-stores/{id}/ingest", tag = "vector-stores", operation_id = "vector_stores_ingest", request_body = VectorStoreIngestBody, params(("id" = String, Path)), responses((status = 200, description = "The document was stored and attached to the store; the work was admitted and billed to the store's owner", body = VectorStoreIngestReply), (status = 400, body = crate::admin::openapi::ErrorEnvelope), (status = 403, description = "The caller may not write the store, or the owner's admission refused the call", body = crate::admin::openapi::ErrorEnvelope), (status = 409, body = crate::admin::openapi::ErrorEnvelope), (status = 429, body = crate::admin::openapi::ErrorEnvelope)))]
async fn ingest<Au: AdminAuthority, S: VectorStoreOwnerFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: VectorStoreIngestBody = json_body(&parts.headers, body).await?;
    let reply = st
        .service
        .ingest(
            &caller.actor,
            &id,
            IngestDocument {
                file: body.file,
                file_url: body.file_url,
                file_id: body.file_id,
                ocr_model: body.ocr_model,
                chunking_strategy: body.chunking_strategy,
            },
        )
        .await?;
    Ok(ok(&shape(&VectorStoreIngestReply {
        vector_store_id: reply.vector_store_id,
        file_id: reply.file_id,
    })))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct VectorStoreSearchBody {
    /// A string or an array of strings.
    #[schema(value_type = Object)]
    query: Value,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    filters: Option<Value>,
    #[serde(default)]
    max_num_results: Option<u32>,
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    ranking_options: Option<Value>,
    #[serde(default)]
    rewrite_query: Option<bool>,
}

/// One hit of a search: the file and its score; the chunk text stays with the owner.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct VectorStoreSearchHit {
    pub file_id: Option<String>,
    pub filename: Option<String>,
    pub score: Option<f64>,
}

#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct VectorStoreSearchReply {
    pub hits: Vec<VectorStoreSearchHit>,
    pub has_more: bool,
}

#[utoipa::path(post, path = "/admin/v1/vector-stores/{id}/search", tag = "vector-stores", operation_id = "vector_stores_search", request_body = VectorStoreSearchBody, params(("id" = String, Path)), responses((status = 200, description = "The files and scores the store finds; the search was admitted and billed to the store's owner", body = VectorStoreSearchReply), (status = 400, body = crate::admin::openapi::ErrorEnvelope), (status = 403, description = "The caller may not write the store, or the owner's admission refused the call", body = crate::admin::openapi::ErrorEnvelope), (status = 409, body = crate::admin::openapi::ErrorEnvelope), (status = 429, body = crate::admin::openapi::ErrorEnvelope)))]
async fn search<Au: AdminAuthority, S: VectorStoreOwnerFlows>(
    State(st): State<Group<Au, S>>,
    caller: AdminCaller,
    Path(id): Path<String>,
    req: Request,
) -> Result<Response, AdminError> {
    let (parts, body) = req.into_parts();
    let body: VectorStoreSearchBody = json_body(&parts.headers, body).await?;
    let found = st
        .service
        .search(
            &caller.actor,
            &id,
            SearchRequest {
                query: body.query,
                filters: body.filters,
                max_num_results: body.max_num_results,
                ranking_options: body.ranking_options,
                rewrite_query: body.rewrite_query,
                extra: Default::default(),
            },
        )
        .await?;
    Ok(ok(&shape(&VectorStoreSearchReply {
        hits: found
            .hits
            .into_iter()
            .map(|hit| VectorStoreSearchHit {
                file_id: hit.file_id,
                filename: hit.filename,
                score: hit.score,
            })
            .collect(),
        has_more: found.has_more,
    })))
}
