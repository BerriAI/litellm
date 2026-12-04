//! `/admin/v1/spend/exports` (design §8.11 exports; plan P10 Task 25): create (must carry
//! `Idempotency-Key`), read the state, and download the artifact. A download streams the chunks
//! of the export in order from the database, so any instance serves it; it is visible only to the
//! requester and to callers that read the whole organization (everyone else gets 404).

use std::io;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use bytes::Bytes;
use http::header::{CACHE_CONTROL, CONTENT_DISPOSITION, CONTENT_TYPE};
use http::{HeaderValue, StatusCode};
use litellm_app::admin::exports::{CreateExport, CreateOutcome, ExportFlows, ExportView};

use serde::Deserialize;
use serde_json::Value;
use ulid::Ulid;

use super::error::AdminError;
use super::extract::{AdminAuthority, AdminCaller, Group, IdempotencyKey, json_body};
use super::{created, ok, shape};
use crate::session::PublicEdge;

pub fn router<Au, E>(auth: Au, service: Arc<E>, edge: PublicEdge) -> Router
where
    Au: AdminAuthority,
    E: ExportFlows,
{
    Router::new()
        .route("/admin/v1/spend/exports", post(create_export::<Au, E>))
        .route("/admin/v1/spend/exports/{id}", get(read::<Au, E>))
        .route(
            "/admin/v1/spend/exports/{id}/download",
            get(download::<Au, E>),
        )
        .with_state(Group {
            auth,
            service,
            edge,
        })
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = SpendExportCreateBody)]
pub(crate) struct CreateBody {
    org_id: String,
    format: String,
    from: String,
    to: String,
}

fn view_json(view: &ExportView) -> Value {
    shape(&SpendExportView {
        id: view.id.to_string(),
        org_id: view.org.map(|o| o.to_string()),
        format: view.format.clone(),
        from: view.from.clone(),
        to: view.to.clone(),
        state: view.state.clone(),
        row_count: view.row_count,
        byte_count: view.byte_count,
        error_code: view.error_code.clone(),
        created_at: view.created_at.clone(),
        finished_at: view.finished_at.clone(),
        expires_at: view.expires_at.clone(),
    })
}

async fn create_export<Au: AdminAuthority, E: ExportFlows>(
    State(st): State<Group<Au, E>>,
    caller: AdminCaller,
    idem: IdempotencyKey,
    req: Request,
) -> Result<Response, AdminError> {
    let idem = idem.require()?;
    let (parts, body) = req.into_parts();
    let raw: Value = json_body(&parts.headers, body).await?;
    let body: CreateBody = serde_json::from_value(raw.clone())
        .map_err(|_| AdminError::bad_request("the body is not a valid request"))?;
    let request = CreateExport {
        org_id: body.org_id,
        format: body.format,
        from: body.from,
        to: body.to,
    };
    let outcome = st
        .service
        .create(&caller.actor, request, &idem, &raw)
        .await?;
    Ok(match outcome {
        CreateOutcome::Created(view) => created(&view_json(&view)),
        CreateOutcome::Replayed(view) => ok(&view_json(&view)),
    })
}

async fn read<Au: AdminAuthority, E: ExportFlows>(
    State(st): State<Group<Au, E>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let view = st.service.get(&caller.actor, &id).await?;
    Ok(ok(&view_json(&view)))
}

/// The chunks of an export as one body; a chunk that cannot be read ends the body with an error,
/// so a client never takes a truncated file for a whole one.
fn chunks<E: ExportFlows>(service: Arc<E>, id: Ulid) -> Body {
    let stream = futures_util::stream::unfold(Some((service, 0_i32)), move |state| async move {
        let (service, seq) = state?;
        match service.chunk(id, seq).await {
            Ok(Some(chunk)) => Some((Ok(Bytes::from(chunk)), Some((service, seq + 1)))),
            Ok(None) => None,
            Err(_) => Some((
                Err(io::Error::other("an export chunk could not be read")),
                None,
            )),
        }
    });
    Body::from_stream(stream)
}

async fn download<Au: AdminAuthority, E: ExportFlows>(
    State(st): State<Group<Au, E>>,
    caller: AdminCaller,
    Path(id): Path<String>,
) -> Result<Response, AdminError> {
    let view = st.service.open(&caller.actor, &id).await?;
    let extension = if view.format == "parquet" {
        "parquet.gz"
    } else {
        "csv.gz"
    };
    let disposition = format!(
        "attachment; filename=\"spend-export-{}.{extension}\"",
        view.id
    );
    let mut response = Response::new(chunks(Arc::clone(&st.service), view.id));
    *response.status_mut() = StatusCode::OK;
    let headers = response.headers_mut();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/gzip"));
    headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(
        "x-content-type-options",
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        CONTENT_DISPOSITION,
        HeaderValue::from_str(&disposition)
            .map_err(|_| AdminError::internal(&"the download name is not a header value"))?,
    );
    Ok(response)
}

/// A spend export job; `state` says whether its file is ready to download.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct SpendExportView {
    pub id: String,
    pub org_id: Option<String>,
    pub format: String,
    pub from: String,
    pub to: String,
    pub state: String,
    pub row_count: i64,
    pub byte_count: i64,
    pub error_code: Option<String>,
    pub created_at: String,
    pub finished_at: Option<String>,
    pub expires_at: Option<String>,
}
