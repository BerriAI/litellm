//! `POST /v1/rag/query` and `/rag/query` (design §8.23.8). The request is a chat completion that
//! names a `retrieval_config`; the route checks its shape against the `[rag]` limits and hands it
//! to the chat pipeline, whose attached retrieval operation searches the vector store, reranks and
//! injects the fenced context before the completion runs. Admission, pre-call guardrails,
//! streaming and settlement are the chat route's own.

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::response::Response;
use axum::routing::post;
use axum::{Extension, Router};
use futures_util::StreamExt;
use http::{HeaderMap, StatusCode, header};
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::ChatEndpoint;
use litellm_app::inference::rag::query::parse_query;
use litellm_app::inference::rag::{IngestCall, IngestReply, RagIngest};
use litellm_app::uploads::{BodyError, BodyStream};
use serde_json::json;

use crate::error::ErrorProtocol;
use crate::inference::{Http, detached, fail, read_managed_body, serve_call, traced};
use crate::ops::json_response;

const PATHS: [&str; 2] = ["/v1/rag/query", "/rag/query"];

pub(crate) fn routes<A: ApiAuthentication + 'static>() -> Router<Arc<Http<A>>> {
    PATHS.into_iter().fold(Router::new(), |router, path| {
        router.route(
            path,
            post(move |State(http): State<Arc<Http<A>>>, req: Request| query::<A>(http, req, path)),
        )
    })
}

async fn query<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    req: Request,
    path: &'static str,
) -> Response {
    let (parts, body) = req.into_parts();
    let (http_ref, parts_ref) = (&http, &parts);
    traced(&http, &parts.headers, path, |entry| async move {
        let (http, parts) = (http_ref, parts_ref);
        if let Err(error) = http.authenticate(&parts, path).await {
            return fail(&error, ErrorProtocol::OpenAi);
        }
        let raw = match read_managed_body(&http, &parts.headers, body).await {
            Ok(bytes) => bytes,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        // A query without a `retrieval_config` is not a query: the pipeline would run a plain chat.
        if let Err(error) = parse_query(&raw, &http.edge.rag_limits) {
            return fail(&error, ErrorProtocol::OpenAi);
        }
        serve_call::<ChatEndpoint, A>(
            &http,
            entry,
            ErrorProtocol::OpenAi,
            path,
            &parts,
            Body::from(raw),
        )
        .await
    })
    .await
}

const INGEST_PATHS: [&str; 2] = ["/v1/rag/ingest", "/rag/ingest"];

/// Makes `ingest` available to the ingest routes of `router`.
pub fn attach<A: ApiAuthentication + 'static>(router: Router, ingest: Arc<RagIngest<A>>) -> Router {
    router.layer(Extension(ingest))
}

pub(crate) fn ingest_routes<A: ApiAuthentication + 'static>() -> Router<Arc<Http<A>>> {
    INGEST_PATHS
        .into_iter()
        .fold(Router::new(), |router, path| {
            router.route(
                path,
                post(
                    move |State(http): State<Arc<Http<A>>>,
                          Extension(ingest): Extension<Arc<RagIngest<A>>>,
                          req: Request| {
                        ingest_document::<A>(http, ingest, req, path)
                    },
                ),
            )
        })
}

fn is_multipart(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            value
                .to_ascii_lowercase()
                .starts_with("multipart/form-data")
        })
}

async fn ingest_document<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    ingest: Arc<RagIngest<A>>,
    req: Request,
    path: &'static str,
) -> Response {
    let (parts, body) = req.into_parts();
    let (http_ref, parts_ref) = (&http, &parts);
    traced(&http, &parts.headers, path, |entry| async move {
        let (http, parts) = (http_ref, parts_ref);
        let Some(in_flight) = http.edge.drain.enter() else {
            return fail(&AppError::ShuttingDown, ErrorProtocol::OpenAi);
        };
        let principal = match http.authenticate(&parts, path).await {
            Ok(principal) => principal,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        let call = IngestCall {
            request_id: entry.request_id(),
            cancel: http.edge.shutdown.child_token(),
        };
        let headers = parts.headers.clone();
        let finished = if is_multipart(&headers) {
            // The document is read as it arrives and is never held whole by this route.
            let stream: BodyStream = body
                .into_data_stream()
                .map(|chunk| chunk.map_err(|_| BodyError::Read))
                .boxed();
            detached(&http.svc.tasks, async move {
                let _in_flight = in_flight;
                ingest
                    .ingest_multipart(&principal, call, &headers, stream)
                    .await
            })
            .await
        } else {
            let raw = match read_managed_body(&http, &headers, body).await {
                Ok(bytes) => bytes,
                Err(error) => return fail(&error, ErrorProtocol::OpenAi),
            };
            detached(&http.svc.tasks, async move {
                let _in_flight = in_flight;
                ingest.ingest_json(&principal, call, &raw).await
            })
            .await
        };
        render(finished)
    })
    .await
}

fn render(finished: Result<Result<IngestReply, AppError>, AppError>) -> Response {
    match finished {
        Ok(Ok(reply)) => json_response(
            StatusCode::OK,
            &json!({
                "id": reply.id.to_string(),
                "status": "completed",
                "vector_store_id": reply.vector_store_id,
                "file_id": reply.file_id,
            }),
        ),
        Ok(Err(error)) | Err(error) => fail(&error, ErrorProtocol::OpenAi),
    }
}
