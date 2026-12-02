//! `POST /v1/rag/query` and `/rag/query` (design §8.23.8). The vector store search and the
//! optional rerank run first, under the caller's identity; the answer is then the chat
//! completion of the body they produced, served by the chat pipeline like any chat request so
//! that admission, pre-call guardrails, streaming and settlement are the chat route's own.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::response::Response;
use axum::routing::post;
use http::{HeaderName, HeaderValue};
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::ChatEndpoint;
use litellm_app::inference::rag::{RagQuery, RagQueryLimits};

use crate::error::ErrorProtocol;
use crate::inference::{Http, detached, fail, read_managed_body, serve_call, traced};

const PATHS: [&str; 2] = ["/v1/rag/query", "/rag/query"];
const WARNING_HEADER: &str = "x-litellm-rag-warning";
const RERANK_UNAVAILABLE: &str = "rerank_unavailable";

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
    traced(&http, &parts.headers, path, |entry| async {
        let Some(in_flight) = http.edge.drain.enter() else {
            return fail(&AppError::ShuttingDown, ErrorProtocol::OpenAi);
        };
        let principal = match http.authenticate(&parts, path).await {
            Ok(principal) => principal,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        let raw = match read_managed_body(&http, &parts.headers, body).await {
            Ok(bytes) => bytes,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        let rag = RagQuery::new(Arc::clone(&http.svc), RagQueryLimits::default());
        let request_id = entry.request_id();
        let cancel = http.edge.shutdown.child_token();
        let prepared = detached(&http.svc.tasks, async move {
            rag.prepare(&principal, request_id, cancel, &raw).await
        })
        .await;
        drop(in_flight);
        let prepared = match prepared {
            Ok(Ok(prepared)) => prepared,
            Ok(Err(error)) | Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        let mut response = serve_call::<ChatEndpoint, A>(
            &http,
            entry,
            ErrorProtocol::OpenAi,
            path,
            &parts,
            Body::from(prepared.body),
        )
        .await;
        if prepared.rerank_degraded {
            response.headers_mut().insert(
                HeaderName::from_static(WARNING_HEADER),
                HeaderValue::from_static(RERANK_UNAVAILABLE),
            );
        }
        response
    })
    .await
}
