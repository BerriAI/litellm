//! `POST /v1/rag/query` and `/rag/query` (design §8.23.8). The request is a chat completion that
//! names a `retrieval_config`; the route checks its shape against the `[rag]` limits and hands it
//! to the chat pipeline, whose attached retrieval operation searches the vector store, reranks and
//! injects the fenced context before the completion runs. Admission, pre-call guardrails,
//! streaming and settlement are the chat route's own.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::response::Response;
use axum::routing::post;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::ChatEndpoint;
use litellm_app::inference::rag::query::parse_query;

use crate::error::ErrorProtocol;
use crate::inference::{Http, fail, read_managed_body, serve_call, traced};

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
    traced(&http, &parts.headers, path, |entry| async {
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
