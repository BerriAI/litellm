//! `POST /v1/search`, `POST /v1/search/{name}` and `GET /v1/search/tools` (design §8.23.9). Every
//! route authenticates as an inference caller before the body is read; a tool the caller may not
//! use does not exist for it.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::extract::{ConnectInfo, Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use http::StatusCode;
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::search::{SearchCalls, SearchRequest};
use litellm_domain::ids::RequestId;
use litellm_protocol::search::Request as SearchBody;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use ulid::Ulid;

use crate::auth::credentials;
use crate::client_ip::{TrustedProxies, request_context};
use crate::error::{ErrorProtocol, ratelimit_headers};
use crate::inference::{detached, fail};
use crate::ops::json_response;

const ROUTE: &str = "/v1/search";
const CALL_PATHS: [&str; 2] = ["/v1/search", "/search"];
const NAMED_PATHS: [&str; 2] = ["/v1/search/{name}", "/search/{name}"];
const TOOLS_PATHS: [&str; 2] = ["/v1/search/tools", "/search/tools"];

pub struct SearchApi<A: ApiAuthentication, S> {
    pub auth: Arc<A>,
    pub service: Arc<S>,
    pub trusted_proxies: TrustedProxies,
    pub identity_header_names: Vec<String>,
    pub webhook_header_names: Vec<String>,
    pub max_body_bytes: usize,
    pub tasks: TaskTracker,
    pub shutdown: CancellationToken,
}

pub fn router<A, S>(api: SearchApi<A, S>) -> Router
where
    A: ApiAuthentication + 'static,
    S: SearchCalls,
{
    let router = CALL_PATHS.into_iter().fold(Router::new(), |router, path| {
        router.route(path, post(invoke::<A, S>))
    });
    let router = NAMED_PATHS.into_iter().fold(router, |router, path| {
        router.route(path, post(invoke_named::<A, S>))
    });
    TOOLS_PATHS
        .into_iter()
        .fold(router, |router, path| {
            router.route(path, get(tools::<A, S>))
        })
        .with_state(Arc::new(api))
}

fn refused(error: AppError) -> Response {
    fail(&error, ErrorProtocol::OpenAi)
}

async fn authenticate<A, S>(
    api: &SearchApi<A, S>,
    parts: &http::request::Parts,
) -> Result<Arc<Principal>, AppError>
where
    A: ApiAuthentication + 'static,
{
    let creds = credentials(&parts.headers)?;
    let peer = parts
        .extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|connected| connected.0)
        .ok_or(AppError::Internal("the peer address is not available"))?;
    let ctx = request_context(
        parts,
        peer,
        &api.trusted_proxies,
        ROUTE,
        &api.identity_header_names,
        &api.webhook_header_names,
    );
    Ok(api
        .auth
        .authenticate_inference(creds.as_ref(), &ctx)
        .await?)
}

async fn invoke<A, S>(State(api): State<Arc<SearchApi<A, S>>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: SearchCalls,
{
    serve(api, None, req).await
}

async fn invoke_named<A, S>(
    State(api): State<Arc<SearchApi<A, S>>>,
    Path(name): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: SearchCalls,
{
    serve(api, Some(name), req).await
}

async fn serve<A, S>(api: Arc<SearchApi<A, S>>, name: Option<String>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: SearchCalls,
{
    let (parts, body) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(error) => return refused(error),
    };
    let limit = api.max_body_bytes;
    let Ok(bytes) = axum::body::to_bytes(body, limit).await else {
        return refused(AppError::PayloadTooLarge { limit_bytes: limit });
    };
    let Ok(request) = serde_json::from_slice::<SearchBody>(&bytes) else {
        return refused(AppError::InvalidRequest {
            reason: "the request does not match the search schema".to_owned(),
        });
    };
    let cancel = api.shutdown.child_token();
    let client_gone = cancel.clone().drop_guard();
    let call = SearchRequest {
        name,
        request,
        request_id: RequestId::from_ulid(Ulid::new()),
        cancel,
    };
    let service = Arc::clone(&api.service);
    let finished = detached(
        &api.tasks,
        async move { service.search(&principal, call).await },
    )
    .await;
    drop(client_gone.disarm());
    match finished {
        Ok(Ok(reply)) => {
            let Ok(value) = serde_json::to_value(&reply.response) else {
                return refused(AppError::Internal("the search answer cannot be encoded"));
            };
            let mut response = json_response(StatusCode::OK, &value);
            if let Some(limits) = &reply.ratelimit {
                response.headers_mut().extend(ratelimit_headers(limits));
            }
            response
        }
        Ok(Err(error)) | Err(error) => refused(error),
    }
}

async fn tools<A, S>(State(api): State<Arc<SearchApi<A, S>>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: SearchCalls,
{
    let (parts, _) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(error) => return refused(error),
    };
    match api.service.tools(&principal).await {
        Ok(listed) => {
            let data: Vec<Value> = listed
                .into_iter()
                .map(|tool| {
                    json!({
                        "search_tool_name": tool.name,
                        "search_provider": tool.provider,
                        "search_tool_info": tool.info,
                    })
                })
                .collect();
            json_response(StatusCode::OK, &json!({"object": "list", "data": data}))
        }
        Err(error) => refused(error),
    }
}
