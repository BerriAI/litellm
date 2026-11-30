use std::net::SocketAddr;
use std::sync::Arc;

use axum::extract::{ConnectInfo, Path, Request, State};
use axum::response::Response;
use http::StatusCode;
use litellm_app::agents::{AgentCalls, AgentChatRequest, AgentRequest};
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_domain::ids::RequestId;
use litellm_domain::platform::agent::rpc::{ErrorCode, error_body};
use serde_json::Value;
use ulid::Ulid;
use url::Url;

use super::A2aApi;
use super::rpc::{render, render_chat};
use crate::auth::credentials;
use crate::client_ip::request_context;
use crate::error::ErrorProtocol;
use crate::inference::{detached, fail};
use crate::ops::json_response;

const ROUTE: &str = "/a2a";

fn refused(error: AppError) -> Response {
    fail(&error, ErrorProtocol::OpenAi)
}

fn headers_of(parts: &http::request::Parts) -> Vec<(String, String)> {
    parts
        .headers
        .iter()
        .filter_map(|(name, value)| {
            Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
        })
        .collect()
}

fn gateway_url(base: &Url, agent: &str) -> Result<String, AppError> {
    let mut url = base.clone();
    url.path_segments_mut()
        .map_err(|()| AppError::Internal("the public base url cannot hold a path"))?
        .pop_if_empty()
        .extend(["a2a", agent]);
    Ok(url.to_string())
}

async fn authenticate<A, S>(
    api: &A2aApi<A, S>,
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

pub(super) async fn card<A, S>(
    State(api): State<Arc<A2aApi<A, S>>>,
    Path(agent): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: AgentCalls,
{
    let (parts, _) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(error) => return refused(error),
    };
    let url = match gateway_url(&api.public_base_url, &agent) {
        Ok(url) => url,
        Err(error) => return refused(error),
    };
    match api
        .service
        .card(&principal, &agent, &url, &headers_of(&parts))
        .await
    {
        Ok(card) => json_response(StatusCode::OK, &card),
        Err(error) => refused(error),
    }
}

fn not_found() -> Response {
    let body = error_body(&Value::Null, ErrorCode::Server, "Agent not found");
    json_response(StatusCode::NOT_FOUND, &body)
}

pub(super) async fn invoke<A, S>(
    State(api): State<Arc<A2aApi<A, S>>>,
    Path(agent): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: AgentCalls,
{
    let (parts, body) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(error) => return refused(error),
    };
    let limit = api.max_body_bytes;
    let Ok(body) = axum::body::to_bytes(body, limit).await else {
        return refused(AppError::PayloadTooLarge { limit_bytes: limit });
    };
    let gateway = match gateway_url(&api.public_base_url, &agent) {
        Ok(url) => url,
        Err(error) => return refused(error),
    };
    let cancel = api.shutdown.child_token();
    let client_gone = cancel.clone().drop_guard();
    let request = AgentRequest {
        headers: headers_of(&parts),
        body,
        gateway_url: gateway,
        request_id: RequestId::from_ulid(Ulid::new()),
        cancel,
    };
    let service = Arc::clone(&api.service);
    let keepalive = api.sse_keepalive;
    let finished = detached(&api.tasks, async move {
        service.call(&principal, &agent, request).await
    })
    .await;
    drop(client_gone.disarm());
    match finished {
        Ok(Ok(response)) => render(response, keepalive),
        Ok(Err(AppError::NotFound)) => not_found(),
        Ok(Err(error)) | Err(error) => refused(error),
    }
}

pub(super) async fn chat<A, S>(State(api): State<Arc<A2aApi<A, S>>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: AgentCalls,
{
    let (parts, body) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(error) => return refused(error),
    };
    let limit = api.max_body_bytes;
    let Ok(body) = axum::body::to_bytes(body, limit).await else {
        return refused(AppError::PayloadTooLarge { limit_bytes: limit });
    };
    let Ok(chat) = serde_json::from_slice::<litellm_protocol::chat::Request>(&body) else {
        return refused(AppError::InvalidRequest {
            reason: "the body is not a chat completion request".to_owned(),
        });
    };
    let cancel = api.shutdown.child_token();
    let client_gone = cancel.clone().drop_guard();
    let request = AgentChatRequest {
        request: chat,
        headers: headers_of(&parts),
        request_id: RequestId::from_ulid(Ulid::new()),
        cancel,
    };
    let service = Arc::clone(&api.service);
    let finished = detached(&api.tasks, async move {
        service.chat(&principal, request).await
    })
    .await;
    drop(client_gone.disarm());
    match finished {
        Ok(Ok(response)) => render_chat(response),
        Ok(Err(error)) | Err(error) => refused(error),
    }
}
