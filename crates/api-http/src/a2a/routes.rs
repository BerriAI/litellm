use std::net::SocketAddr;
use std::sync::Arc;

use axum::extract::{ConnectInfo, Path, Request, State};
use axum::response::Response;
use http::StatusCode;
use litellm_app::agents::{AgentCalls, AgentRequest, CallerCall};
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::request_log::RequestLogContext;
use litellm_domain::ids::RequestId;
use litellm_domain::platform::agent::rpc::{ErrorCode, error_body};
use serde_json::Value;
use ulid::Ulid;
use url::Url;

use super::A2aApi;
use super::rpc::render;
use crate::auth::credentials;
use crate::client_ip::request_context;
use crate::error::ErrorProtocol;
use crate::inference::{detached, fail};
use crate::ops::json_response;

use super::{MODEL_ROUTE, ROUTE};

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
    litellm_domain::platform::agent::card::gateway_agent_url(base, agent)
        .ok_or(AppError::Internal("the public base url cannot hold a path"))
}

async fn authenticate<A, S>(
    api: &A2aApi<A, S>,
    parts: &http::request::Parts,
) -> Result<Arc<Principal>, AppError>
where
    A: ApiAuthentication + 'static,
{
    let creds = credentials(&parts.headers)?;
    let log = parts.extensions.get::<Arc<RequestLogContext>>();
    if let (Some(log), Some(creds)) = (log, creds.as_ref()) {
        log.set_presented_key(creds.token().expose());
    }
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
    let principal = api
        .auth
        .authenticate_inference(creds.as_ref(), &ctx)
        .await?;
    if let Some(log) = log {
        log.set_principal(&principal);
    }
    Ok(principal)
}

/// The caller's credentials for the model call of a stored agent definition (§8.23.7.1), under the
/// chat completions route: the agent route allowed the call to the agent, and the model call is
/// judged as the caller's own chat completion.
fn model_caller<A, S>(
    api: &A2aApi<A, S>,
    parts: &http::request::Parts,
) -> Result<CallerCall, AppError>
where
    A: ApiAuthentication + 'static,
{
    let peer = parts
        .extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|connected| connected.0)
        .ok_or(AppError::Internal("the peer address is not available"))?;
    Ok(CallerCall {
        creds: credentials(&parts.headers)?,
        ctx: request_context(
            parts,
            peer,
            &api.trusted_proxies,
            MODEL_ROUTE,
            &api.identity_header_names,
            &api.webhook_header_names,
        ),
        trace: None,
    })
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
    let caller = match model_caller(&api, &parts) {
        Ok(caller) => caller,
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
        caller: Some(caller),
    };
    let service = Arc::clone(&api.service);
    let keepalive = api.sse_keepalive;
    let finished = detached(&api.tasks, async move {
        service.call(&principal, &agent, request).await
    })
    .await;
    drop(client_gone.disarm());
    match finished {
        Ok(Ok(response)) => {
            if let Some(log) = parts.extensions.get::<Arc<RequestLogContext>>() {
                log.set_agent(response.agent);
            }
            render(response, keepalive)
        }
        Ok(Err(AppError::NotFound)) => not_found(),
        Ok(Err(error)) | Err(error) => refused(error),
    }
}
