//! `GET /v1/agents` (design §8.23.7; plan Task 28): the agents the caller can see, with
//! `health_check` and a semantic `query`. The reply carries the card and a few flags, never a
//! header, a credential or the kill switch.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::extract::{ConnectInfo, Request, State};
use axum::response::Response;
use axum::routing::get;
use http::{HeaderValue, StatusCode, header};
use litellm_app::agents::{
    AgentError, AgentFlows, ListQuery, Listed, SEARCH_TOP_K_DEFAULT, SEARCH_TOP_K_MAX, SearchQuery,
};
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use serde_json::{Value, json};

use crate::auth::credentials;
use crate::client_ip::{TrustedProxies, request_context};
use crate::error::ErrorProtocol;
use crate::inference::fail;
use crate::ops::json_response;
use crate::session::{form_pairs, only};

const PATH: &str = "/v1/agents";

pub struct AgentsListApi<A: ApiAuthentication, S> {
    pub auth: Arc<A>,
    pub service: Arc<S>,
    pub trusted_proxies: TrustedProxies,
    pub identity_header_names: Vec<String>,
    pub webhook_header_names: Vec<String>,
}

pub fn router<A, S>(api: AgentsListApi<A, S>) -> Router
where
    A: ApiAuthentication + 'static,
    S: AgentFlows,
{
    Router::new()
        .route(PATH, get(list::<A, S>))
        .with_state(Arc::new(api))
}

fn refusal(status: StatusCode, kind: &str, code: &str, message: &str) -> Response {
    let body = json!({"error": {"message": message, "type": kind, "code": code}});
    private(json_response(status, &body))
}

fn private(mut response: Response) -> Response {
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

fn bad(message: &str) -> Response {
    refusal(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        "invalid_request",
        message,
    )
}

fn query_of(raw: Option<&str>) -> Result<ListQuery, &'static str> {
    let pairs = form_pairs(raw.unwrap_or("").as_bytes());
    let health_check = match only(&pairs, "health_check") {
        None | Some("false") => false,
        Some("true") => true,
        Some(_) => return Err("`health_check` must be true or false"),
    };
    let top_k = match only(&pairs, "top_k") {
        None => SEARCH_TOP_K_DEFAULT,
        Some(text) => match text.parse::<usize>() {
            Ok(k) if (1..=SEARCH_TOP_K_MAX).contains(&k) => k,
            _ => return Err("`top_k` must be a number from 1 to 100"),
        },
    };
    let search = match only(&pairs, "query") {
        None => None,
        Some("") => return Err("`query` must not be empty"),
        Some(text) => Some(SearchQuery {
            text: text.to_owned(),
            top_k,
        }),
    };
    Ok(ListQuery {
        health_check,
        search,
    })
}

fn listed_json(listed: &Listed) -> Value {
    let spec = &listed.agent.spec;
    let mut item = json!({
        "agent_id": listed.agent.id,
        "agent_name": spec.name,
        "agent_card_params": spec.card,
        "enabled": spec.enabled,
        "execution_mode": spec.execution_mode.as_str(),
        "require_trace_id": spec.require_trace_id,
        "visibility": listed.agent.visibility.as_str(),
    });
    if let (Some(score), Some(map)) = (listed.score, item.as_object_mut()) {
        map.insert("search_score".to_owned(), json!(score));
    }
    item
}

fn failure(error: &AgentError) -> Response {
    match error {
        AgentError::SearchNotConfigured | AgentError::TopKOutOfRange => bad(&error.to_string()),
        AgentError::Budget(failure) => {
            fail(&AppError::Admission(failure.clone()), ErrorProtocol::OpenAi)
        }
        AgentError::SearchUnavailable | AgentError::KekRotating | AgentError::Unavailable => {
            refusal(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "agents_unavailable",
                "the agent listing is unavailable",
            )
        }
        AgentError::NotFound
        | AgentError::Forbidden
        | AgentError::Invalid(_)
        | AgentError::PrivateNetworkNeedsPlatformAdmin
        | AgentError::CredentialUnavailable
        | AgentError::DanglingReference
        | AgentError::Duplicate
        | AgentError::VersionConflict
        | AgentError::IdempotencyMismatch
        | AgentError::NotGlobal
        | AgentError::DiscoverFailed => refusal(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "internal_error",
            "internal error",
        ),
    }
}

async fn list<A, S>(State(api): State<Arc<AgentsListApi<A, S>>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: AgentFlows,
{
    let (parts, _) = req.into_parts();
    let refused = |error: AppError| fail(&error, ErrorProtocol::OpenAi);
    let creds = match credentials(&parts.headers) {
        Ok(creds) => creds,
        Err(error) => return refused(error.into()),
    };
    let Some(peer) = parts
        .extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|connected| connected.0)
    else {
        return refused(AppError::Internal("the peer address is not available"));
    };
    let ctx = request_context(
        &parts,
        peer,
        &api.trusted_proxies,
        PATH,
        &api.identity_header_names,
        &api.webhook_header_names,
    );
    let principal = match api.auth.authenticate_inference(creds.as_ref(), &ctx).await {
        Ok(principal) => principal,
        Err(error) => return refused(error.into()),
    };
    let query = match query_of(parts.uri.query()) {
        Ok(query) => query,
        Err(message) => return bad(message),
    };
    match api.service.listing(&principal, query).await {
        Ok(listed) => {
            let items: Vec<Value> = listed.iter().map(listed_json).collect();
            private(json_response(StatusCode::OK, &Value::Array(items)))
        }
        Err(error) => failure(&error),
    }
}
