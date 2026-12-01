//! `/v1/memory` (design §8.23.5): create, list, read, upsert and delete the caller's memories.
//! Every reply is private, and no error names a key, a value or the metadata.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::{ConnectInfo, Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use http::request::Parts;
use http::{HeaderValue, StatusCode, header};
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::platform::memory::{
    MEMORY_PAGE_SIZE_DEFAULT, Memory, MemoryEdit, MemoryError, MemoryFlows, MemoryKeyFilter,
    MemoryListQuery, NewMemoryRequest,
};
use litellm_domain::ids::{TeamId, UserId};
use serde::{Deserialize, Deserializer};
use serde_json::{Value, json};

use crate::auth::credentials;
use crate::client_ip::{TrustedProxies, request_context};
use crate::error::ErrorProtocol;
use crate::inference::fail;
use crate::ops::json_response;
use crate::session::{form_pairs, only};

const PATH: &str = "/v1/memory";
const BODY_LIMIT: usize = 8 * 1024 * 1024;
const QUERY_NAMES: [&str; 5] = ["search", "key_prefix", "key", "page", "page_size"];

pub struct MemoryApi<A: ApiAuthentication, S> {
    pub auth: Arc<A>,
    pub service: Arc<S>,
    pub trusted_proxies: TrustedProxies,
    pub identity_header_names: Vec<String>,
    pub webhook_header_names: Vec<String>,
}

pub fn router<A, S>(api: MemoryApi<A, S>) -> Router
where
    A: ApiAuthentication + 'static,
    S: MemoryFlows,
{
    Router::new()
        .route(PATH, post(create::<A, S>).get(list::<A, S>))
        .route(
            "/v1/memory/{*key}",
            get(read::<A, S>).put(upsert::<A, S>).delete(remove::<A, S>),
        )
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

fn bad(code: &str, message: &str) -> Response {
    refusal(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        code,
        message,
    )
}

fn failure(error: &MemoryError) -> Response {
    let message = error.to_string();
    match error {
        MemoryError::NotFound => refusal(
            StatusCode::NOT_FOUND,
            "not_found_error",
            "not_found",
            &message,
        ),
        MemoryError::Forbidden => refusal(
            StatusCode::FORBIDDEN,
            "permission_error",
            "forbidden",
            &message,
        ),
        MemoryError::Conflict => refusal(
            StatusCode::CONFLICT,
            "invalid_request_error",
            "memory_key_taken",
            &message,
        ),
        MemoryError::TooLarge => refusal(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            "memory_too_large",
            &message,
        ),
        MemoryError::InvalidKey => bad("invalid_key", &message),
        MemoryError::InvalidScope => bad("invalid_scope", &message),
        MemoryError::InvalidPage => bad("invalid_page", &message),
        MemoryError::MissingValue => bad("missing_value", &message),
        MemoryError::EmptyUpdate => bad("empty_update", &message),
        MemoryError::KekRotating => refusal(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "kek_rotating",
            &message,
        ),
        MemoryError::Unavailable => refusal(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "memory_unavailable",
            &message,
        ),
    }
}

fn memory_json(memory: &Memory) -> Value {
    json!({
        "memory_id": memory.id.to_string(),
        "key": memory.key,
        "value": memory.value.expose(),
        "metadata": memory.metadata,
        "user_id": memory.user.map(|user| user.to_string()),
        "team_id": memory.team.map(|team| team.to_string()),
        "created_at": memory.created_at.to_string(),
        "created_by": memory.created_by.map(|user| user.to_string()),
        "updated_at": memory.updated_at.to_string(),
    })
}

async fn authenticate<A, S>(
    api: &MemoryApi<A, S>,
    parts: &Parts,
) -> Result<Arc<Principal>, Box<Response>>
where
    A: ApiAuthentication + 'static,
{
    let refused = |error: AppError| Box::new(fail(&error, ErrorProtocol::OpenAi));
    let creds = credentials(&parts.headers).map_err(|error| refused(error.into()))?;
    let peer = parts
        .extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|connected| connected.0)
        .ok_or_else(|| refused(AppError::Internal("the peer address is not available")))?;
    let ctx = request_context(
        parts,
        peer,
        &api.trusted_proxies,
        PATH,
        &api.identity_header_names,
        &api.webhook_header_names,
    );
    api.auth
        .authenticate_inference(creds.as_ref(), &ctx)
        .await
        .map_err(|error| refused(error.into()))
}

fn present<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(deserializer).map(Some)
}

#[derive(Deserialize)]
struct CreateBody {
    key: String,
    value: String,
    #[serde(default)]
    metadata: Option<Value>,
    #[serde(default)]
    user_id: Option<String>,
    #[serde(default)]
    team_id: Option<String>,
}

#[derive(Deserialize)]
struct UpsertBody {
    #[serde(default)]
    value: Option<String>,
    #[serde(default, deserialize_with = "present")]
    metadata: Option<Value>,
    #[serde(default)]
    user_id: Option<String>,
    #[serde(default)]
    team_id: Option<String>,
}

async fn body_of<T: for<'de> Deserialize<'de>>(body: Body) -> Result<T, Box<Response>> {
    let bytes = to_bytes(body, BODY_LIMIT)
        .await
        .map_err(|_| Box::new(failure(&MemoryError::TooLarge)))?;
    serde_json::from_slice(&bytes).map_err(|_| {
        Box::new(bad(
            "invalid_body",
            "the body is not a valid memory request",
        ))
    })
}

fn scope_of(
    user_id: Option<&str>,
    team_id: Option<&str>,
) -> Result<(Option<UserId>, Option<TeamId>), Box<Response>> {
    let invalid = || Box::new(failure(&MemoryError::InvalidScope));
    let user = user_id
        .map(|text| text.parse::<UserId>().map_err(|_| invalid()))
        .transpose()?;
    let team = team_id
        .map(|text| text.parse::<TeamId>().map_err(|_| invalid()))
        .transpose()?;
    Ok((user, team))
}

fn list_query(raw: Option<&str>) -> Result<MemoryListQuery, Box<Response>> {
    let pairs = form_pairs(raw.unwrap_or("").as_bytes());
    let repeated = QUERY_NAMES
        .iter()
        .any(|name| pairs.iter().filter(|(key, _)| key == name).count() > 1);
    if repeated {
        return Err(Box::new(bad(
            "invalid_query",
            "a query parameter is given more than once",
        )));
    }
    let number = |name: &str, default: u64| match only(&pairs, name) {
        None => Ok(default),
        Some(text) => text
            .parse::<u64>()
            .map_err(|_| Box::new(failure(&MemoryError::InvalidPage))),
    };
    let key = match (
        only(&pairs, "search"),
        only(&pairs, "key_prefix"),
        only(&pairs, "key"),
    ) {
        (Some(search), _, _) => Some(MemoryKeyFilter::Search(search.to_owned())),
        (None, Some(prefix), _) => Some(MemoryKeyFilter::Prefix(prefix.to_owned())),
        (None, None, Some(exact)) => Some(MemoryKeyFilter::Exact(exact.to_owned())),
        (None, None, None) => None,
    };
    Ok(MemoryListQuery {
        key,
        page: number("page", 1)?,
        page_size: number("page_size", MEMORY_PAGE_SIZE_DEFAULT)?,
    })
}

async fn create<A, S>(State(api): State<Arc<MemoryApi<A, S>>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: MemoryFlows,
{
    let (parts, body) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    let body: CreateBody = match body_of(body).await {
        Ok(body) => body,
        Err(response) => return *response,
    };
    let (user, team) = match scope_of(body.user_id.as_deref(), body.team_id.as_deref()) {
        Ok(scope) => scope,
        Err(response) => return *response,
    };
    let request = NewMemoryRequest {
        key: body.key,
        value: body.value,
        metadata: body.metadata,
        user,
        team,
    };
    match api.service.create(&principal, request).await {
        Ok(memory) => private(json_response(StatusCode::OK, &memory_json(&memory))),
        Err(error) => failure(&error),
    }
}

async fn list<A, S>(State(api): State<Arc<MemoryApi<A, S>>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: MemoryFlows,
{
    let (parts, _) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    let query = match list_query(parts.uri.query()) {
        Ok(query) => query,
        Err(response) => return *response,
    };
    match api.service.list(&principal, query).await {
        Ok(listing) => {
            let memories: Vec<Value> = listing.memories.iter().map(memory_json).collect();
            let body = json!({"memories": memories, "total": listing.total});
            private(json_response(StatusCode::OK, &body))
        }
        Err(error) => failure(&error),
    }
}

async fn read<A, S>(
    State(api): State<Arc<MemoryApi<A, S>>>,
    Path(key): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: MemoryFlows,
{
    let (parts, _) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    match api.service.get(&principal, &key).await {
        Ok(memory) => private(json_response(StatusCode::OK, &memory_json(&memory))),
        Err(error) => failure(&error),
    }
}

async fn upsert<A, S>(
    State(api): State<Arc<MemoryApi<A, S>>>,
    Path(key): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: MemoryFlows,
{
    let (parts, body) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    let body: UpsertBody = match body_of(body).await {
        Ok(body) => body,
        Err(response) => return *response,
    };
    let (user, team) = match scope_of(body.user_id.as_deref(), body.team_id.as_deref()) {
        Ok(scope) => scope,
        Err(response) => return *response,
    };
    let edit = MemoryEdit {
        value: body.value,
        metadata: body.metadata,
        user,
        team,
    };
    match api.service.upsert(&principal, &key, edit).await {
        Ok(memory) => private(json_response(StatusCode::OK, &memory_json(&memory))),
        Err(error) => failure(&error),
    }
}

async fn remove<A, S>(
    State(api): State<Arc<MemoryApi<A, S>>>,
    Path(key): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: MemoryFlows,
{
    let (parts, _) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    match api.service.delete(&principal, &key).await {
        Ok(()) => private(json_response(
            StatusCode::OK,
            &json!({"key": key, "deleted": true}),
        )),
        Err(error) => failure(&error),
    }
}
