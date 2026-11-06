//! `/scim/v2/*` (design §8.21.7; plan Task 28, A.2-g24, E-T26-1): the SCIM 2.0 server routes over
//! `app::identity::scim`.
//!
//! The token of a SCIM client is read from `Authorization: Bearer` only and opens these routes
//! and no others. Every route authenticates first, then reads the body (at most 1 MiB), so an
//! unauthenticated request costs no parsing. A source whose tokens do not work is throttled and a
//! store that cannot count refuses the request. Replies are `application/scim+json`; errors
//! follow RFC 7644 §3.12.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::any;
use http::header::{ALLOW, CACHE_CONTROL, CONTENT_TYPE, LOCATION, RETRY_AFTER};
use http::request::Parts;
use http::{HeaderValue, Method, StatusCode};
use litellm_app::auth::Credentials;
use litellm_app::identity::local::{Blocked, FailureGate};
use litellm_app::identity::scim::{
    ListParams, ScimCaller, ScimFlows, ScimHttpError, ScimOp, ScimReply, ScimResource,
};
use serde_json::Value;

use crate::auth::credentials;
use crate::session::{Early, PublicEdge, early, form_pairs, only, public_context, retry_seconds};

const BODY_LIMIT: usize = 1024 * 1024;
const THROTTLE_NAME: &str = "scim-auth";
const SCIM_MEDIA_TYPE: &str = "application/scim+json";
const COLLECTION_METHODS: &str = "GET, POST";
const ITEM_METHODS: &str = "GET, PUT, PATCH, DELETE";
const DISCOVERY_METHODS: &str = "GET";

pub struct ScimState<S, T> {
    pub scim: Arc<S>,
    pub throttle: Arc<T>,
    pub edge: PublicEdge,
}

impl<S, T> Clone for ScimState<S, T> {
    fn clone(&self) -> Self {
        ScimState {
            scim: Arc::clone(&self.scim),
            throttle: Arc::clone(&self.throttle),
            edge: self.edge.clone(),
        }
    }
}

/// One group of routes with the resource it serves.
struct Group<S, T> {
    state: ScimState<S, T>,
    resource: ScimResource,
}

impl<S, T> Clone for Group<S, T> {
    fn clone(&self) -> Self {
        Group {
            state: self.state.clone(),
            resource: self.resource,
        }
    }
}

#[derive(Clone, Copy)]
enum Document {
    ServiceProviderConfig,
    Schemas,
    ResourceTypes,
}

struct Discovery<S, T> {
    state: ScimState<S, T>,
    document: Document,
}

impl<S, T> Clone for Discovery<S, T> {
    fn clone(&self) -> Self {
        Discovery {
            state: self.state.clone(),
            document: self.document,
        }
    }
}

pub fn router<S, T>(state: ScimState<S, T>) -> Router
where
    S: ScimFlows,
    T: FailureGate,
{
    let resource = |resource| Group {
        state: state.clone(),
        resource,
    };
    let document = |document| Discovery {
        state: state.clone(),
        document,
    };
    let users = Router::new()
        .route("/scim/v2/Users", any(collection::<S, T>))
        .route("/scim/v2/Users/{id}", any(item::<S, T>))
        .with_state(resource(ScimResource::Users));
    let groups = Router::new()
        .route("/scim/v2/Groups", any(collection::<S, T>))
        .route("/scim/v2/Groups/{id}", any(item::<S, T>))
        .with_state(resource(ScimResource::Groups));
    let config = Router::new()
        .route("/scim/v2", any(whole::<S, T>))
        .route("/scim/v2/", any(whole::<S, T>))
        .route("/scim/v2/ServiceProviderConfig", any(whole::<S, T>))
        .with_state(document(Document::ServiceProviderConfig));
    let schemas = Router::new()
        .route("/scim/v2/Schemas", any(whole::<S, T>))
        .route("/scim/v2/Schemas/{*id}", any(described::<S, T>))
        .with_state(document(Document::Schemas));
    let types = Router::new()
        .route("/scim/v2/ResourceTypes", any(whole::<S, T>))
        .route("/scim/v2/ResourceTypes/{id}", any(described::<S, T>))
        .with_state(document(Document::ResourceTypes));
    users
        .merge(groups)
        .merge(config)
        .merge(schemas)
        .merge(types)
}

fn scim_error(status: StatusCode, scim_type: Option<&'static str>, detail: &str) -> ScimHttpError {
    ScimHttpError {
        status: status.as_u16(),
        scim_type,
        detail: detail.to_owned(),
        retry_after: None,
    }
}

fn scim_response(status: u16, body: Option<&Value>, location: Option<&str>) -> Response {
    let status = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let mut resp = match body {
        Some(body) => Response::new(Body::from(body.to_string())),
        None => Response::new(Body::empty()),
    };
    *resp.status_mut() = status;
    let headers = resp.headers_mut();
    if body.is_some() {
        headers.insert(CONTENT_TYPE, HeaderValue::from_static(SCIM_MEDIA_TYPE));
    }
    headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if let Some(location) = location.and_then(|l| HeaderValue::from_str(l).ok()) {
        headers.insert(LOCATION, location);
    }
    resp
}

fn error_response(error: &ScimHttpError) -> Response {
    let mut resp = scim_response(error.status, Some(&error.body()), None);
    if let Some(seconds) = error.retry_after {
        resp.headers_mut()
            .insert(RETRY_AFTER, seconds.max(1).into());
    }
    resp
}

fn reply_response(reply: &ScimReply) -> Response {
    scim_response(reply.status, reply.body.as_ref(), reply.location.as_deref())
}

fn method_not_allowed(allowed: &'static str) -> Response {
    let mut resp = error_response(&scim_error(
        StatusCode::METHOD_NOT_ALLOWED,
        None,
        "method not allowed",
    ));
    resp.headers_mut()
        .insert(ALLOW, HeaderValue::from_static(allowed));
    resp
}

fn blocked_response(blocked: Blocked) -> Response {
    match blocked {
        Blocked::Banned { retry_after } => {
            let mut error = scim_error(
                StatusCode::TOO_MANY_REQUESTS,
                None,
                "too many failed requests",
            );
            error.retry_after = Some(retry_seconds(retry_after));
            error_response(&error)
        }
        Blocked::Unavailable => error_response(&scim_error(
            StatusCode::SERVICE_UNAVAILABLE,
            None,
            "authentication is unavailable",
        )),
    }
}

/// The caller of the request: the source must not be banned, the bearer token must open a SCIM
/// provider. A token that does not count against the source until it fails with 401.
async fn authenticated<S: ScimFlows, T: FailureGate>(
    state: &ScimState<S, T>,
    parts: &Parts,
    route: &str,
) -> Result<ScimCaller, Early> {
    let ctx = public_context(parts, &state.edge, route)?;
    state
        .throttle
        .admit(&ctx, THROTTLE_NAME)
        .await
        .map_err(|blocked| early(blocked_response(blocked)))?;
    let outcome = match credentials(&parts.headers) {
        Ok(Some(Credentials::Bearer(token))) => state.scim.authenticate(&token, &ctx).await,
        _ => Err(scim_error(
            StatusCode::UNAUTHORIZED,
            None,
            "authentication failed",
        )),
    };
    match outcome {
        Ok(caller) => Ok(caller),
        Err(error) => {
            if error.status == StatusCode::UNAUTHORIZED.as_u16() {
                state.throttle.count_failure(&ctx, THROTTLE_NAME).await;
            }
            Err(early(error_response(&error)))
        }
    }
}

async fn json_body(body: Body) -> Result<Value, ScimHttpError> {
    let bytes = axum::body::to_bytes(body, BODY_LIMIT).await.map_err(|_| {
        scim_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            None,
            "the request body is too large",
        )
    })?;
    serde_json::from_slice(&bytes).map_err(|_| {
        scim_error(
            StatusCode::BAD_REQUEST,
            Some("invalidSyntax"),
            "the body is not valid JSON",
        )
    })
}

fn list_params(parts: &Parts) -> Result<ListParams, ScimHttpError> {
    let pairs = form_pairs(parts.uri.query().unwrap_or("").as_bytes());
    let number = |name: &str| -> Result<Option<i64>, ScimHttpError> {
        only(&pairs, name)
            .map(|raw| {
                raw.parse().map_err(|_| {
                    scim_error(
                        StatusCode::BAD_REQUEST,
                        Some("invalidValue"),
                        "a paging value is not a number",
                    )
                })
            })
            .transpose()
    };
    Ok(ListParams {
        filter: only(&pairs, "filter").map(str::to_owned),
        start_index: number("startIndex")?,
        count: number("count")?,
    })
}

async fn operation(
    parts: &Parts,
    body: Body,
    id: Option<String>,
) -> Result<Option<ScimOp>, ScimHttpError> {
    let op = match (&parts.method, id) {
        (&Method::GET, None) => ScimOp::List(list_params(parts)?),
        (&Method::POST, None) => ScimOp::Create(json_body(body).await?),
        (&Method::GET, Some(id)) => ScimOp::Get(id),
        (&Method::PUT, Some(id)) => ScimOp::Replace(id, json_body(body).await?),
        (&Method::PATCH, Some(id)) => ScimOp::Patch(id, json_body(body).await?),
        (&Method::DELETE, Some(id)) => ScimOp::Delete(id),
        _ => return Ok(None),
    };
    Ok(Some(op))
}

fn allowed_methods(id: &Option<String>) -> &'static str {
    if id.is_some() {
        ITEM_METHODS
    } else {
        COLLECTION_METHODS
    }
}

async fn serve_resource<S: ScimFlows, T: FailureGate>(
    group: Group<S, T>,
    id: Option<String>,
    req: Request,
) -> Response {
    let (parts, body) = req.into_parts();
    let allowed = allowed_methods(&id);
    let route = if id.is_some() {
        "/scim/v2/{resource}/{id}"
    } else {
        "/scim/v2/{resource}"
    };
    let caller = match authenticated(&group.state, &parts, route).await {
        Ok(caller) => caller,
        Err(refused) => return *refused,
    };
    let op = match operation(&parts, body, id).await {
        Ok(Some(op)) => op,
        Ok(None) => return method_not_allowed(allowed),
        Err(error) => return error_response(&error),
    };
    match group.state.scim.handle(&caller, group.resource, op).await {
        Ok(reply) => reply_response(&reply),
        Err(error) => error_response(&error),
    }
}

async fn collection<S: ScimFlows, T: FailureGate>(
    State(group): State<Group<S, T>>,
    req: Request,
) -> Response {
    serve_resource(group, None, req).await
}

async fn item<S: ScimFlows, T: FailureGate>(
    State(group): State<Group<S, T>>,
    Path(id): Path<String>,
    req: Request,
) -> Response {
    serve_resource(group, Some(id), req).await
}

fn document<S: ScimFlows>(scim: &S, which: Document) -> Value {
    match which {
        Document::ServiceProviderConfig => scim.service_provider_config(),
        Document::Schemas => scim.schemas(),
        Document::ResourceTypes => scim.resource_types(),
    }
}

/// The one entry of a ListResponse whose `id` is `id`.
fn entry_of(list: &Value, id: &str) -> Option<Value> {
    list.get("Resources")?
        .as_array()?
        .iter()
        .find(|entry| entry.get("id").and_then(Value::as_str) == Some(id))
        .cloned()
}

async fn serve_document<S: ScimFlows, T: FailureGate>(
    discovery: Discovery<S, T>,
    id: Option<String>,
    req: Request,
) -> Response {
    let (parts, _) = req.into_parts();
    let caller = authenticated(&discovery.state, &parts, "/scim/v2/discovery").await;
    if let Err(refused) = caller {
        return *refused;
    }
    if parts.method != Method::GET {
        return method_not_allowed(DISCOVERY_METHODS);
    }
    let whole = document(discovery.state.scim.as_ref(), discovery.document);
    match id {
        None => scim_response(200, Some(&whole), None),
        Some(id) => match entry_of(&whole, &id) {
            Some(entry) => scim_response(200, Some(&entry), None),
            None => error_response(&scim_error(
                StatusCode::NOT_FOUND,
                None,
                "resource not found",
            )),
        },
    }
}

async fn whole<S: ScimFlows, T: FailureGate>(
    State(discovery): State<Discovery<S, T>>,
    req: Request,
) -> Response {
    serve_document(discovery, None, req).await
}

async fn described<S: ScimFlows, T: FailureGate>(
    State(discovery): State<Discovery<S, T>>,
    Path(id): Path<String>,
    req: Request,
) -> Response {
    serve_document(discovery, Some(id), req).await
}
