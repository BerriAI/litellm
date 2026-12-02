//! `/v1/workflows/runs` (design §8.23.14): create, list, read and patch runs, append and list
//! their events and messages. Every reply is private.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::{ConnectInfo, Path, Request, State};
use axum::response::Response;
use axum::routing::get;
use http::request::Parts;
use http::{HeaderValue, StatusCode, header};
use litellm_app::auth::Principal;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::platform::workflows::{
    NewEventRequest, NewMessageRequest, NewRunRequest, RunListQuery, RunPatch,
    WORKFLOW_EVENTS_DEFAULT, WORKFLOW_MESSAGES_DEFAULT, WORKFLOW_RUNS_DEFAULT, WorkflowError,
    WorkflowEvent, WorkflowFlows, WorkflowMessage, WorkflowRun,
};
use litellm_domain::ids::WorkflowRunId;
use litellm_domain::platform::workflow::RunStatus;
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value, json};

use crate::auth::credentials;
use crate::client_ip::{TrustedProxies, request_context};
use crate::error::ErrorProtocol;
use crate::inference::fail;
use crate::ops::json_response;
use crate::session::{form_pairs, only};

const PATH: &str = "/v1/workflows/runs";
const BODY_LIMIT: usize = 2 * 1024 * 1024;
const QUERY_NAMES: [&str; 3] = ["workflow_type", "status", "limit"];

pub struct WorkflowsApi<A: ApiAuthentication, S> {
    pub auth: Arc<A>,
    pub service: Arc<S>,
    pub trusted_proxies: TrustedProxies,
    pub identity_header_names: Vec<String>,
    pub webhook_header_names: Vec<String>,
}

pub fn router<A, S>(api: WorkflowsApi<A, S>) -> Router
where
    A: ApiAuthentication + 'static,
    S: WorkflowFlows,
{
    Router::new()
        .route(PATH, get(list_runs::<A, S>).post(create_run::<A, S>))
        .route(
            "/v1/workflows/runs/{id}",
            get(get_run::<A, S>).patch(update_run::<A, S>),
        )
        .route(
            "/v1/workflows/runs/{id}/events",
            get(list_events::<A, S>).post(append_event::<A, S>),
        )
        .route(
            "/v1/workflows/runs/{id}/messages",
            get(list_messages::<A, S>).post(append_message::<A, S>),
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

fn failure(error: &WorkflowError) -> Response {
    let message = error.to_string();
    match error {
        WorkflowError::NotFound => refusal(
            StatusCode::NOT_FOUND,
            "not_found_error",
            "not_found",
            &message,
        ),
        WorkflowError::Forbidden => refusal(
            StatusCode::FORBIDDEN,
            "permission_error",
            "forbidden",
            &message,
        ),
        WorkflowError::TooLarge => refusal(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            "workflow_too_large",
            &message,
        ),
        WorkflowError::InvalidName => bad("invalid_name", &message),
        WorkflowError::InvalidLimit => bad("invalid_limit", &message),
        WorkflowError::EmptyUpdate => bad("empty_update", &message),
        WorkflowError::Unavailable => refusal(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "workflows_unavailable",
            &message,
        ),
    }
}

/// A run as both the data plane and the management API show it.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct WorkflowRunView {
    pub run_id: String,
    pub session_id: String,
    pub workflow_type: String,
    pub status: String,
    #[schema(value_type = Object, nullable)]
    pub input: Option<Value>,
    #[schema(value_type = Object, nullable)]
    pub output: Option<Value>,
    #[schema(value_type = Object, nullable)]
    pub metadata: Option<Value>,
    pub created_by: String,
    pub team_id: String,
    pub created_at: String,
    pub updated_at: String,
}

impl WorkflowRunView {
    pub(crate) fn of(run: &WorkflowRun) -> WorkflowRunView {
        WorkflowRunView {
            run_id: run.id.to_string(),
            session_id: run.session_id.clone(),
            workflow_type: run.workflow_type.clone(),
            status: run.status.clone(),
            input: run.input.clone(),
            output: run.output.clone(),
            metadata: run.metadata.clone(),
            created_by: run.owner_principal.clone(),
            team_id: run.team.to_string(),
            created_at: run.created_at.to_string(),
            updated_at: run.updated_at.to_string(),
        }
    }
}

/// One event of a run's log.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct WorkflowEventView {
    pub event_id: String,
    pub run_id: String,
    pub event_type: String,
    pub step_name: String,
    pub sequence_number: u64,
    #[schema(value_type = Object, nullable)]
    pub data: Option<Value>,
    pub created_at: String,
}

impl WorkflowEventView {
    pub(crate) fn of(event: &WorkflowEvent) -> WorkflowEventView {
        WorkflowEventView {
            event_id: event.id.to_string(),
            run_id: event.run.to_string(),
            event_type: event.event_type.clone(),
            step_name: event.step_name.clone(),
            sequence_number: event.sequence,
            data: event.data.clone(),
            created_at: event.created_at.to_string(),
        }
    }
}

/// One message of a run's conversation.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct WorkflowMessageView {
    pub message_id: String,
    pub run_id: String,
    pub role: String,
    pub content: String,
    pub sequence_number: u64,
    pub session_id: Option<String>,
    pub created_at: String,
}

impl WorkflowMessageView {
    pub(crate) fn of(message: &WorkflowMessage) -> WorkflowMessageView {
        WorkflowMessageView {
            message_id: message.id.to_string(),
            run_id: message.run.to_string(),
            role: message.role.clone(),
            content: message.content.clone(),
            sequence_number: message.sequence,
            session_id: message.session_id.clone(),
            created_at: message.created_at.to_string(),
        }
    }
}

fn run_json(run: &WorkflowRun) -> Value {
    crate::admin::shape(&WorkflowRunView::of(run))
}

fn event_json(event: &WorkflowEvent) -> Value {
    crate::admin::shape(&WorkflowEventView::of(event))
}

fn message_json(message: &WorkflowMessage) -> Value {
    crate::admin::shape(&WorkflowMessageView::of(message))
}

async fn authenticate<A, S>(
    api: &WorkflowsApi<A, S>,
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

fn object<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<Value>, D::Error> {
    Option::<Map<String, Value>>::deserialize(deserializer).map(|map| map.map(Value::Object))
}

#[derive(Deserialize)]
struct RunBody {
    workflow_type: String,
    #[serde(default, deserialize_with = "object")]
    input: Option<Value>,
    #[serde(default, deserialize_with = "object")]
    metadata: Option<Value>,
}

#[derive(Deserialize)]
struct PatchBody {
    #[serde(default)]
    status: Option<String>,
    #[serde(default, deserialize_with = "object")]
    output: Option<Value>,
    #[serde(default, deserialize_with = "object")]
    metadata: Option<Value>,
}

#[derive(Deserialize)]
struct EventBody {
    event_type: String,
    step_name: String,
    #[serde(default, deserialize_with = "object")]
    data: Option<Value>,
}

#[derive(Deserialize)]
struct MessageBody {
    role: String,
    content: String,
    #[serde(default)]
    session_id: Option<String>,
}

async fn body_of<T: for<'de> Deserialize<'de>>(body: Body) -> Result<T, Box<Response>> {
    let bytes = to_bytes(body, BODY_LIMIT)
        .await
        .map_err(|_| Box::new(failure(&WorkflowError::TooLarge)))?;
    serde_json::from_slice(&bytes).map_err(|_| {
        Box::new(bad(
            "invalid_body",
            "the body is not a valid workflow request",
        ))
    })
}

fn run_id(text: &str) -> Result<WorkflowRunId, Box<Response>> {
    text.parse::<WorkflowRunId>()
        .map_err(|_| Box::new(failure(&WorkflowError::NotFound)))
}

fn limit_of(raw: Option<&str>, default: u64) -> Result<u64, Box<Response>> {
    let pairs = form_pairs(raw.unwrap_or("").as_bytes());
    if pairs.iter().filter(|(key, _)| key == "limit").count() > 1 {
        return Err(Box::new(bad(
            "invalid_query",
            "a query parameter is given more than once",
        )));
    }
    match only(&pairs, "limit") {
        None => Ok(default),
        Some(text) => text
            .parse::<u64>()
            .map_err(|_| Box::new(failure(&WorkflowError::InvalidLimit))),
    }
}

fn run_query(raw: Option<&str>) -> Result<RunListQuery, Box<Response>> {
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
    let statuses = only(&pairs, "status")
        .map(|text| {
            text.split(',')
                .map(|status| status.trim().to_owned())
                .collect()
        })
        .unwrap_or_default();
    Ok(RunListQuery {
        workflow_type: only(&pairs, "workflow_type")
            .filter(|text| !text.is_empty())
            .map(str::to_owned),
        statuses,
        limit: limit_of(raw, WORKFLOW_RUNS_DEFAULT)?,
    })
}

async fn create_run<A, S>(State(api): State<Arc<WorkflowsApi<A, S>>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: WorkflowFlows,
{
    let (parts, body) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    let body: RunBody = match body_of(body).await {
        Ok(body) => body,
        Err(response) => return *response,
    };
    let request = NewRunRequest {
        workflow_type: body.workflow_type,
        input: body.input,
        metadata: body.metadata,
    };
    match api.service.create_run(&principal, request).await {
        Ok(run) => private(json_response(StatusCode::OK, &run_json(&run))),
        Err(error) => failure(&error),
    }
}

async fn list_runs<A, S>(State(api): State<Arc<WorkflowsApi<A, S>>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: WorkflowFlows,
{
    let (parts, _) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    let query = match run_query(parts.uri.query()) {
        Ok(query) => query,
        Err(response) => return *response,
    };
    match api.service.list_runs(&principal, query).await {
        Ok(runs) => {
            let listed: Vec<Value> = runs.iter().map(run_json).collect();
            let body = json!({"runs": listed, "count": listed.len()});
            private(json_response(StatusCode::OK, &body))
        }
        Err(error) => failure(&error),
    }
}

async fn get_run<A, S>(
    State(api): State<Arc<WorkflowsApi<A, S>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: WorkflowFlows,
{
    let (parts, _) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    let id = match run_id(&id) {
        Ok(id) => id,
        Err(response) => return *response,
    };
    match api.service.get_run(&principal, id).await {
        Ok(detail) => {
            let mut body = run_json(&detail.run);
            if let Some(fields) = body.as_object_mut() {
                let latest: Vec<Value> = detail.latest_event.iter().map(event_json).collect();
                fields.insert("events".to_owned(), Value::Array(latest));
            }
            private(json_response(StatusCode::OK, &body))
        }
        Err(error) => failure(&error),
    }
}

async fn update_run<A, S>(
    State(api): State<Arc<WorkflowsApi<A, S>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: WorkflowFlows,
{
    let (parts, body) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    let id = match run_id(&id) {
        Ok(id) => id,
        Err(response) => return *response,
    };
    let body: PatchBody = match body_of(body).await {
        Ok(body) => body,
        Err(response) => return *response,
    };
    let status = match body.status.as_deref().map(RunStatus::parse) {
        Some(None) => return bad("invalid_status", "the status is not a run status"),
        Some(Some(status)) => Some(status),
        None => None,
    };
    let patch = RunPatch {
        status,
        output: body.output,
        metadata: body.metadata,
    };
    match api.service.update_run(&principal, id, patch).await {
        Ok(run) => private(json_response(StatusCode::OK, &run_json(&run))),
        Err(error) => failure(&error),
    }
}

async fn append_event<A, S>(
    State(api): State<Arc<WorkflowsApi<A, S>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: WorkflowFlows,
{
    let (parts, body) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    let id = match run_id(&id) {
        Ok(id) => id,
        Err(response) => return *response,
    };
    let body: EventBody = match body_of(body).await {
        Ok(body) => body,
        Err(response) => return *response,
    };
    let request = NewEventRequest {
        event_type: body.event_type,
        step_name: body.step_name,
        data: body.data,
    };
    match api.service.append_event(&principal, id, request).await {
        Ok(event) => private(json_response(StatusCode::OK, &event_json(&event))),
        Err(error) => failure(&error),
    }
}

async fn list_events<A, S>(
    State(api): State<Arc<WorkflowsApi<A, S>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: WorkflowFlows,
{
    let (parts, _) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    let id = match run_id(&id) {
        Ok(id) => id,
        Err(response) => return *response,
    };
    let limit = match limit_of(parts.uri.query(), WORKFLOW_EVENTS_DEFAULT) {
        Ok(limit) => limit,
        Err(response) => return *response,
    };
    match api.service.list_events(&principal, id, limit).await {
        Ok(events) => {
            let listed: Vec<Value> = events.iter().map(event_json).collect();
            let body = json!({"events": listed, "count": listed.len()});
            private(json_response(StatusCode::OK, &body))
        }
        Err(error) => failure(&error),
    }
}

async fn append_message<A, S>(
    State(api): State<Arc<WorkflowsApi<A, S>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: WorkflowFlows,
{
    let (parts, body) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    let id = match run_id(&id) {
        Ok(id) => id,
        Err(response) => return *response,
    };
    let body: MessageBody = match body_of(body).await {
        Ok(body) => body,
        Err(response) => return *response,
    };
    let request = NewMessageRequest {
        role: body.role,
        content: body.content,
        session_id: body.session_id,
    };
    match api.service.append_message(&principal, id, request).await {
        Ok(message) => private(json_response(StatusCode::OK, &message_json(&message))),
        Err(error) => failure(&error),
    }
}

async fn list_messages<A, S>(
    State(api): State<Arc<WorkflowsApi<A, S>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: WorkflowFlows,
{
    let (parts, _) = req.into_parts();
    let principal = match authenticate(&api, &parts).await {
        Ok(principal) => principal,
        Err(response) => return *response,
    };
    let id = match run_id(&id) {
        Ok(id) => id,
        Err(response) => return *response,
    };
    let limit = match limit_of(parts.uri.query(), WORKFLOW_MESSAGES_DEFAULT) {
        Ok(limit) => limit,
        Err(response) => return *response,
    };
    match api.service.list_messages(&principal, id, limit).await {
        Ok(messages) => {
            let listed: Vec<Value> = messages.iter().map(message_json).collect();
            let body = json!({"messages": listed, "count": listed.len()});
            private(json_response(StatusCode::OK, &body))
        }
        Err(error) => failure(&error),
    }
}
