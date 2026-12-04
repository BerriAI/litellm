//! The gateway API of harness sessions (design §8.23.6): create, read, end, turns over SSE,
//! approvals, interrupt, workspace files and the harness listing. Every route authenticates as an
//! inference caller before the body is read, and a session key is refused on all of them: only
//! the caller that started a session drives it. The session key itself works on the inference
//! routes under `/harness/v1` and nowhere else.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::str::FromStr;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{ConnectInfo, Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use bytes::Bytes;
use futures_util::StreamExt;
use http::{HeaderValue, StatusCode, header};
use litellm_app::admission::AdmissionFailure;
use litellm_app::auth::AuthError;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::platform::error::PlatformError;
use litellm_app::sandbox::{
    CreateSession, HarnessFlows, SessionCaller, SessionError, StoredHarnessSession, TurnInput,
};
use litellm_domain::ids::{HarnessSessionId, SandboxProfileId};
use litellm_domain::sandbox::harness::{Harness, Permission, SessionRequest};
use litellm_domain::sandbox::harness_wire::HarnessEventWire;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use crate::auth::credentials;
use crate::client_ip::{TrustedProxies, request_context};
use crate::error::ErrorProtocol;
use crate::inference::{detached, fail};
use crate::ops::json_response;

const SESSIONS: &str = "/v1/harness/sessions";
const SESSION: &str = "/v1/harness/sessions/{id}";
const TURNS: &str = "/v1/harness/sessions/{id}/turns";
const APPROVAL: &str = "/v1/harness/sessions/{id}/approvals/{approval_id}";
const INTERRUPT: &str = "/v1/harness/sessions/{id}/interrupt";
const FILE: &str = "/v1/harness/sessions/{id}/files/{path}";
const CAPABILITIES: &str = "/v1/harness/capabilities";

pub struct HarnessApi<A: ApiAuthentication, S> {
    pub auth: Arc<A>,
    pub service: Arc<S>,
    pub trusted_proxies: TrustedProxies,
    pub identity_header_names: Vec<String>,
    pub webhook_header_names: Vec<String>,
    pub max_body_bytes: usize,
    pub tasks: TaskTracker,
    /// The parent of the end of every turn stream: once it is cancelled the streams end, which
    /// the turn pump treats as the caller leaving (it interrupts the turn and settles partial
    /// evidence), so a signalled server leaves within its grace (plan P9 Task 54).
    pub shutdown: CancellationToken,
}

pub fn router<A, S>(api: HarnessApi<A, S>) -> Router
where
    A: ApiAuthentication + 'static,
    S: HarnessFlows + 'static,
{
    Router::new()
        .route(SESSIONS, post(create::<A, S>))
        .route(SESSION, get(read::<A, S>).delete(end::<A, S>))
        .route(TURNS, post(turn::<A, S>))
        .route(APPROVAL, post(approve::<A, S>))
        .route(INTERRUPT, post(interrupt::<A, S>))
        .route("/v1/harness/sessions/{id}/files/{*path}", get(file::<A, S>))
        .route(CAPABILITIES, get(capabilities::<A, S>))
        .with_state(Arc::new(api))
}

fn app_error(error: SessionError) -> AppError {
    match error {
        SessionError::NotFound => AppError::NotFound,
        SessionError::Forbidden => AppError::Auth(AuthError::Forbidden),
        SessionError::Invalid(reason) => AppError::InvalidRequest { reason },
        refused @ (SessionError::SandboxUnavailable | SessionError::Unpriced) => {
            tracing::warn!(event = "harness_sandbox_refused", reason = %refused);
            AppError::Platform(PlatformError::SandboxUnavailable)
        }
        SessionError::QuotaExceeded { retry_after } => {
            AppError::Platform(PlatformError::QueueFull { retry_after })
        }
        SessionError::SessionStateLost => AppError::Platform(PlatformError::SessionStateLost),
        SessionError::BudgetExceeded | SessionError::NoTurnBudget => {
            AppError::Platform(PlatformError::SandboxBudgetExceeded)
        }
        SessionError::TurnInProgress => AppError::Platform(PlatformError::TurnInProgress),
        SessionError::Unavailable => AppError::Admission(AdmissionFailure::PersistenceUnavailable),
    }
}

fn refused(error: AppError) -> Response {
    fail(&error, ErrorProtocol::OpenAi)
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

fn session_id(text: &str) -> Result<HarnessSessionId, AppError> {
    HarnessSessionId::from_str(text).map_err(|_| AppError::NotFound)
}

async fn authenticate<A, S>(
    api: &HarnessApi<A, S>,
    parts: &http::request::Parts,
    route: &str,
) -> Result<SessionCaller, AppError>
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
        route,
        &api.identity_header_names,
        &api.webhook_header_names,
    );
    let principal = api
        .auth
        .authenticate_inference(creds.as_ref(), &ctx)
        .await?;
    Ok(SessionCaller::from_principal(&principal))
}

async fn json_body<T, A, S>(api: &HarnessApi<A, S>, body: Body) -> Result<T, AppError>
where
    T: serde::de::DeserializeOwned,
    A: ApiAuthentication + 'static,
{
    let limit = api.max_body_bytes;
    let bytes = axum::body::to_bytes(body, limit)
        .await
        .map_err(|_| AppError::PayloadTooLarge { limit_bytes: limit })?;
    serde_json::from_slice(&bytes).map_err(|_| invalid("the request does not match the schema"))
}

fn session_json(session: &StoredHarnessSession) -> Value {
    json!({
        "id": session.id.to_string(),
        "object": "harness.session",
        "harness": session.harness.as_str(),
        "profile": session.profile.to_string(),
        "status": session.status.name(),
        "native_session_id": session.native_session_id,
        "created_at": session.created_at.to_string(),
        "expires_at": session.expires_at.to_string(),
        "last_turn_at": session.last_turn_at.map(|at| at.to_string()),
        "turns": session.billed_turns,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateBody {
    harness: String,
    profile: String,
    model: String,
    permissions: Option<String>,
    max_turns: Option<u32>,
    timeout_s: Option<u32>,
}

impl CreateBody {
    fn into_request(self) -> Result<CreateSession, AppError> {
        let harness = Harness::from_str(&self.harness).map_err(|()| invalid("unknown harness"))?;
        let permissions = match self.permissions {
            Some(text) => {
                Permission::from_str(&text).map_err(|()| invalid("unknown permissions"))?
            }
            None => Permission::ReadOnly,
        };
        let profile =
            SandboxProfileId::from_str(&self.profile).map_err(|_| invalid("unknown profile"))?;
        if self.model.trim().is_empty() {
            return Err(invalid("a session names the model it runs"));
        }
        Ok(CreateSession {
            request: SessionRequest {
                harness,
                permissions,
                max_turns: self.max_turns,
                timeout_seconds: self.timeout_s,
                structured_output: false,
                custom_tools: false,
                skills: false,
                disable_tools: false,
                resume: false,
            },
            profile,
            models: vec![self.model],
            model_group: None,
        })
    }
}

async fn create<A, S>(State(api): State<Arc<HarnessApi<A, S>>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: HarnessFlows + 'static,
{
    let (parts, body) = req.into_parts();
    let caller = match authenticate(&api, &parts, SESSIONS).await {
        Ok(authenticated) => authenticated,
        Err(error) => return refused(error),
    };
    let request = match json_body::<CreateBody, _, _>(&api, body)
        .await
        .and_then(CreateBody::into_request)
    {
        Ok(request) => request,
        Err(error) => return refused(error),
    };
    let service = Arc::clone(&api.service);
    let finished = detached(
        &api.tasks,
        async move { service.create(&caller, request).await },
    )
    .await;
    match finished {
        Ok(Ok(session)) => json_response(StatusCode::CREATED, &session_json(&session)),
        Ok(Err(error)) => refused(app_error(error)),
        Err(error) => refused(error),
    }
}

async fn read<A, S>(
    State(api): State<Arc<HarnessApi<A, S>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: HarnessFlows + 'static,
{
    let (parts, _) = req.into_parts();
    let caller = match authenticate(&api, &parts, SESSION).await {
        Ok(authenticated) => authenticated,
        Err(error) => return refused(error),
    };
    let id = match session_id(&id) {
        Ok(id) => id,
        Err(error) => return refused(error),
    };
    match api.service.get(&caller, id).await {
        Ok(session) => json_response(StatusCode::OK, &session_json(&session)),
        Err(error) => refused(app_error(error)),
    }
}

async fn end<A, S>(
    State(api): State<Arc<HarnessApi<A, S>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: HarnessFlows + 'static,
{
    let (parts, _) = req.into_parts();
    let caller = match authenticate(&api, &parts, SESSION).await {
        Ok(authenticated) => authenticated,
        Err(error) => return refused(error),
    };
    let id = match session_id(&id) {
        Ok(id) => id,
        Err(error) => return refused(error),
    };
    let service = Arc::clone(&api.service);
    let finished = detached(&api.tasks, async move { service.delete(&caller, id).await }).await;
    match finished {
        Ok(Ok(())) => json_response(
            StatusCode::OK,
            &json!({"id": id.to_string(), "object": "harness.session", "deleted": true}),
        ),
        Ok(Err(error)) => refused(app_error(error)),
        Err(error) => refused(error),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TurnBody {
    prompt: String,
    max_turns: Option<u32>,
    timeout_s: Option<u32>,
}

fn frame(event: &HarnessEventWire) -> Option<Bytes> {
    let value = serde_json::to_value(event).ok()?;
    let name = value.get("type")?.as_str()?;
    Some(Bytes::from(format!("event: {name}\ndata: {value}\n\n")))
}

async fn turn<A, S>(
    State(api): State<Arc<HarnessApi<A, S>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: HarnessFlows + 'static,
{
    let (parts, body) = req.into_parts();
    let caller = match authenticate(&api, &parts, TURNS).await {
        Ok(authenticated) => authenticated,
        Err(error) => return refused(error),
    };
    let id = match session_id(&id) {
        Ok(id) => id,
        Err(error) => return refused(error),
    };
    let turn = match json_body::<TurnBody, _, _>(&api, body).await {
        Ok(turn) if !turn.prompt.trim().is_empty() => turn,
        Ok(_) => return refused(invalid("a turn needs a prompt")),
        Err(error) => return refused(error),
    };
    let input = TurnInput {
        prompt: turn.prompt,
        max_turns: turn.max_turns,
        timeout_secs: turn.timeout_s,
    };
    let service = Arc::clone(&api.service);
    let started = detached(
        &api.tasks,
        async move { service.turn(&caller, id, input).await },
    )
    .await;
    let events = match started {
        Ok(Ok(events)) => events,
        Ok(Err(error)) => return refused(app_error(error)),
        Err(error) => return refused(error),
    };
    let frames = events
        .take_until(api.shutdown.child_token().cancelled_owned())
        .filter_map(|event| std::future::ready(frame(&event)))
        .map(Ok::<Bytes, Infallible>);
    let mut response = Response::new(Body::from_stream(frames));
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    response
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ApprovalBody {
    allow: bool,
    reason: Option<String>,
}

async fn approve<A, S>(
    State(api): State<Arc<HarnessApi<A, S>>>,
    Path((id, approval)): Path<(String, String)>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: HarnessFlows + 'static,
{
    let (parts, body) = req.into_parts();
    let caller = match authenticate(&api, &parts, APPROVAL).await {
        Ok(authenticated) => authenticated,
        Err(error) => return refused(error),
    };
    let id = match session_id(&id) {
        Ok(id) => id,
        Err(error) => return refused(error),
    };
    let answer = match json_body::<ApprovalBody, _, _>(&api, body).await {
        Ok(answer) => answer,
        Err(error) => return refused(error),
    };
    match api
        .service
        .answer_approval(&caller, id, &approval, answer.allow, answer.reason)
        .await
    {
        Ok(()) => json_response(
            StatusCode::OK,
            &json!({"approval_id": approval, "allow": answer.allow}),
        ),
        Err(error) => refused(app_error(error)),
    }
}

async fn interrupt<A, S>(
    State(api): State<Arc<HarnessApi<A, S>>>,
    Path(id): Path<String>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: HarnessFlows + 'static,
{
    let (parts, _) = req.into_parts();
    let caller = match authenticate(&api, &parts, INTERRUPT).await {
        Ok(authenticated) => authenticated,
        Err(error) => return refused(error),
    };
    let id = match session_id(&id) {
        Ok(id) => id,
        Err(error) => return refused(error),
    };
    match api.service.interrupt(&caller, id).await {
        Ok(session) => json_response(StatusCode::OK, &session_json(&session)),
        Err(error) => refused(app_error(error)),
    }
}

async fn file<A, S>(
    State(api): State<Arc<HarnessApi<A, S>>>,
    Path((id, path)): Path<(String, String)>,
    req: Request,
) -> Response
where
    A: ApiAuthentication + 'static,
    S: HarnessFlows + 'static,
{
    let (parts, _) = req.into_parts();
    let caller = match authenticate(&api, &parts, FILE).await {
        Ok(authenticated) => authenticated,
        Err(error) => return refused(error),
    };
    let id = match session_id(&id) {
        Ok(id) => id,
        Err(error) => return refused(error),
    };
    match api.service.read_file(&caller, id, &path).await {
        Ok(bytes) => {
            let mut response = Response::new(Body::from(bytes));
            response.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            );
            response
        }
        Err(error) => refused(app_error(error)),
    }
}

async fn capabilities<A, S>(State(api): State<Arc<HarnessApi<A, S>>>, req: Request) -> Response
where
    A: ApiAuthentication + 'static,
    S: HarnessFlows + 'static,
{
    let (parts, _) = req.into_parts();
    let caller = match authenticate(&api, &parts, CAPABILITIES).await {
        Ok(authenticated) => authenticated,
        Err(error) => return refused(error),
    };
    match api.service.harnesses(&caller).await {
        Ok(harnesses) => {
            let data: Vec<Value> = harnesses
                .into_iter()
                .map(|harness| {
                    let caps = harness.capabilities();
                    json!({
                        "harness": harness.as_str(),
                        "structured_output": caps.structured_output,
                        "tool_approval": caps.tool_approval,
                        "tool_filtering": caps.tool_filtering,
                        "history": caps.history,
                        "custom_tools": caps.custom_tools,
                        "skills": caps.skills,
                        "resume": caps.resume,
                        "permission_modes": caps
                            .permission_modes
                            .iter()
                            .map(Permission::as_str)
                            .collect::<Vec<_>>(),
                    })
                })
                .collect();
            json_response(StatusCode::OK, &json!({"object": "list", "data": data}))
        }
        Err(error) => refused(app_error(error)),
    }
}
