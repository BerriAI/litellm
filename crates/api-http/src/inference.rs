//! The inference surface over HTTP (design §4.3, §8.4.2.4, §8.11, appendix A.2; plan Task 25):
//! the call routes, `/v1/models`, the Azure-style aliases, the unauthenticated `event_logging`
//! route and the health routes of [`crate::ops`].
//!
//! The edge generates the request id, reads the body under its size limit as it arrives, turns
//! the pipeline's answer into a response, and renders every refusal through [`crate::error`].

pub mod compliance;
pub mod harness;
pub mod traces;

use std::convert::Infallible;
use std::future::Future;
use std::net::SocketAddr;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, Path, Request, State};
use axum::http::request::Parts;
use axum::response::Response;
use axum::routing::{MethodRouter, get, post};
use bytes::BytesMut;
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use litellm_app::agents::{
    AGENT_MODEL_PREFIX, AgentCalls, AgentChatRequest, AgentChatResponse, AgentModelCalls,
    CallerCall,
};
use litellm_app::auth::{AuthError, Principal};
use litellm_app::error::AppError;
use litellm_app::guardrails::resolver::policy_header_values;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::count_tokens::{CountTokens, Counted};
use litellm_app::inference::models::ModelListing;
use litellm_app::inference::utils::Utils;
use litellm_app::inference::{
    CallEndpoint, CallPipeline, CallResponse, ChatEndpoint, CompletionsEndpoint,
    EmbeddingsEndpoint, GenerateContentEndpoint, Inbound, MessagesEndpoint, PipelineServices,
    ResponseBody, ResponseHeaders, ResponsesEndpoint,
};
use litellm_app::mcp::round::{ToolLoopEntry, ToolLoopReply, ToolWire};
use litellm_app::ops::edge::{EventLogGate, EventLogVerdict, SharedStatus};
use litellm_domain::identity::network::{
    HARNESS_CHAT, HARNESS_COMPLETIONS, HARNESS_COUNT_TOKENS, HARNESS_EMBEDDINGS, HARNESS_MESSAGES,
    HARNESS_MODEL, HARNESS_MODELS, HARNESS_RESPONSES,
};
use litellm_domain::ids::RequestId;
use litellm_domain::usage::event::TraceRef;
use litellm_protocol::chat;
use litellm_protocol::utils::{CountMethod, TokenCounterResponse};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio_util::sync::{CancellationToken, DropGuard};
use tokio_util::task::TaskTracker;
use tracing::Instrument;

use crate::auth::{credentials, is_websocket_upgrade, websocket_credentials};
use crate::client_ip::{TrustedProxies, request_context};
use crate::error::{ErrorProtocol, ratelimit_headers, render};
use crate::ops::{DrainState, InFlightGuard, inference_health, json_response};
use crate::realtime::{Realtime, RealtimeEdge};

/// The body `event_logging` accepts, 1 MiB (design §8.23.13).
pub const EVENT_LOGGING_MAX_BYTES: usize = 1_048_576;
const MAX_CLIENT_REQUEST_ID: usize = 128;
const MAX_TRACESTATE_BYTES: usize = 512;
const MAX_TRACESTATE_MEMBERS: usize = 32;
const X_REQUEST_ID: &str = "x-request-id";
const TRACEPARENT: &str = "traceparent";
const TRACESTATE: &str = "tracestate";
const EVENT_LOGGING_PATH: &str = "/api/event_logging/batch";
const CHAT_PATH: &str = "/v1/chat/completions";
const MODELS_PATH: &str = "/v1/models";
const MODEL_PATH: &str = "/v1/models/{id}";
const COUNT_TOKENS_PATH: &str = "/v1/messages/count_tokens";
/// Headers the pipeline never receives: credentials, and the ids this module owns.
const WITHHELD: [&str; 9] = [
    "x-goog-api-key",
    "authorization",
    "proxy-authorization",
    "x-api-key",
    "x-litellm-api-key",
    "cookie",
    X_REQUEST_ID,
    TRACEPARENT,
    TRACESTATE,
];

/// The request headers the authentication methods read besides the credentials: those a trusted
/// proxy sets to identify the caller, and those the custom authentication webhook may receive.
/// Both come from the identity providers' configuration, which changes while the gateway runs.
pub trait AuthHeaderNames: Send + Sync {
    fn identity(&self) -> Vec<String>;

    fn webhook(&self) -> Vec<String>;
}

/// Where the chat route finds the tool loop, which is built after the edge (it needs the MCP
/// gateway): empty until the server sets it, and then every chat request that names MCP tools of
/// this gateway is served by the loop.
#[derive(Clone, Default)]
pub struct ToolLoopSlot(Arc<OnceLock<Arc<dyn ToolLoopEntry>>>);

impl ToolLoopSlot {
    /// Sets the loop once; a second call keeps the first.
    pub fn set(&self, entry: Arc<dyn ToolLoopEntry>) {
        self.0.set(entry).ok();
    }

    fn get(&self) -> Option<&Arc<dyn ToolLoopEntry>> {
        self.0.get()
    }
}

/// The model calls of stored agent definitions (§8.23.7.1): the caller's own chat completion,
/// through the tool loop when the definition offers MCP servers and through the pipeline
/// otherwise, so the caller's key is authenticated, admitted, limited and billed for it like any
/// chat call. A definition asks for no stream, and a streamed answer is refused, never relayed
/// unsettled.
pub struct PipelineAgentModels<A: ApiAuthentication> {
    svc: Arc<PipelineServices<A>>,
    tool_loop: ToolLoopSlot,
}

impl<A: ApiAuthentication> PipelineAgentModels<A> {
    pub fn new(svc: Arc<PipelineServices<A>>, tool_loop: ToolLoopSlot) -> PipelineAgentModels<A> {
        PipelineAgentModels { svc, tool_loop }
    }
}

impl<A: ApiAuthentication + 'static> AgentModelCalls for PipelineAgentModels<A> {
    fn complete(
        &self,
        principal: Arc<Principal>,
        inbound: Inbound,
    ) -> BoxFuture<'static, Result<Value, AppError>> {
        let looped = self
            .tool_loop
            .get()
            .filter(|tool_loop| tool_loop.wants(&inbound.body))
            .cloned();
        let svc = Arc::clone(&self.svc);
        Box::pin(async move {
            let streamed = || AppError::Internal("an agent definition's model call was streamed");
            if let Some(tool_loop) = looped {
                return match tool_loop.serve(ToolWire::Chat, principal, inbound).await? {
                    ToolLoopReply::Complete(value) => Ok(value),
                    ToolLoopReply::Stream(_) => Err(streamed()),
                };
            }
            let pipeline = CallPipeline::<ChatEndpoint, A>::new(svc);
            // The pipeline authenticates the caller again; the definition the call runs for goes
            // with it, so its usage events name the definition as their agent target.
            let response = match principal.agent_target {
                Some(agent) => pipeline.run_for_agent(inbound, agent).await?,
                None => pipeline.run(inbound).await?,
            };
            match response.body {
                ResponseBody::Complete(answer) => serde_json::to_value(answer)
                    .map_err(|_| AppError::Internal("response encoding")),
                ResponseBody::Stream(_) => Err(streamed()),
            }
        })
    }
}

/// The agent path a chat request reaches when its `model` is `a2a/<agent>`: the lookup,
/// authorization, admission and settlement of a call to a registered agent. Without one, such a
/// model is looked up as a model group and is not found.
pub trait AgentChatEntry: Send + Sync {
    fn chat<'a>(
        &'a self,
        principal: &'a Principal,
        request: AgentChatRequest,
    ) -> BoxFuture<'a, Result<AgentChatResponse, AppError>>;
}

impl<S: AgentCalls> AgentChatEntry for S {
    fn chat<'a>(
        &'a self,
        principal: &'a Principal,
        request: AgentChatRequest,
    ) -> BoxFuture<'a, Result<AgentChatResponse, AppError>> {
        Box::pin(AgentCalls::chat(self, principal, request))
    }
}

/// What the HTTP edge needs besides the pipeline's services.
pub struct Edge {
    pub models: Arc<dyn ModelListing>,
    pub event_log: Arc<dyn EventLogGate>,
    pub shared_status: Arc<SharedStatus>,
    pub drain: Arc<DrainState>,
    pub trusted_proxies: TrustedProxies,
    /// The headers the authentication methods read besides the credentials.
    pub auth_headers: Arc<dyn AuthHeaderNames>,
    /// Largest accepted request body (32 MiB by default).
    pub max_body_bytes: usize,
    /// Longest a request body may stay silent before the read is abandoned (408).
    pub body_idle_timeout: Duration,
    /// Longest an authenticated body may take to arrive in total (408).
    pub body_read_timeout: Duration,
    /// The same for the unauthenticated `event_logging` body.
    pub event_logging_body_timeout: Duration,
    /// `[server] drain_token`; without one `/health/drain` does not exist.
    pub drain_token: Option<SecretValue>,
    /// Longest `/health/drain` waits for the work in flight.
    pub drain_timeout: Duration,
    /// The parent of every call's cancellation token: cancelled when the drain ran out of time, so
    /// the calls still running settle as cancelled instead of being left to lease recovery.
    pub shutdown: CancellationToken,
    /// The WebSocket routes and realtime helpers (§8.18.3).
    pub realtime: RealtimeEdge,
    /// Where a chat request for `a2a/<agent>` goes; `None` serves no agent on this route.
    pub agents: Option<Arc<dyn AgentChatEntry>>,
    /// The model and tool loop of the chat route (design §8.10.17).
    pub tool_loop: ToolLoopSlot,
    /// The request log (design §8.26): when set, every request gets a context and one record.
    pub request_log: Option<Arc<litellm_app::request_log::RequestLogHook>>,
    /// The bounds of a RAG query (`[rag]`), which the route checks the request against.
    pub rag_limits: litellm_app::inference::rag::RagQueryLimits,
}

pub(crate) struct Http<A: ApiAuthentication> {
    pub(crate) svc: Arc<PipelineServices<A>>,
    pub(crate) edge: Edge,
}

impl<A: ApiAuthentication + 'static> Http<A> {
    /// The principal of an inference request. Credentials come from the one extraction in
    /// [`crate::auth`], the source IP from the request context's `client_ip`.
    pub(crate) async fn authenticate(
        &self,
        parts: &Parts,
        route: &str,
    ) -> Result<Arc<Principal>, AppError> {
        let creds = if is_websocket_upgrade(&parts.headers) {
            websocket_credentials(&parts.headers)?
        } else {
            credentials(&parts.headers)?
        };
        let ctx = self.context(parts, route)?;
        Ok(self
            .svc
            .auth
            .authenticate_inference(creds.as_ref(), &ctx)
            .await?)
    }

    pub(crate) fn context(
        &self,
        parts: &Parts,
        route: &str,
    ) -> Result<litellm_app::auth::RequestContext, AppError> {
        let peer = parts
            .extensions
            .get::<ConnectInfo<SocketAddr>>()
            .map(|connected| connected.0)
            .ok_or(AppError::Internal("the peer address is not available"))?;
        Ok(request_context(
            parts,
            peer,
            &self.edge.trusted_proxies,
            route,
            &self.edge.auth_headers.identity(),
            &self.edge.auth_headers.webhook(),
        ))
    }
}

/// The routes of the inference surface over `services`, with the pieces of `edge`.
pub fn router<A: ApiAuthentication + 'static>(
    services: Arc<PipelineServices<A>>,
    edge: Edge,
) -> Router {
    let realtime = Arc::new(Realtime::new(&services, &edge.realtime));
    let log = edge
        .request_log
        .clone()
        .map(|hook| crate::request_log_mw::LogEdge::new(hook, edge.trusted_proxies.clone()));
    let http = Arc::new(Http {
        svc: services,
        edge,
    });
    let router = Router::new()
        .route(
            CHAT_PATH,
            call_route::<ChatEndpoint, A>(ErrorProtocol::OpenAi, CHAT_PATH),
        )
        .route(
            "/v1/completions",
            call_route::<CompletionsEndpoint, A>(ErrorProtocol::OpenAi, "/v1/completions"),
        )
        .route(
            "/v1/messages",
            call_route::<MessagesEndpoint, A>(ErrorProtocol::Anthropic, "/v1/messages"),
        )
        .route(
            "/v1/embeddings",
            call_route::<EmbeddingsEndpoint, A>(ErrorProtocol::OpenAi, "/v1/embeddings"),
        )
        .route(
            "/embeddings",
            call_route::<EmbeddingsEndpoint, A>(ErrorProtocol::OpenAi, "/embeddings"),
        )
        .route(
            COUNT_TOKENS_PATH,
            count_tokens_route::<A>(COUNT_TOKENS_PATH),
        )
        .route(
            "/openai/deployments/{model}/chat/completions",
            alias_route::<ChatEndpoint, A>(
                ErrorProtocol::OpenAi,
                "/openai/deployments/{model}/chat/completions",
            ),
        )
        .route(
            "/openai/deployments/{model}/completions",
            alias_route::<CompletionsEndpoint, A>(
                ErrorProtocol::OpenAi,
                "/openai/deployments/{model}/completions",
            ),
        )
        .route(
            "/engines/{model}/chat/completions",
            alias_route::<ChatEndpoint, A>(
                ErrorProtocol::OpenAi,
                "/engines/{model}/chat/completions",
            ),
        )
        .route(
            "/engines/{model}/completions",
            alias_route::<CompletionsEndpoint, A>(
                ErrorProtocol::OpenAi,
                "/engines/{model}/completions",
            ),
        )
        .route(
            "/openai/deployments/{model}/embeddings",
            alias_route::<EmbeddingsEndpoint, A>(
                ErrorProtocol::OpenAi,
                "/openai/deployments/{model}/embeddings",
            ),
        )
        .route(
            "/engines/{model}/embeddings",
            alias_route::<EmbeddingsEndpoint, A>(
                ErrorProtocol::OpenAi,
                "/engines/{model}/embeddings",
            ),
        )
        .route(GEMINI_PATH, gemini_route::<A>(GEMINI_PATH))
        .route(
            GEMINI_UNPREFIXED_PATH,
            gemini_route::<A>(GEMINI_UNPREFIXED_PATH),
        )
        .route("/utils/model_info", get(utils_model_info::<A>))
        .route(
            "/v1/utils/supported_params",
            get(utils_supported_params::<A>),
        )
        .route("/v1/utils/token_counter", post(utils_token_counter::<A>))
        .route(
            UtilCall::Transform.path(),
            utils_route::<A>(UtilCall::Transform),
        )
        .route(
            UtilCall::Tokenize.path(),
            utils_route::<A>(UtilCall::Tokenize),
        )
        .route(
            UtilCall::Detokenize.path(),
            utils_route::<A>(UtilCall::Detokenize),
        )
        .route(UtilCall::Cost.path(), utils_route::<A>(UtilCall::Cost))
        .route(MODELS_PATH, list_models_route::<A>(MODELS_PATH))
        .route("/v1/models/{*id}", get_model_route::<A>(MODEL_PATH))
        .route(EVENT_LOGGING_PATH, post(event_logging::<A>))
        .merge(crate::responses::routes::<A>())
        .merge(crate::files::routes::<A>())
        .merge(crate::media::routes::<A>())
        .merge(crate::decisions::routes::<A>())
        .merge(crate::jobs::routes::<A>())
        .merge(crate::jobs::service_routes::<A>())
        .merge(crate::jobs::run_routes::<A>())
        .merge(crate::resources::routes::<A>())
        .merge(crate::rag::routes::<A>())
        .merge(crate::rag::ingest_routes::<A>())
        .merge(crate::realtime::routes::<A>(realtime))
        .merge(inference_health::<A>())
        .merge(crate::session_summary::routes::<A>())
        .merge(harness_inference::<A>())
        .with_state(Arc::clone(&http))
        .layer(axum::middleware::from_fn_with_state(
            Arc::clone(&http),
            crate::skills_local::intercept::<A>,
        ))
        .layer(axum::middleware::from_fn_with_state(
            Arc::clone(&http),
            crate::passthrough::intercept::<A>,
        ));
    crate::request_log_mw::attach(router, log)
}

/// The inference handlers under `/harness/v1`, the entrypoint of the CLIs a harness session runs.
/// Only a session key reaches them, and a session key reaches nothing else.
fn harness_inference<A: ApiAuthentication + 'static>() -> Router<Arc<Http<A>>> {
    Router::new()
        .route(
            HARNESS_CHAT,
            call_route::<ChatEndpoint, A>(ErrorProtocol::OpenAi, HARNESS_CHAT),
        )
        .route(
            HARNESS_COMPLETIONS,
            call_route::<CompletionsEndpoint, A>(ErrorProtocol::OpenAi, HARNESS_COMPLETIONS),
        )
        .route(
            HARNESS_MESSAGES,
            call_route::<MessagesEndpoint, A>(ErrorProtocol::Anthropic, HARNESS_MESSAGES),
        )
        .route(
            HARNESS_RESPONSES,
            call_route::<ResponsesEndpoint, A>(ErrorProtocol::OpenAi, HARNESS_RESPONSES),
        )
        .route(
            HARNESS_EMBEDDINGS,
            call_route::<EmbeddingsEndpoint, A>(ErrorProtocol::OpenAi, HARNESS_EMBEDDINGS),
        )
        .route(
            HARNESS_COUNT_TOKENS,
            count_tokens_route::<A>(HARNESS_COUNT_TOKENS),
        )
        .route(HARNESS_MODELS, list_models_route::<A>(HARNESS_MODELS))
        .route(
            "/harness/v1/models/{*id}",
            get_model_route::<A>(HARNESS_MODEL),
        )
}

#[derive(Clone, Copy)]
struct Route {
    pattern: &'static str,
    protocol: ErrorProtocol,
    form: StreamForm,
}

/// How the frames of a streamed answer go to the client.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamForm {
    /// Server-sent events, as the pipeline frames them.
    Sse,
    /// One JSON array whose elements are the events (Gemini's `streamGenerateContent` without
    /// `alt=sse`).
    JsonArray,
}

/// What a route's path says about the body: the model, and for Gemini whether it streams.
struct PathBinding {
    model: String,
    stream: Option<bool>,
}

pub(crate) fn call_route<E: CallEndpoint, A: ApiAuthentication + 'static>(
    protocol: ErrorProtocol,
    pattern: &'static str,
) -> MethodRouter<Arc<Http<A>>> {
    let route = Route {
        pattern,
        protocol,
        form: StreamForm::Sse,
    };
    post(move |State(http): State<Arc<Http<A>>>, req: Request| {
        serve::<E, A>(http, req, route, None)
    })
}

pub(crate) fn alias_route<E: CallEndpoint, A: ApiAuthentication + 'static>(
    protocol: ErrorProtocol,
    pattern: &'static str,
) -> MethodRouter<Arc<Http<A>>> {
    let route = Route {
        pattern,
        protocol,
        form: StreamForm::Sse,
    };
    post(
        move |State(http): State<Arc<Http<A>>>, Path(model): Path<String>, req: Request| {
            serve::<E, A>(
                http,
                req,
                route,
                Some(PathBinding {
                    model,
                    stream: None,
                }),
            )
        },
    )
}

/// The ids a client may send: its own request id (kept as a correlation field only) and the
/// W3C trace context. A value that is not valid is ignored, never an error.
struct ClientIds {
    client_request_id: Option<String>,
    traceparent: Option<String>,
    tracestate: Option<String>,
}

impl ClientIds {
    fn of(headers: &HeaderMap) -> ClientIds {
        let traceparent = single(headers, TRACEPARENT).filter(|value| valid_traceparent(value));
        let tracestate = traceparent
            .as_ref()
            .and_then(|_| joined_tracestate(headers));
        ClientIds {
            client_request_id: single(headers, X_REQUEST_ID)
                .filter(|value| value.bytes().all(|byte| byte.is_ascii_graphic()))
                .map(|value| value.chars().take(MAX_CLIENT_REQUEST_ID).collect()),
            traceparent,
            tracestate,
        }
    }
}

/// The value of `name` when it is sent exactly once, as visible ASCII.
fn single(headers: &HeaderMap, name: &str) -> Option<String> {
    let mut values = headers.get_all(name).iter();
    match (values.next(), values.next()) {
        (Some(value), None) => value.to_str().ok().map(str::to_owned),
        _ => None,
    }
}

fn is_lower_hex(text: &str, len: usize) -> bool {
    text.len() == len
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_nonzero(text: &str) -> bool {
    text.bytes().any(|byte| byte != b'0')
}

/// W3C Trace Context `traceparent`: `version-traceid-parentid-flags`, lowercase hex, `ff` is
/// not a version, ids are not all zero, and version `00` has no further field.
fn valid_traceparent(value: &str) -> bool {
    let mut fields = value.split('-');
    let (Some(version), Some(trace), Some(parent), Some(flags)) =
        (fields.next(), fields.next(), fields.next(), fields.next())
    else {
        return false;
    };
    is_lower_hex(version, 2)
        && version != "ff"
        && is_lower_hex(trace, 32)
        && is_nonzero(trace)
        && is_lower_hex(parent, 16)
        && is_nonzero(parent)
        && is_lower_hex(flags, 2)
        && (version != "00" || fields.next().is_none())
}

fn joined_tracestate(headers: &HeaderMap) -> Option<String> {
    let values: Option<Vec<&str>> = headers
        .get_all(TRACESTATE)
        .iter()
        .map(|value| value.to_str().ok())
        .collect();
    let joined = values?.join(",");
    let visible = joined.chars().all(|c| matches!(c, ' '..='~'));
    (!joined.trim().is_empty()
        && visible
        && joined.len() <= MAX_TRACESTATE_BYTES
        && joined.split(',').count() <= MAX_TRACESTATE_MEMBERS)
        .then_some(joined)
}

/// One request's identity at the edge: the id the service generated and what the client sent.
pub(crate) struct Entry {
    request_id: RequestId,
    ids: ClientIds,
}

impl Entry {
    pub(crate) fn request_id(&self) -> RequestId {
        self.request_id
    }

    fn begin<A: ApiAuthentication>(http: &Http<A>, headers: &HeaderMap) -> Entry {
        Entry {
            request_id: RequestId::from_ulid(http.svc.ids.ulid()),
            ids: ClientIds::of(headers),
        }
    }

    fn span(&self, route: &str) -> tracing::Span {
        tracing::info_span!(
            "http.request",
            route,
            request_id = %self.request_id,
            client_request_id = self.ids.client_request_id.as_deref(),
            traceparent = self.ids.traceparent.as_deref(),
            tracestate = self.ids.tracestate.as_deref(),
        )
    }

    /// The headers a pipeline receives for a request that arrived with `headers`.
    pub(crate) fn forwarded_headers(&self, headers: &HeaderMap) -> Vec<(String, String)> {
        forwarded(headers, &self.ids)
    }

    fn stamp(&self, mut response: Response) -> Response {
        if let Ok(value) = HeaderValue::from_str(&self.request_id.to_string()) {
            response
                .headers_mut()
                .insert(HeaderName::from_static(X_REQUEST_ID), value);
        }
        response
    }
}

/// Runs `work` under the span of a new request and stamps its response with the id the service
/// generated for it.
pub(crate) async fn traced<A, F, Fut>(
    http: &Http<A>,
    headers: &HeaderMap,
    route: &str,
    work: F,
) -> Response
where
    A: ApiAuthentication,
    F: FnOnce(Arc<Entry>) -> Fut,
    Fut: Future<Output = Response>,
{
    let entry = Arc::new(Entry::begin(http, headers));
    let response = work(Arc::clone(&entry)).instrument(entry.span(route)).await;
    entry.stamp(response)
}

fn answer((status, headers, body): (StatusCode, HeaderMap, Bytes)) -> Response {
    let mut response = Response::new(Body::from(body));
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    response
}

pub(crate) fn fail(error: &AppError, protocol: ErrorProtocol) -> Response {
    let mut response = answer(render(error, protocol));
    response
        .extensions_mut()
        .insert(crate::request_log_mw::LoggedError::of(error));
    response
}

enum BodyError {
    TooLarge,
    Timeout,
    Unreadable,
}

fn is_length_limit(error: &axum::Error) -> bool {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(current) = source {
        if current.is::<http_body_util::LengthLimitError>() {
            return true;
        }
        source = current.source();
    }
    false
}

/// Reads `body` chunk by chunk and stops at the first byte past `limit`; nothing beyond the
/// limit is ever held. A body that stays silent for `idle`, or that has not arrived completely
/// within `total`, is abandoned. With `keep` false the
/// bytes are counted and dropped.
async fn read_body(
    body: Body,
    headers: &HeaderMap,
    limit: usize,
    idle: Duration,
    total: Duration,
    keep: bool,
) -> Result<Bytes, BodyError> {
    tokio::time::timeout(total, read_chunks(body, headers, limit, idle, keep))
        .await
        .map_err(|_| BodyError::Timeout)?
}

async fn read_chunks(
    body: Body,
    headers: &HeaderMap,
    limit: usize,
    idle: Duration,
    keep: bool,
) -> Result<Bytes, BodyError> {
    let declared = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<usize>().ok());
    if declared.is_some_and(|length| length > limit) {
        return Err(BodyError::TooLarge);
    }
    let mut stream = body.into_data_stream();
    let mut seen = 0usize;
    let mut kept = BytesMut::new();
    while let Some(chunk) = tokio::time::timeout(idle, stream.next())
        .await
        .map_err(|_| BodyError::Timeout)?
    {
        let chunk = chunk.map_err(|error| {
            if is_length_limit(&error) {
                BodyError::TooLarge
            } else {
                BodyError::Unreadable
            }
        })?;
        seen = seen.saturating_add(chunk.len());
        if seen > limit {
            return Err(BodyError::TooLarge);
        }
        if keep {
            kept.extend_from_slice(&chunk);
        }
    }
    Ok(kept.freeze())
}

/// The body of a management request under the edge's size limit and read timeouts.
pub(crate) async fn read_managed_body<A: ApiAuthentication>(
    http: &Http<A>,
    headers: &HeaderMap,
    body: Body,
) -> Result<Bytes, AppError> {
    let limit = http.edge.max_body_bytes;
    read_body(
        body,
        headers,
        limit,
        http.edge.body_idle_timeout,
        http.edge.body_read_timeout,
        true,
    )
    .await
    .map_err(|error| body_failure(&error, limit))
}

/// The body of a passthrough request under the endpoint's own limit and the edge read timeouts.
pub(crate) async fn read_limited_body<A: ApiAuthentication>(
    http: &Http<A>,
    headers: &HeaderMap,
    body: Body,
    limit: usize,
) -> Result<Bytes, AppError> {
    read_body(
        body,
        headers,
        limit,
        http.edge.body_idle_timeout,
        http.edge.body_read_timeout,
        true,
    )
    .await
    .map_err(|error| body_failure(&error, limit))
}

fn body_failure(error: &BodyError, limit: usize) -> AppError {
    match error {
        BodyError::TooLarge => AppError::PayloadTooLarge { limit_bytes: limit },
        BodyError::Timeout => AppError::BodyTimeout,
        BodyError::Unreadable => AppError::InvalidRequest {
            reason: "the request body could not be read".to_owned(),
        },
    }
}

/// The body of a route whose path names the model (and for Gemini whether the call streams):
/// absent from the body it is added, a different one is a conflict. A body that is not a JSON
/// object is left for the pipeline to refuse.
fn with_path_binding(raw: Bytes, binding: &PathBinding) -> Result<Bytes, AppError> {
    let Ok(Value::Object(mut object)) = serde_json::from_slice::<Value>(&raw) else {
        return Ok(raw);
    };
    let conflict = |field: &str| AppError::InvalidRequest {
        reason: format!("`{field}` in the request body differs from the request path"),
    };
    let mut changed = false;
    match object.get("model") {
        Some(Value::String(named)) if *named == binding.model => {}
        Some(_) => return Err(conflict("model")),
        None => {
            object.insert("model".to_owned(), Value::String(binding.model.clone()));
            changed = true;
        }
    }
    if let Some(stream) = binding.stream {
        match object.get("stream") {
            Some(Value::Bool(named)) if *named == stream => {}
            Some(_) => return Err(conflict("stream")),
            None => {
                object.insert("stream".to_owned(), Value::Bool(stream));
                changed = true;
            }
        }
    }
    if !changed {
        return Ok(raw);
    }
    serde_json::to_vec(&object)
        .map(Bytes::from)
        .map_err(|_| AppError::Internal("request encoding"))
}

pub(crate) fn api_version(parts: &Parts) -> Option<String> {
    url::form_urlencoded::parse(parts.uri.query()?.as_bytes())
        .find(|(name, _)| name == "api-version")
        .map(|(_, value)| value.into_owned())
}

fn forwarded(headers: &HeaderMap, ids: &ClientIds) -> Vec<(String, String)> {
    let trace = [
        (TRACEPARENT, ids.traceparent.as_ref()),
        (TRACESTATE, ids.tracestate.as_ref()),
    ]
    .into_iter()
    .filter_map(|(name, value)| Some((name.to_owned(), value?.clone())));
    headers
        .iter()
        .filter(|(name, _)| !WITHHELD.contains(&name.as_str()))
        .filter_map(|(name, value)| {
            Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
        })
        .chain(trace)
        .collect()
}

async fn serve<E: CallEndpoint, A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    req: Request,
    route: Route,
    path_model: Option<PathBinding>,
) -> Response {
    let (parts, body) = req.into_parts();
    traced(&http, &parts.headers, route.pattern, |entry| {
        call::<E, A>(&http, entry, route, path_model, &parts, body)
    })
    .await
}

/// What the edge hands a pipeline once the request is admitted to the instance: the call, the
/// slot that counts it as in flight, and the guard that cancels it when the client goes away.
struct Arrival {
    /// The caller, authenticated once at the edge.
    principal: Arc<Principal>,
    inbound: Inbound,
    in_flight: InFlightGuard,
    client_gone: DropGuard,
}

/// Authenticates the caller before the body is read, so that a request that cannot be served
/// never makes the instance buffer it, then reads the body under the size limit.
async fn arrive<A: ApiAuthentication + 'static>(
    http: &Http<A>,
    entry: &Entry,
    route: Route,
    path_model: Option<PathBinding>,
    parts: &Parts,
    body: Body,
) -> Result<Arrival, AppError> {
    let in_flight = http.edge.drain.enter().ok_or(AppError::ShuttingDown)?;
    let creds = credentials(&parts.headers)?.ok_or(AppError::Auth(AuthError::Unauthenticated))?;
    let log = parts
        .extensions
        .get::<Arc<litellm_app::request_log::RequestLogContext>>();
    if let Some(log) = log {
        log.set_presented_key(creds.token().expose());
    }
    let ctx = http.context(parts, route.pattern)?;
    let principal = http
        .svc
        .auth
        .authenticate_inference(Some(&creds), &ctx)
        .await?;
    if let Some(log) = log {
        log.set_principal(&principal);
    }
    let limit = http.edge.max_body_bytes;
    let raw = read_body(
        body,
        &parts.headers,
        limit,
        http.edge.body_idle_timeout,
        http.edge.body_read_timeout,
        true,
    )
    .await
    .map_err(|error| body_failure(&error, limit))?;
    let raw = match path_model.as_ref() {
        None => raw,
        Some(binding) => with_path_binding(raw, binding)?,
    };
    let cancel = http.edge.shutdown.child_token();
    let client_gone = cancel.clone().drop_guard();
    Ok(Arrival {
        principal,
        inbound: Inbound {
            creds: Some(creds),
            ctx,
            headers: forwarded(&parts.headers, &entry.ids),
            api_version: api_version(parts),
            body: raw,
            request_id: entry.request_id,
            trace: entry
                .ids
                .traceparent
                .as_deref()
                .and_then(TraceRef::from_traceparent),
            cancel,
        },
        in_flight,
        client_gone,
    })
}

/// Runs `work` on the service's task tracker, apart from the request: a client that leaves
/// drops the handler's future and cancels the call through its token, but the call itself still
/// settles, and shutdown waits for it.
pub(crate) async fn detached<T: Send + 'static>(
    tasks: &TaskTracker,
    work: impl Future<Output = T> + Send + 'static,
) -> Result<T, AppError> {
    tasks
        .spawn(work.instrument(tracing::Span::current()))
        .await
        .map_err(|_| AppError::Internal("the call task failed"))
}

/// The routes whose requests the tool loop may serve: chat completions and Responses creation, not
/// the harness aliases or the Azure style paths.
const RESPONSES_PATHS: [&str; 3] = ["/v1/responses", "/responses", "/openai/v1/responses"];

fn tool_wire<E: CallEndpoint>(pattern: &str, bound: bool) -> Option<ToolWire> {
    if bound {
        return None;
    }
    if is_chat::<E>() && pattern == CHAT_PATH {
        Some(ToolWire::Chat)
    } else if std::any::TypeId::of::<E>() == std::any::TypeId::of::<ResponsesEndpoint>()
        && RESPONSES_PATHS.contains(&pattern)
    {
        Some(ToolWire::Responses)
    } else {
        None
    }
}

/// Whether the endpoint is the chat completions endpoint.
fn is_chat<E: CallEndpoint>() -> bool {
    std::any::TypeId::of::<E>() == std::any::TypeId::of::<ChatEndpoint>()
}

/// The answer of the tool loop: the chat completion, or the SSE frames of the streamed loop. The
/// slot that counts the request as in flight stays with a stream until it ends.
fn tool_loop_success(reply: ToolLoopReply, in_flight: InFlightGuard) -> Response {
    let facts = litellm_app::request_log::ResponseFacts {
        deployment: None,
        fallback: false,
        cost: None,
    };
    let mut headers = HeaderMap::new();
    let body = match reply {
        ToolLoopReply::Complete(completion) => match serde_json::to_vec(&completion) {
            Ok(bytes) => {
                headers.insert(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static("application/json"),
                );
                Body::from(bytes)
            }
            Err(_) => {
                return fail(
                    &AppError::Internal("response encoding"),
                    ErrorProtocol::OpenAi,
                );
            }
        },
        ToolLoopReply::Stream(frames) => {
            headers.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/event-stream"),
            );
            headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
            Body::from_stream(frames.map(move |frame| {
                let _held = &in_flight;
                Ok::<Bytes, Infallible>(frame)
            }))
        }
    };
    let mut out = Response::new(body);
    *out.headers_mut() = headers;
    out.extensions_mut().insert(facts);
    out
}

/// Whether `body` is a chat completion request whose model names an agent (`a2a/<agent>`). Only
/// the chat endpoint carries one; any other endpoint looks the name up as a model group.
fn chat_for_agent<E: CallEndpoint>(body: &[u8]) -> bool {
    #[derive(serde::Deserialize)]
    struct Named {
        model: Option<String>,
    }
    is_chat::<E>()
        && serde_json::from_slice::<Named>(body)
            .ok()
            .and_then(|named| named.model)
            .is_some_and(|model| model.starts_with(AGENT_MODEL_PREFIX))
}

/// The chat for an agent, run to its end on the instance's task tracker like any call.
async fn chat_agent<A: ApiAuthentication + 'static>(
    http: &Arc<Http<A>>,
    agents: &Arc<dyn AgentChatEntry>,
    parts: &Parts,
    inbound: Inbound,
) -> Result<AgentChatResponse, AppError> {
    // The call is a call to an agent, so it is admitted as one: the key's route allowlist, the
    // admin-only routes and the harness rule are judged against the A2A route again, exactly as the
    // `/a2a` routes do, and a refusal is the same refusal.
    let ctx = http.context(parts, crate::a2a::ROUTE)?;
    let principal = http
        .svc
        .auth
        .authenticate_inference(inbound.creds.as_ref(), &ctx)
        .await?;
    let request = serde_json::from_slice::<chat::Request>(&inbound.body).map_err(|_| {
        AppError::InvalidRequest {
            reason: "the body is not a chat completion request".to_owned(),
        }
    })?;
    let request = AgentChatRequest {
        request,
        headers: inbound.headers,
        request_id: inbound.request_id,
        cancel: inbound.cancel,
        caller: Some(CallerCall {
            creds: inbound.creds,
            ctx: inbound.ctx,
            trace: inbound.trace,
        }),
    };
    let agents = Arc::clone(agents);
    let answered = detached(&http.svc.tasks, async move {
        agents.chat(&principal, request).await
    })
    .await??;
    if let Some(log) = parts
        .extensions
        .get::<Arc<litellm_app::request_log::RequestLogContext>>()
    {
        log.set_agent(answered.agent);
    }
    Ok(answered)
}

async fn call<E: CallEndpoint, A: ApiAuthentication + 'static>(
    http: &Arc<Http<A>>,
    entry: Arc<Entry>,
    route: Route,
    path_model: Option<PathBinding>,
    parts: &Parts,
    body: Body,
) -> Response {
    let bound = path_model.is_some();
    let Arrival {
        principal,
        inbound,
        in_flight,
        client_gone,
    } = match arrive(http, &entry, route, path_model, parts, body).await {
        Ok(arrival) => arrival,
        Err(error) => return fail(&error, route.protocol),
    };
    if let Some(agents) = http
        .edge
        .agents
        .as_ref()
        .filter(|_| route.pattern == CHAT_PATH && !bound && chat_for_agent::<E>(&inbound.body))
    {
        let finished = chat_agent(http, agents, parts, inbound).await;
        drop(client_gone.disarm());
        drop(in_flight);
        return match finished {
            Ok(response) => crate::a2a::rpc::render_chat(response),
            Err(error) => fail(&error, route.protocol),
        };
    }
    let drain = Arc::clone(&http.edge.drain);
    let log = parts
        .extensions
        .get::<Arc<litellm_app::request_log::RequestLogContext>>()
        .cloned();
    let looped = tool_wire::<E>(route.pattern, bound).and_then(|wire| {
        http.edge
            .tool_loop
            .get()
            .filter(|tool_loop| tool_loop.wants(&inbound.body))
            .map(|tool_loop| (Arc::clone(tool_loop), wire))
    });
    if let Some((tool_loop, wire)) = looped {
        let finished = detached(&http.svc.tasks, async move {
            let run = tool_loop.serve(wire, principal, inbound);
            let result = match &log {
                Some(log) => log.scope(run).await,
                None => run.await,
            };
            drain.tally(result.as_ref().err());
            (result, in_flight)
        })
        .await;
        drop(client_gone.disarm());
        return match finished {
            Ok((Ok(reply), in_flight)) => tool_loop_success(reply, in_flight),
            Ok((Err(error), _)) | Err(error) => fail(&error, route.protocol),
        };
    }
    let pipeline = CallPipeline::<E, A>::new(Arc::clone(&http.svc));
    let finished = detached(&http.svc.tasks, async move {
        let run = pipeline.run(inbound);
        let result = match &log {
            Some(log) => log.scope(run).await,
            None => run.await,
        };
        drain.tally(result.as_ref().err());
        (result, in_flight)
    })
    .await;
    drop(client_gone.disarm());
    match finished {
        Ok((Ok(response), in_flight)) => {
            success::<E>(response, route.protocol, route.form, in_flight)
        }
        Ok((Err(error), _)) | Err(error) => fail(&error, route.protocol),
    }
}

/// Serves a call whose body a route already read to decide where it goes, under the entry that
/// route opened.
pub(crate) async fn serve_call<E: CallEndpoint, A: ApiAuthentication + 'static>(
    http: &Arc<Http<A>>,
    entry: Arc<Entry>,
    protocol: ErrorProtocol,
    pattern: &'static str,
    parts: &Parts,
    body: Body,
) -> Response {
    let route = Route {
        pattern,
        protocol,
        form: StreamForm::Sse,
    };
    call::<E, A>(http, entry, route, None, parts, body).await
}

/// What a counting route counts.
#[derive(Clone, Copy)]
enum CountKind {
    Messages,
    ResponsesInput,
    Gemini,
    TokenCounter,
}

/// `POST /v1/messages/count_tokens`: counted in the request rate, never billed.
fn count_tokens_route<A: ApiAuthentication + 'static>(
    pattern: &'static str,
) -> MethodRouter<Arc<Http<A>>> {
    post(move |State(http): State<Arc<Http<A>>>, req: Request| {
        count_tokens::<A>(http, req, pattern)
    })
}

async fn count_tokens<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    req: Request,
    pattern: &'static str,
) -> Response {
    let route = Route {
        pattern,
        protocol: ErrorProtocol::Anthropic,
        form: StreamForm::Sse,
    };
    serve_count(http, req, route, CountKind::Messages, None).await
}

/// `POST /v1/responses/input_tokens`, counted like `count_tokens`.
pub(crate) fn input_tokens_route<A: ApiAuthentication + 'static>(
    pattern: &'static str,
) -> MethodRouter<Arc<Http<A>>> {
    let route = Route {
        pattern,
        protocol: ErrorProtocol::OpenAi,
        form: StreamForm::Sse,
    };
    post(move |State(http): State<Arc<Http<A>>>, req: Request| {
        serve_count(http, req, route, CountKind::ResponsesInput, None)
    })
}

async fn serve_count<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    req: Request,
    route: Route,
    kind: CountKind,
    binding: Option<PathBinding>,
) -> Response {
    let (parts, body) = req.into_parts();
    traced(&http, &parts.headers, route.pattern, |entry| {
        count::<A>(&http, entry, route, kind, binding, &parts, body)
    })
    .await
}

async fn count<A: ApiAuthentication + 'static>(
    http: &Arc<Http<A>>,
    entry: Arc<Entry>,
    route: Route,
    kind: CountKind,
    binding: Option<PathBinding>,
    parts: &Parts,
    body: Body,
) -> Response {
    let Arrival {
        inbound,
        in_flight,
        client_gone,
        ..
    } = match arrive(http, &entry, route, binding, parts, body).await {
        Ok(arrival) => arrival,
        Err(error) => return fail(&error, route.protocol),
    };
    let counting = CountTokens::new(Arc::clone(&http.svc));
    let drain = Arc::clone(&http.edge.drain);
    let finished = detached(&http.svc.tasks, async move {
        let result = match kind {
            CountKind::Messages => counting.run(inbound).await,
            CountKind::ResponsesInput => counting.run_input(inbound).await,
            CountKind::Gemini => counting.run_gemini(inbound).await,
            CountKind::TokenCounter => counting.run_token_counter(inbound).await,
        };
        drain.tally(result.as_ref().err());
        let _in_flight = in_flight;
        result
    })
    .await;
    drop(client_gone.disarm());
    match finished {
        Ok(Ok(counted)) => counted_response(&counted, route.protocol, kind),
        Ok(Err(error)) | Err(error) => fail(&error, route.protocol),
    }
}

fn counted_response(counted: &Counted, protocol: ErrorProtocol, kind: CountKind) -> Response {
    let encoded = match kind {
        CountKind::Messages => serde_json::to_vec(&counted.response),
        CountKind::ResponsesInput => serde_json::to_vec(&json!({
            "object": "response.input_tokens",
            "input_tokens": counted.response.input_tokens,
        })),
        CountKind::Gemini => {
            serde_json::to_vec(&json!({ "totalTokens": counted.response.input_tokens }))
        }
        CountKind::TokenCounter => serde_json::to_vec(&TokenCounterResponse {
            tokens: counted.response.input_tokens,
            method: if counted.estimated {
                CountMethod::Estimated
            } else {
                CountMethod::Exact
            },
            tokenizer: counted.tokenizer.unwrap_or_default().to_owned(),
            extra: Default::default(),
        }),
    };
    let Ok(bytes) = encoded else {
        return fail(&AppError::Internal("response encoding"), protocol);
    };
    let mut headers = ratelimit_headers(&counted.ratelimit);
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    if counted.estimated {
        set(&mut headers, "x-litellm-token-count", "estimated");
    }
    let mut out = Response::new(Body::from(bytes));
    *out.headers_mut() = headers;
    out
}

fn set(headers: &mut HeaderMap, name: &'static str, value: &str) {
    if let Ok(value) = HeaderValue::from_str(value) {
        headers.insert(HeaderName::from_static(name), value);
    }
}

/// The event data of one SSE frame; comment frames (keepalives) carry none.
fn frame_data(frame: &Bytes) -> Option<&[u8]> {
    frame
        .strip_prefix(b"data: ")
        .map(|data| data.strip_suffix(b"\n\n").unwrap_or(data))
}

/// The events of an SSE stream as the elements of one JSON array.
fn json_array(
    frames: litellm_app::inference::ClientStream,
) -> impl futures_util::Stream<Item = Bytes> {
    let elements = frames
        .scan(false, |seen, frame| {
            let element = frame_data(&frame).map(|data| {
                let separator: &[u8] = if *seen { b",\n" } else { b"" };
                *seen = true;
                Bytes::from([separator, data].concat())
            });
            std::future::ready(Some(element))
        })
        .filter_map(std::future::ready);
    futures_util::stream::once(std::future::ready(Bytes::from_static(b"[")))
        .chain(elements)
        .chain(futures_util::stream::once(std::future::ready(
            Bytes::from_static(b"]"),
        )))
}

const GEMINI_PATH: &str = "/v1beta/models/{*spec}";
/// The same methods without the version prefix, as the reference also mounts them
/// (`/models/{model_name:path}:{method}`, [用户裁定 2026-12-06：ruling 91]).
const GEMINI_UNPREFIXED_PATH: &str = "/models/{*spec}";

/// The Gemini native methods under `pattern`: one handler and one policy for every prefix.
fn gemini_route<A: ApiAuthentication + 'static>(
    pattern: &'static str,
) -> MethodRouter<Arc<Http<A>>> {
    post(
        move |State(http): State<Arc<Http<A>>>, Path(spec): Path<String>, req: Request| {
            gemini::<A>(http, spec, req, pattern)
        },
    )
}

/// `POST {/v1beta}/models/{model}:{generateContent | streamGenerateContent | countTokens}`.
async fn gemini<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    spec: String,
    req: Request,
    pattern: &'static str,
) -> Response {
    let sse = req.uri().query().is_some_and(|query| {
        query
            .split('&')
            .filter_map(|pair| pair.split_once('='))
            .any(|(name, value)| name == "alt" && value == "sse")
    });
    let route = |form| Route {
        pattern,
        protocol: ErrorProtocol::Google,
        form,
    };
    let Some((model, method)) = spec.rsplit_once(':').filter(|(model, _)| !model.is_empty()) else {
        return fail(&AppError::NotFound, ErrorProtocol::Google);
    };
    let binding = |stream| PathBinding {
        model: model.to_owned(),
        stream,
    };
    match method {
        "generateContent" => {
            serve::<GenerateContentEndpoint, A>(
                http,
                req,
                route(StreamForm::Sse),
                Some(binding(Some(false))),
            )
            .await
        }
        "streamGenerateContent" => {
            let form = if sse {
                StreamForm::Sse
            } else {
                StreamForm::JsonArray
            };
            serve::<GenerateContentEndpoint, A>(http, req, route(form), Some(binding(Some(true))))
                .await
        }
        "countTokens" => {
            serve_count(
                http,
                req,
                route(StreamForm::Sse),
                CountKind::Gemini,
                Some(binding(None)),
            )
            .await
        }
        _ => fail(&AppError::NotFound, ErrorProtocol::Google),
    }
}

/// `POST /v1/utils/token_counter`.
async fn utils_token_counter<A: ApiAuthentication + 'static>(
    State(http): State<Arc<Http<A>>>,
    req: Request,
) -> Response {
    let route = Route {
        pattern: "/v1/utils/token_counter",
        protocol: ErrorProtocol::OpenAi,
        form: StreamForm::Sse,
    };
    serve_count(http, req, route, CountKind::TokenCounter, None).await
}

fn query_value(query: Option<&str>, name: &str) -> Option<String> {
    query?
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .find(|(key, _)| *key == name)
        .map(|(_, value)| value.to_owned())
}

fn answered_json<T: serde::Serialize>(
    answered: &litellm_app::inference::utils::Answered<T>,
) -> Response {
    let mut response = json_of(&answered.answer);
    response
        .headers_mut()
        .extend(ratelimit_headers(&answered.ratelimit));
    response
}

/// `GET /v1/utils/supported_params?model=`.
async fn utils_supported_params<A: ApiAuthentication + 'static>(
    State(http): State<Arc<Http<A>>>,
    req: Request,
) -> Response {
    let route = Route {
        pattern: "/v1/utils/supported_params",
        protocol: ErrorProtocol::OpenAi,
        form: StreamForm::Sse,
    };
    let (parts, body) = req.into_parts();
    let (http_ref, parts_ref) = (&http, &parts);
    traced(&http, &parts.headers, route.pattern, |entry| async move {
        let (http, parts) = (http_ref, parts_ref);
        let Arrival {
            inbound,
            in_flight: _in_flight,
            client_gone,
            ..
        } = match arrive(http, &entry, route, None, parts, body).await {
            Ok(arrival) => arrival,
            Err(error) => return fail(&error, route.protocol),
        };
        let Some(model) = query_value(parts.uri.query(), "model") else {
            return fail(
                &AppError::InvalidRequest {
                    reason: "the `model` query parameter is required".to_owned(),
                },
                route.protocol,
            );
        };
        let result = Utils::new(Arc::clone(&http.svc))
            .supported_params(&inbound, &model)
            .await;
        drop(client_gone.disarm());
        match result {
            Ok(answered) => answered_json(&answered),
            Err(error) => fail(&error, route.protocol),
        }
    })
    .await
}

/// The `/v1/utils/*` tool endpoints that take a JSON body (design A.4.1): counted in the request
/// rate like `count_tokens`, never billed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UtilCall {
    Transform,
    Tokenize,
    Detokenize,
    Cost,
}

impl UtilCall {
    const fn path(self) -> &'static str {
        match self {
            UtilCall::Transform => "/v1/utils/transform_request",
            UtilCall::Tokenize => "/v1/utils/tokenize",
            UtilCall::Detokenize => "/v1/utils/detokenize",
            UtilCall::Cost => "/v1/utils/cost",
        }
    }
}

fn utils_route<A: ApiAuthentication + 'static>(call: UtilCall) -> MethodRouter<Arc<Http<A>>> {
    post(move |State(http): State<Arc<Http<A>>>, req: Request| {
        utils_call::<A>(http, req, call)
    })
}

async fn utils_call<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    req: Request,
    call: UtilCall,
) -> Response {
    let route = Route {
        pattern: call.path(),
        protocol: ErrorProtocol::OpenAi,
        form: StreamForm::Sse,
    };
    let (parts, body) = req.into_parts();
    let (http_ref, parts_ref) = (&http, &parts);
    traced(&http, &parts.headers, route.pattern, |entry| async move {
        let (http, parts) = (http_ref, parts_ref);
        let Arrival {
            inbound,
            in_flight: _in_flight,
            client_gone,
            ..
        } = match arrive(http, &entry, route, None, parts, body).await {
            Ok(arrival) => arrival,
            Err(error) => return fail(&error, route.protocol),
        };
        let utils = Utils::new(Arc::clone(&http.svc));
        let result = match call {
            UtilCall::Transform => utils
                .transform_request(&inbound)
                .await
                .map(|answered| answered_json(&answered)),
            UtilCall::Tokenize => utils
                .tokenize(&inbound)
                .await
                .map(|answered| answered_json(&answered)),
            UtilCall::Detokenize => utils
                .detokenize(&inbound)
                .await
                .map(|answered| answered_json(&answered)),
            UtilCall::Cost => utils
                .cost(&inbound)
                .await
                .map(|answered| answered_json(&answered)),
        };
        drop(client_gone.disarm());
        result.unwrap_or_else(|error| fail(&error, route.protocol))
    })
    .await
}

/// `GET /utils/model_info[?model=]`: the model listing with its full information.
async fn utils_model_info<A: ApiAuthentication + 'static>(
    State(http): State<Arc<Http<A>>>,
    req: Request,
) -> Response {
    let (parts, _) = req.into_parts();
    traced(&http, &parts.headers, "/utils/model_info", |_| async {
        let principal = match http.authenticate(&parts, "/utils/model_info").await {
            Ok(principal) => principal,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        match query_value(parts.uri.query(), "model") {
            Some(id) => match http.edge.models.get(&principal, &id, true).await {
                Ok(model) => json_of(&model),
                Err(error) => fail(&error, ErrorProtocol::OpenAi),
            },
            None => match http.edge.models.list(&principal, true).await {
                Ok(list) => json_of(&list),
                Err(error) => fail(&error, ErrorProtocol::OpenAi),
            },
        }
    })
    .await
}

pub fn gateway_headers(source: &ResponseHeaders) -> HeaderMap {
    let mut headers = ratelimit_headers(&source.ratelimit);
    set(&mut headers, "x-litellm-model-group", &source.model_group);
    if let Some(deployment) = source.deployment {
        set(
            &mut headers,
            "x-litellm-deployment",
            &deployment.to_string(),
        );
    }
    set(
        &mut headers,
        "x-litellm-fallback",
        if source.fallback { "true" } else { "false" },
    );
    if !source.dropped_params.is_empty() {
        set(
            &mut headers,
            "x-litellm-dropped-params",
            &source.dropped_params.join(","),
        );
    }
    if source.prioritized {
        set(
            &mut headers,
            "x-litellm-request-prioritization-used",
            "true",
        );
    }
    if let Some((applied, sources)) = policy_header_values(&source.policies) {
        set(&mut headers, "x-litellm-applied-policies", &applied);
        set(&mut headers, "x-litellm-policy-sources", &sources);
    }
    for (name, value) in &source.extra {
        if let (Ok(name), Ok(value)) = (
            HeaderName::from_bytes(name.as_bytes()),
            HeaderValue::from_str(value),
        ) {
            headers.insert(name, value);
        }
    }
    if let Some(cost) = &source.response_cost {
        set(
            &mut headers,
            "x-litellm-response-cost",
            &cost.amount().to_string(),
        );
    }
    headers
}

/// The response of a served call. A stream carries `in_flight` with it, so the instance counts
/// the call as in flight until the client has the last frame or goes away. The handler does not
/// cancel the call's token on return: the stream's settlement runs behind the response.
pub(crate) fn success<E: CallEndpoint>(
    response: CallResponse<E>,
    protocol: ErrorProtocol,
    form: StreamForm,
    in_flight: InFlightGuard,
) -> Response {
    let Ok(status) = StatusCode::from_u16(response.status) else {
        return fail(
            &AppError::Internal("the pipeline answered with an invalid status"),
            protocol,
        );
    };
    let facts = litellm_app::request_log::ResponseFacts {
        deployment: response.headers.deployment,
        fallback: response.headers.fallback,
        cost: response.headers.response_cost,
    };
    let mut headers = gateway_headers(&response.headers);
    let body = match response.body {
        ResponseBody::Complete(complete) => match E::raw_body(&complete) {
            Some((content_type, bytes)) => {
                let Ok(content_type) = HeaderValue::from_str(&content_type) else {
                    return fail(&AppError::Internal("response encoding"), protocol);
                };
                headers.insert(header::CONTENT_TYPE, content_type);
                Body::from(bytes)
            }
            None => match serde_json::to_vec(&complete) {
                Ok(bytes) => {
                    headers.insert(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("application/json"),
                    );
                    Body::from(bytes)
                }
                Err(_) => return fail(&AppError::Internal("response encoding"), protocol),
            },
        },
        ResponseBody::Stream(frames) => {
            let (content_type, frames) = match form {
                StreamForm::Sse => ("text/event-stream", frames.boxed()),
                StreamForm::JsonArray => ("application/json", json_array(frames).boxed()),
            };
            headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
            headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
            Body::from_stream(frames.map(move |frame| {
                let _held = &in_flight;
                Ok::<Bytes, Infallible>(frame)
            }))
        }
    };
    let mut out = Response::new(body);
    *out.status_mut() = status;
    *out.headers_mut() = headers;
    out.extensions_mut().insert(facts);
    out
}

/// Whether `?expand=` names `model_info`.
fn expands_model_info(query: Option<&str>) -> bool {
    query.is_some_and(|query| {
        query
            .split('&')
            .filter_map(|pair| pair.split_once('='))
            .filter(|(name, _)| *name == "expand")
            .any(|(_, value)| value.split(',').any(|item| item == "model_info"))
    })
}

fn list_models_route<A: ApiAuthentication + 'static>(
    pattern: &'static str,
) -> MethodRouter<Arc<Http<A>>> {
    get(move |State(http): State<Arc<Http<A>>>, req: Request| list_models::<A>(http, req, pattern))
}

async fn list_models<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    req: Request,
    pattern: &'static str,
) -> Response {
    let (parts, _) = req.into_parts();
    traced(&http, &parts.headers, pattern, |_| async {
        let principal = match http.authenticate(&parts, pattern).await {
            Ok(principal) => principal,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        let expand = expands_model_info(parts.uri.query());
        match http.edge.models.list(&principal, expand).await {
            Ok(list) => json_of(&list),
            Err(error) => fail(&error, ErrorProtocol::OpenAi),
        }
    })
    .await
}

fn get_model_route<A: ApiAuthentication + 'static>(
    pattern: &'static str,
) -> MethodRouter<Arc<Http<A>>> {
    get(
        move |State(http): State<Arc<Http<A>>>, Path(id): Path<String>, req: Request| {
            get_model::<A>(http, id, req, pattern)
        },
    )
}

async fn get_model<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    id: String,
    req: Request,
    pattern: &'static str,
) -> Response {
    let (parts, _) = req.into_parts();
    traced(&http, &parts.headers, pattern, |_| async {
        let principal = match http.authenticate(&parts, pattern).await {
            Ok(principal) => principal,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        let expand = expands_model_info(parts.uri.query());
        match http.edge.models.get(&principal, &id, expand).await {
            Ok(model) => json_of(&model),
            Err(error) => fail(&error, ErrorProtocol::OpenAi),
        }
    })
    .await
}

fn json_of<T: serde::Serialize>(value: &T) -> Response {
    match serde_json::to_value(value) {
        Ok(body) => json_response(StatusCode::OK, &body),
        Err(_) => fail(
            &AppError::Internal("response encoding"),
            ErrorProtocol::OpenAi,
        ),
    }
}

/// `POST /api/event_logging/batch`: no authentication, body of at most 1 MiB that is counted
/// and never parsed, and a per-IP throttle on the real client IP. When the throttle cannot be
/// read the request is refused (503): the route is open to anyone, so it fails closed.
async fn event_logging<A: ApiAuthentication + 'static>(
    State(http): State<Arc<Http<A>>>,
    req: Request,
) -> Response {
    let (parts, body) = req.into_parts();
    let protocol = ErrorProtocol::Anthropic;
    traced(&http, &parts.headers, EVENT_LOGGING_PATH, |_| async {
        let ctx = match http.context(&parts, EVENT_LOGGING_PATH) {
            Ok(ctx) => ctx,
            Err(error) => return fail(&error, protocol),
        };
        match http.edge.event_log.check(ctx.client_ip).await {
            EventLogVerdict::Admit => {}
            EventLogVerdict::Limited { retry_after } => {
                return fail(&AppError::EdgeRateLimited { retry_after }, protocol);
            }
            EventLogVerdict::Unavailable => {
                return fail(&AppError::LimiterUnavailable, protocol);
            }
        }
        let idle = http.edge.body_idle_timeout;
        match read_body(
            body,
            &parts.headers,
            EVENT_LOGGING_MAX_BYTES,
            idle,
            http.edge.event_logging_body_timeout,
            false,
        )
        .await
        {
            Ok(_) => json_response(StatusCode::OK, &json!({"status": "ok"})),
            Err(error) => fail(&body_failure(&error, EVENT_LOGGING_MAX_BYTES), protocol),
        }
    })
    .await
}
