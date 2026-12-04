//! The WebSocket routes and the realtime helpers (design §8.18.1 Session form, §8.18.3 B table,
//! §8.18.4.3): `/v1/realtime`, `/v1/live/sessions`, `/vertex_ai/live`, WebSocket
//! `/v1/responses`, and `client_secrets`, `transcription_sessions` and `calls`.
//!
//! The caller is authenticated on the upgrade request, before the connection is accepted. After
//! the upgrade, two pumps move frames between the socket and the session's channels, and the one
//! mapping from a session's end to a close code is [`close_for`].

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{FromRequestParts, Request, State};
use axum::http::request::Parts;
use axum::response::{IntoResponse, Response};
use axum::routing::{MethodRouter, get, post};
use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::SplitStream;
use futures_util::{SinkExt, StreamExt};
use http::{HeaderMap, HeaderValue, StatusCode, header};
use litellm_app::auth::AuthError;
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::PipelineServices;
use litellm_app::session::{
    AuditSink, ClientSocket, GeminiLiveEndpoint, HelperConfig, HelperInbound, LiveWire,
    RealtimeEndpoint, RealtimeHelper, RealtimeHelpers, SessionConfig, SessionEnd, SessionInbound,
    SessionPipeline, SessionSummary, TranscriptionCheck, WsResponsesConfig, WsResponsesEndpoint,
    live_wire,
};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::auth::{credentials, websocket_credentials};
use crate::error::{ErrorProtocol, ratelimit_headers};
use crate::inference::{Entry, Http, detached, fail, read_limited_body, traced};
use crate::request_log_mw::SocketClosing;

/// The largest WebSocket frame, 15 MiB (design §8.18.2); a larger one closes with 1009.
pub const DEFAULT_MAX_FRAME_BYTES: usize = 15 * 1024 * 1024;
/// The most bytes of request headers a WebSocket upgrade may carry before it is authenticated.
pub const DEFAULT_MAX_HANDSHAKE_BYTES: usize = 32 * 1024;
const MAX_QUERY_BYTES: usize = 4096;
const CHANNEL_FRAMES: usize = 256;
const SUBPROTOCOLS: [&str; 2] = ["realtime", "openai-beta.realtime-v1"];
/// The query parameters of an upgrade request that reach the upstream.
const FORWARDED_QUERY: [&str; 2] = ["model", "intent"];

/// What the WebSocket routes and realtime helpers need besides the pipeline's services.
pub struct RealtimeEdge {
    pub session: SessionConfig,
    pub responses: WsResponsesConfig,
    pub helpers: HelperConfig,
    pub transcription: Arc<dyn TranscriptionCheck>,
    pub audit: Arc<dyn AuditSink>,
    pub max_frame_bytes: usize,
    pub max_handshake_bytes: usize,
}

impl RealtimeEdge {
    pub fn new(audit: Arc<dyn AuditSink>) -> RealtimeEdge {
        RealtimeEdge {
            session: SessionConfig::default(),
            responses: WsResponsesConfig::default(),
            helpers: HelperConfig::default(),
            transcription: Arc::new(litellm_app::session::AllowAll),
            audit,
            max_frame_bytes: DEFAULT_MAX_FRAME_BYTES,
            max_handshake_bytes: DEFAULT_MAX_HANDSHAKE_BYTES,
        }
    }
}

/// The session engines of the WebSocket routes and the helpers, built once over the services.
pub(crate) struct Realtime<A: ApiAuthentication> {
    openai: SessionPipeline<RealtimeEndpoint, A>,
    gemini: SessionPipeline<GeminiLiveEndpoint, A>,
    responses: WsResponsesEndpoint<A>,
    helpers: RealtimeHelpers<A>,
    max_frame_bytes: usize,
    max_handshake_bytes: usize,
}

impl<A: ApiAuthentication + 'static> Realtime<A> {
    pub(crate) fn new(svc: &Arc<PipelineServices<A>>, edge: &RealtimeEdge) -> Realtime<A> {
        Realtime {
            openai: SessionPipeline::new(
                Arc::clone(svc),
                edge.session,
                Arc::clone(&edge.transcription),
            ),
            gemini: SessionPipeline::new(
                Arc::clone(svc),
                edge.session,
                Arc::clone(&edge.transcription),
            ),
            responses: WsResponsesEndpoint::new(
                Arc::clone(svc),
                edge.responses,
                Arc::clone(&edge.audit),
            ),
            helpers: RealtimeHelpers::new(Arc::clone(svc), edge.helpers),
            max_frame_bytes: edge.max_frame_bytes,
            max_handshake_bytes: edge.max_handshake_bytes,
        }
    }
}

/// Which engine serves a WebSocket route.
#[derive(Clone, Copy)]
enum Route {
    Realtime,
    /// `/v1/live/sessions`: the wire follows the providers of the requested group.
    Live,
    VertexLive,
    Responses,
}

#[derive(Clone, Copy)]
enum Wire {
    OpenAi,
    Gemini,
    Responses,
}

const SOCKET_ROUTES: [(&str, Route); 6] = [
    ("/v1/realtime", Route::Realtime),
    ("/openai/v1/realtime", Route::Realtime),
    ("/v1/live/sessions", Route::Live),
    ("/openai/v1/live/sessions", Route::Live),
    ("/vertex_ai/live", Route::VertexLive),
    ("/v1/responses", Route::Responses),
];

const HELPER_ROUTES: [(&str, RealtimeHelper); 6] = [
    ("/v1/realtime/client_secrets", RealtimeHelper::ClientSecret),
    (
        "/openai/v1/realtime/client_secrets",
        RealtimeHelper::ClientSecret,
    ),
    (
        "/v1/realtime/transcription_sessions",
        RealtimeHelper::TranscriptionSession,
    ),
    (
        "/openai/v1/realtime/transcription_sessions",
        RealtimeHelper::TranscriptionSession,
    ),
    ("/v1/realtime/calls", RealtimeHelper::Call),
    ("/openai/v1/realtime/calls", RealtimeHelper::Call),
];

pub(crate) fn routes<A: ApiAuthentication + 'static>(
    realtime: Arc<Realtime<A>>,
) -> Router<Arc<Http<A>>> {
    let sockets = SOCKET_ROUTES
        .into_iter()
        .fold(Router::new(), |router, (pattern, route)| {
            router.route(pattern, socket_route(&realtime, route, pattern))
        });
    HELPER_ROUTES
        .into_iter()
        .fold(sockets, |router, (pattern, helper)| {
            router.route(pattern, helper_route(&realtime, helper, pattern))
        })
}

fn socket_route<A: ApiAuthentication + 'static>(
    realtime: &Arc<Realtime<A>>,
    route: Route,
    pattern: &'static str,
) -> MethodRouter<Arc<Http<A>>> {
    let realtime = Arc::clone(realtime);
    get(move |State(http): State<Arc<Http<A>>>, req: Request| {
        upgrade(http, Arc::clone(&realtime), route, pattern, req)
    })
}

fn helper_route<A: ApiAuthentication + 'static>(
    realtime: &Arc<Realtime<A>>,
    helper: RealtimeHelper,
    pattern: &'static str,
) -> MethodRouter<Arc<Http<A>>> {
    let realtime = Arc::clone(realtime);
    post(move |State(http): State<Arc<Http<A>>>, req: Request| {
        helper_call(http, Arc::clone(&realtime), helper, pattern, req)
    })
}

pub(crate) fn header_bytes(headers: &HeaderMap) -> usize {
    headers
        .iter()
        .map(|(name, value)| name.as_str().len() + value.len())
        .fold(0, usize::saturating_add)
}

/// The query parameters that reach the upstream, decoded; `None` for a query too long to take.
fn forwarded_query(query: Option<&str>) -> Option<Vec<(String, String)>> {
    let query = query.unwrap_or_default();
    if query.len() > MAX_QUERY_BYTES {
        return None;
    }
    Some(
        url::form_urlencoded::parse(query.as_bytes())
            .filter(|(name, _)| FORWARDED_QUERY.contains(&name.as_ref()))
            .map(|(name, value)| (name.into_owned(), value.into_owned()))
            .collect(),
    )
}

/// The upgrade request: the caller is authenticated first, and only then is the connection
/// accepted. A request that fails any step is answered with a plain HTTP response and never
/// becomes a WebSocket.
async fn upgrade<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    realtime: Arc<Realtime<A>>,
    route: Route,
    pattern: &'static str,
    req: Request,
) -> Response {
    let (mut parts, _) = req.into_parts();
    let hold = crate::request_log_mw::context_of(&parts.extensions).map(|log| log.hold_end());
    let shared = Arc::clone(&http);
    let headers = parts.headers.clone();
    traced(&http, &headers, pattern, |entry| async move {
        let http = shared;
        let Some(in_flight) = http.edge.drain.enter() else {
            return fail(&AppError::ShuttingDown, ErrorProtocol::OpenAi);
        };
        if header_bytes(&parts.headers) > realtime.max_handshake_bytes {
            return StatusCode::REQUEST_HEADER_FIELDS_TOO_LARGE.into_response();
        }
        let inbound = match handshake(&http, &entry, &parts, pattern).await {
            Ok(inbound) => inbound,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        let wire = match wire_of(&http, route, &inbound).await {
            Ok(wire) => wire,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        let upgrade = match WebSocketUpgrade::from_request_parts(&mut parts, &()).await {
            Ok(upgrade) => upgrade,
            Err(rejection) => return rejection.into_response(),
        };
        let limit = realtime.max_frame_bytes;
        let drain = Arc::clone(&http.edge.drain);
        upgrade
            .protocols(SUBPROTOCOLS)
            .max_message_size(limit)
            .max_frame_size(limit)
            .on_upgrade(move |socket| async move {
                let tasks = http.svc.tasks.clone();
                let (to_session, incoming) = mpsc::channel(CHANNEL_FRAMES);
                let (outgoing, from_session) = mpsc::channel(CHANNEL_FRAMES);
                let client = ClientSocket { incoming, outgoing };
                let session = tasks.spawn(async move {
                    let result = start(&realtime, wire, inbound, client).await;
                    drain.tally(result.as_ref().err());
                    drop(in_flight);
                    result
                });
                bridge(socket, session, to_session, from_session, limit, hold).await;
            })
    })
    .await
}

/// Authenticates the upgrade request and builds what the session engine is handed.
async fn handshake<A: ApiAuthentication + 'static>(
    http: &Http<A>,
    entry: &Entry,
    parts: &Parts,
    pattern: &str,
) -> Result<SessionInbound, AppError> {
    let creds =
        websocket_credentials(&parts.headers)?.ok_or(AppError::Auth(AuthError::Unauthenticated))?;
    let ctx = http.context(parts, pattern)?;
    let log = crate::request_log_mw::context_of(&parts.extensions);
    if let Some(log) = &log {
        log.set_presented_key(creds.token().expose());
    }
    let principal = http
        .svc
        .auth
        .authenticate_inference(Some(&creds), &ctx)
        .await?;
    if let Some(log) = &log {
        log.set_principal(&principal);
    }
    let query = forwarded_query(parts.uri.query()).ok_or_else(|| AppError::InvalidRequest {
        reason: "the query string is too long".to_owned(),
    })?;
    Ok(SessionInbound {
        creds: Some(creds),
        ctx,
        query,
        request_id: entry.request_id(),
        cancel: http.edge.shutdown.child_token(),
    })
}

async fn wire_of<A: ApiAuthentication + 'static>(
    http: &Http<A>,
    route: Route,
    inbound: &SessionInbound,
) -> Result<Wire, AppError> {
    match route {
        Route::Realtime => Ok(Wire::OpenAi),
        Route::VertexLive => Ok(Wire::Gemini),
        Route::Responses => Ok(Wire::Responses),
        Route::Live => {
            let Some(creds) = inbound.creds.as_ref() else {
                return Err(AppError::Auth(AuthError::Unauthenticated));
            };
            let principal = http
                .svc
                .auth
                .authenticate_inference(Some(creds), &inbound.ctx)
                .await?;
            let model = inbound
                .query
                .iter()
                .find(|(name, _)| name == "model")
                .map(|(_, value)| value.as_str())
                .unwrap_or_default();
            Ok(match live_wire(&http.svc, &principal, model)? {
                LiveWire::Realtime => Wire::OpenAi,
                LiveWire::GeminiLive => Wire::Gemini,
            })
        }
    }
}

fn start<A: ApiAuthentication + 'static>(
    realtime: &Arc<Realtime<A>>,
    wire: Wire,
    inbound: SessionInbound,
    client: ClientSocket,
) -> BoxFuture<'static, Result<SessionSummary, AppError>> {
    let realtime = Arc::clone(realtime);
    Box::pin(async move {
        match wire {
            Wire::OpenAi => realtime.openai.run(inbound, client).await,
            Wire::Gemini => realtime.gemini.run(inbound, client).await,
            Wire::Responses => realtime.responses.run(inbound, client).await,
        }
    })
}

/// How the client's side of the socket ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadEnd {
    Closed,
    TooLarge,
    Failed,
}

pub(crate) fn is_capacity(error: axum::Error) -> bool {
    error
        .into_inner()
        .downcast::<tungstenite::Error>()
        .is_ok_and(|error| matches!(*error, tungstenite::Error::Capacity(_)))
}

async fn read_loop(
    mut stream: SplitStream<WebSocket>,
    to_session: mpsc::Sender<Bytes>,
    limit: usize,
) -> ReadEnd {
    while let Some(message) = stream.next().await {
        let frame = match message {
            Ok(Message::Text(text)) => Bytes::copy_from_slice(text.as_bytes()),
            Ok(Message::Binary(bytes)) => bytes,
            Ok(Message::Ping(_) | Message::Pong(_)) => continue,
            Ok(Message::Close(_)) => return ReadEnd::Closed,
            Err(error) => {
                return if is_capacity(error) {
                    ReadEnd::TooLarge
                } else {
                    ReadEnd::Failed
                };
            }
        };
        if frame.len() > limit {
            return ReadEnd::TooLarge;
        }
        if to_session.send(frame).await.is_err() {
            return ReadEnd::Closed;
        }
    }
    ReadEnd::Closed
}

fn message_of(frame: Bytes) -> Message {
    match String::from_utf8(frame.to_vec()) {
        Ok(text) => Message::Text(text.into()),
        Err(_) => Message::Binary(frame),
    }
}

/// Moves the session's frames to the socket until the session ends, then closes the socket with
/// the code the end maps to. The client's frames travel in a task of their own, so a session
/// that is slow to read never stops the frames it writes.
async fn bridge(
    socket: WebSocket,
    session: JoinHandle<Result<SessionSummary, AppError>>,
    to_session: mpsc::Sender<Bytes>,
    mut from_session: mpsc::Receiver<Bytes>,
    limit: usize,
    hold: Option<litellm_app::request_log::EndHold>,
) {
    let (mut sink, stream) = socket.split();
    let reader = tokio::spawn(read_loop(stream, to_session, limit));
    while let Some(frame) = from_session.recv().await {
        if sink.send(message_of(frame)).await.is_err() {
            break;
        }
    }
    drop(from_session);
    let read = if reader.is_finished() {
        reader.await.ok()
    } else {
        reader.abort();
        None
    };
    let ended = session.await.unwrap_or_else(|error| {
        tracing::error!(event = "session_task_failed", %error);
        Err(AppError::Internal("the session task failed"))
    });
    tracing::info!(event = "ws_session_ended", client_read = ?read, ended = ?ended);
    if let Some(hold) = &hold {
        crate::request_log_mw::note_socket_close(hold, &closing_of(read, &ended));
    }
    if let Some((code, reason)) = close_for(read, &ended) {
        let frame = CloseFrame {
            code,
            reason: reason.into(),
        };
        if sink.send(Message::Close(Some(frame))).await.is_err() {
            tracing::debug!(event = "ws_close_frame_not_delivered", code);
        }
    }
}

/// How the connection ended for the request log, from the same two ends the close code is.
fn closing_of(
    read: Option<ReadEnd>,
    ended: &Result<SessionSummary, AppError>,
) -> SocketClosing<'_> {
    if read == Some(ReadEnd::TooLarge) {
        return SocketClosing::FrameTooLarge;
    }
    match ended {
        Ok(summary) => match summary.end {
            SessionEnd::ClientClosed if read == Some(ReadEnd::Failed) => {
                SocketClosing::ClientFailed
            }
            SessionEnd::ClientClosed => SocketClosing::ClientClosed,
            SessionEnd::UpstreamEnded => SocketClosing::UpstreamEnded,
            SessionEnd::Limit(_) | SessionEnd::NextTurnRefused => SocketClosing::LimitReached,
            SessionEnd::Shutdown => SocketClosing::Shutdown,
        },
        Err(error) => SocketClosing::Failed(error),
    }
}

/// The close code and reason a connection ends with, `None` when the client closed first. The
/// only place a session's end becomes a close code.
fn close_for(
    read: Option<ReadEnd>,
    ended: &Result<SessionSummary, AppError>,
) -> Option<(u16, &'static str)> {
    if read == Some(ReadEnd::TooLarge) {
        return Some((1009, "frame too large"));
    }
    match ended {
        Ok(summary) => match summary.end {
            SessionEnd::ClientClosed => {
                (read == Some(ReadEnd::Failed)).then_some((1002, "protocol error"))
            }
            SessionEnd::UpstreamEnded => Some((1011, "upstream closed")),
            SessionEnd::Limit(_) | SessionEnd::NextTurnRefused => {
                Some((1008, "session limit reached"))
            }
            SessionEnd::Shutdown => Some((1001, "going away")),
        },
        Err(error) if error.is_client_fault() || matches!(error, AppError::Admission(_)) => {
            Some((1008, "policy violation"))
        }
        Err(_) => Some((1011, "internal error")),
    }
}

/// A helper call: the caller is authenticated before the body is read, and the exchange runs
/// apart from the request so that a client that leaves does not abandon a call that was admitted.
async fn helper_call<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    realtime: Arc<Realtime<A>>,
    helper: RealtimeHelper,
    pattern: &'static str,
    req: Request,
) -> Response {
    let (parts, body) = req.into_parts();
    let shared = Arc::clone(&http);
    let headers = parts.headers.clone();
    traced(&http, &headers, pattern, |entry| async move {
        let http = shared;
        let Some(in_flight) = http.edge.drain.enter() else {
            return fail(&AppError::ShuttingDown, ErrorProtocol::OpenAi);
        };
        let prepared = prepare_helper(&http, &entry, &parts, body, helper, pattern).await;
        let inbound = match prepared {
            Ok(inbound) => inbound,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        let drain = Arc::clone(&http.edge.drain);
        let finished = detached(&http.svc.tasks, async move {
            let result = realtime.helpers.run(inbound).await;
            drain.tally(result.as_ref().err());
            let _in_flight = in_flight;
            result
        })
        .await;
        match finished {
            Ok(Ok(outcome)) => helper_response(helper, outcome),
            Ok(Err(error)) | Err(error) => fail(&error, ErrorProtocol::OpenAi),
        }
    })
    .await
}

async fn prepare_helper<A: ApiAuthentication + 'static>(
    http: &Http<A>,
    entry: &Entry,
    parts: &Parts,
    body: Body,
    helper: RealtimeHelper,
    pattern: &str,
) -> Result<HelperInbound, AppError> {
    let creds = credentials(&parts.headers)?.ok_or(AppError::Auth(AuthError::Unauthenticated))?;
    let ctx = http.context(parts, pattern)?;
    http.svc
        .auth
        .authenticate_inference(Some(&creds), &ctx)
        .await?;
    let media = parts
        .headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .map(|value| value.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let content_type = match (helper, media.as_str()) {
        (RealtimeHelper::Call, "application/sdp") => "application/sdp",
        (
            RealtimeHelper::ClientSecret | RealtimeHelper::TranscriptionSession,
            "" | "application/json",
        ) => "application/json",
        _ => return Err(AppError::UnsupportedMediaType),
    };
    let limit = litellm_app::session::MAX_HELPER_BODY_BYTES;
    let body = read_limited_body(http, &parts.headers, body, limit).await?;
    let query = forwarded_query(parts.uri.query()).ok_or_else(|| AppError::InvalidRequest {
        reason: "the query string is too long".to_owned(),
    })?;
    Ok(HelperInbound {
        creds: Some(creds),
        ctx,
        request_id: entry.request_id(),
        cancel: http.edge.shutdown.child_token(),
        helper,
        content_type: content_type.to_owned(),
        query,
        body,
    })
}

fn helper_response(
    helper: RealtimeHelper,
    outcome: litellm_app::session::HelperOutcome,
) -> Response {
    let litellm_app::session::HelperOutcome { reply, ratelimit } = outcome;
    let status = StatusCode::from_u16(reply.status)
        .ok()
        .filter(StatusCode::is_success)
        .unwrap_or(StatusCode::BAD_GATEWAY);
    let mut response = Response::new(Body::from(reply.body));
    *response.status_mut() = status;
    *response.headers_mut() = ratelimit_headers(&ratelimit);
    let content_type = HeaderValue::from_str(&reply.content_type)
        .unwrap_or_else(|_| HeaderValue::from_static("application/json"));
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, content_type);
    if helper != RealtimeHelper::Call {
        response
            .headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    }
    response
}
