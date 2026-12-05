//! The HTTP edge of the passthrough (design §8.18.9). A request whose path and method match a
//! registered endpoint is served by it before the router sees it, so that a registered path
//! inside a built-in wildcard prefix takes effect; every other request goes on to the router.
//! The service is attached to the router with [`attach`].

use std::io;
use std::sync::Arc;

use axum::Extension;
use axum::Router;
use axum::body::Body;
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{FromRequestParts, MatchedPath, Request, State};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use futures_util::stream::SplitStream;
use futures_util::{SinkExt, StreamExt};
use http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use litellm_app::auth::{AuthError, Principal};
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::passthrough::{
    Audience, Auth, Caller, Hit, PassthroughBody, PassthroughRequest, PassthroughResponse,
    PassthroughService, PassthroughSockets, PassthroughTarget, SocketCaller, SocketClient,
    SocketEnd, SocketMessage, SocketSummary, SocketUpgrade,
};
use litellm_domain::ids::RequestId;
use litellm_domain::passthrough::route::HttpMethod;
use litellm_domain::passthrough::usage::Handler;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::auth::{credentials, is_websocket_upgrade, offered_subprotocols, websocket_credentials};
use crate::capability_switch::{EndpointFamily, is_off, refusal};
use crate::error::{ErrorProtocol, ratelimit_headers};
use crate::inference::{Http, detached, fail, read_limited_body, traced};
use crate::realtime::{ReadEnd, header_bytes, is_capacity};
use crate::request_log_mw::{SocketClosing, claim, context_of, note_socket_close};
use litellm_app::request_log::{EndHold, RequestLogContext};
use litellm_domain::request_log::Surface;

const ROUTE_LABEL: &str = "passthrough";
const MAX_QUERY_BYTES: usize = 4096;
const CHANNEL_FRAMES: usize = 256;

enum Served {
    Endpoint(Arc<PassthroughTarget>),
    Provider(Handler),
}

/// Makes `service` serve the registered endpoints of `router`.
pub fn attach(router: Router, service: Arc<PassthroughService>) -> Router {
    router.layer(Extension(service))
}

/// Makes `sockets` serve the WebSocket upgrades of the registered endpoints of `router`. Without
/// it an upgrade request to a registered path is refused, never served as a plain request.
pub fn attach_sockets(router: Router, sockets: Arc<PassthroughSockets>) -> Router {
    router.layer(Extension(sockets))
}

/// A failed authentication keeps the caller-supplied key prefix in the log, never the credential.
fn note_presented_key(log: &RequestLogContext, headers: &HeaderMap, upgrade: bool) {
    let creds = if upgrade {
        websocket_credentials(headers)
    } else {
        credentials(headers)
    };
    if let Ok(Some(creds)) = creds {
        log.set_presented_key(creds.token().expose());
    }
}

fn headers_of(parts: &http::request::Parts) -> Vec<(String, String)> {
    parts
        .headers
        .iter()
        .filter(|(name, _)| name.as_str() != "sec-websocket-protocol")
        .filter_map(|(name, value)| {
            Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
        })
        .chain(
            Some(offered_subprotocols(&parts.headers))
                .filter(|tokens| !tokens.is_empty())
                .map(|tokens| ("sec-websocket-protocol".to_owned(), tokens.join(", "))),
        )
        .collect()
}

fn render(response: PassthroughResponse, in_flight: crate::ops::InFlightGuard) -> Response {
    let Ok(status) = StatusCode::from_u16(response.status) else {
        return fail(
            &AppError::Internal("the upstream answered with an invalid status"),
            ErrorProtocol::OpenAi,
        );
    };
    let body = match response.body {
        PassthroughBody::Complete(bytes) => Body::from(bytes),
        PassthroughBody::Stream(stream) => Body::from_stream(stream.map(move |chunk| {
            let _held = &in_flight;
            chunk.map_err(io::Error::other)
        })),
    };
    let mut out = Response::new(body);
    *out.status_mut() = status;
    for (name, value) in &response.headers {
        if let (Ok(name), Ok(value)) = (
            HeaderName::from_bytes(name.as_bytes()),
            HeaderValue::from_str(value),
        ) {
            out.headers_mut().append(name, value);
        }
    }
    if let Some(limits) = &response.ratelimit {
        out.headers_mut().extend(ratelimit_headers(limits));
    }
    out
}

/// Whether the passthrough providers may serve the path: no router route matched it, or only the
/// files or batches alias did and its first segment names no provider of the registry. The aliases
/// answer for the providers of the registry; a passthrough-only prefix belongs to the passthrough
/// route, which authenticates first.
fn owns_path<A: ApiAuthentication + 'static>(http: &Http<A>, req: &Request) -> bool {
    let Some(matched) = req.extensions().get::<MatchedPath>() else {
        return true;
    };
    (crate::files::is_alias(matched.as_str()) || crate::jobs::is_alias(matched.as_str()))
        && req
            .uri()
            .path()
            .split('/')
            .nth(1)
            .is_some_and(|segment| http.svc.providers.resolve(segment).is_none())
}

pub(crate) async fn intercept<A: ApiAuthentication + 'static>(
    State(http): State<Arc<Http<A>>>,
    req: Request,
    next: Next,
) -> Response {
    let Some(service) = req.extensions().get::<Arc<PassthroughService>>().cloned() else {
        return next.run(req).await;
    };
    let Ok(method) = req.method().as_str().parse::<HttpMethod>() else {
        return next.run(req).await;
    };
    let global = service
        .table()
        .lookup(method, req.uri().path(), Audience::Global);
    let open = match &global {
        Hit::Endpoint(target) => target.auth == Auth::None,
        Hit::Pass => false,
    };
    let provider = owns_path(&http, &req)
        .then(|| service.table().provider(method, req.uri().path()))
        .flatten();
    let may_need_caller = matches!(global, Hit::Endpoint(_))
        || service.table().org_candidate(method, req.uri().path());
    if !open && !may_need_caller && provider.is_none() {
        return next.run(req).await;
    }
    let upgrade = is_websocket_upgrade(req.headers());
    if upgrade && header_bytes(req.headers()) > http.edge.realtime.max_handshake_bytes {
        return StatusCode::REQUEST_HEADER_FIELDS_TOO_LARGE.into_response();
    }
    let sockets = req.extensions().get::<Arc<PassthroughSockets>>().cloned();
    let (parts, body) = req.into_parts();
    let log = context_of(&parts.extensions);
    if let Some(log) = &log {
        note_presented_key(log, &parts.headers, upgrade);
    }
    let (principal, served) = if let (true, Hit::Endpoint(first)) = (open, global) {
        (None, Served::Endpoint(first))
    } else {
        let principal = match http.authenticate(&parts, ROUTE_LABEL).await {
            Ok(principal) => principal,
            Err(error) => {
                claim(log.as_ref(), Surface::Passthrough, "passthrough");
                return fail(&error, ErrorProtocol::OpenAi);
            }
        };
        match service
            .table()
            .lookup(method, parts.uri.path(), Audience::Org(principal.org))
        {
            Hit::Endpoint(target) => (Some(principal), Served::Endpoint(target)),
            Hit::Pass => match provider {
                Some(handler) => (Some(principal), Served::Provider(handler)),
                None => return next.run(Request::from_parts(parts, body)).await,
            },
        }
    };
    if is_off(&parts.extensions, EndpointFamily::Passthrough) {
        return refusal(EndpointFamily::Passthrough);
    }
    let body_limit = match &served {
        Served::Endpoint(target) => target.body_limit,
        Served::Provider(_) => service.provider_body_limit(),
    };
    let principal = principal.filter(|_| match &served {
        Served::Endpoint(target) => target.auth == Auth::Required,
        Served::Provider(_) => true,
    });
    let family = match (&served, upgrade) {
        (Served::Endpoint(_), true) => "passthrough_socket",
        (Served::Endpoint(_), false) => "passthrough",
        (Served::Provider(_), _) => "passthrough_provider",
    };
    claim(log.as_ref(), Surface::Passthrough, family);
    if let (Some(log), Some(principal)) = (&log, &principal) {
        log.set_principal(principal);
    }
    if upgrade {
        let (Some(sockets), Served::Endpoint(target)) = (sockets, served) else {
            return fail(&AppError::NotFound, ErrorProtocol::OpenAi);
        };
        return socket_upgrade(http, sockets, principal, target, parts).await;
    }
    traced(&http, &parts.headers, ROUTE_LABEL, |_| async {
        let Some(in_flight) = http.edge.drain.enter() else {
            return fail(&AppError::ShuttingDown, ErrorProtocol::OpenAi);
        };
        let context = match http.context(&parts, ROUTE_LABEL) {
            Ok(context) => context,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        let raw = match read_limited_body(&http, &parts.headers, body, body_limit).await {
            Ok(raw) => raw,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        let cancel = http.edge.shutdown.child_token();
        let client_gone = cancel.clone().drop_guard();
        let request = PassthroughRequest {
            method,
            path: parts.uri.path().to_owned(),
            query: parts.uri.query().map(str::to_owned),
            headers: headers_of(&parts),
            body: raw,
            request_id: RequestId::from_ulid(http.svc.ids.ulid()),
            cancel,
        };
        let drain = Arc::clone(&http.edge.drain);
        let finished = detached(&http.svc.tasks, async move {
            let caller = match &principal {
                Some(principal) => Caller::Keyed(principal),
                None => Caller::Anonymous(context.client_ip),
            };
            let result = match (&served, &principal) {
                (Served::Endpoint(target), _) => service.call(caller, target, request).await,
                (Served::Provider(handler), Some(principal)) => {
                    service.call_provider(principal, *handler, request).await
                }
                (Served::Provider(_), None) => Err(AppError::Auth(AuthError::Unauthenticated)),
            };
            drain.tally(result.as_ref().err());
            result
        })
        .await;
        drop(client_gone.disarm());
        match finished {
            Ok(Ok(response)) => render(response, in_flight),
            Ok(Err(error)) | Err(error) => fail(&error, ErrorProtocol::OpenAi),
        }
    })
    .await
}

/// The upgrade request of a registered endpoint: the caller is authorized and the session is
/// opened (window armed, upstream connected) before the connection is accepted. A request that
/// fails any step is answered with a plain HTTP response and never becomes a WebSocket.
async fn socket_upgrade<A: ApiAuthentication + 'static>(
    http: Arc<Http<A>>,
    sockets: Arc<PassthroughSockets>,
    principal: Option<Arc<Principal>>,
    target: Arc<PassthroughTarget>,
    mut parts: http::request::Parts,
) -> Response {
    let hold = context_of(&parts.extensions).map(|log| log.hold_end());
    let headers = parts.headers.clone();
    let shared = Arc::clone(&http);
    traced(&http, &headers, ROUTE_LABEL, |entry| async move {
        let http = shared;
        let Some(in_flight) = http.edge.drain.enter() else {
            return fail(&AppError::ShuttingDown, ErrorProtocol::OpenAi);
        };
        let context = match http.context(&parts, ROUTE_LABEL) {
            Ok(context) => context,
            Err(error) => return fail(&error, ErrorProtocol::OpenAi),
        };
        if parts
            .uri
            .query()
            .is_some_and(|query| query.len() > MAX_QUERY_BYTES)
        {
            let error = AppError::InvalidRequest {
                reason: "the query string is too long".to_owned(),
            };
            return fail(&error, ErrorProtocol::OpenAi);
        }
        let caller = match principal {
            Some(principal) => SocketCaller::Keyed(principal),
            None => SocketCaller::Anonymous(context.client_ip),
        };
        let upgrade = match WebSocketUpgrade::from_request_parts(&mut parts, &()).await {
            Ok(upgrade) => upgrade,
            Err(rejection) => return rejection.into_response(),
        };
        let request = SocketUpgrade {
            path: parts.uri.path().to_owned(),
            query: parts.uri.query().map(str::to_owned),
            headers: headers_of(&parts),
            request_id: entry.request_id(),
            cancel: http.edge.shutdown.child_token(),
        };
        let open = match sockets.open(caller, target, request).await {
            Ok(open) => open,
            Err(error) => {
                http.edge.drain.tally(Some(&error));
                return fail(&error, ErrorProtocol::OpenAi);
            }
        };
        http.edge.drain.tally(None);
        let limit = sockets.max_message_bytes();
        let tasks = http.svc.tasks.clone();
        upgrade
            .protocols(offered_subprotocols(&parts.headers))
            .max_message_size(limit)
            .max_frame_size(limit)
            .on_upgrade(move |socket| async move {
                let (to_session, incoming) = mpsc::channel(CHANNEL_FRAMES);
                let (outgoing, from_session) = mpsc::channel(CHANNEL_FRAMES);
                let session = tasks.spawn(async move {
                    let summary = open.run(SocketClient { incoming, outgoing }).await;
                    drop(in_flight);
                    summary
                });
                bridge(socket, session, to_session, from_session, limit, hold).await;
            })
    })
    .await
}

async fn read_loop(
    mut stream: SplitStream<WebSocket>,
    to_session: mpsc::Sender<SocketMessage>,
    limit: usize,
) -> ReadEnd {
    while let Some(message) = stream.next().await {
        let frame = match message {
            Ok(Message::Text(text)) => SocketMessage::Text(text.as_str().to_owned()),
            Ok(Message::Binary(bytes)) => SocketMessage::Binary(bytes),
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

fn message_of(frame: SocketMessage) -> Message {
    match frame {
        SocketMessage::Text(text) => Message::Text(text.into()),
        SocketMessage::Binary(bytes) => Message::Binary(bytes),
    }
}

/// Moves the session's frames to the socket until the session ends, then closes the socket with
/// the code the end maps to. The client's frames travel in a task of their own, so a session
/// that is slow to read never stops the frames it writes.
async fn bridge(
    socket: WebSocket,
    session: JoinHandle<SocketSummary>,
    to_session: mpsc::Sender<SocketMessage>,
    mut from_session: mpsc::Receiver<SocketMessage>,
    limit: usize,
    hold: Option<EndHold>,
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
    let ended = session.await.ok();
    if let Some(hold) = &hold {
        note_socket_close(hold, &closing_of(read, ended));
    }
    if let Some((code, reason)) = close_for(read, ended) {
        let frame = CloseFrame {
            code,
            reason: reason.into(),
        };
        if sink.send(Message::Close(Some(frame))).await.is_err() {
            tracing::debug!(event = "passthrough_socket_close_frame_not_delivered", code);
        }
    }
}

/// How the connection ended for the request log, from the same two ends the close code is.
fn closing_of(read: Option<ReadEnd>, ended: Option<SocketSummary>) -> SocketClosing<'static> {
    if read == Some(ReadEnd::TooLarge) {
        return SocketClosing::FrameTooLarge;
    }
    let Some(summary) = ended else {
        return SocketClosing::SessionLost;
    };
    match summary.end {
        SocketEnd::ClientClosed if read == Some(ReadEnd::Failed) => SocketClosing::ClientFailed,
        SocketEnd::ClientClosed => SocketClosing::ClientClosed,
        SocketEnd::UpstreamEnded => SocketClosing::UpstreamEnded,
        SocketEnd::Limit(_) | SocketEnd::NextWindowRefused => SocketClosing::LimitReached,
        SocketEnd::FrameRejected => SocketClosing::FrameRejected,
        SocketEnd::Shutdown => SocketClosing::Shutdown,
    }
}

/// The close code and reason a connection ends with, `None` when the client closed first. The
/// only place a session's end becomes a close code.
fn close_for(read: Option<ReadEnd>, ended: Option<SocketSummary>) -> Option<(u16, &'static str)> {
    if read == Some(ReadEnd::TooLarge) {
        return Some((1009, "frame too large"));
    }
    let Some(summary) = ended else {
        return Some((1011, "internal error"));
    };
    match summary.end {
        SocketEnd::ClientClosed => {
            (read == Some(ReadEnd::Failed)).then_some((1002, "protocol error"))
        }
        SocketEnd::UpstreamEnded => Some((1011, "upstream closed")),
        SocketEnd::Limit(_) | SocketEnd::NextWindowRefused => Some((1008, "session limit reached")),
        SocketEnd::FrameRejected => Some((1008, "policy violation")),
        SocketEnd::Shutdown => Some((1001, "going away")),
    }
}
