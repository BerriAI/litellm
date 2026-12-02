//! The 2024-11-05 HTTP+SSE transport (design §8.10.5): `GET /mcp/sse` opens a stream whose first
//! event names the message endpoint, `POST /mcp/sse/messages?session_id=` feeds the session, and
//! the answers arrive on the stream.
//!
//! The protocol service of a session runs on the instance that holds its SSE connection, so a
//! message that reaches another instance finds no session and is answered 404: the client has to
//! reconnect. That is inherent to the transport (appendix A). The endpoint a client is told to
//! post to is a path on the origin that served the stream, never an absolute URL.

use std::collections::HashMap;
use std::convert::Infallible;
use std::io;
use std::sync::{Arc, Mutex, PoisonError};

use axum::Router;
use axum::body::Body;
use axum::extract::{RawQuery, State};
use axum::response::Response;
use axum::routing::{get, post};
use bytes::Bytes;
use futures_util::StreamExt;
use http::header::{CACHE_CONTROL, CONTENT_TYPE};
use http::{HeaderValue, Request, StatusCode};
use http_body_util::{BodyExt, LengthLimitError, Limited};
use litellm_app::mcp::session::{LegacySender, McpFlows, RelayError, session_origin};
use litellm_domain::mcp::session::{DEFAULT_PER_OWNER_SESSIONS, OwnerFp, RouteScope, SessionId};
use rand::RngCore;
use rmcp::model::{ClientJsonRpcMessage, GetExtensions, ServerJsonRpcMessage};
use rmcp::service::{RoleServer, serve_server_with_ct};
use rmcp::transport::Transport;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use super::Authenticated;
use super::handler::GatewayHandler;
use super::policy::{DownstreamTransport, ProtocolPolicy};
use super::routes::{McpHttp, admit, refusal};
use crate::session::{form_pairs, only};

const ENDPOINT_PATH: &str = "/mcp/sse/messages";
const STREAM_BUFFER: usize = 64;
const SESSION_BUFFER: usize = 64;
const PROTOCOL_VERSION_HEADER: &str = "mcp-protocol-version";
const KEEP_ALIVE_EVERY: std::time::Duration = std::time::Duration::from_secs(60);

struct LegacySession {
    owner: OwnerFp,
    /// The principal reference and permission generation the stream was opened under; a forwarded
    /// message must come from the same principal at the same generation.
    principal_ref: String,
    generation: u64,
    /// Ends the session service and the stream.
    cancel: CancellationToken,
    to_service: mpsc::Sender<ClientJsonRpcMessage>,
    /// Who opened the stream: the identity a message forwarded from another instance runs as.
    /// The instance that received that message has authenticated and authorized it first, and no
    /// credential crosses instances.
    authenticated: Authenticated,
}

/// The SSE sessions this instance holds.
#[derive(Default)]
pub struct LegacySessions {
    sessions: Mutex<HashMap<String, LegacySession>>,
}

impl std::fmt::Debug for LegacySessions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LegacySessions(..)")
    }
}

fn attach_parts(message: &mut ClientJsonRpcMessage, parts: http::request::Parts) {
    match message {
        ClientJsonRpcMessage::Request(request) => {
            request.request.extensions_mut().insert(parts);
        }
        ClientJsonRpcMessage::Notification(notification) => {
            notification.notification.extensions_mut().insert(parts);
        }
        _ => {}
    }
}

impl LegacySessions {
    /// Delivers a message another instance forwarded to the session this instance holds.
    /// The holder has no credential of the sender, so it cannot resolve the principal afresh: the
    /// sender (resolved by the receiving instance) has to be the stream's owner at the stream's
    /// permission generation, otherwise the message is dropped and the session ended, because the
    /// identity it would run as is stale.
    pub async fn deliver_forwarded(
        &self,
        sid: &str,
        sender: &LegacySender,
        body: serde_json::Value,
    ) {
        let target = {
            let mut sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
            let verdict = sessions.get(sid).map(|session| {
                let current = session.owner == sender.owner
                    && session.principal_ref == sender.principal_ref
                    && session.generation == sender.generation;
                (
                    current,
                    session.to_service.clone(),
                    session.authenticated.clone(),
                )
            });
            match verdict {
                Some((true, to_service, authenticated)) => Some((to_service, authenticated)),
                Some((false, ..)) => {
                    tracing::warn!("mcp_legacy_forward_refused_stale_identity");
                    if let Some(stale) = sessions.remove(sid) {
                        stale.cancel.cancel();
                    }
                    None
                }
                None => None,
            }
        };
        let Some((sender, authenticated)) = target else {
            tracing::debug!("mcp_legacy_forward_without_session");
            return;
        };
        let Ok(mut message) = serde_json::from_value::<ClientJsonRpcMessage>(body) else {
            tracing::warn!("mcp_legacy_forward_malformed");
            return;
        };
        let (mut parts, ()) = Request::new(()).into_parts();
        parts.extensions.insert(authenticated);
        attach_parts(&mut message, parts);
        if sender.send(message).await.is_err() {
            tracing::debug!("mcp_legacy_forward_session_ended");
        }
    }

    fn insert(&self, id: String, session: LegacySession) -> bool {
        let mut sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        let held = sessions
            .values()
            .filter(|held| held.owner == session.owner)
            .count();
        let cap = usize::try_from(DEFAULT_PER_OWNER_SESSIONS).unwrap_or(usize::MAX);
        if held >= cap {
            return false;
        }
        sessions.insert(id, session);
        true
    }

    /// Ends the session of `id` held here, if any.
    pub fn revoke(&self, id: &str) {
        if let Some(session) = self
            .sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(id)
        {
            session.cancel.cancel();
        }
    }

    fn remove(&self, id: &str) {
        self.sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(id);
    }

    /// The channel of a session the caller owns; a session of someone else is as absent as an
    /// unknown one.
    fn sender_of(&self, id: &str, owner: &OwnerFp) -> Option<mpsc::Sender<ClientJsonRpcMessage>> {
        let sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        sessions
            .get(id)
            .filter(|session| &session.owner == owner)
            .map(|session| session.to_service.clone())
    }
}

pub fn routes<F: McpFlows>(state: Arc<McpHttp<F>>) -> Router {
    Router::new()
        .route("/mcp/sse", get(open::<F>))
        .route("/mcp/sse/", get(open::<F>))
        .route("/mcp/sse/messages", post(message::<F>))
        .route("/mcp/sse/messages/", post(message::<F>))
        .with_state(state)
}

/// The server half of a session as an rmcp transport.
struct ChannelTransport {
    out: mpsc::Sender<ServerJsonRpcMessage>,
    inbound: mpsc::Receiver<ClientJsonRpcMessage>,
}

impl Transport<RoleServer> for ChannelTransport {
    type Error = io::Error;

    fn send(
        &mut self,
        item: ServerJsonRpcMessage,
    ) -> impl Future<Output = Result<(), io::Error>> + Send + 'static {
        let out = self.out.clone();
        async move {
            out.send(item)
                .await
                .map_err(|_| io::Error::from(io::ErrorKind::BrokenPipe))
        }
    }

    fn receive(&mut self) -> impl Future<Output = Option<ClientJsonRpcMessage>> + Send {
        self.inbound.recv()
    }

    async fn close(&mut self) -> Result<(), io::Error> {
        self.inbound.close();
        Ok(())
    }
}

fn session_id() -> String {
    let mut bytes = [0u8; 16];
    rand::rngs::OsRng.fill_bytes(&mut bytes);
    hex_encode(&bytes)
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Whether the request names a version that is not valid on HTTP+SSE (the table of
/// `ProtocolPolicy::transport_allows`; today `2026-07-28`).
fn removed_version(protocol: &ProtocolPolicy, parts: &http::request::Parts) -> bool {
    parts
        .headers
        .get(PROTOCOL_VERSION_HEADER)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|version| !protocol.transport_allows(version, DownstreamTransport::LegacySse))
}

fn frame(event: &str, data: &str) -> Bytes {
    Bytes::from(format!("event: {event}\ndata: {data}\n\n"))
}

async fn open<F: McpFlows>(State(st): State<Arc<McpHttp<F>>>, request: Request<Body>) -> Response {
    let (mut parts, _) = request.into_parts();
    if removed_version(&st.config.protocol, &parts) {
        return refusal(StatusCode::BAD_REQUEST, "unsupported_protocol_version");
    }
    let (authenticated, client_ip) = match admit(&st, &mut parts, &RouteScope::Aggregate).await {
        Ok(admitted) => admitted,
        Err(response) => return *response,
    };
    let Some(origin) = session_origin(
        &authenticated.principal,
        &authenticated.scope,
        client_ip,
        None,
    ) else {
        return refusal(StatusCode::INTERNAL_SERVER_ERROR, "internal");
    };
    let id = session_id();
    let (to_service, inbound) = mpsc::channel(SESSION_BUFFER);
    let (out, outbound) = mpsc::channel(STREAM_BUFFER);
    let cancel = st.config.shutdown.child_token();
    let session = LegacySession {
        owner: origin.owner_fp.clone(),
        principal_ref: origin.principal_ref.clone(),
        generation: origin.config_generation,
        cancel: cancel.clone(),
        to_service,
        authenticated,
    };
    if !st.config.legacy.insert(id.clone(), session) {
        return refusal(StatusCode::TOO_MANY_REQUESTS, "session_cap");
    }
    let held_sid = SessionId::new(id.clone());
    if let (Some(relay), Some(held)) = (&st.config.relay, &held_sid)
        && relay.register(held, &origin).await.is_err()
    {
        st.config.legacy.remove(&id);
        return refusal(StatusCode::SERVICE_UNAVAILABLE, "session_store_unavailable");
    }
    let handler = GatewayHandler::new(st.flows.clone(), st.config.protocol.clone())
        .with_peers(st.config.peers.clone())
        .with_sessions(st.config.sessions.clone())
        .with_legacy_session(id.clone());
    let sessions = st.clone();
    let session_cancel = cancel.clone();
    let sid = id.clone();
    tokio::spawn(async move {
        let transport = ChannelTransport { out, inbound };
        match serve_server_with_ct(handler, transport, session_cancel).await {
            Ok(running) => {
                if let Err(error) = running.waiting().await {
                    tracing::warn!(%error, "mcp_legacy_session_ended_abnormally");
                }
            }
            Err(error) => tracing::debug!(%error, "mcp_legacy_session_not_initialized"),
        }
        sessions.config.legacy.remove(&sid);
        if let (Some(relay), Some(held)) = (&sessions.config.relay, SessionId::new(sid)) {
            relay.forget(&held).await;
        }
    });
    if let (Some(relay), Some(held)) = (st.config.relay.clone(), held_sid) {
        let alive = cancel.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(KEEP_ALIVE_EVERY);
            tick.tick().await;
            loop {
                tokio::select! {
                    _ = alive.cancelled() => return,
                    _ = tick.tick() => {
                        if relay.keep_alive(&held).await == Err(RelayError::NotHeld) {
                            alive.cancel();
                            return;
                        }
                    }
                }
            }
        });
    }
    let guard = cancel.drop_guard();
    let endpoint = format!("{ENDPOINT_PATH}?session_id={id}");
    let stream = futures_util::stream::once(async move { frame("endpoint", &endpoint) })
        .chain(
            futures_util::stream::unfold(outbound, |mut outbound| async move {
                outbound.recv().await.map(|message| (message, outbound))
            })
            .filter_map(|message| async move {
                serde_json::to_string(&message)
                    .ok()
                    .map(|data| frame("message", &data))
            }),
        )
        .map(move |bytes| {
            let _held = &guard;
            Ok::<Bytes, Infallible>(bytes)
        });
    let mut response = Response::new(Body::from_stream(stream));
    let headers = response.headers_mut();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    response
}

async fn message<F: McpFlows>(
    State(st): State<Arc<McpHttp<F>>>,
    RawQuery(query): RawQuery,
    request: Request<Body>,
) -> Response {
    let (mut parts, body) = request.into_parts();
    if removed_version(&st.config.protocol, &parts) {
        return refusal(StatusCode::BAD_REQUEST, "unsupported_protocol_version");
    }
    let (authenticated, client_ip) = match admit(&st, &mut parts, &RouteScope::Aggregate).await {
        Ok(admitted) => admitted,
        Err(response) => return *response,
    };
    let Some(origin) = session_origin(
        &authenticated.principal,
        &authenticated.scope,
        client_ip,
        None,
    ) else {
        return refusal(StatusCode::INTERNAL_SERVER_ERROR, "internal");
    };
    let pairs = form_pairs(query.as_deref().unwrap_or("").as_bytes());
    let Some(wanted) = only(&pairs, "session_id") else {
        return refusal(StatusCode::NOT_FOUND, "session_not_found");
    };
    let local = st.config.legacy.sender_of(wanted, &origin.owner_fp);
    let bytes = match Limited::new(body, st.config.limits.max_message_bytes)
        .collect()
        .await
    {
        Ok(collected) => collected.to_bytes(),
        Err(error) if error.downcast_ref::<LengthLimitError>().is_some() => {
            return refusal(StatusCode::PAYLOAD_TOO_LARGE, "message_too_large");
        }
        Err(_) => return refusal(StatusCode::BAD_REQUEST, "unreadable_body"),
    };
    let Ok(body) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return refusal(StatusCode::BAD_REQUEST, "invalid_message");
    };
    let Ok(mut message) = serde_json::from_value::<ClientJsonRpcMessage>(body.clone()) else {
        return refusal(StatusCode::BAD_REQUEST, "invalid_message");
    };
    let held = SessionId::new(wanted);
    let Some(sender) = local else {
        let (Some(relay), Some(held)) = (&st.config.relay, &held) else {
            return refusal(StatusCode::NOT_FOUND, "session_not_found");
        };
        let from = LegacySender {
            owner: origin.owner_fp.clone(),
            principal_ref: origin.principal_ref.clone(),
            generation: origin.config_generation,
        };
        return match relay.forward(held, &from, body).await {
            Ok(()) => accepted(),
            Err(RelayError::NotHeld) => refusal(StatusCode::NOT_FOUND, "session_not_found"),
            Err(RelayError::Unavailable) => {
                refusal(StatusCode::SERVICE_UNAVAILABLE, "session_store_unavailable")
            }
        };
    };
    // The store record is the fact: a session ended by an administrator is gone here too.
    if let (Some(relay), Some(held)) = (&st.config.relay, &held) {
        match relay.keep_alive(held).await {
            Ok(()) => {}
            Err(RelayError::NotHeld) => {
                st.config.legacy.revoke(wanted);
                return refusal(StatusCode::NOT_FOUND, "session_not_found");
            }
            Err(RelayError::Unavailable) => {
                return refusal(StatusCode::SERVICE_UNAVAILABLE, "session_store_unavailable");
            }
        }
    }
    parts.extensions.insert(origin);
    parts.extensions.insert(authenticated);
    attach_parts(&mut message, parts);
    if sender.send(message).await.is_err() {
        return refusal(StatusCode::NOT_FOUND, "session_not_found");
    }
    accepted()
}

fn accepted() -> Response {
    let mut response = Response::new(Body::empty());
    *response.status_mut() = StatusCode::ACCEPTED;
    response
}
