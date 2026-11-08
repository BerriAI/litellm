//! An upstream WebSocket as a realtime session (§8.18.5): the dialed socket's messages become
//! the session's events and the client's frames become messages. Dropping the session drops the
//! connection.

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::{SinkExt, StreamExt};
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::passthrough::{FaultKind, SocketMessage, UpstreamFault, UpstreamSocket};
use litellm_ports::provider::UpstreamError;
use litellm_ports::session::{ClientFrameBytes, UpstreamEvent, UpstreamSession};
use litellm_protocol::realtime::ServerEvent;

use crate::exchange::malformed;

/// A failed dial or a broken connection.
pub fn fault_error(fault: UpstreamFault) -> UpstreamError {
    let class = match fault.kind {
        FaultKind::Policy | FaultKind::Connect | FaultKind::Transport => {
            UpstreamErrorClass::Connection
        }
        FaultKind::Timeout => UpstreamErrorClass::Timeout,
        FaultKind::Request => UpstreamErrorClass::Server,
    };
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: fault.sent,
    }
}

fn event_of(text: &str) -> Result<UpstreamEvent, UpstreamError> {
    serde_json::from_str::<ServerEvent>(text)
        .map(|event| UpstreamEvent::Event(Box::new(event)))
        .map_err(|_| malformed())
}

/// With `binary_is_json` a binary message is read as a JSON event (Gemini Live sends its JSON
/// in binary frames); otherwise it stays binary.
fn upstream_event(
    message: SocketMessage,
    binary_is_json: bool,
) -> Result<UpstreamEvent, UpstreamError> {
    match message {
        SocketMessage::Text(text) => event_of(&text),
        SocketMessage::Binary(bytes) if binary_is_json => match std::str::from_utf8(&bytes) {
            Ok(text) => event_of(text),
            Err(_) => Err(malformed()),
        },
        SocketMessage::Binary(bytes) => Ok(UpstreamEvent::Binary(bytes)),
    }
}

fn socket_message(frame: ClientFrameBytes) -> SocketMessage {
    let ClientFrameBytes(bytes) = frame;
    match String::from_utf8(Vec::from(bytes)) {
        Ok(text) => SocketMessage::Text(text),
        Err(err) => SocketMessage::Binary(Bytes::from(err.into_bytes())),
    }
}

/// `on_client` sees every frame the client sends before it goes upstream.
pub fn session_of(
    socket: UpstreamSocket,
    binary_is_json: bool,
    on_client: impl Fn(ClientFrameBytes) -> ClientFrameBytes + Send + Sync + 'static,
) -> UpstreamSession {
    let UpstreamSocket { sink, events } = socket;
    let sink = sink
        .sink_map_err(fault_error)
        .with(move |frame: ClientFrameBytes| {
            std::future::ready(Ok::<SocketMessage, UpstreamError>(socket_message(
                on_client(frame),
            )))
        });
    let events = events
        .map(move |message| upstream_event(message.map_err(fault_error)?, binary_is_json))
        .boxed();
    let closed: BoxFuture<'static, ()> = Box::pin(std::future::ready(()));
    UpstreamSession::new(Box::pin(sink), events, move || closed)
}
