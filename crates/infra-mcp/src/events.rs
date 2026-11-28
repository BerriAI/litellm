//! rmcp `EventStore` over the Redis event bus (design §8.10.5, adr_008). rmcp hands the store
//! neither the session of a stream nor of a replay, so one store serves exactly one session.

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use futures_util::StreamExt;
use litellm_domain::mcp::ServerEvent;
use litellm_domain::mcp::event_id::{self, EventId};
use litellm_domain::mcp::session::SessionId;
use litellm_ports::mcp::{McpEventBus, McpStoreError};
use moka::sync::Cache;
use rmcp::model::ServerJsonRpcMessage;
use rmcp::transport::streamable_http_server::session::ServerSseMessage;
use rmcp::transport::streamable_http_server::session::store::{
    EventStore, EventStoreError, EventStream,
};
use serde_json::{Value, json};

const MESSAGE_METHOD: &str = "rpc.message";
const LOGGER_NAME: &str = "litellm-mcp-gateway";
const REPLAY_FAILED: &str = "The event stream failed and was closed, reconnect to resume.";
const BOUND_STREAMS: u64 = 1024;
const FORWARD_BUFFER: usize = 16;

#[derive(Debug, thiserror::Error)]
pub enum EventStoreFault {
    #[error("event store is not bound to a session")]
    Unbound,
    #[error("event does not encode as a stored event")]
    Unencodable,
    #[error(transparent)]
    Store(#[from] McpStoreError),
    #[error(transparent)]
    Replay(#[from] litellm_ports::mcp::ReplayError),
}

/// The session an event store serves. A session whose id rmcp generates is bound right after
/// `create_session` returns, before any event can be stored.
#[derive(Clone, Default)]
pub struct SessionScope(Arc<OnceLock<SessionId>>);

impl SessionScope {
    pub fn bound(sid: SessionId) -> SessionScope {
        let scope = SessionScope::default();
        scope.bind(sid);
        scope
    }

    /// Binds the scope once; later calls keep the first session and return `false`.
    pub fn bind(&self, sid: SessionId) -> bool {
        self.0.set(sid).is_ok()
    }

    fn get(&self) -> Result<&SessionId, EventStoreFault> {
        self.0.get().ok_or(EventStoreFault::Unbound)
    }
}

pub struct GatewayEventStore<B> {
    bus: Arc<B>,
    scope: SessionScope,
    bound_streams: Cache<String, ()>,
}

impl<B> GatewayEventStore<B> {
    pub fn new(bus: Arc<B>, scope: SessionScope) -> GatewayEventStore<B> {
        GatewayEventStore {
            bus,
            scope,
            bound_streams: Cache::new(BOUND_STREAMS),
        }
    }
}

fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn to_stored(event: &ServerSseMessage) -> Result<ServerEvent, EventStoreFault> {
    if event.message.is_none() && event.retry.is_none() {
        return Err(EventStoreFault::Unencodable);
    }
    let message = event
        .message
        .as_deref()
        .map(serde_json::to_value)
        .transpose()
        .map_err(|_| EventStoreFault::Unencodable)?;
    Ok(ServerEvent {
        method: MESSAGE_METHOD.to_owned(),
        params: json!({"message": message, "retry_ms": event.retry.map(millis)}),
    })
}

fn notification(event: ServerEvent) -> Option<ServerJsonRpcMessage> {
    serde_json::from_value(json!({
        "jsonrpc": "2.0",
        "method": event.method,
        "params": event.params,
    }))
    .ok()
}

fn from_stored(id: &EventId, event: ServerEvent) -> Option<ServerSseMessage> {
    let (message, retry) = if event.method == MESSAGE_METHOD {
        let message = match event.params.get("message")? {
            Value::Null => None,
            value => Some(serde_json::from_value::<ServerJsonRpcMessage>(value.clone()).ok()?),
        };
        let retry = event
            .params
            .get("retry_ms")
            .and_then(Value::as_u64)
            .map(Duration::from_millis);
        (message, retry)
    } else {
        (Some(notification(event)?), None)
    };
    let event_id = event_id::encode(id);
    match (message, retry) {
        (Some(message), retry) => {
            let mut sse = ServerSseMessage::new(event_id, message);
            sse.retry = retry;
            Some(sse)
        }
        (None, Some(retry)) => Some(ServerSseMessage::priming(event_id, retry)),
        (None, None) => None,
    }
}

fn error_event() -> Option<ServerSseMessage> {
    notification(ServerEvent {
        method: "notifications/message".to_owned(),
        params: json!({"level": "error", "logger": LOGGER_NAME, "data": REPLAY_FAILED}),
    })
    .map(ServerSseMessage::from_message)
}

#[async_trait::async_trait]
impl<B: McpEventBus + 'static> EventStore for GatewayEventStore<B> {
    async fn store_event(
        &self,
        stream_id: &str,
        event: &ServerSseMessage,
    ) -> Result<String, EventStoreError> {
        let sid = self.scope.get()?;
        let stored = to_stored(event)?;
        if !self.bound_streams.contains_key(stream_id) {
            self.bus
                .bind_stream(stream_id, sid)
                .await
                .map_err(EventStoreFault::from)?;
            self.bound_streams.insert(stream_id.to_owned(), ());
        }
        let id = self
            .bus
            .append(sid, stream_id, &stored)
            .await
            .map_err(EventStoreFault::from)?;
        Ok(event_id::encode(&id))
    }

    async fn replay_events_after(
        &self,
        last_event_id: &str,
    ) -> Result<EventStream, EventStoreError> {
        let sid = self.scope.get()?;
        let mut replay = self
            .bus
            .replay_after(sid, last_event_id)
            .await
            .map_err(EventStoreFault::from)?;
        let (tx, mut rx) = tokio::sync::mpsc::channel(FORWARD_BUFFER);
        tokio::spawn(async move {
            loop {
                let next = tokio::select! {
                    () = tx.closed() => return,
                    next = replay.next() => next,
                };
                let message = match next {
                    None => return,
                    Some(Ok((id, event))) => match from_stored(&id, event) {
                        Some(message) => message,
                        None => {
                            tracing::error!("stored mcp event does not decode, stream closed");
                            send_error_event(&tx).await;
                            return;
                        }
                    },
                    Some(Err(error)) => {
                        tracing::warn!(%error, "mcp replay failed after it started, stream closed");
                        send_error_event(&tx).await;
                        return;
                    }
                };
                if tx.send(message).await.is_err() {
                    return;
                }
            }
        });
        Ok(Box::pin(futures_util::stream::poll_fn(move |cx| {
            rx.poll_recv(cx)
        })))
    }
}

async fn send_error_event(tx: &tokio::sync::mpsc::Sender<ServerSseMessage>) {
    if let Some(message) = error_event()
        && tx.send(message).await.is_err()
    {
        tracing::debug!("client left before the replay error event");
    }
}
