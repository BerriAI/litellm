use std::{
    collections::HashMap,
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use litellm_http::{Client, websocket::MessageLimit};
use litellm_secret_value::SecretValue;
use litellm_ws_relay::{
    Provider, ProviderSocket, Received, WebSocket, WebSocketProvider, WebSocketTarget,
};

use super::Error;

#[derive(Clone)]
pub struct ResponsesWebSocketConnection(Arc<Connection>);

struct Connection {
    socket: WebSocket,
    closed: AtomicBool,
}

impl ResponsesWebSocketConnection {
    #[tracing::instrument(
        name = "litellm.websocket.connect_url",
        level = "debug",
        skip_all,
        fields(outcome)
    )]
    pub async fn connect_url(
        client: &Client,
        url: &str,
        headers: &HashMap<String, String>,
        timeout: Option<Duration>,
    ) -> Result<Self, Error> {
        litellm_inference::diagnostic::operation("litellm.websocket.connect_url", async {
            let target = WebSocketTarget {
                url: SecretValue::new(url),
                headers: headers
                    .iter()
                    .map(|(name, value)| (name.clone(), SecretValue::new(value.as_str())))
                    .collect(),
            };
            let provider = WebSocketProvider {
                http: client,
                limit: MessageLimit::Transport,
                connect_timeout: timeout,
            };
            let socket = provider.connect(&target).await?;
            Ok(Self(Arc::new(Connection {
                socket,
                closed: AtomicBool::new(false),
            })))
        })
        .await
    }

    #[tracing::instrument(
        name = "litellm.websocket.send_text",
        level = "debug",
        skip_all,
        fields(outcome)
    )]
    pub async fn send_text(&self, text: String) -> Result<(), Error> {
        litellm_inference::diagnostic::operation("litellm.websocket.send_text", async {
            if self.is_closed() {
                return Err(litellm_http::Error::websocket_closed().into());
            }
            self.0.socket.send(text).await
        })
        .await
    }

    #[tracing::instrument(
        name = "litellm.websocket.recv_text",
        level = "debug",
        skip_all,
        fields(outcome)
    )]
    pub async fn recv_text(&self) -> Result<Option<String>, Error> {
        litellm_inference::diagnostic::operation("litellm.websocket.recv_text", async {
            if self.is_closed() {
                return Ok(None);
            }
            match self.0.socket.recv().await? {
                Received::Frame(text) => Ok(Some(text)),
                Received::Closed(_) => {
                    self.0.closed.store(true, Ordering::Release);
                    Ok(None)
                }
                Received::Dropped(reason) => {
                    self.0.closed.store(true, Ordering::Release);
                    tracing::debug!(reason, "Responses WebSocket dropped");
                    Err(litellm_http::Error::websocket_closed().into())
                }
            }
        })
        .await
    }

    #[tracing::instrument(
        name = "litellm.websocket.close",
        level = "debug",
        skip_all,
        fields(outcome)
    )]
    pub async fn close(&self) {
        let Ok(()) = litellm_inference::diagnostic::operation("litellm.websocket.close", async {
            self.0.closed.store(true, Ordering::Release);
            self.0.socket.close().await;
            Ok::<(), Infallible>(())
        })
        .await;
    }

    fn is_closed(&self) -> bool {
        self.0.closed.load(Ordering::Acquire)
    }
}
