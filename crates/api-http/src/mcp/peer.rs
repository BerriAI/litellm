//! The downstream client of one session as the application sees it (design §8.10.10): requests an
//! upstream server makes during a call (sampling, elicitation, roots) and the notifications the
//! gateway sends (log lines, resource updates, `list_changed`) travel over the rmcp peer of the
//! session's connection.

use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_app::mcp::features::{
    ClientCaps, DownstreamPeer, ELICITATION_METHOD, MESSAGE_NOTIFICATION, PROGRESS_NOTIFICATION,
    PeerError, RESOURCE_UPDATED, ROOTS_METHOD, SAMPLING_METHOD,
};
#[allow(
    deprecated,
    reason = "sampling and logging are deprecated in the newest protocol, older clients still use them"
)]
use rmcp::model::{CreateMessageRequestParams, LoggingMessageNotificationParam};
use rmcp::model::{
    ElicitRequestParams, ProgressNotificationParam, ResourceUpdatedNotificationParam,
};
use rmcp::service::{Peer, RoleServer, ServiceError, SubscriptionSendError, SubscriptionSink};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

pub const TOOLS_LIST_CHANGED: &str = "notifications/tools/list_changed";
pub const RESOURCES_LIST_CHANGED: &str = "notifications/resources/list_changed";

#[derive(Clone)]
pub struct RmcpPeer {
    peer: Peer<RoleServer>,
    caps: ClientCaps,
}

impl RmcpPeer {
    /// The peer with the capabilities its client declared in `initialize`; a client that declared
    /// none (or none this gateway reads) can be asked for nothing.
    pub fn new(peer: Peer<RoleServer>) -> RmcpPeer {
        let caps = peer
            .peer_info()
            .and_then(|info| serde_json::to_value(&info.capabilities).ok())
            .map(|capabilities| ClientCaps::from_json(&capabilities))
            .unwrap_or_default();
        RmcpPeer { peer, caps }
    }
}

fn service_error(error: ServiceError) -> PeerError {
    match error {
        ServiceError::McpError(data) => PeerError::Rpc {
            code: i64::from(data.code.0),
            message: data.message.into_owned(),
            data: data.data,
        },
        ServiceError::Timeout { .. } => PeerError::Timeout,
        ServiceError::TransportClosed | ServiceError::TransportSend(_) => PeerError::Disconnected,
        _ => PeerError::Unsupported,
    }
}

fn invalid(what: &'static str) -> PeerError {
    PeerError::Rpc {
        code: -32602,
        message: format!("the {what} are not valid"),
        data: None,
    }
}

fn typed<T: DeserializeOwned>(params: Value, what: &'static str) -> Result<T, PeerError> {
    serde_json::from_value(params).map_err(|_| invalid(what))
}

fn json_of<T: Serialize>(result: &T) -> Result<Value, PeerError> {
    serde_json::to_value(result).map_err(|_| invalid("result"))
}

impl RmcpPeer {
    #[allow(
        deprecated,
        reason = "sampling and roots are deprecated in the newest protocol; older clients use them"
    )]
    async fn ask(&self, method: &str, params: Value) -> Result<Value, PeerError> {
        match method {
            SAMPLING_METHOD => {
                let params: CreateMessageRequestParams = typed(params, "sampling parameters")?;
                json_of(
                    &self
                        .peer
                        .create_message(params)
                        .await
                        .map_err(service_error)?,
                )
            }
            ELICITATION_METHOD => {
                let params: ElicitRequestParams = typed(params, "elicitation parameters")?;
                json_of(
                    &self
                        .peer
                        .create_elicitation(params)
                        .await
                        .map_err(service_error)?,
                )
            }
            ROOTS_METHOD => json_of(&self.peer.list_roots().await.map_err(service_error)?),
            _ => Err(PeerError::Unsupported),
        }
    }

    #[allow(deprecated, reason = "logging is deprecated in the newest protocol")]
    async fn tell(&self, method: &str, params: Value) -> Result<(), PeerError> {
        let sent = match method {
            MESSAGE_NOTIFICATION => {
                let params: LoggingMessageNotificationParam = typed(params, "log message")?;
                self.peer.notify_logging_message(params).await
            }
            RESOURCE_UPDATED => {
                let params: ResourceUpdatedNotificationParam = typed(params, "update")?;
                self.peer.notify_resource_updated(params).await
            }
            PROGRESS_NOTIFICATION => {
                let params: ProgressNotificationParam = typed(params, "progress")?;
                self.peer.notify_progress(params).await
            }
            TOOLS_LIST_CHANGED => self.peer.notify_tool_list_changed().await,
            RESOURCES_LIST_CHANGED => self.peer.notify_resource_list_changed().await,
            _ => return Err(PeerError::Unsupported),
        };
        sent.map_err(service_error)
    }
}

impl DownstreamPeer for RmcpPeer {
    fn caps(&self) -> ClientCaps {
        self.caps
    }

    fn request<'a>(
        &'a self,
        method: &'a str,
        params: Value,
        timeout: Duration,
        cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, PeerError>> {
        Box::pin(async move {
            tokio::select! {
                biased;
                () = cancel.cancelled() => Err(PeerError::Disconnected),
                answered = tokio::time::timeout(timeout, self.ask(method, params)) => {
                    answered.map_err(|_| PeerError::Timeout)?
                }
            }
        })
    }

    fn notify<'a>(
        &'a self,
        method: &'a str,
        params: Value,
    ) -> BoxFuture<'a, Result<(), PeerError>> {
        Box::pin(self.tell(method, params))
    }
}

/// The stream of one `subscriptions/listen` (2026-07-28) as the client the manager notifies. The
/// sink only lets through what the listen asked for and tags it with the listen's id; anything else
/// is `Unsupported` and dropped.
#[derive(Clone)]
pub struct ListenPeer {
    sink: SubscriptionSink,
}

impl ListenPeer {
    pub fn new(sink: SubscriptionSink) -> ListenPeer {
        ListenPeer { sink }
    }
}

fn listen_error(error: SubscriptionSendError) -> PeerError {
    match error {
        SubscriptionSendError::NotificationNotAccepted(_)
        | SubscriptionSendError::UnsupportedNotification(_) => PeerError::Unsupported,
        SubscriptionSendError::SubscriptionClosed | SubscriptionSendError::Service(_) => {
            PeerError::Disconnected
        }
        _ => PeerError::Disconnected,
    }
}

pub const PROMPTS_LIST_CHANGED: &str = "notifications/prompts/list_changed";

impl DownstreamPeer for ListenPeer {
    fn caps(&self) -> ClientCaps {
        ClientCaps::default()
    }

    fn request<'a>(
        &'a self,
        _method: &'a str,
        _params: Value,
        _timeout: Duration,
        _cancel: &'a CancellationToken,
    ) -> BoxFuture<'a, Result<Value, PeerError>> {
        Box::pin(async { Err(PeerError::Unsupported) })
    }

    fn notify<'a>(
        &'a self,
        method: &'a str,
        params: Value,
    ) -> BoxFuture<'a, Result<(), PeerError>> {
        Box::pin(async move {
            let sent = match method {
                TOOLS_LIST_CHANGED => self.sink.notify_tool_list_changed().await,
                PROMPTS_LIST_CHANGED => self.sink.notify_prompt_list_changed().await,
                RESOURCES_LIST_CHANGED => self.sink.notify_resource_list_changed().await,
                RESOURCE_UPDATED => match params.get("uri").and_then(Value::as_str) {
                    Some(uri) => self.sink.notify_resource_updated(uri).await,
                    None => return Err(PeerError::Unsupported),
                },
                _ => return Err(PeerError::Unsupported),
            };
            sent.map_err(listen_error)
        })
    }
}
