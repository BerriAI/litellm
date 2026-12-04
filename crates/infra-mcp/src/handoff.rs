//! Instance channel (design §8.10.5): which streams this instance holds, and the listener that
//! applies `Revoke` and delivers forwarded client responses.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::StreamExt;
use litellm_domain::ids::InstanceId;
use litellm_domain::mcp::session::SessionId;
use litellm_ports::mcp::{InstanceMsg, LegacySender, McpEventBus, McpStoreError};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

struct Hold {
    epoch: u64,
    token: CancellationToken,
    ended: CancellationToken,
}

/// What taking the stream of a session yields: the token that ends the new holder's pump, the
/// token the pump cancels when it is gone, and the previous holder's own, which a takeover waits for.
pub(crate) struct Taken {
    pub(crate) token: CancellationToken,
    pub(crate) ended: CancellationToken,
    pub(crate) previous_ended: Option<CancellationToken>,
}

pub struct InstanceChannel {
    instance: InstanceId,
    holds: Mutex<HashMap<SessionId, Hold>>,
}

impl InstanceChannel {
    pub fn new(instance: InstanceId) -> Arc<InstanceChannel> {
        Arc::new(InstanceChannel {
            instance,
            holds: Mutex::new(HashMap::new()),
        })
    }

    pub fn instance(&self) -> &InstanceId {
        &self.instance
    }

    pub fn holds_stream(&self, sid: &SessionId) -> bool {
        self.holds
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(sid)
            .is_some_and(|hold| !hold.token.is_cancelled())
    }

    pub(crate) fn hold(&self, sid: &SessionId, epoch: u64) -> Taken {
        let token = CancellationToken::new();
        let ended = CancellationToken::new();
        let previous = self
            .holds
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(
                sid.clone(),
                Hold {
                    epoch,
                    token: token.clone(),
                    ended: ended.clone(),
                },
            );
        let previous_ended = previous.map(|previous| {
            previous.token.cancel();
            previous.ended
        });
        Taken {
            token,
            ended,
            previous_ended,
        }
    }

    pub(crate) fn release(&self, sid: &SessionId, epoch: u64) {
        let mut holds = self.holds.lock().unwrap_or_else(PoisonError::into_inner);
        if holds.get(sid).is_some_and(|hold| hold.epoch == epoch) {
            holds.remove(sid);
        }
    }

    /// Ends the stream of a closed session. The hold stays until its pump releases it, so a later
    /// takeover still waits for the pump.
    pub(crate) fn release_session(&self, sid: &SessionId) {
        let holds = self.holds.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(hold) = holds.get(sid) {
            hold.token.cancel();
        }
    }

    pub fn revoke(&self, sid: &SessionId, epoch: u64) {
        let holds = self.holds.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(hold) = holds.get(sid).filter(|hold| hold.epoch < epoch) {
            hold.token.cancel();
        }
    }
}

pub trait ClientResponseSink: Send + Sync {
    fn deliver(
        &self,
        sid: SessionId,
        rpc_id: String,
        body: Value,
    ) -> Pin<Box<dyn Future<Output = ()> + Send + '_>>;

    /// A forwarded message of a legacy SSE session this instance holds. Instances without legacy
    /// sessions have nothing to deliver it to.
    fn deliver_legacy(
        &self,
        sid: SessionId,
        sender: LegacySender,
        body: Value,
    ) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
        let _ = (sid, sender, body);
        Box::pin(async {})
    }

    /// The session was revoked: close the legacy SSE session of that id this instance holds.
    fn revoke_legacy(&self, sid: SessionId) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
        let _ = sid;
        Box::pin(async {})
    }
}

/// Subscribes to this instance's channel and applies messages until the process ends. The first
/// subscription is opened before returning, so no message sent afterwards is missed. When a later
/// subscription ends or cannot be reopened, it is retried after `retry_after`.
pub async fn spawn_listener<B: McpEventBus + 'static>(
    channel: Arc<InstanceChannel>,
    bus: Arc<B>,
    sink: Arc<dyn ClientResponseSink>,
    retry_after: std::time::Duration,
) -> Result<tokio::task::JoinHandle<()>, McpStoreError> {
    let first = bus.subscribe_instance(channel.instance()).await?;
    Ok(tokio::spawn(async move {
        let mut messages = Some(first);
        loop {
            let current = match messages.take() {
                Some(current) => Ok(current),
                None => bus.subscribe_instance(channel.instance()).await,
            };
            match current {
                Ok(mut current) => {
                    while let Some(message) = current.next().await {
                        apply(&channel, sink.as_ref(), message).await;
                    }
                    tracing::warn!("instance channel subscription ended, reopening");
                }
                Err(error) => {
                    tracing::error!(%error, "instance channel subscription failed, retrying");
                }
            }
            tokio::time::sleep(retry_after).await;
        }
    }))
}

async fn apply(channel: &InstanceChannel, sink: &dyn ClientResponseSink, message: InstanceMsg) {
    match message {
        InstanceMsg::Revoke { sid, epoch } => {
            channel.revoke(&sid, epoch);
            sink.revoke_legacy(sid).await;
        }
        InstanceMsg::ClientResponse { sid, rpc_id, body } => sink.deliver(sid, rpc_id, body).await,
        InstanceMsg::LegacyMessage { sid, sender, body } => {
            sink.deliver_legacy(sid, sender, body).await;
        }
        InstanceMsg::NewEvents(_) => {}
    }
}
