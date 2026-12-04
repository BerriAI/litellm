//! The cross-instance side of the legacy SSE transport (design §8.10.5): the holder of a client's
//! SSE stream writes a session record naming itself, and a message that lands on another instance
//! is published to the holder's instance channel. The record is the fact; nothing but the session
//! id and the message body is ever published.

use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::ids::InstanceId;
use litellm_domain::mcp::server::ProtocolVersion;
use litellm_domain::mcp::session::{
    DownstreamTransport, McpSessionRecord, SessionId, SessionOrigin,
};
use litellm_domain::state::mcp_session::McpSessionState;
use litellm_ports::mcp::{
    InstanceMsg, LegacyRelay, LegacySender, McpEventBus, McpSessionStore, RelayError,
    SessionRevoker,
};
use serde_json::{Value, json};

pub struct RedisLegacyRelay<S, B> {
    sessions: Arc<S>,
    bus: Arc<B>,
    instance: InstanceId,
    idle_ttl: Duration,
}

impl<S, B> RedisLegacyRelay<S, B> {
    pub fn new(
        sessions: Arc<S>,
        bus: Arc<B>,
        instance: InstanceId,
        idle_ttl: Duration,
    ) -> RedisLegacyRelay<S, B> {
        RedisLegacyRelay {
            sessions,
            bus,
            instance,
            idle_ttl,
        }
    }
}

impl<S, B> std::fmt::Debug for RedisLegacyRelay<S, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RedisLegacyRelay(..)")
    }
}

impl<S, B> LegacyRelay for RedisLegacyRelay<S, B>
where
    S: McpSessionStore + 'static,
    B: McpEventBus + 'static,
{
    fn register<'a>(
        &'a self,
        sid: &'a SessionId,
        origin: &'a SessionOrigin,
    ) -> BoxFuture<'a, Result<(), RelayError>> {
        Box::pin(async move {
            let now = Timestamp::now();
            let record = McpSessionRecord {
                owner_fp: origin.owner_fp.clone(),
                principal_ref: origin.principal_ref.clone(),
                config_generation: origin.config_generation,
                scope: origin.scope.clone(),
                protocol_version: ProtocolVersion::V2024_11_05,
                client_caps: json!({}),
                client_info: json!({}),
                upstream: Default::default(),
                stream_owner: Some(self.instance),
                stream_epoch: 0,
                created_at: now,
                last_seen: now,
                state: McpSessionState::Active,
                transport: DownstreamTransport::LegacySse,
                meta: origin.meta.clone(),
            };
            self.sessions
                .create(sid, &record, b"{}")
                .await
                .map_err(|error| {
                    tracing::error!(%error, "mcp_legacy_register_failed");
                    RelayError::Unavailable
                })
        })
    }

    fn keep_alive<'a>(&'a self, sid: &'a SessionId) -> BoxFuture<'a, Result<(), RelayError>> {
        Box::pin(async move {
            match self.sessions.touch(sid, self.idle_ttl).await {
                Ok(true) => Ok(()),
                Ok(false) => Err(RelayError::NotHeld),
                Err(_) => Err(RelayError::Unavailable),
            }
        })
    }

    fn forget<'a>(&'a self, sid: &'a SessionId) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            if let Err(error) = self.sessions.terminate(sid).await {
                tracing::warn!(%error, "mcp_legacy_forget_failed");
            }
        })
    }

    fn forward<'a>(
        &'a self,
        sid: &'a SessionId,
        sender: &'a LegacySender,
        body: Value,
    ) -> BoxFuture<'a, Result<(), RelayError>> {
        Box::pin(async move {
            let record = self
                .sessions
                .load(sid)
                .await
                .map_err(|_| RelayError::Unavailable)?
                .ok_or(RelayError::NotHeld)?;
            if record.transport != DownstreamTransport::LegacySse
                || record.owner_fp != sender.owner
                || record.principal_ref != sender.principal_ref
                || record.config_generation != sender.generation
            {
                return Err(RelayError::NotHeld);
            }
            let holder = record.stream_owner.ok_or(RelayError::NotHeld)?;
            self.sessions
                .touch(sid, self.idle_ttl)
                .await
                .map_err(|_| RelayError::Unavailable)?;
            self.bus
                .publish_instance(
                    &holder,
                    &InstanceMsg::LegacyMessage {
                        sid: sid.clone(),
                        sender: sender.clone(),
                        body,
                    },
                )
                .await
                .map_err(|_| RelayError::Unavailable)
        })
    }
}

/// Publishes `Revoke` to the instance that holds the streams of a session, so an administrator's
/// termination closes them at once instead of at the next epoch check. A session with no record
/// or no holder has nothing to close.
pub struct InstanceRevoker<S, B> {
    sessions: Arc<S>,
    bus: Arc<B>,
}

impl<S, B> InstanceRevoker<S, B> {
    pub fn new(sessions: Arc<S>, bus: Arc<B>) -> InstanceRevoker<S, B> {
        InstanceRevoker { sessions, bus }
    }
}

impl<S, B> SessionRevoker for InstanceRevoker<S, B>
where
    S: McpSessionStore + 'static,
    B: McpEventBus + 'static,
{
    fn revoke<'a>(&'a self, sid: &'a SessionId) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            let holder = match self.sessions.load(sid).await {
                Ok(Some(record)) => record.stream_owner,
                Ok(None) => None,
                Err(error) => {
                    tracing::warn!(%error, "mcp_revoke_load_failed");
                    None
                }
            };
            let Some(holder) = holder else { return };
            // No epoch is newer than the maximum: every stream the holder has for the session ends.
            let message = InstanceMsg::Revoke {
                sid: sid.clone(),
                epoch: u64::MAX,
            };
            if let Err(error) = self.bus.publish_instance(&holder, &message).await {
                tracing::warn!(%error, "mcp_revoke_publish_failed");
            }
        })
    }
}
