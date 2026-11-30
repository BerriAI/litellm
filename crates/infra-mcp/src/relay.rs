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
    DownstreamTransport, McpSessionRecord, OwnerFp, SessionId, SessionOrigin,
};
use litellm_domain::state::mcp_session::McpSessionState;
use litellm_ports::mcp::{InstanceMsg, LegacyRelay, McpEventBus, McpSessionStore, RelayError};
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
        owner: &'a OwnerFp,
        body: Value,
    ) -> BoxFuture<'a, Result<(), RelayError>> {
        Box::pin(async move {
            let record = self
                .sessions
                .load(sid)
                .await
                .map_err(|_| RelayError::Unavailable)?
                .ok_or(RelayError::NotHeld)?;
            if record.transport != DownstreamTransport::LegacySse || &record.owner_fp != owner {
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
                        body,
                    },
                )
                .await
                .map_err(|_| RelayError::Unavailable)
        })
    }
}
