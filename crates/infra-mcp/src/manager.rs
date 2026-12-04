//! Gateway `SessionManager` (design §8.10.5, adr_008): one rmcp `LocalSessionManager` per session
//! with a session-scoped event store, plus fail-closed persistence, single stream ownership and
//! cross-instance forwarding of client responses.
//!
//! Three rmcp 3.8.0 behaviors this relies on, to be rechecked on every rmcp upgrade: the restore
//! replay reaches `initialize_session` carrying `SessionRestoreMarker`, a worker ending on
//! `keep_alive` calls `close_session` without deleting the stored session, and
//! `LocalSessionManager::create_session` generates the (UUID v4) session id itself.

use std::collections::{BTreeMap, HashMap};
use std::pin::Pin;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use futures_util::{Stream, StreamExt};
use jiff::Timestamp;
use litellm_domain::mcp::server::ProtocolVersion;
use litellm_domain::mcp::session::{DownstreamTransport, McpSessionRecord, SessionCaps, SessionId};
use litellm_domain::state::mcp_session::McpSessionState;
use litellm_ports::mcp::{
    CapOutcome, InstanceMsg, Lease, McpEventBus, McpSessionStore, McpStoreError, ReplayError,
    SessionEndHook,
};
use litellm_ports::telemetry::{McpMetrics, NoopMcpMetrics};
use rmcp::model::{
    ClientJsonRpcMessage, ClientRequest, GetExtensions, InitializeRequestParams,
    ServerJsonRpcMessage,
};
use rmcp::transport::streamable_http_server::session::local::{
    LocalSessionManager, LocalSessionManagerError,
};
use rmcp::transport::streamable_http_server::session::store::{
    EventStore, EventStoreError, EventStream, SessionState,
};
use rmcp::transport::streamable_http_server::session::{
    RestoreOutcome, ServerSseMessage, SessionId as RmcpSessionId, SessionManager,
    SessionRestoreMarker,
};
use serde_json::Value;
use tokio::sync::RwLock;
use tokio_util::sync::{CancellationToken, DropGuard};

use crate::events::{EventStoreFault, GatewayEventStore, SessionScope};
use crate::handoff::{ClientResponseSink, InstanceChannel};
use crate::ownership::SessionOrigin;

const SID_LOG_CHARS: usize = 8;
const FORWARD_BUFFER: usize = 16;

pub(crate) fn short(sid: &SessionId) -> String {
    sid.as_str().chars().take(SID_LOG_CHARS).collect()
}

#[derive(Debug, Clone)]
pub struct GatewaySessionConfig {
    pub idle_timeout: Duration,
    pub worker_keep_alive: Duration,
    pub lease_ttl: Duration,
    pub pending_ttl: Duration,
    pub epoch_check_interval: Duration,
    pub caps: SessionCaps,
}

#[derive(Debug, thiserror::Error)]
pub enum ManagerError {
    #[error("session not found")]
    SessionNotFound,
    #[error("not a valid session id")]
    InvalidSessionId,
    #[error("session ended")]
    Gone,
    #[error("request carries no session origin")]
    MissingOrigin,
    #[error("not an initialize request")]
    NotInitialize,
    #[error("protocol version is not a gateway version")]
    UnsupportedProtocol,
    #[error("initialize parameters do not encode")]
    Unencodable,
    #[error("event id is foreign to this session")]
    ForeignEvent,
    #[error("event store unavailable")]
    ReplayUnavailable,
    #[error("owner holds too many sessions")]
    TooManySessions,
    #[error(transparent)]
    Store(#[from] McpStoreError),
    #[error(transparent)]
    Local(#[from] LocalSessionManagerError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseRoute {
    Local,
    Forwarded,
    Gone,
}

struct Held {
    token: CancellationToken,
    epoch: u64,
    /// Cancels the hold's `ended` token when the hold is dropped, which a takeover waits for.
    _ended: DropGuard,
}

struct ForwardPlan<S> {
    sessions: Arc<S>,
    channel: Arc<InstanceChannel>,
    sid: SessionId,
    pending_ttl: Duration,
    check_interval: Duration,
    lease: Option<Lease>,
    held: Option<Held>,
}

pub struct GatewaySessionManager<S, B> {
    sessions: Arc<S>,
    bus: Arc<B>,
    channel: Arc<InstanceChannel>,
    config: GatewaySessionConfig,
    locals: RwLock<HashMap<RmcpSessionId, Arc<LocalSessionManager>>>,
    on_end: Option<Arc<dyn SessionEndHook>>,
    metrics: Arc<dyn McpMetrics>,
}

impl<S, B> GatewaySessionManager<S, B> {
    pub fn sessions(&self) -> &Arc<S> {
        &self.sessions
    }

    pub fn config(&self) -> &GatewaySessionConfig {
        &self.config
    }

    pub fn channel(&self) -> &Arc<InstanceChannel> {
        &self.channel
    }
}

impl<S, B> GatewaySessionManager<S, B>
where
    S: McpSessionStore + 'static,
    B: McpEventBus + 'static,
{
    pub fn new(
        sessions: Arc<S>,
        bus: Arc<B>,
        channel: Arc<InstanceChannel>,
        config: GatewaySessionConfig,
    ) -> GatewaySessionManager<S, B> {
        GatewaySessionManager {
            sessions,
            bus,
            channel,
            config,
            locals: RwLock::new(HashMap::new()),
            on_end: None,
            metrics: Arc::new(NoopMcpMetrics),
        }
    }

    /// Counts the sessions this instance holds and the streams that moved to it.
    pub fn with_metrics(mut self, metrics: Arc<dyn McpMetrics>) -> GatewaySessionManager<S, B> {
        self.metrics = metrics;
        self
    }

    pub fn with_session_end(
        mut self,
        hook: Arc<dyn SessionEndHook>,
    ) -> GatewaySessionManager<S, B> {
        self.on_end = Some(hook);
        self
    }

    fn new_local(&self, scope: SessionScope) -> Arc<LocalSessionManager> {
        let store: Arc<dyn EventStore> = Arc::new(GatewayEventStore::new(self.bus.clone(), scope));
        let mut local = LocalSessionManager::default().with_event_store(store);
        local.session_config.keep_alive = Some(self.config.worker_keep_alive);
        Arc::new(local)
    }

    async fn local(&self, id: &RmcpSessionId) -> Result<Arc<LocalSessionManager>, ManagerError> {
        self.locals
            .read()
            .await
            .get(id)
            .cloned()
            .ok_or(ManagerError::SessionNotFound)
    }

    async fn admit_owner(&self, origin: &SessionOrigin) -> Result<(), ManagerError> {
        match self
            .sessions
            .enforce_cap(&origin.owner_fp, self.config.caps)
            .await?
        {
            CapOutcome::WithinCap => Ok(()),
            CapOutcome::Evicted(evicted) => {
                for sid in &evicted {
                    self.close_local(sid).await;
                }
                Ok(())
            }
            CapOutcome::RejectTooMany => Err(ManagerError::TooManySessions),
        }
    }

    pub async fn close_local(&self, sid: &SessionId) {
        let removed = self.locals.write().await.remove(sid.as_str());
        self.channel.release_session(sid);
        if removed.is_some() {
            self.metrics.session_closed();
        }
        if removed.is_some()
            && let Some(hook) = &self.on_end
        {
            hook.session_ended(sid.as_str()).await;
        }
        if let Some(local) = removed {
            let id: RmcpSessionId = sid.as_str().into();
            if let Err(error) = local.close_session(&id).await {
                tracing::warn!(%error, sid = %short(sid), "closing the local session failed");
            }
        }
    }

    async fn take_stream(&self, sid: &SessionId) -> Result<Held, ManagerError> {
        let claim = self
            .sessions
            .claim_stream(sid, self.channel.instance())
            .await
            .map_err(|error| match error {
                McpStoreError::Fenced => ManagerError::Gone,
                other => ManagerError::Store(other),
            })?;
        if let Some(previous) = claim
            .previous_owner
            .filter(|p| p != self.channel.instance())
        {
            self.metrics.stream_handoff();
            let revoke = InstanceMsg::Revoke {
                sid: sid.clone(),
                epoch: claim.epoch,
            };
            if let Err(error) = self.bus.publish_instance(&previous, &revoke).await {
                tracing::warn!(%error, sid = %short(sid), "revoke of the previous stream owner was not sent");
            }
        }
        let taken = self.channel.hold(sid, claim.epoch);
        let held = Held {
            token: taken.token,
            epoch: claim.epoch,
            _ended: taken.ended.drop_guard(),
        };
        if let Some(previous_ended) = taken.previous_ended {
            // The previous pump still owns the local stream until it is gone: a stream opened
            // before that would be a shadow without notifications.
            previous_ended.cancelled().await;
        }
        Ok(held)
    }

    fn plan(&self, sid: &SessionId, lease: Option<Lease>, held: Option<Held>) -> ForwardPlan<S> {
        ForwardPlan {
            sessions: self.sessions.clone(),
            channel: self.channel.clone(),
            sid: sid.clone(),
            pending_ttl: self.config.pending_ttl,
            check_interval: self.config.epoch_check_interval,
            lease,
            held,
        }
    }

    /// Opens the replay of `last_event_id` for `sid`, then takes the stream. A foreign or
    /// unbound event id fails before any claim, so a refused resume never revokes the holder.
    pub async fn resume_stream(
        &self,
        sid: &SessionId,
        last_event_id: &str,
    ) -> Result<EventStream, ManagerError> {
        let events = GatewayEventStore::new(self.bus.clone(), SessionScope::bound(sid.clone()));
        let replay = events
            .replay_events_after(last_event_id)
            .await
            .map_err(replay_failure)?;
        let held = self.take_stream(sid).await?;
        Ok(forward(replay, self.plan(sid, None, Some(held))))
    }

    /// Where a JSON-RPC response of the client has to go: this instance, the instance that waits
    /// for it (forwarded), or nowhere because the waiter is gone.
    pub async fn route_client_response(
        &self,
        sid: &SessionId,
        rpc_id: &str,
        body: Value,
    ) -> Result<ResponseRoute, ManagerError> {
        match self.sessions.pending_owner(sid, rpc_id).await? {
            None => Ok(ResponseRoute::Gone),
            Some(owner) if &owner == self.channel.instance() => Ok(ResponseRoute::Local),
            Some(owner) => {
                let message = InstanceMsg::ClientResponse {
                    sid: sid.clone(),
                    rpc_id: rpc_id.to_owned(),
                    body,
                };
                self.bus.publish_instance(&owner, &message).await?;
                Ok(ResponseRoute::Forwarded)
            }
        }
    }
}

fn replay_failure(error: EventStoreError) -> ManagerError {
    match error.downcast_ref::<EventStoreFault>() {
        Some(EventStoreFault::Replay(ReplayError::ForeignOrUnbound)) => ManagerError::ForeignEvent,
        _ => ManagerError::ReplayUnavailable,
    }
}

fn gateway_sid(id: &RmcpSessionId) -> Result<SessionId, ManagerError> {
    SessionId::new(id.as_ref()).ok_or(ManagerError::InvalidSessionId)
}

fn initialize_of(message: &ClientJsonRpcMessage) -> Option<&rmcp::model::InitializeRequest> {
    match message {
        ClientJsonRpcMessage::Request(request) => match &request.request {
            ClientRequest::InitializeRequest(init) => Some(init),
            _ => None,
        },
        _ => None,
    }
}

fn session_record(
    origin: &SessionOrigin,
    params: &InitializeRequestParams,
) -> Result<McpSessionRecord, ManagerError> {
    let version = match serde_json::to_value(&params.protocol_version) {
        Ok(Value::String(raw)) => {
            ProtocolVersion::from_str(&raw).map_err(|_| ManagerError::UnsupportedProtocol)?
        }
        _ => return Err(ManagerError::UnsupportedProtocol),
    };
    let encode =
        |value: Result<Value, serde_json::Error>| value.map_err(|_| ManagerError::Unencodable);
    let now = Timestamp::now();
    Ok(McpSessionRecord {
        owner_fp: origin.owner_fp.clone(),
        principal_ref: origin.principal_ref.clone(),
        config_generation: origin.config_generation,
        scope: origin.scope.clone(),
        protocol_version: version,
        client_caps: encode(serde_json::to_value(&params.capabilities))?,
        client_info: encode(serde_json::to_value(&params.client_info))?,
        upstream: BTreeMap::new(),
        stream_owner: None,
        stream_epoch: 0,
        created_at: now,
        last_seen: now,
        state: McpSessionState::Active,
        transport: DownstreamTransport::StreamableHttp,
        meta: origin.meta.clone(),
    })
}

fn request_id_of(message: &ServerSseMessage) -> Option<String> {
    match message.message.as_deref()? {
        ServerJsonRpcMessage::Request(request) => Some(request.id.to_string()),
        _ => None,
    }
}

async fn register_pending<S: McpSessionStore>(plan: &ForwardPlan<S>, message: &ServerSseMessage) {
    let Some(rpc_id) = request_id_of(message) else {
        return;
    };
    let registered = plan
        .sessions
        .register_pending(
            &plan.sid,
            &rpc_id,
            plan.channel.instance(),
            plan.pending_ttl,
        )
        .await;
    if let Err(error) = registered {
        tracing::warn!(%error, sid = %short(&plan.sid), "pending request was not registered, its response is only served locally");
    }
}

async fn superseded<S: McpSessionStore>(plan: &ForwardPlan<S>, held: &Held) -> bool {
    match plan.sessions.stream_epoch(&plan.sid).await {
        Ok(Some(epoch)) => epoch > held.epoch,
        Ok(None) => true,
        Err(error) => {
            tracing::debug!(%error, sid = %short(&plan.sid), "stream epoch check failed, keeping the stream");
            false
        }
    }
}

async fn cancelled(held: Option<&Held>) {
    match held {
        Some(held) => held.token.cancelled().await,
        None => std::future::pending().await,
    }
}

async fn tick(interval: &mut Option<tokio::time::Interval>) {
    match interval {
        Some(interval) => {
            interval.tick().await;
        }
        None => std::future::pending().await,
    }
}

/// Pumps `inner` to the returned stream until it ends, the client leaves, the stream is revoked
/// or superseded. Server-to-client requests are registered as pending before they are sent, and
/// the in-flight lease and stream hold are released when the pump ends.
fn forward<S: McpSessionStore + 'static>(
    inner: impl Stream<Item = ServerSseMessage> + Send + 'static,
    plan: ForwardPlan<S>,
) -> EventStream {
    let (tx, mut rx) = tokio::sync::mpsc::channel(FORWARD_BUFFER);
    tokio::spawn(async move {
        let mut inner = Box::pin(inner);
        let mut interval = plan.held.as_ref().map(|_| {
            let mut interval = tokio::time::interval(plan.check_interval);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            interval
        });
        loop {
            tokio::select! {
                () = tx.closed() => break,
                () = cancelled(plan.held.as_ref()) => break,
                () = tick(&mut interval) => {
                    if let Some(held) = &plan.held
                        && superseded(&plan, held).await
                    {
                        break;
                    }
                }
                next = inner.next() => {
                    let Some(message) = next else { break };
                    let delivered = tokio::select! {
                        () = cancelled(plan.held.as_ref()) => break,
                        delivered = async {
                            register_pending(&plan, &message).await;
                            tx.send(message).await
                        } => delivered,
                    };
                    if delivered.is_err() {
                        break;
                    }
                }
            }
        }
        drop(inner);
        if let Some(held) = &plan.held {
            plan.channel.release(&plan.sid, held.epoch);
        }
        if let Some(lease) = &plan.lease
            && let Err(error) = plan.sessions.release_in_flight(lease).await
        {
            tracing::warn!(%error, sid = %short(&plan.sid), "releasing the in-flight lease failed, it expires on its own");
        }
    });
    Box::pin(futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx)))
}

impl<S, B> SessionManager for GatewaySessionManager<S, B>
where
    S: McpSessionStore + 'static,
    B: McpEventBus + 'static,
{
    type Error = ManagerError;
    type Transport = <LocalSessionManager as SessionManager>::Transport;

    async fn create_session(&self) -> Result<(RmcpSessionId, Self::Transport), ManagerError> {
        let scope = SessionScope::default();
        let local = self.new_local(scope.clone());
        let (id, transport) = local.create_session().await?;
        let Ok(sid) = gateway_sid(&id) else {
            local.close_session(&id).await?;
            return Err(ManagerError::InvalidSessionId);
        };
        scope.bind(sid);
        self.locals.write().await.insert(id.clone(), local);
        self.metrics.session_opened();
        Ok((id, transport))
    }

    async fn initialize_session(
        &self,
        id: &RmcpSessionId,
        message: ClientJsonRpcMessage,
    ) -> Result<ServerJsonRpcMessage, ManagerError> {
        let local = self.local(id).await?;
        let sid = gateway_sid(id)?;
        let init = initialize_of(&message).ok_or(ManagerError::NotInitialize)?;
        if init.extensions().get::<SessionRestoreMarker>().is_some() {
            if self.sessions.load(&sid).await?.is_none() {
                self.close_local(&sid).await;
                return Err(ManagerError::Gone);
            }
            return Ok(local.initialize_session(id, message).await?);
        }
        let origin = init
            .extensions()
            .get::<http::request::Parts>()
            .and_then(|parts| parts.extensions.get::<SessionOrigin>())
            .ok_or(ManagerError::MissingOrigin)?;
        let record = session_record(origin, &init.params)?;
        let stored = serde_json::to_vec(&SessionState::new(init.params.clone()))
            .map_err(|_| ManagerError::Unencodable)?;
        self.admit_owner(origin).await?;
        self.sessions.create(&sid, &record, &stored).await?;
        match local.initialize_session(id, message).await {
            Ok(response) => Ok(response),
            Err(error) => {
                if let Err(terminate) = self.sessions.terminate(&sid).await {
                    tracing::warn!(error = %terminate, sid = %short(&sid), "record of a failed initialize was not removed");
                }
                self.close_local(&sid).await;
                Err(error.into())
            }
        }
    }

    async fn has_session(&self, id: &RmcpSessionId) -> Result<bool, ManagerError> {
        Ok(self.locals.read().await.contains_key(id))
    }

    async fn close_session(&self, id: &RmcpSessionId) -> Result<(), ManagerError> {
        self.close_local(&gateway_sid(id)?).await;
        Ok(())
    }

    async fn create_stream(
        &self,
        id: &RmcpSessionId,
        message: ClientJsonRpcMessage,
    ) -> Result<impl Stream<Item = ServerSseMessage> + Send + Sync + 'static, ManagerError> {
        let local = self.local(id).await?;
        let sid = gateway_sid(id)?;
        let lease = self
            .sessions
            .lease_in_flight(&sid, self.channel.instance(), self.config.lease_ttl)
            .await?;
        match local.create_stream(id, message).await {
            Ok(stream) => Ok(forward(stream, self.plan(&sid, Some(lease), None))),
            Err(error) => {
                if let Err(release) = self.sessions.release_in_flight(&lease).await {
                    tracing::warn!(error = %release, sid = %short(&sid), "releasing the in-flight lease failed, it expires on its own");
                }
                Err(error.into())
            }
        }
    }

    async fn accept_message(
        &self,
        id: &RmcpSessionId,
        message: ClientJsonRpcMessage,
    ) -> Result<(), ManagerError> {
        Ok(self.local(id).await?.accept_message(id, message).await?)
    }

    async fn create_standalone_stream(
        &self,
        id: &RmcpSessionId,
    ) -> Result<impl Stream<Item = ServerSseMessage> + Send + Sync + 'static, ManagerError> {
        let local = self.local(id).await?;
        let sid = gateway_sid(id)?;
        let held = self.take_stream(&sid).await?;
        match local.create_standalone_stream(id).await {
            Ok(stream) => Ok(forward(stream, self.plan(&sid, None, Some(held)))),
            Err(error) => {
                self.channel.release(&sid, held.epoch);
                Err(error.into())
            }
        }
    }

    async fn resume(
        &self,
        id: &RmcpSessionId,
        last_event_id: String,
    ) -> Result<impl Stream<Item = ServerSseMessage> + Send + Sync + 'static, ManagerError> {
        self.resume_stream(&gateway_sid(id)?, &last_event_id).await
    }

    async fn restore_session(
        &self,
        id: RmcpSessionId,
    ) -> Result<RestoreOutcome<Self::Transport>, ManagerError> {
        let sid = gateway_sid(&id)?;
        let mut locals = self.locals.write().await;
        if locals.contains_key(&id) {
            return Ok(RestoreOutcome::AlreadyPresent);
        }
        let local = self.new_local(SessionScope::bound(sid));
        let outcome = local.restore_session(id.clone()).await?;
        locals.insert(id, local);
        self.metrics.session_opened();
        Ok(outcome)
    }
}

impl<S, B> ClientResponseSink for GatewaySessionManager<S, B>
where
    S: McpSessionStore + 'static,
    B: McpEventBus + 'static,
{
    fn deliver(
        &self,
        sid: SessionId,
        _rpc_id: String,
        body: Value,
    ) -> Pin<Box<dyn std::future::Future<Output = ()> + Send + '_>> {
        Box::pin(async move {
            let Ok(message) = serde_json::from_value::<ClientJsonRpcMessage>(body) else {
                tracing::warn!(sid = %short(&sid), "forwarded client response does not decode, dropped");
                return;
            };
            let id: RmcpSessionId = sid.as_str().into();
            let Ok(local) = self.local(&id).await else {
                tracing::debug!(sid = %short(&sid), "forwarded client response for a session without a worker here, dropped");
                return;
            };
            if let Err(error) = local.accept_message(&id, message).await {
                tracing::warn!(%error, sid = %short(&sid), "forwarded client response was not accepted");
            }
        })
    }
}
