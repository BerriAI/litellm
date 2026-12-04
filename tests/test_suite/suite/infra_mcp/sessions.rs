//! rmcp `SessionStore` and `EventStore` adapters over the shared Redis under the case prefix
//! (plan P7 Task 15).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::extract::Request;
use axum::middleware::{self, Next};
use axum::response::Response;

use futures_util::StreamExt;
use litellm_domain::ids::InstanceId;
use litellm_domain::mcp::ServerEvent;
use litellm_domain::mcp::event_id::{self, EventId, SessionTag};
use litellm_domain::mcp::session::SessionId;
use litellm_domain::mcp::session::{RouteScope, SessionCaps, SessionMeta, owner_fingerprint};
use litellm_infra_mcp::{
    EventStoreFault, GatewayEventStore, GatewaySessionConfig, GatewaySessionManager,
    GatewaySessionStore, InstanceChannel, ManagerError, OwnershipConfig, OwnershipLayer,
    SessionOrigin, SessionScope, SessionStoreFault, spawn_listener,
};
use litellm_infra_redis::{
    KeySpace, RedisClient, RedisConfig, RedisMcpEvents, RedisMcpSessions, RedisMode, RedisStatus,
};
use litellm_ports::mcp::{
    InstanceMsg, InstanceStream, McpEventBus, McpSessionStore, McpStoreError, ReplayError,
    ReplayStream,
};
use litellm_test_suite::live::require;
use litellm_test_suite::redis::{TestRedis, kill_client};
use litellm_test_suite::spans::set_thread_default;
use litellm_util::secret::SecretValue;
use rmcp::handler::server::ServerHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ClientJsonRpcMessage, ClientRequest,
    ContentBlock, InitializeRequestParams, InitializeResult, ListToolsResult,
    PaginatedRequestParams, ServerCapabilities, ServerJsonRpcMessage,
};
use rmcp::service::{RequestContext, RoleServer};
use rmcp::transport::streamable_http_server::session::ServerSseMessage;
use rmcp::transport::streamable_http_server::session::store::{
    EventStore, SessionState, SessionStore,
};
use rmcp::transport::streamable_http_server::session::{SessionManager, SessionRestoreMarker};
use rmcp::transport::{StreamableHttpServerConfig, StreamableHttpService};
use serde_json::{Value, json};
use tower::Layer;

use crate::infra_redis::limiter::connect;
use crate::infra_redis::mcp::{LogBuf, TAG_KEY, cfg, now_ms, record, sid};

struct Rig {
    t: TestRedis,
    client: RedisClient,
    sessions: Arc<RedisMcpSessions>,
    events: Arc<RedisMcpEvents>,
}

async fn rig(case: &str) -> Rig {
    let t = TestRedis::new(case).unwrap();
    let client = connect(&t).await;
    let keys = KeySpace::new(t.prefix());
    Rig {
        sessions: Arc::new(RedisMcpSessions::new(client.clone(), keys.clone(), cfg())),
        events: Arc::new(RedisMcpEvents::new(client.clone(), keys, cfg(), TAG_KEY)),
        client,
        t,
    }
}

async fn live_session(r: &Rig) -> SessionId {
    let s = sid();
    r.sessions
        .create(
            &s,
            &record("key_1", None, now_ms()),
            &serde_json::to_vec(&state("initial")).unwrap(),
        )
        .await
        .unwrap();
    s
}

fn state(client: &str) -> SessionState {
    SessionState::new(
        serde_json::from_value(json!({
            "protocolVersion": "2025-06-18",
            "capabilities": {"sampling": {}},
            "clientInfo": {"name": client, "version": "1.0"},
        }))
        .unwrap(),
    )
}

fn json_of<T: serde::Serialize>(value: &T) -> Value {
    serde_json::to_value(value).unwrap()
}

fn message(raw: Value) -> ServerJsonRpcMessage {
    serde_json::from_value(raw).unwrap()
}

fn notification(method: &str) -> ServerSseMessage {
    ServerSseMessage::from_message(message(json!({"jsonrpc": "2.0", "method": method})))
}

fn response(id: u64) -> ServerSseMessage {
    ServerSseMessage::from_message(message(json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {"content": [{"type": "text", "text": "done"}], "isError": false},
    })))
}

fn event_store(r: &Rig, s: &SessionId) -> GatewayEventStore<RedisMcpEvents> {
    GatewayEventStore::new(r.events.clone(), SessionScope::bound(s.clone()))
}

async fn next(
    stream: &mut rmcp::transport::streamable_http_server::session::store::EventStream,
) -> Option<ServerSseMessage> {
    tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .unwrap()
}

async fn wait_up(client: &RedisClient) {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while client.status() != RedisStatus::Up {
        assert!(std::time::Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test]
async fn store_failure_is_returned_not_swallowed() {
    let r = rig("mcp_store_down").await;
    let s = live_session(&r).await;
    let store = GatewaySessionStore::new(r.sessions.clone());
    let id = r.client.connection_id().await.unwrap();
    kill_client(&r.t, id).await.unwrap();
    let error = store.store(s.as_str(), &state("down")).await.unwrap_err();
    assert!(matches!(
        error.downcast_ref::<SessionStoreFault>(),
        Some(SessionStoreFault::Store(McpStoreError::Unavailable))
    ));
    wait_up(&r.client).await;
    let kept = store.load(s.as_str()).await.unwrap().unwrap();
    assert_eq!(json_of(&kept), json_of(&state("initial")));
}

#[tokio::test]
async fn store_roundtrips_initialize_params_and_never_recreates_a_session() {
    let r = rig("mcp_store_roundtrip").await;
    let s = live_session(&r).await;
    let store = GatewaySessionStore::new(r.sessions.clone());
    let saved = state("inspector");
    store.store(s.as_str(), &saved).await.unwrap();
    let loaded = store.load(s.as_str()).await.unwrap().unwrap();
    assert_eq!(json_of(&loaded), json_of(&saved));

    let gone = sid();
    let error = store.store(gone.as_str(), &saved).await.unwrap_err();
    assert!(matches!(
        error.downcast_ref::<SessionStoreFault>(),
        Some(SessionStoreFault::Store(McpStoreError::Fenced))
    ));
    assert!(store.load(gone.as_str()).await.unwrap().is_none());
    assert!(store.load("not a session id").await.unwrap().is_none());
}

#[tokio::test]
async fn tombstone_loads_as_none() {
    let r = rig("mcp_store_tombstone").await;
    let s = live_session(&r).await;
    let store = GatewaySessionStore::new(r.sessions.clone());
    store.store(s.as_str(), &state("a")).await.unwrap();
    r.sessions.terminate(&s).await.unwrap();
    assert!(store.load(s.as_str()).await.unwrap().is_none());
}

#[tokio::test]
async fn delete_writes_tombstone_instead_of_removing() {
    let r = rig("mcp_store_delete").await;
    let s = live_session(&r).await;
    let store = GatewaySessionStore::new(r.sessions.clone());
    store.store(s.as_str(), &state("a")).await.unwrap();
    store.delete(s.as_str()).await.unwrap();
    assert!(store.load(s.as_str()).await.unwrap().is_none());
    assert_eq!(
        r.sessions
            .create(&s, &record("key_1", None, now_ms()), b"{}")
            .await,
        Err(McpStoreError::Fenced)
    );
}

#[tokio::test]
async fn event_store_registers_stream_to_session_mapping_on_first_event() {
    let r = rig("mcp_events_bind").await;
    let s = live_session(&r).await;
    let store = event_store(&r, &s);
    let first = store
        .store_event("req-1", &notification("a"))
        .await
        .unwrap();
    store
        .store_event("req-1", &notification("b"))
        .await
        .unwrap();
    let mut replay = store.replay_events_after(&first).await.unwrap();
    let replayed = next(&mut replay).await.unwrap();
    assert_eq!(
        json_of(replayed.message.as_deref().unwrap())["method"],
        json!("b")
    );

    let unbound = r
        .events
        .append(
            &s,
            "never-bound",
            &ServerEvent {
                method: "x".into(),
                params: json!({}),
            },
        )
        .await
        .unwrap();
    assert_eq!(
        r.events
            .replay_after(&s, &event_id::encode(&unbound))
            .await
            .err(),
        Some(ReplayError::ForeignOrUnbound)
    );
}

#[tokio::test]
async fn replay_after_foreign_id_returns_error_before_any_event() {
    let r = rig("mcp_events_foreign").await;
    let (a, b) = (live_session(&r).await, live_session(&r).await);
    let (store_a, store_b) = (event_store(&r, &a), event_store(&r, &b));
    let id_a = store_a
        .store_event("req-a", &notification("one"))
        .await
        .unwrap();
    store_a
        .store_event("req-a", &notification("two"))
        .await
        .unwrap();
    store_b
        .store_event("req-b", &notification("mine"))
        .await
        .unwrap();

    let error = store_b.replay_events_after(&id_a).await.err().unwrap();
    assert!(matches!(
        error.downcast_ref::<EventStoreFault>(),
        Some(EventStoreFault::Replay(ReplayError::ForeignOrUnbound))
    ));
    let error = store_b.replay_events_after("garbage").await.err().unwrap();
    assert!(matches!(
        error.downcast_ref::<EventStoreFault>(),
        Some(EventStoreFault::Replay(ReplayError::ForeignOrUnbound))
    ));
}

#[tokio::test]
async fn replay_tails_live_events_after_backlog() {
    let r = rig("mcp_events_tail").await;
    let s = live_session(&r).await;
    let store = event_store(&r, &s);
    let first = store
        .store_event("req-1", &notification("a"))
        .await
        .unwrap();
    store.store_event("req-1", &response(7)).await.unwrap();
    store
        .store_event(
            "req-1",
            &ServerSseMessage::priming("ignored", Duration::from_millis(1500)),
        )
        .await
        .unwrap();

    let mut replay = store.replay_events_after(&first).await.unwrap();
    let backlog = next(&mut replay).await.unwrap();
    assert_eq!(json_of(backlog.message.as_deref().unwrap())["id"], json!(7));
    assert_eq!(
        json_of(backlog.message.as_deref().unwrap())["result"]["content"][0]["text"],
        json!("done")
    );
    let priming = next(&mut replay).await.unwrap();
    assert!(priming.message.is_none());
    assert_eq!(priming.retry, Some(Duration::from_millis(1500)));
    assert!(priming.event_id.is_some());

    let live = store
        .store_event("req-1", &notification("live"))
        .await
        .unwrap();
    let tailed = next(&mut replay).await.unwrap();
    assert_eq!(tailed.event_id.as_deref(), Some(live.as_str()));
    assert_eq!(
        json_of(tailed.message.as_deref().unwrap())["method"],
        json!("live")
    );
}

#[tokio::test]
async fn mid_replay_failure_emits_one_error_event_then_closes() {
    let r = rig("mcp_events_corrupt").await;
    let s = live_session(&r).await;
    let store = event_store(&r, &s);
    let first = store
        .store_event("req-1", &notification("a"))
        .await
        .unwrap();
    r.events
        .append(
            &s,
            "req-1",
            &ServerEvent {
                method: "rpc.message".into(),
                params: json!({"message": 5}),
            },
        )
        .await
        .unwrap();
    store
        .store_event("req-1", &notification("after"))
        .await
        .unwrap();

    let mut replay = store.replay_events_after(&first).await.unwrap();
    let failure = next(&mut replay).await.unwrap();
    assert!(failure.event_id.is_none());
    let body = json_of(failure.message.as_deref().unwrap());
    assert_eq!(body["method"], json!("notifications/message"));
    assert_eq!(body["params"]["level"], json!("error"));
    assert!(next(&mut replay).await.is_none());
}

struct FailingBus;

impl McpEventBus for FailingBus {
    async fn append(
        &self,
        _: &SessionId,
        _: &str,
        _: &ServerEvent,
    ) -> Result<EventId, McpStoreError> {
        Err(McpStoreError::Unavailable)
    }

    async fn replay_after(&self, _: &SessionId, _: &str) -> Result<ReplayStream, ReplayError> {
        let id = EventId {
            epoch: 1,
            stream_seq: "1-0".to_owned(),
            session_tag: SessionTag::of("x", &[0u8; 32]),
        };
        let first = ServerEvent {
            method: "notifications/tools/list_changed".to_owned(),
            params: json!({}),
        };
        Ok(Box::pin(futures_util::stream::iter([
            Ok((id, first)),
            Err(ReplayError::Unavailable),
        ])))
    }

    async fn bind_stream(&self, _: &str, _: &SessionId) -> Result<(), McpStoreError> {
        Ok(())
    }

    async fn publish_instance(&self, _: &InstanceId, _: &InstanceMsg) -> Result<(), McpStoreError> {
        Err(McpStoreError::Unavailable)
    }

    async fn subscribe_instance(&self, _: &InstanceId) -> Result<InstanceStream, McpStoreError> {
        Err(McpStoreError::Unavailable)
    }
}

#[tokio::test]
async fn bus_failure_after_replay_started_emits_one_error_event_then_closes() {
    let store = GatewayEventStore::new(Arc::new(FailingBus), SessionScope::bound(sid()));
    let mut replay = store.replay_events_after("anything").await.unwrap();
    let delivered = next(&mut replay).await.unwrap();
    assert_eq!(
        json_of(delivered.message.as_deref().unwrap())["method"],
        json!("notifications/tools/list_changed")
    );
    let failure = next(&mut replay).await.unwrap();
    assert!(failure.event_id.is_none());
    assert_eq!(
        json_of(failure.message.as_deref().unwrap())["params"]["level"],
        json!("error")
    );
    assert!(next(&mut replay).await.is_none());
}

#[tokio::test]
async fn append_failure_is_returned_not_swallowed() {
    let store = GatewayEventStore::new(Arc::new(FailingBus), SessionScope::bound(sid()));
    let error = store
        .store_event("req-1", &notification("a"))
        .await
        .unwrap_err();
    assert!(matches!(
        error.downcast_ref::<EventStoreFault>(),
        Some(EventStoreFault::Store(McpStoreError::Unavailable))
    ));
}

#[tokio::test]
async fn unbound_scope_refuses_store_and_replay_until_bound() {
    let scope = SessionScope::default();
    let store = GatewayEventStore::new(Arc::new(FailingBus), scope.clone());
    let error = store
        .store_event("req-1", &notification("a"))
        .await
        .unwrap_err();
    assert!(matches!(
        error.downcast_ref::<EventStoreFault>(),
        Some(EventStoreFault::Unbound)
    ));
    assert!(store.replay_events_after("x").await.is_err());
    assert!(scope.bind(sid()));
    assert!(!scope.bind(sid()));
    assert!(store.replay_events_after("x").await.is_ok());
}

type Mgr = GatewaySessionManager<FaultSessions, FaultBus>;

#[derive(Default)]
struct Faults {
    create_down: AtomicBool,
    sessions_down: AtomicBool,
    replay_open: AtomicBool,
    replay_mid: AtomicBool,
    publish_down: AtomicBool,
    epoch_check_stalled: AtomicBool,
}

struct FaultSessions {
    inner: Arc<RedisMcpSessions>,
    faults: Arc<Faults>,
}

macro_rules! forward_store {
    ($($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)*) => {$(
        fn $name(&self, $($arg: $ty),*)
            -> impl std::future::Future<Output = Result<$ret, McpStoreError>> + Send {
            self.inner.$name($($arg),*)
        }
    )*};
}

impl McpSessionStore for FaultSessions {
    async fn create(
        &self,
        sid: &SessionId,
        rec: &litellm_domain::mcp::session::McpSessionRecord,
        init: &[u8],
    ) -> Result<(), McpStoreError> {
        if self.faults.create_down.load(Ordering::SeqCst) {
            return Err(McpStoreError::Unavailable);
        }
        self.inner.create(sid, rec, init).await
    }

    async fn enforce_cap(
        &self,
        owner: &litellm_domain::mcp::session::OwnerFp,
        caps: litellm_domain::mcp::session::SessionCaps,
    ) -> Result<litellm_ports::mcp::CapOutcome, McpStoreError> {
        if self.faults.sessions_down.load(Ordering::SeqCst) {
            return Err(McpStoreError::Unavailable);
        }
        self.inner.enforce_cap(owner, caps).await
    }

    async fn stream_epoch(&self, sid: &SessionId) -> Result<Option<u64>, McpStoreError> {
        if self.faults.epoch_check_stalled.load(Ordering::SeqCst) {
            tokio::time::sleep(EPOCH_CHECK_STALL).await;
        }
        self.inner.stream_epoch(sid).await
    }

    forward_store! {
        load(sid: &SessionId) -> Option<litellm_domain::mcp::session::McpSessionRecord>;
        load_init(sid: &SessionId) -> Option<Vec<u8>>;
        replace_init(sid: &SessionId, init: &[u8]) -> ();
        touch(sid: &SessionId, ttl: Duration) -> bool;
        lease_in_flight(sid: &SessionId, instance: &InstanceId, ttl: Duration) -> litellm_ports::mcp::Lease;
        release_in_flight(lease: &litellm_ports::mcp::Lease) -> ();
        terminate(sid: &SessionId) -> ();
        owner_sessions(owner: &litellm_domain::mcp::session::OwnerFp, limit: usize) -> Vec<litellm_domain::mcp::session::OwnedSession>;
        list_by_org(org: litellm_domain::ids::OrgId, cursor: Option<&str>, limit: usize) -> litellm_ports::mcp::Page<litellm_ports::mcp::SessionSummary>;
        list_identified_by_org(org: litellm_domain::ids::OrgId, cursor: Option<&str>, limit: usize) -> litellm_ports::mcp::Page<litellm_ports::mcp::IdentifiedSession>;
        claim_stream(sid: &SessionId, instance: &InstanceId) -> litellm_ports::mcp::StreamClaim;
        record_upstream(sid: &SessionId, server: litellm_domain::ids::McpServerId, upstream: &litellm_domain::mcp::session::UpstreamRef) -> ();
        register_pending(sid: &SessionId, rpc_id: &str, instance: &InstanceId, ttl: Duration) -> ();
        pending_owner(sid: &SessionId, rpc_id: &str) -> Option<InstanceId>;
    }
}

struct FaultBus {
    inner: Arc<RedisMcpEvents>,
    faults: Arc<Faults>,
}

impl McpEventBus for FaultBus {
    fn append(
        &self,
        sid: &SessionId,
        stream_id: &str,
        event: &ServerEvent,
    ) -> impl std::future::Future<Output = Result<EventId, McpStoreError>> + Send {
        self.inner.append(sid, stream_id, event)
    }

    async fn replay_after(
        &self,
        sid: &SessionId,
        last_event_id: &str,
    ) -> Result<ReplayStream, ReplayError> {
        if self.faults.replay_open.load(Ordering::SeqCst) {
            return Err(ReplayError::Unavailable);
        }
        let stream = self.inner.replay_after(sid, last_event_id).await?;
        if self.faults.replay_mid.load(Ordering::SeqCst) {
            return Ok(Box::pin(stream.take(1).chain(futures_util::stream::once(
                async { Err(ReplayError::Unavailable) },
            ))));
        }
        Ok(stream)
    }

    fn bind_stream(
        &self,
        stream_id: &str,
        sid: &SessionId,
    ) -> impl std::future::Future<Output = Result<(), McpStoreError>> + Send {
        self.inner.bind_stream(stream_id, sid)
    }

    fn publish_instance(
        &self,
        instance: &InstanceId,
        msg: &InstanceMsg,
    ) -> impl std::future::Future<Output = Result<(), McpStoreError>> + Send {
        let down = self.faults.publish_down.load(Ordering::SeqCst);
        let inner = self.inner.clone();
        let instance = *instance;
        let msg = msg.clone();
        async move {
            if down {
                return Err(McpStoreError::Unavailable);
            }
            inner.publish_instance(&instance, &msg).await
        }
    }

    fn subscribe_instance(
        &self,
        instance: &InstanceId,
    ) -> impl std::future::Future<Output = Result<InstanceStream, McpStoreError>> + Send {
        self.inner.subscribe_instance(instance)
    }
}

#[derive(Default)]
struct Probe {
    initializes: Mutex<Vec<bool>>,
    release: tokio::sync::Notify,
}

impl Probe {
    fn initializes(&self) -> Vec<bool> {
        self.initializes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

#[derive(Clone)]
struct ProbeHandler {
    name: &'static str,
    probe: Arc<Probe>,
}

fn text_result(text: impl Into<String>) -> CallToolResponse {
    CallToolResult::success(vec![ContentBlock::text(text)]).into()
}

impl ServerHandler for ProbeHandler {
    fn get_info(&self) -> InitializeResult {
        InitializeResult::new(ServerCapabilities::builder().enable_tools().build())
    }

    async fn initialize(
        &self,
        request: InitializeRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<InitializeResult, rmcp::ErrorData> {
        context.peer.set_peer_info(request.clone());
        self.probe
            .initializes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(context.extensions.get::<SessionRestoreMarker>().is_some());
        self.negotiate_initialize(&request)
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, rmcp::ErrorData> {
        let tools = ["whoami", "emit", "ask", "slow"].map(
            |name| json!({"name": name, "description": name, "inputSchema": {"type": "object"}}),
        );
        serde_json::from_value(json!({ "tools": tools }))
            .map_err(|e| rmcp::ErrorData::internal_error(e.to_string(), None))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, rmcp::ErrorData> {
        match request.name.as_ref() {
            "whoami" => Ok(text_result(self.name)),
            "emit" => {
                let peer = context.peer.clone();
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    for _ in 0..3 {
                        if let Err(error) = peer.notify_tool_list_changed().await {
                            eprintln!("emit failed: {error}");
                        }
                    }
                });
                Ok(text_result("emitted"))
            }
            "slow" => {
                self.probe.release.notified().await;
                Ok(text_result("released"))
            }
            "ask" => {
                let action = context
                    .peer
                    .elicit_url_with_timeout(
                        "confirm",
                        url::Url::parse("https://example.com/confirm")
                            .map_err(|e| rmcp::ErrorData::internal_error(e.to_string(), None))?,
                        "e1",
                        Some(Duration::from_secs(10)),
                    )
                    .await
                    .map_err(|e| rmcp::ErrorData::internal_error(e.to_string(), None))?;
                Ok(text_result(format!("{action:?}")))
            }
            other => Err(rmcp::ErrorData::invalid_params(
                format!("unknown tool {other}"),
                None,
            )),
        }
    }
}

fn origin_of(who: &str) -> SessionOrigin {
    let fp = owner_fingerprint(Some(who), None, &RouteScope::Aggregate, None).unwrap();
    SessionOrigin {
        owner_fp: fp,
        principal_ref: who.to_owned(),
        config_generation: 1,
        scope: RouteScope::Aggregate,
        meta: SessionMeta {
            org: None,
            user: None,
            team: None,
            key_alias: None,
            client_ip: "127.0.0.1".parse().unwrap(),
        },
    }
}

async fn identity(mut request: Request, next: Next) -> Response {
    let who = request
        .headers()
        .get("x-principal")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("alice")
        .to_owned();
    request.extensions_mut().insert(origin_of(&who));
    next.run(request).await
}

struct Mesh {
    t: TestRedis,
    sessions: Arc<FaultSessions>,
    events: Arc<RedisMcpEvents>,
    faults: Arc<Faults>,
}

async fn mesh(case: &str) -> Mesh {
    let t = TestRedis::new(case).unwrap();
    let client = connect(&t).await;
    mesh_on(t, client)
}

fn mesh_on(t: TestRedis, client: RedisClient) -> Mesh {
    let keys = KeySpace::new(t.prefix());
    let faults = Arc::new(Faults::default());
    Mesh {
        sessions: Arc::new(FaultSessions {
            inner: Arc::new(RedisMcpSessions::new(client.clone(), keys.clone(), cfg())),
            faults: faults.clone(),
        }),
        events: Arc::new(RedisMcpEvents::new(client.clone(), keys, cfg(), TAG_KEY)),
        faults,
        t,
    }
}

#[derive(Clone)]
struct NodeCfg {
    worker_keep_alive: Duration,
    epoch_check_interval: Duration,
    caps: SessionCaps,
}

impl Default for NodeCfg {
    fn default() -> NodeCfg {
        NodeCfg {
            worker_keep_alive: Duration::from_secs(60),
            epoch_check_interval: Duration::from_millis(200),
            caps: SessionCaps::default(),
        }
    }
}

#[allow(
    clippy::disallowed_types,
    reason = "the test node talks to its own listener over a plain HTTP client"
)]
struct Node {
    id: InstanceId,
    client: reqwest::Client,
    base: String,
    manager: Arc<Mgr>,
    probe: Arc<Probe>,
    server: tokio::task::JoinHandle<()>,
    listener: tokio::task::JoinHandle<()>,
}

impl Drop for Node {
    fn drop(&mut self) {
        self.server.abort();
        self.listener.abort();
    }
}

impl Node {
    fn stop(&self) {
        self.server.abort();
    }
}

impl Mesh {
    #[allow(
        clippy::disallowed_types,
        clippy::disallowed_methods,
        reason = "the test node talks to its own listener over a plain HTTP client"
    )]
    async fn node(&self, name: &'static str, node_cfg: NodeCfg) -> Node {
        let id = InstanceId::new(ulid::Ulid::new());
        let channel = InstanceChannel::new(id);
        let bus = Arc::new(FaultBus {
            inner: self.events.clone(),
            faults: self.faults.clone(),
        });
        let manager = Arc::new(GatewaySessionManager::new(
            self.sessions.clone(),
            bus.clone(),
            channel.clone(),
            GatewaySessionConfig {
                idle_timeout: Duration::from_secs(60),
                worker_keep_alive: node_cfg.worker_keep_alive,
                lease_ttl: Duration::from_secs(60),
                pending_ttl: Duration::from_secs(30),
                epoch_check_interval: node_cfg.epoch_check_interval,
                caps: node_cfg.caps,
            },
        ));
        let listener = spawn_listener(channel, bus, manager.clone(), Duration::from_millis(200))
            .await
            .unwrap();
        let probe = Arc::new(Probe::default());
        let handler = ProbeHandler {
            name,
            probe: probe.clone(),
        };
        let mut config = StreamableHttpServerConfig::default().disable_allowed_hosts();
        config.session_store = Some(Arc::new(GatewaySessionStore::new(self.sessions.clone())));
        let service =
            StreamableHttpService::new(move || Ok(handler.clone()), manager.clone(), config);
        let layered = OwnershipLayer::new(
            manager.clone(),
            OwnershipConfig {
                max_body_bytes: 1 << 20,
                sse_keep_alive: Some(Duration::from_secs(15)),
            },
        )
        .layer(service);
        let app = Router::new()
            .route_service("/mcp", layered)
            .layer(middleware::from_fn(identity));
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let server = tokio::spawn(async move {
            if let Err(error) = axum::serve(tcp, app).await {
                eprintln!("mcp node stopped: {error}");
            }
        });
        Node {
            id,
            client: reqwest::Client::builder().build().unwrap(),
            base: format!("http://{addr}/mcp"),
            manager,
            probe,
            server,
            listener,
        }
    }
}

struct Ev {
    id: Option<String>,
    data: String,
}

impl Ev {
    fn json(&self) -> Value {
        serde_json::from_str(&self.data).unwrap_or(Value::Null)
    }

    fn method(&self) -> Option<String> {
        self.json()["method"].as_str().map(str::to_owned)
    }
}

struct Events {
    response: reqwest::Response,
    buf: String,
    eof: bool,
}

impl Events {
    fn new(response: reqwest::Response) -> Events {
        Events {
            response,
            buf: String::new(),
            eof: false,
        }
    }

    fn take_block(&mut self) -> Option<Ev> {
        loop {
            let end = self.buf.find("\n\n")?;
            let block: String = self.buf.drain(..end + 2).collect();
            let mut id = None;
            let mut data = Vec::new();
            let mut has_field = false;
            for line in block.lines() {
                if let Some(rest) = line.strip_prefix("id:") {
                    id = Some(rest.trim().to_owned());
                    has_field = true;
                } else if let Some(rest) = line.strip_prefix("data:") {
                    data.push(rest.trim().to_owned());
                    has_field = true;
                } else if line.starts_with("retry:") {
                    has_field = true;
                }
            }
            if has_field {
                return Some(Ev {
                    id,
                    data: data.join("\n"),
                });
            }
        }
    }

    async fn within(&mut self, limit: Duration) -> Result<Option<Ev>, tokio::time::error::Elapsed> {
        tokio::time::timeout(limit, async {
            loop {
                if let Some(event) = self.take_block() {
                    return Some(event);
                }
                if self.eof {
                    return None;
                }
                match self.response.chunk().await {
                    Ok(Some(chunk)) => self
                        .buf
                        .push_str(&String::from_utf8_lossy(&chunk).replace("\r\n", "\n")),
                    Ok(None) | Err(_) => self.eof = true,
                }
            }
        })
        .await
    }

    async fn next(&mut self) -> Option<Ev> {
        self.within(Duration::from_secs(10)).await.unwrap()
    }

    async fn next_method(&mut self, method: &str) -> Ev {
        loop {
            let event = self.next().await.unwrap();
            if event.method().as_deref() == Some(method) {
                return event;
            }
        }
    }

    async fn result_for(&mut self, id: u64) -> Value {
        loop {
            let event = self.next().await.unwrap();
            let body = event.json();
            if body["id"] == json!(id)
                && (body.get("result").is_some() || body.get("error").is_some())
            {
                return body;
            }
        }
    }

    async fn closed_within(&mut self, limit: Duration) -> bool {
        matches!(self.within(limit).await, Ok(None))
    }

    async fn stays_open(&mut self, limit: Duration) -> bool {
        self.within(limit).await.is_err()
    }
}

fn request(
    method: reqwest::Method,
    node: &Node,
    sid: Option<&str>,
    who: &str,
) -> reqwest::RequestBuilder {
    let mut builder = node
        .client
        .request(method, &node.base)
        .header("accept", "application/json, text/event-stream")
        .header("mcp-protocol-version", "2025-06-18")
        .header("x-principal", who);
    if let Some(sid) = sid {
        builder = builder.header("mcp-session-id", sid);
    }
    builder
}

async fn post(node: &Node, sid: Option<&str>, who: &str, body: &Value) -> reqwest::Response {
    request(reqwest::Method::POST, node, sid, who)
        .header("content-type", "application/json")
        .body(body.to_string())
        .send()
        .await
        .unwrap()
}

async fn get(node: &Node, sid: &str, who: &str, last_event_id: Option<&str>) -> reqwest::Response {
    let mut builder = request(reqwest::Method::GET, node, Some(sid), who);
    if let Some(last) = last_event_id {
        builder = builder.header("last-event-id", last);
    }
    builder.send().await.unwrap()
}

fn initialize_body() -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {"elicitation": {"form": {}, "url": {}}},
            "clientInfo": {"name": "mesh-client", "version": "1.0"},
        },
    })
}

async fn open_session_as(node: &Node, who: &str) -> String {
    let response = post(node, None, who, &initialize_body()).await;
    assert_eq!(response.status(), 200);
    let sid = response
        .headers()
        .get("mcp-session-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let mut events = Events::new(response);
    events.result_for(1).await;
    let initialized = post(
        node,
        Some(&sid),
        who,
        &json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
    )
    .await;
    assert_eq!(initialized.status(), 202);
    sid
}

async fn open_session(node: &Node) -> String {
    open_session_as(node, "alice").await
}

fn call_body(id: u64, tool: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {"name": tool, "arguments": {}},
    })
}

async fn call(node: &Node, sid: &str, id: u64, tool: &str) -> Events {
    let response = post(node, Some(sid), "alice", &call_body(id, tool)).await;
    let status = response.status();
    if status != 200 {
        panic!("{status}: {}", response.text().await.unwrap());
    }
    Events::new(response)
}

fn result_text(result: &Value) -> String {
    result["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

fn sid_of(sid: &str) -> SessionId {
    SessionId::new(sid).unwrap()
}

async fn emit_three(node: &Node, sid: &str, stream: &mut Events) -> Vec<String> {
    let mut finished = call(node, sid, 50, "emit").await;
    finished.result_for(50).await;
    let mut ids = Vec::new();
    for _ in 0..3 {
        let event = stream.next_method("notifications/tools/list_changed").await;
        ids.push(event.id.unwrap());
    }
    ids
}

async fn cross_instance_scenario(mesh: &Mesh) {
    let a = mesh.node("A", NodeCfg::default()).await;
    let b = mesh.node("B", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let mut stream = Events::new(get(&a, &sid, "alice", None).await);
    let ids = emit_three(&a, &sid, &mut stream).await;
    a.stop();

    let mut served = call(&b, &sid, 2, "whoami").await;
    assert_eq!(result_text(&served.result_for(2).await), "B");
    assert_eq!(b.probe.initializes(), vec![true]);

    let first_id = ids.first().unwrap();
    let mut resumed = Events::new(get(&b, &sid, "alice", Some(first_id)).await);
    for expected in &ids[1..] {
        let event = resumed
            .next_method("notifications/tools/list_changed")
            .await;
        assert_eq!(event.id.as_deref(), Some(expected.as_str()));
    }
    assert!(resumed.stays_open(Duration::from_millis(400)).await);

    let mut live = Events::new(get(&b, &sid, "alice", None).await);
    let live_ids = emit_three(&b, &sid, &mut live).await;
    assert_eq!(live_ids.len(), 3);
    assert!(live_ids.iter().all(|id| !ids.contains(id)));

    let unknown = post(
        &b,
        Some("00000000-0000-4000-8000-000000000000"),
        "alice",
        &call_body(3, "whoami"),
    )
    .await;
    assert_eq!(unknown.status(), 404);
}

#[tokio::test]
async fn s1_to_s6_cross_instance_restore_and_replay() {
    cross_instance_scenario(&mesh("mcp_mesh_s1_s6").await).await;
}

async fn sorted_body(response: reqwest::Response) -> (u16, Vec<(String, String)>, Vec<u8>) {
    let status = response.status().as_u16();
    let mut headers: Vec<(String, String)> = response
        .headers()
        .iter()
        .filter(|(name, _)| matches!(name.as_str(), "content-type" | "content-length"))
        .map(|(name, value)| (name.to_string(), value.to_str().unwrap().to_owned()))
        .collect();
    headers.sort();
    (status, headers, response.bytes().await.unwrap().to_vec())
}

async fn send_as(node: &Node, method: &reqwest::Method, sid: &str, who: &str) -> reqwest::Response {
    let builder = request(method.clone(), node, Some(sid), who);
    if method == reqwest::Method::POST {
        builder
            .header("content-type", "application/json")
            .body(call_body(9, "whoami").to_string())
            .send()
            .await
            .unwrap()
    } else {
        builder.send().await.unwrap()
    }
}

#[tokio::test]
async fn foreign_owner_gets_uniform_404() {
    let m = mesh("mcp_mesh_foreign").await;
    let a = m.node("A", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let missing = "11111111-1111-4111-8111-111111111111";
    for method in [
        reqwest::Method::POST,
        reqwest::Method::GET,
        reqwest::Method::DELETE,
    ] {
        let foreign = sorted_body(send_as(&a, &method, &sid, "bob").await).await;
        let absent = sorted_body(send_as(&a, &method, missing, "bob").await).await;
        assert_eq!(foreign.0, 404);
        assert_eq!(foreign, absent);
    }
    let mut owned = call(&a, &sid, 2, "whoami").await;
    assert_eq!(result_text(&owned.result_for(2).await), "A");
}

async fn foreign_event_scenario(mesh: &Mesh) {
    let a = mesh.node("A", NodeCfg::default()).await;
    let victim = open_session_as(&a, "bob").await;
    let mut stream = Events::new(
        request(reqwest::Method::GET, &a, Some(&victim), "bob")
            .send()
            .await
            .unwrap(),
    );
    let emitting = post(&a, Some(&victim), "bob", &call_body(50, "emit")).await;
    assert_eq!(emitting.status(), 200);
    let id = stream
        .next_method("notifications/tools/list_changed")
        .await
        .id
        .unwrap();
    drop(emitting);
    let attacker = open_session(&a).await;
    let stolen = get(&a, &attacker, "alice", Some(&id)).await;
    assert_eq!(stolen.status(), 404);
    let (_, _, body) = sorted_body(stolen).await;
    assert_eq!(body, br#"{"error":"foreign_session"}"#);
}

#[tokio::test]
async fn foreign_event_id_is_rejected_not_empty_200() {
    foreign_event_scenario(&mesh("mcp_mesh_foreign_event").await).await;
}

async fn one_owner_scenario(mesh: &Mesh) {
    let a = mesh.node("A", NodeCfg::default()).await;
    let b = mesh.node("B", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let mut on_a = Events::new(get(&a, &sid, "alice", None).await);
    let ids = emit_three(&a, &sid, &mut on_a).await;

    let mut on_b = Events::new(get(&b, &sid, "alice", None).await);
    assert_eq!(on_b.next().await.unwrap().id.as_deref(), Some("0"));
    assert!(on_a.closed_within(Duration::from_secs(5)).await);
    assert!(on_b.stays_open(Duration::from_millis(500)).await);
    let mut posted = call(&a, &sid, 2, "whoami").await;
    assert_eq!(result_text(&posted.result_for(2).await), "A");

    let mut resumed = Events::new(get(&a, &sid, "alice", Some(&ids[0])).await);
    assert!(on_b.closed_within(Duration::from_secs(5)).await);
    for expected in &ids[1..] {
        let event = resumed
            .next_method("notifications/tools/list_changed")
            .await;
        assert_eq!(event.id.as_deref(), Some(expected.as_str()));
    }
    assert!(resumed.stays_open(Duration::from_millis(500)).await);
    let record = mesh.sessions.load(&sid_of(&sid)).await.unwrap().unwrap();
    assert_eq!(record.stream_owner, Some(a.id));
}

#[tokio::test]
async fn get_resume_stream_has_exactly_one_owner_across_instances() {
    one_owner_scenario(&mesh("mcp_mesh_one_owner").await).await;
}

#[tokio::test]
async fn concurrent_restore_leaves_one_stream_owner() {
    let m = mesh("mcp_mesh_concurrent").await;
    let a = m.node("A", NodeCfg::default()).await;
    let b = m.node("B", NodeCfg::default()).await;
    let c = m.node("C", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let (on_b, on_c) = tokio::join!(get(&b, &sid, "alice", None), get(&c, &sid, "alice", None));
    assert_eq!((on_b.status().as_u16(), on_c.status().as_u16()), (200, 200));
    let mut on_b = Events::new(on_b);
    let mut on_c = Events::new(on_c);
    assert_eq!(on_b.next().await.unwrap().id.as_deref(), Some("0"));
    assert_eq!(on_c.next().await.unwrap().id.as_deref(), Some("0"));
    let (b_closed, c_closed) = tokio::join!(
        on_b.closed_within(Duration::from_secs(3)),
        on_c.closed_within(Duration::from_secs(3))
    );
    assert!(b_closed != c_closed);
    let record = m.sessions.load(&sid_of(&sid)).await.unwrap().unwrap();
    let survivor = if b_closed { c.id } else { b.id };
    assert_eq!(record.stream_owner, Some(survivor));
}

#[tokio::test]
async fn resume_outside_window_replays_whole_window_with_warning() {
    let m = mesh("mcp_mesh_window").await;
    let a = m.node("A", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let mut stream = Events::new(get(&a, &sid, "alice", None).await);
    let ids = emit_three(&a, &sid, &mut stream).await;
    let tag = SessionTag::of(&sid, &TAG_KEY);
    let outside = event_id::encode(&EventId {
        epoch: 1,
        stream_seq: "1-0".to_owned(),
        session_tag: tag,
    });
    let mut replay = Events::new(get(&a, &sid, "alice", Some(&outside)).await);
    let warning = replay.next_method("notifications/message").await;
    assert_eq!(warning.json()["params"]["level"], json!("warning"));
    for expected in &ids {
        let event = replay.next_method("notifications/tools/list_changed").await;
        assert_eq!(event.id.as_deref(), Some(expected.as_str()));
    }
}

#[tokio::test]
async fn elicitation_response_on_other_instance_is_forwarded() {
    let m = mesh("mcp_mesh_elicit").await;
    let a = m.node("A", NodeCfg::default()).await;
    let b = m.node("B", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let mut asking = call(&a, &sid, 7, "ask").await;
    let request = asking.next_method("elicitation/create").await.json();
    let rpc_id = request["id"].clone();
    let gone = post(
        &b,
        Some(&sid),
        "alice",
        &json!({"jsonrpc": "2.0", "id": 987_654, "result": {"action": "accept"}}),
    )
    .await;
    assert_eq!(gone.status(), 404);
    let answered = post(
        &b,
        Some(&sid),
        "alice",
        &json!({"jsonrpc": "2.0", "id": rpc_id, "result": {"action": "accept"}}),
    )
    .await;
    assert_eq!(answered.status(), 202);
    assert!(result_text(&asking.result_for(7).await).contains("Accept"));
    assert!(b.probe.initializes().is_empty());
}

#[tokio::test]
async fn initialize_fails_closed_when_redis_is_down() {
    let m = mesh("mcp_mesh_down").await;
    let a = m.node("A", NodeCfg::default()).await;
    for flag in [&m.faults.sessions_down, &m.faults.create_down] {
        flag.store(true, Ordering::SeqCst);
        let response = post(&a, None, "alice", &initialize_body()).await;
        assert!(!response.status().is_success());
        assert!(response.headers().get("mcp-session-id").is_none());
        flag.store(false, Ordering::SeqCst);
    }
    let owner = owner_fingerprint(Some("alice"), None, &RouteScope::Aggregate, None).unwrap();
    assert!(
        m.sessions
            .owner_sessions(&owner, 10)
            .await
            .unwrap()
            .is_empty()
    );
    assert!(!open_session(&a).await.is_empty());
}

#[tokio::test]
async fn stateless_get_with_foreign_event_id_is_rejected() {
    let m = mesh("mcp_mesh_stateless").await;
    let a = m.node("A", NodeCfg::default()).await;
    let sid = open_session_as(&a, "bob").await;
    let mut stream = Events::new(
        request(reqwest::Method::GET, &a, Some(&sid), "bob")
            .send()
            .await
            .unwrap(),
    );
    let emitting = post(&a, Some(&sid), "bob", &call_body(50, "emit")).await;
    assert_eq!(emitting.status(), 200);
    let id = stream
        .next_method("notifications/tools/list_changed")
        .await
        .id
        .unwrap();
    drop(emitting);
    for who in ["alice", "bob"] {
        let response = request(reqwest::Method::GET, &a, None, who)
            .header("mcp-protocol-version", "2026-07-28")
            .header("last-event-id", &id)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 404);
    }
}

#[tokio::test]
async fn keep_alive_close_then_restore_without_repeating_initialize_side_effects() {
    let m = mesh("mcp_mesh_keepalive").await;
    let a = m
        .node(
            "A",
            NodeCfg {
                worker_keep_alive: Duration::from_millis(700),
                ..NodeCfg::default()
            },
        )
        .await;
    let sid = open_session(&a).await;
    let rmcp_sid: Arc<str> = sid.as_str().into();
    let gateway_sid = sid_of(&sid);
    let server = litellm_domain::ids::McpServerId::new(ulid::Ulid::new());
    let upstream = litellm_domain::mcp::session::UpstreamRef {
        upstream_session_id: "up-1".to_owned(),
        credential_fp: [4u8; 32],
        config_version: 2,
    };
    m.sessions
        .record_upstream(&gateway_sid, server, &upstream)
        .await
        .unwrap();
    let before = m.sessions.load(&gateway_sid).await.unwrap().unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while a.manager.has_session(&rmcp_sid).await.unwrap() {
        assert!(std::time::Instant::now() < deadline, "worker never closed");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let mut served = call(&a, &sid, 2, "whoami").await;
    assert_eq!(result_text(&served.result_for(2).await), "A");
    assert_eq!(a.probe.initializes(), vec![false, true]);
    let after = m.sessions.load(&gateway_sid).await.unwrap().unwrap();
    assert_eq!(after.upstream, before.upstream);
    assert_eq!(after.created_at, before.created_at);
    assert_eq!(after.owner_fp, before.owner_fp);
}

#[tokio::test]
async fn replay_store_failure_is_503_or_error_event_never_empty_200() {
    let m = mesh("mcp_mesh_replay_fault").await;
    let a = m.node("A", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let mut stream = Events::new(get(&a, &sid, "alice", None).await);
    let ids = emit_three(&a, &sid, &mut stream).await;

    m.faults.replay_open.store(true, Ordering::SeqCst);
    let refused = get(&a, &sid, "alice", Some(&ids[0])).await;
    assert_eq!(refused.status(), 503);
    m.faults.replay_open.store(false, Ordering::SeqCst);

    m.faults.replay_mid.store(true, Ordering::SeqCst);
    let started = get(&a, &sid, "alice", Some(&ids[0])).await;
    assert_eq!(started.status(), 200);
    let mut replay = Events::new(started);
    replay.next_method("notifications/tools/list_changed").await;
    let failure = replay.next_method("notifications/message").await;
    assert_eq!(failure.json()["params"]["level"], json!("error"));
    assert!(replay.closed_within(Duration::from_secs(5)).await);
}

#[tokio::test]
async fn per_owner_session_cap_evicts_oldest_idle_or_429() {
    let m = mesh("mcp_mesh_cap").await;
    let a = m
        .node(
            "A",
            NodeCfg {
                caps: SessionCaps { per_owner: 2 },
                ..NodeCfg::default()
            },
        )
        .await;
    let first = open_session(&a).await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    let second = open_session(&a).await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    let third = open_session(&a).await;
    let evicted = post(&a, Some(&first), "alice", &call_body(2, "whoami")).await;
    assert_eq!(evicted.status(), 404);
    for kept in [&second, &third] {
        let mut served = call(&a, kept, 3, "whoami").await;
        assert_eq!(result_text(&served.result_for(3).await), "A");
    }
    let mut leases = Vec::new();
    for kept in [&second, &third] {
        leases.push(
            m.sessions
                .lease_in_flight(&sid_of(kept), &a.id, Duration::from_secs(60))
                .await
                .unwrap(),
        );
    }
    let refused = post(&a, None, "alice", &initialize_body()).await;
    assert_eq!(refused.status(), 429);
    assert!(refused.headers().get("mcp-session-id").is_none());
    for lease in &leases {
        m.sessions.release_in_flight(lease).await.unwrap();
    }
}

#[tokio::test]
async fn tombstone_returns_404_for_same_id_until_idle_ttl() {
    let m = mesh("mcp_mesh_tombstone").await;
    let a = m.node("A", NodeCfg::default()).await;
    let b = m.node("B", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let deleted = request(reqwest::Method::DELETE, &a, Some(&sid), "alice")
        .send()
        .await
        .unwrap();
    assert_eq!(deleted.status(), 202);
    for node in [&a, &b] {
        let posted = post(node, Some(&sid), "alice", &call_body(2, "whoami")).await;
        assert_eq!(posted.status(), 404);
        assert_eq!(get(node, &sid, "alice", None).await.status(), 404);
    }
    let owner = owner_fingerprint(Some("alice"), None, &RouteScope::Aggregate, None).unwrap();
    let gateway = sid_of(&sid);
    assert_eq!(
        m.sessions
            .create(&gateway, &record("alice", None, now_ms()), b"{}")
            .await,
        Err(McpStoreError::Fenced)
    );
    assert!(
        m.sessions
            .owner_sessions(&owner, 10)
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn client_supplied_session_id_on_initialize_is_ignored() {
    let m = mesh("mcp_mesh_fixation").await;
    let a = m.node("A", NodeCfg::default()).await;
    let chosen = "attacker-chosen-session-id";
    let response = post(&a, Some(chosen), "alice", &initialize_body()).await;
    assert_eq!(response.status(), 200);
    let issued = response
        .headers()
        .get("mcp-session-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    assert_ne!(issued, chosen);
    let probe = post(&a, Some(chosen), "alice", &call_body(2, "whoami")).await;
    assert_eq!(probe.status(), 404);
    assert!(m.sessions.load(&sid_of(chosen)).await.unwrap().is_none());
}

#[tokio::test]
async fn in_flight_uses_instance_leases_not_bare_counters() {
    let m = mesh("mcp_mesh_lease").await;
    let a = m.node("A", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let owner = owner_fingerprint(Some("alice"), None, &RouteScope::Aggregate, None).unwrap();
    let in_flight = || async {
        m.sessions
            .owner_sessions(&owner, 10)
            .await
            .unwrap()
            .iter()
            .map(|s| s.in_flight)
            .sum::<u32>()
    };
    assert_eq!(in_flight().await, 0);
    let mut slow = call(&a, &sid, 2, "slow").await;
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while in_flight().await != 1 {
        assert!(std::time::Instant::now() < deadline, "lease never taken");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    a.probe.release.notify_one();
    assert_eq!(result_text(&slow.result_for(2).await), "released");
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while in_flight().await != 0 {
        assert!(std::time::Instant::now() < deadline, "lease never released");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test]
async fn session_ids_are_cspr_generated_with_at_least_122_bits_and_unique_across_100k() {
    let m = mesh("mcp_mesh_ids").await;
    let a = m.node("A", NodeCfg::default()).await;
    let mut seen = std::collections::HashSet::new();
    for _ in 0..100_000 {
        let (id, transport) = a.manager.create_session().await.unwrap();
        let text: &str = id.as_ref();
        let bytes = text.as_bytes();
        assert_eq!(bytes.len(), 36);
        assert_eq!(bytes.get(14), Some(&b'4'));
        assert!(matches!(bytes.get(19), Some(b'8' | b'9' | b'a' | b'b')));
        assert!(seen.insert(text.to_owned()));
        drop(transport);
        a.manager.close_session(&id).await.unwrap();
    }
    assert_eq!(seen.len(), 100_000);
}

#[tokio::test]
async fn session_id_never_appears_in_full_in_logs_spans_errors_or_debug() {
    let logs = LogBuf::default();
    let _guard = set_thread_default(
        tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::TRACE)
            .with_target(true)
            .finish(),
    );
    let m = mesh("mcp_mesh_logs").await;
    let a = m.node("A", NodeCfg::default()).await;
    let b = m.node("B", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let mut stream = Events::new(get(&a, &sid, "alice", None).await);
    let ids = emit_three(&a, &sid, &mut stream).await;
    let mut on_b = Events::new(get(&b, &sid, "alice", None).await);
    assert!(stream.closed_within(Duration::from_secs(5)).await);
    m.faults.replay_open.store(true, Ordering::SeqCst);
    assert_eq!(get(&b, &sid, "alice", Some(&ids[0])).await.status(), 503);
    m.faults.replay_open.store(false, Ordering::SeqCst);
    let mut asking = call(&a, &sid, 7, "ask").await;
    let ask = asking.next_method("elicitation/create").await.json();
    post(
        &b,
        Some(&sid),
        "alice",
        &json!({"jsonrpc": "2.0", "id": ask["id"].clone(), "result": {"action": "accept"}}),
    )
    .await;
    asking.result_for(7).await;
    post(
        &b,
        Some(&sid),
        "alice",
        &json!({"jsonrpc": "2.0", "id": 424_242, "result": {}}),
    )
    .await;
    let _ = on_b.stays_open(Duration::from_millis(200)).await;
    let gateway = sid_of(&sid);
    let errors = [
        format!("{:?}", a.manager.resume_stream(&gateway, "bad").await.err()),
        format!("{:?}", ManagerError::SessionNotFound),
        format!("{:?}", m.sessions.load(&gateway).await.unwrap()),
    ];
    let own_lines: Vec<String> = logs
        .text()
        .lines()
        .filter(|line| line.contains("litellm_infra_mcp"))
        .map(str::to_owned)
        .collect();
    assert!(!own_lines.is_empty());
    for text in own_lines.iter().chain(errors.iter()) {
        assert!(!text.contains(&sid), "full session id in: {text}");
    }
}

#[tokio::test]
async fn s1_to_s8_on_redis_cluster() {
    let Some(vars) = require(
        "infra_mcp::sessions::s1_to_s8_on_redis_cluster",
        &["LITELLM_TEST_REDIS_CLUSTER_URLS"],
    )
    .unwrap() else {
        return;
    };
    let urls: Vec<SecretValue> = vars["LITELLM_TEST_REDIS_CLUSTER_URLS"]
        .split(',')
        .map(|url| SecretValue::new(url.trim().to_owned()))
        .collect();
    for case in [
        "mcp_mesh_cluster_a",
        "mcp_mesh_cluster_b",
        "mcp_mesh_cluster_c",
    ] {
        let t = TestRedis::new(case).unwrap();
        let mut config = RedisConfig::new(RedisMode::Cluster { urls: urls.clone() });
        config.key_prefix = t.prefix().to_owned();
        let client = RedisClient::connect_lazy(config);
        let mesh = {
            wait_up(&client).await;
            mesh_on(t, client)
        };
        match case {
            "mcp_mesh_cluster_a" => cross_instance_scenario(&mesh).await,
            "mcp_mesh_cluster_b" => foreign_event_scenario(&mesh).await,
            _ => one_owner_scenario(&mesh).await,
        }
    }
}

#[tokio::test]
async fn elicitation_response_on_same_instance_reaches_the_waiting_worker() {
    let m = mesh("mcp_mesh_elicit_local").await;
    let a = m.node("A", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let mut asking = call(&a, &sid, 7, "ask").await;
    let request = asking.next_method("elicitation/create").await.json();
    let answered = post(
        &a,
        Some(&sid),
        "alice",
        &json!({"jsonrpc": "2.0", "id": request["id"].clone(), "result": {"action": "decline"}}),
    )
    .await;
    assert_eq!(answered.status(), 202);
    assert!(result_text(&asking.result_for(7).await).contains("Decline"));
}

#[tokio::test]
async fn priming_event_id_resumes_as_a_plain_standalone_stream() {
    let m = mesh("mcp_mesh_priming").await;
    let a = m.node("A", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let mut first = Events::new(get(&a, &sid, "alice", None).await);
    assert_eq!(first.next().await.unwrap().id.as_deref(), Some("0"));
    let again = get(&a, &sid, "alice", Some("0")).await;
    assert_eq!(again.status(), 200);
    let mut stream = Events::new(again);
    assert_eq!(stream.next().await.unwrap().id.as_deref(), Some("0"));
    let ids = emit_three(&a, &sid, &mut stream).await;
    assert_eq!(ids.len(), 3);
}

/// How long a stalled epoch check of a stream pump takes to answer.
const EPOCH_CHECK_STALL: Duration = Duration::from_millis(800);

#[tokio::test]
async fn taking_over_the_stream_waits_for_the_previous_pump_to_release_the_session() {
    let m = mesh("mcp_mesh_takeover_wait").await;
    let a = m
        .node(
            "A",
            NodeCfg {
                epoch_check_interval: Duration::from_millis(50),
                ..NodeCfg::default()
            },
        )
        .await;
    let sid = open_session(&a).await;
    let mut first = Events::new(get(&a, &sid, "alice", None).await);
    assert_eq!(first.next().await.unwrap().id.as_deref(), Some("0"));
    m.faults.epoch_check_stalled.store(true, Ordering::SeqCst);
    tokio::time::sleep(Duration::from_millis(150)).await;
    let mut taken = Events::new(get(&a, &sid, "alice", None).await);
    m.faults.epoch_check_stalled.store(false, Ordering::SeqCst);
    let primed = taken
        .within(Duration::from_secs(5))
        .await
        .expect("the new stream is primed, not a shadow without events");
    assert!(primed.is_some());
    let ids = emit_three(&a, &sid, &mut taken).await;
    assert_eq!(ids.len(), 3);
}

#[tokio::test]
async fn taking_the_stream_back_after_a_revoke_waits_for_the_revoked_pump() {
    let m = mesh("mcp_mesh_takeback_wait").await;
    let cfg = NodeCfg {
        epoch_check_interval: Duration::from_millis(50),
        ..NodeCfg::default()
    };
    let a = m.node("A", cfg.clone()).await;
    let b = m.node("B", cfg).await;
    let sid = open_session(&a).await;
    let mut on_a = Events::new(get(&a, &sid, "alice", None).await);
    assert_eq!(on_a.next().await.unwrap().id.as_deref(), Some("0"));
    m.faults.epoch_check_stalled.store(true, Ordering::SeqCst);
    tokio::time::sleep(Duration::from_millis(150)).await;
    let on_b = Events::new(get(&b, &sid, "alice", None).await);
    tokio::time::sleep(Duration::from_millis(150)).await;
    m.faults.epoch_check_stalled.store(false, Ordering::SeqCst);
    drop(on_b);
    let mut back = Events::new(get(&a, &sid, "alice", None).await);
    let primed = back
        .within(Duration::from_secs(5))
        .await
        .expect("the retaken stream is primed, not a shadow without events");
    assert!(primed.is_some());
    let ids = emit_three(&a, &sid, &mut back).await;
    assert_eq!(ids.len(), 3);
}

#[tokio::test]
async fn revoke_alone_closes_the_previous_stream_owner() {
    let m = mesh("mcp_mesh_revoke").await;
    let quiet = NodeCfg {
        epoch_check_interval: Duration::from_secs(3600),
        ..NodeCfg::default()
    };
    let a = m.node("A", quiet.clone()).await;
    let b = m.node("B", quiet).await;
    let sid = open_session(&a).await;
    let mut on_a = Events::new(get(&a, &sid, "alice", None).await);
    assert_eq!(on_a.next().await.unwrap().id.as_deref(), Some("0"));
    assert!(on_a.stays_open(Duration::from_millis(700)).await);
    let on_b = Events::new(get(&b, &sid, "alice", None).await);
    assert!(on_a.closed_within(Duration::from_secs(5)).await);
    drop(on_b);
}

#[tokio::test]
async fn lost_revoke_is_covered_by_the_stream_epoch_check() {
    let m = mesh("mcp_mesh_epoch").await;
    let a = m.node("A", NodeCfg::default()).await;
    let b = m.node("B", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let mut on_a = Events::new(get(&a, &sid, "alice", None).await);
    assert_eq!(on_a.next().await.unwrap().id.as_deref(), Some("0"));
    assert!(on_a.stays_open(Duration::from_millis(700)).await);
    m.faults.publish_down.store(true, Ordering::SeqCst);
    let on_b = Events::new(get(&b, &sid, "alice", None).await);
    assert!(on_a.closed_within(Duration::from_secs(5)).await);
    m.faults.publish_down.store(false, Ordering::SeqCst);
    drop(on_b);
}

#[tokio::test]
async fn refused_resume_does_not_take_the_stream_from_its_holder() {
    let m = mesh("mcp_mesh_refused_resume").await;
    let a = m.node("A", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let mut held = Events::new(get(&a, &sid, "alice", None).await);
    assert_eq!(held.next().await.unwrap().id.as_deref(), Some("0"));
    let other = open_session(&a).await;
    let foreign = {
        let mut stream = Events::new(get(&a, &other, "alice", None).await);
        stream.next().await;
        let ids = emit_three(&a, &other, &mut stream).await;
        ids.first().cloned().unwrap()
    };
    assert_eq!(get(&a, &sid, "alice", Some(&foreign)).await.status(), 404);
    assert!(held.stays_open(Duration::from_millis(600)).await);
}

#[tokio::test]
async fn every_request_refreshes_the_session_ttl() {
    let m = mesh("mcp_mesh_ttl").await;
    let a = m.node("A", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let key = format!("{}mcp:{{s:{sid}}}:rec", m.t.prefix());
    let pttl = || async {
        let mut conn = m.t.connection().await.unwrap();
        ::redis::cmd("PTTL")
            .arg(&key)
            .query_async::<i64>(&mut conn)
            .await
            .unwrap()
    };
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let aged = pttl().await;
    assert!(aged < 59_000, "{aged}");
    let mut served = call(&a, &sid, 2, "whoami").await;
    served.result_for(2).await;
    assert!(pttl().await > aged + 1_000);
}

#[tokio::test]
async fn resume_without_event_stream_accept_is_406() {
    let m = mesh("mcp_mesh_accept").await;
    let a = m.node("A", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let mut stream = Events::new(get(&a, &sid, "alice", None).await);
    let ids = emit_three(&a, &sid, &mut stream).await;
    let refused = a
        .client
        .get(&a.base)
        .header("accept", "application/json")
        .header("mcp-protocol-version", "2025-06-18")
        .header("x-principal", "alice")
        .header("mcp-session-id", &sid)
        .header("last-event-id", &ids[0])
        .send()
        .await
        .unwrap();
    assert_eq!(refused.status(), 406);
}

#[tokio::test]
async fn initialize_persists_the_origin_and_negotiated_session_fields() {
    let m = mesh("mcp_mesh_record").await;
    let a = m.node("A", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let record = m.sessions.load(&sid_of(&sid)).await.unwrap().unwrap();
    let alice = owner_fingerprint(Some("alice"), None, &RouteScope::Aggregate, None).unwrap();
    assert_eq!(record.owner_fp, alice);
    assert_eq!(record.principal_ref, "alice");
    assert_eq!(record.config_generation, 1);
    assert_eq!(record.scope, RouteScope::Aggregate);
    assert_eq!(
        record.protocol_version,
        litellm_domain::mcp::server::ProtocolVersion::V2025_06_18
    );
    assert_eq!(record.client_info["name"], json!("mesh-client"));
    assert!(record.client_caps["elicitation"].is_object());
    assert_eq!(
        record.state,
        litellm_domain::state::mcp_session::McpSessionState::Active
    );
    assert_eq!(
        record.transport,
        litellm_domain::mcp::session::DownstreamTransport::StreamableHttp
    );
    assert!(record.upstream.is_empty());
    assert_eq!(record.stream_epoch, 0);
    let stored = m.sessions.load_init(&sid_of(&sid)).await.unwrap().unwrap();
    let params: Value = serde_json::from_slice(&stored).unwrap();
    assert_eq!(
        params["initialize_params"]["clientInfo"]["name"],
        json!("mesh-client")
    );
}

#[tokio::test]
async fn oversized_post_body_is_413_before_any_session_work() {
    let m = mesh("mcp_mesh_body").await;
    let a = m.node("A", NodeCfg::default()).await;
    let sid = open_session(&a).await;
    let filler = "x".repeat((1 << 20) + 1);
    let response = post(
        &a,
        Some(&sid),
        "alice",
        &json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "whoami", "arguments": {"pad": filler}}}),
    )
    .await;
    assert_eq!(response.status(), 413);
}

async fn capped_node_with_busy_alice(m: &Mesh) -> (Node, String, litellm_ports::mcp::Lease) {
    let a = m
        .node(
            "A",
            NodeCfg {
                caps: SessionCaps { per_owner: 1 },
                ..NodeCfg::default()
            },
        )
        .await;
    let sid = open_session(&a).await;
    let lease = m
        .sessions
        .lease_in_flight(&sid_of(&sid), &a.id, Duration::from_secs(60))
        .await
        .unwrap();
    (a, sid, lease)
}

#[tokio::test]
async fn escaped_initialize_method_spelling_is_still_capped() {
    let m = mesh("mcp_mesh_escaped").await;
    let (a, _sid, _lease) = capped_node_with_busy_alice(&m).await;
    let body = initialize_body()
        .to_string()
        .replace("\"initialize\"", "\"initiali\\u007ae\"");
    assert!(body.contains("\\u007a"));
    let response = a
        .client
        .post(&a.base)
        .header("accept", "application/json, text/event-stream")
        .header("content-type", "application/json")
        .header("mcp-protocol-version", "2025-06-18")
        .header("x-principal", "alice")
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 429);
    assert!(response.headers().get("mcp-session-id").is_none());
}

#[tokio::test]
async fn batch_containing_initialize_is_refused() {
    let m = mesh("mcp_mesh_batch").await;
    let a = m.node("A", NodeCfg::default()).await;
    let response = post(&a, None, "alice", &json!([initialize_body()])).await;
    assert_eq!(response.status(), 400);
    assert!(response.headers().get("mcp-session-id").is_none());
    let owner = owner_fingerprint(Some("alice"), None, &RouteScope::Aggregate, None).unwrap();
    assert!(
        m.sessions
            .owner_sessions(&owner, 10)
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn initialize_session_enforces_the_cap_without_the_layer() {
    let m = mesh("mcp_mesh_direct_cap").await;
    let (a, _sid, lease) = capped_node_with_busy_alice(&m).await;
    let params: InitializeRequestParams =
        serde_json::from_value(initialize_body()["params"].clone()).unwrap();
    let message = || {
        let mut init = rmcp::model::InitializeRequest::default();
        init.params = params.clone();
        let mut message = ClientJsonRpcMessage::request(
            ClientRequest::InitializeRequest(init),
            rmcp::model::NumberOrString::Number(1),
        );
        let (mut parts, ()) = http::Request::new(()).into_parts();
        parts.extensions.insert(origin_of("alice"));
        message.insert_extension(parts);
        message
    };
    let (id, _transport) = a.manager.create_session().await.unwrap();
    let refused = tokio::time::timeout(
        Duration::from_secs(5),
        a.manager.initialize_session(&id, message()),
    )
    .await
    .expect("initialize_session must refuse before the worker handshake");
    assert!(matches!(refused, Err(ManagerError::TooManySessions)));
    let owner = owner_fingerprint(Some("alice"), None, &RouteScope::Aggregate, None).unwrap();
    assert_eq!(
        m.sessions.owner_sessions(&owner, 10).await.unwrap().len(),
        1
    );
    m.sessions.release_in_flight(&lease).await.unwrap();
}
