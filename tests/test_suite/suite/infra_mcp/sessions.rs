//! rmcp `SessionStore` and `EventStore` adapters over the shared Redis under the case prefix
//! (plan P7 Task 15).

use std::sync::Arc;
use std::time::Duration;

use futures_util::StreamExt;
use litellm_domain::ids::InstanceId;
use litellm_domain::mcp::ServerEvent;
use litellm_domain::mcp::event_id::{self, EventId, SessionTag};
use litellm_domain::mcp::session::SessionId;
use litellm_infra_mcp::{
    EventStoreFault, GatewayEventStore, GatewaySessionStore, SessionScope, SessionStoreFault,
};
use litellm_infra_redis::{KeySpace, RedisClient, RedisMcpEvents, RedisMcpSessions, RedisStatus};
use litellm_ports::mcp::{
    InstanceMsg, InstanceStream, McpEventBus, McpSessionStore, McpStoreError, ReplayError,
    ReplayStream,
};
use litellm_test_suite::redis::{TestRedis, kill_client};
use rmcp::model::ServerJsonRpcMessage;
use rmcp::transport::streamable_http_server::session::ServerSseMessage;
use rmcp::transport::streamable_http_server::session::store::{
    EventStore, SessionState, SessionStore,
};
use serde_json::{Value, json};

use crate::infra_redis::limiter::connect;
use crate::infra_redis::mcp::{TAG_KEY, cfg, now_ms, record, sid};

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
