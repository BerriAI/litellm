//! The router composed with the real ownership layer and the Redis session manager (design
//! §8.10.5, D13): what the server assembly builds, over real Redis.

use std::sync::Arc;
use std::time::Duration;

use http::StatusCode;
use litellm_domain::ids::InstanceId;
use litellm_domain::mcp::session::SessionCaps;
use litellm_infra_mcp::{
    GatewaySessionConfig, GatewaySessionManager, GatewaySessionStore, InstanceChannel,
    OwnershipConfig, OwnershipLayer, spawn_listener,
};
use litellm_infra_redis::{KeySpace, RedisMcpEvents, RedisMcpSessions};
use litellm_ports::mcp::SessionEndHook;
use litellm_test_suite::redis::TestRedis;
use serde_json::{Value, json};

use super::{Rig, config, initialize_body, open_session, request, rig_on, rpc_body, send};
use crate::infra_redis::limiter::connect;
use crate::infra_redis::mcp::{TAG_KEY, cfg};

pub(crate) async fn redis_rig(case: &str, per_owner: u32) -> (Rig, TestRedis) {
    redis_rig_with(case, per_owner, None).await
}

async fn redis_rig_with(
    case: &str,
    per_owner: u32,
    hook: Option<Arc<dyn SessionEndHook>>,
) -> (Rig, TestRedis) {
    let t = TestRedis::new(case).unwrap();
    let client = connect(&t).await;
    let keys = KeySpace::new(t.prefix());
    let sessions = Arc::new(RedisMcpSessions::new(client.clone(), keys.clone(), cfg()));
    let events = Arc::new(RedisMcpEvents::new(client, keys, cfg(), TAG_KEY));
    let channel = InstanceChannel::new(InstanceId::new(ulid::Ulid::new()));
    let manager = GatewaySessionManager::new(
        sessions.clone(),
        events.clone(),
        channel.clone(),
        GatewaySessionConfig {
            idle_timeout: Duration::from_secs(60),
            worker_keep_alive: Duration::from_secs(60),
            lease_ttl: Duration::from_secs(60),
            pending_ttl: Duration::from_secs(30),
            epoch_check_interval: Duration::from_millis(200),
            caps: SessionCaps { per_owner },
        },
    );
    let manager = Arc::new(match hook {
        Some(hook) => manager.with_session_end(hook),
        None => manager,
    });
    let listener = spawn_listener(channel, events, manager.clone(), Duration::from_millis(200))
        .await
        .unwrap();
    std::mem::forget(listener);
    let mut config = config();
    config.session_store = Some(Arc::new(GatewaySessionStore::new(sessions)));
    let layer = OwnershipLayer::new(
        manager.clone(),
        OwnershipConfig {
            max_body_bytes: 16 * 1024,
            sse_keep_alive: None,
        },
    );
    (rig_on(config, manager, layer), t)
}

fn sid_headers(sid: &str) -> [(&str, &str); 2] {
    [
        ("mcp-session-id", sid),
        ("mcp-protocol-version", "2025-06-18"),
    ]
}

#[tokio::test]
async fn ownership_layer_and_redis_sessions_compose_with_the_router() {
    let (rig, _redis) = redis_rig("http_mcp_ownership_composition", 100).await;
    let sid = open_session(&rig, "/mcp", "good-a").await;
    let listed = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &sid_headers(&sid),
            Some(&rpc_body(2, "tools/list", json!({}))),
        ),
    )
    .await;
    assert_eq!(listed.status, StatusCode::OK, "{:?}", listed.messages);
    assert_eq!(listed.result()["tools"][0]["name"], "echo");

    // Another owner presenting the same id learns nothing: the answer is the unknown-session one.
    let foreign = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-b"),
            &sid_headers(&sid),
            Some(&rpc_body(3, "tools/list", json!({}))),
        ),
    )
    .await;
    assert_eq!(foreign.status, StatusCode::NOT_FOUND);
    let unknown = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-b"),
            &sid_headers("no-such-session"),
            Some(&rpc_body(3, "tools/list", json!({}))),
        ),
    )
    .await;
    assert_eq!(unknown.status, StatusCode::NOT_FOUND);
    assert_eq!(foreign.messages, unknown.messages);

    // DELETE ends the session.
    let deleted = send(
        &rig,
        request("DELETE", "/mcp", Some("good-a"), &sid_headers(&sid), None),
    )
    .await;
    assert!(deleted.status.is_success(), "{}", deleted.status);
    let after = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &sid_headers(&sid),
            Some(&rpc_body(4, "tools/list", json!({}))),
        ),
    )
    .await;
    assert_eq!(after.status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn session_cap_evicts_idle_sessions_and_answers_429_when_all_are_in_flight() {
    let (rig, _redis) = redis_rig("http_mcp_session_cap", 1).await;
    let first = open_session(&rig, "/mcp", "good-a").await;

    // Without anything in flight the next initialize evicts the idle session.
    let second = open_session(&rig, "/mcp", "good-a").await;
    assert_ne!(first, second);
    let evicted = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &sid_headers(&first),
            Some(&rpc_body(2, "tools/list", json!({}))),
        ),
    )
    .await;
    assert_eq!(evicted.status, StatusCode::NOT_FOUND);

    // A call in flight keeps its session: the third initialize has nothing to evict.
    let slow = {
        let router = rig.router.clone();
        let request = request(
            "POST",
            "/mcp",
            Some("good-a"),
            &sid_headers(&second),
            Some(&rpc_body(
                3,
                "tools/call",
                json!({"name": "slow", "arguments": {}}),
            )),
        );
        tokio::spawn(async move {
            use tower::ServiceExt;
            let response = router.oneshot(request).await.unwrap();
            super::read(response).await
        })
    };
    for _ in 0..200 {
        if rig
            .flows
            .seen
            .calls
            .load(std::sync::atomic::Ordering::SeqCst)
            > 0
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let attempt = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &[],
            Some(&initialize_body("2025-06-18")),
        ),
    )
    .await;
    assert_eq!(attempt.status, StatusCode::TOO_MANY_REQUESTS);
    rig.flows.release.notify_waiters();
    let released = slow.await.unwrap();
    assert_eq!(released.status, StatusCode::OK);
    let text: &Value = &released.result()["content"][0]["text"];
    assert_eq!(text, "released");
}

/// Records the sessions it was told ended.
#[derive(Default)]
struct EndedSessions(std::sync::Mutex<Vec<String>>);

impl SessionEndHook for EndedSessions {
    fn session_ended<'a>(&'a self, session_id: &'a str) -> futures_util::future::BoxFuture<'a, ()> {
        Box::pin(async move {
            self.0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(session_id.to_owned());
        })
    }
}

#[tokio::test]
async fn the_session_end_hook_is_told_when_the_owner_ends_the_session() {
    let ended = Arc::new(EndedSessions::default());
    let hook: Arc<dyn SessionEndHook> = ended.clone();
    let (rig, _redis) = redis_rig_with("http_mcp_session_end_hook", 100, Some(hook)).await;
    let sid = open_session(&rig, "/mcp", "good-a").await;
    assert!(
        ended.0.lock().unwrap().is_empty(),
        "an open session ends nothing"
    );
    let deleted = send(
        &rig,
        request("DELETE", "/mcp", Some("good-a"), &sid_headers(&sid), None),
    )
    .await;
    assert!(deleted.status.is_success(), "{}", deleted.status);
    assert_eq!(*ended.0.lock().unwrap(), [sid]);
}
