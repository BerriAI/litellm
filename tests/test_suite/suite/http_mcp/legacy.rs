//! The 2024-11-05 HTTP+SSE transport (plan P7 Task 22). Cross-instance hand-off needs the
//! session records of the server assembly and is not part of this file.

use std::time::Duration;

use axum::body::Body;
use http::StatusCode;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use super::{initialize_body, request, rig, rpc_body, send};

/// Reads the next SSE frame of an open stream.
async fn next_frame(body: &mut Body, buffer: &mut String) -> (String, String) {
    loop {
        if let Some(end) = buffer.find("\n\n") {
            let frame: String = buffer.drain(..end + 2).collect();
            let mut event = String::new();
            let mut data = String::new();
            for line in frame.lines() {
                if let Some(value) = line.strip_prefix("event:") {
                    event = value.trim().to_owned();
                } else if let Some(value) = line.strip_prefix("data:") {
                    data = value.trim().to_owned();
                }
            }
            return (event, data);
        }
        let frame = tokio::time::timeout(Duration::from_secs(10), body.frame())
            .await
            .expect("a frame in time")
            .expect("the stream is open")
            .expect("a readable frame");
        if let Some(data) = frame.data_ref() {
            buffer.push_str(&String::from_utf8_lossy(data));
        }
    }
}

async fn open(rig: &super::Rig, token: &str) -> (Body, String, String) {
    let response = rig
        .router
        .clone()
        .oneshot(request("GET", "/mcp/sse", Some(token), &[], None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    let mut body = response.into_body();
    let mut buffer = String::new();
    let (event, endpoint) = next_frame(&mut body, &mut buffer).await;
    assert_eq!(event, "endpoint");
    (body, buffer, endpoint)
}

async fn post(rig: &super::Rig, endpoint: &str, token: &str, body: &Value) -> StatusCode {
    send(rig, request("POST", endpoint, Some(token), &[], Some(body)))
        .await
        .status
}

#[tokio::test]
async fn sse_endpoint_event_and_messages_roundtrip() {
    let rig = rig();
    let (mut stream, mut buffer, endpoint) = open(&rig, "good-a").await;
    assert!(
        endpoint.starts_with("/mcp/sse/messages?session_id="),
        "{endpoint}"
    );

    assert_eq!(
        post(&rig, &endpoint, "good-a", &initialize_body("2024-11-05")).await,
        StatusCode::ACCEPTED
    );
    let (event, data) = next_frame(&mut stream, &mut buffer).await;
    assert_eq!(event, "message");
    let init: Value = serde_json::from_str(&data).unwrap();
    assert_eq!(init["id"], 1);
    assert_eq!(init["result"]["protocolVersion"], "2024-11-05");

    assert_eq!(
        post(
            &rig,
            &endpoint,
            "good-a",
            &json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )
        .await,
        StatusCode::ACCEPTED
    );
    assert_eq!(
        post(
            &rig,
            &endpoint,
            "good-a",
            &rpc_body(2, "tools/list", json!({}))
        )
        .await,
        StatusCode::ACCEPTED
    );
    let (_, data) = next_frame(&mut stream, &mut buffer).await;
    let listed: Value = serde_json::from_str(&data).unwrap();
    assert_eq!(listed["id"], 2);
    assert_eq!(listed["result"]["tools"][0]["name"], "echo");

    assert_eq!(
        post(
            &rig,
            &endpoint,
            "good-a",
            &rpc_body(
                3,
                "tools/call",
                json!({"name": "echo", "arguments": {"text": "sse"}})
            )
        )
        .await,
        StatusCode::ACCEPTED
    );
    let (_, data) = next_frame(&mut stream, &mut buffer).await;
    let called: Value = serde_json::from_str(&data).unwrap();
    assert_eq!(called["result"]["content"][0]["text"], "sse");
}

#[tokio::test]
async fn foreign_owner_session_is_uniform_404() {
    let rig = rig();
    let (_stream, _buffer, endpoint) = open(&rig, "good-a").await;
    let init = initialize_body("2024-11-05");
    let foreign = post(&rig, &endpoint, "good-b", &init).await;
    assert_eq!(foreign, StatusCode::NOT_FOUND);
    let unknown = post(
        &rig,
        "/mcp/sse/messages?session_id=00000000000000000000000000000000",
        "good-a",
        &init,
    )
    .await;
    assert_eq!(
        unknown,
        StatusCode::NOT_FOUND,
        "an unknown id answers like a foreign one"
    );
    let missing = post(&rig, "/mcp/sse/messages", "good-a", &init).await;
    assert_eq!(missing, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn messages_when_holder_is_gone_are_404() {
    let rig = rig();
    let (stream, _buffer, endpoint) = open(&rig, "good-a").await;
    drop(stream);
    let mut status = StatusCode::ACCEPTED;
    for _ in 0..50 {
        status = post(&rig, &endpoint, "good-a", &initialize_body("2024-11-05")).await;
        if status == StatusCode::NOT_FOUND {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn sse_rejects_2026_07_28() {
    let rig = rig();
    let reply = send(
        &rig,
        request(
            "GET",
            "/mcp/sse",
            Some("good-a"),
            &[("mcp-protocol-version", "2026-07-28")],
            None,
        ),
    )
    .await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    let (_stream, _buffer, endpoint) = open(&rig, "good-a").await;
    let message = send(
        &rig,
        request(
            "POST",
            &endpoint,
            Some("good-a"),
            &[("mcp-protocol-version", "2026-07-28")],
            Some(&initialize_body("2024-11-05")),
        ),
    )
    .await;
    assert_eq!(message.status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn host_and_origin_are_validated_and_endpoint_url_is_same_origin() {
    let rig = rig();
    let mut rebinding = request("GET", "/mcp/sse", Some("good-a"), &[], None);
    rebinding
        .headers_mut()
        .insert("host", "evil.example".parse().unwrap());
    let reply = send(&rig, rebinding).await;
    assert_eq!(reply.status, StatusCode::FORBIDDEN);
    let cross_site = send(
        &rig,
        request(
            "GET",
            "/mcp/sse",
            Some("good-a"),
            &[("origin", "https://evil.example")],
            None,
        ),
    )
    .await;
    assert_eq!(cross_site.status, StatusCode::FORBIDDEN);
    let (_stream, _buffer, endpoint) = open(&rig, "good-a").await;
    assert!(
        endpoint.starts_with('/') && !endpoint.starts_with("//") && !endpoint.contains("://"),
        "the endpoint is a path on the serving origin: {endpoint}"
    );
}

#[tokio::test]
async fn unauthenticated_sse_is_401() {
    let rig = rig();
    let reply = send(&rig, request("GET", "/mcp/sse", None, &[], None)).await;
    assert_eq!(reply.status, StatusCode::UNAUTHORIZED);
    assert!(reply.headers.get("www-authenticate").is_some());
}

#[tokio::test]
async fn legacy_sessions_are_capped_per_owner() {
    let rig = rig();
    let mut held = Vec::new();
    for _ in 0..100 {
        held.push(open(&rig, "good-a").await);
    }
    let refused = send(&rig, request("GET", "/mcp/sse", Some("good-a"), &[], None)).await;
    assert_eq!(refused.status, StatusCode::TOO_MANY_REQUESTS);
    let other = open(&rig, "good-b").await;
    drop(other);
    drop(held);
}

mod across_instances {
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::Arc;

    use litellm_api_http::mcp::legacy::LegacySessions;
    use litellm_domain::ids::InstanceId;
    use litellm_domain::mcp::session::{OwnerFp, SessionId};
    use litellm_infra_mcp::{
        ClientResponseSink, InstanceChannel, InstanceRevoker, RedisLegacyRelay, spawn_listener,
    };
    use litellm_infra_redis::{KeySpace, RedisMcpEvents, RedisMcpSessions};
    use litellm_ports::mcp::{
        InstanceMsg, LegacySender, McpEventBus, McpSessionStore, SessionRevoker,
    };
    use litellm_test_suite::redis::TestRedis;
    use serde_json::Value;
    use tower::layer::util::Identity;

    use super::super::{Rig, config, rig_with};
    use super::*;
    use crate::infra_redis::limiter::connect;
    use crate::infra_redis::mcp::{TAG_KEY, cfg};

    struct Sink(Arc<LegacySessions>);

    impl ClientResponseSink for Sink {
        fn deliver(
            &self,
            _sid: SessionId,
            _rpc_id: String,
            _body: Value,
        ) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
            Box::pin(async {})
        }

        fn deliver_legacy(
            &self,
            sid: SessionId,
            sender: LegacySender,
            body: Value,
        ) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
            Box::pin(async move {
                self.0.deliver_forwarded(sid.as_str(), &sender, body).await;
            })
        }

        fn revoke_legacy(&self, sid: SessionId) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
            Box::pin(async move { self.0.revoke(sid.as_str()) })
        }
    }

    struct Nodes {
        a: Rig,
        b: Rig,
        a_instance: InstanceId,
        sessions: Arc<RedisMcpSessions>,
        events: Arc<RedisMcpEvents>,
        _redis: TestRedis,
    }

    async fn two_nodes(case: &str) -> Nodes {
        let redis = TestRedis::new(case).unwrap();
        let client = connect(&redis).await;
        let keys = KeySpace::new(redis.prefix());
        let sessions = Arc::new(RedisMcpSessions::new(client.clone(), keys.clone(), cfg()));
        let events = Arc::new(RedisMcpEvents::new(client, keys, cfg(), TAG_KEY));
        let mut nodes = Vec::new();
        let mut instances = Vec::new();
        for _ in 0..2 {
            let instance = InstanceId::new(ulid::Ulid::new());
            instances.push(instance);
            let legacy = Arc::new(LegacySessions::default());
            let relay = Arc::new(RedisLegacyRelay::new(
                sessions.clone(),
                events.clone(),
                instance,
                Duration::from_secs(60),
            ));
            let listener = spawn_listener(
                InstanceChannel::new(instance),
                events.clone(),
                Arc::new(Sink(legacy.clone())),
                Duration::from_millis(200),
            )
            .await
            .unwrap();
            std::mem::forget(listener);
            let mut config = config();
            config.legacy = legacy;
            config.relay = Some(relay);
            nodes.push(rig_with(config, Identity::new()));
        }
        let b = nodes.pop().unwrap();
        let a = nodes.pop().unwrap();
        Nodes {
            a,
            b,
            a_instance: instances[0],
            sessions,
            events,
            _redis: redis,
        }
    }

    #[tokio::test]
    async fn messages_on_other_instance_are_handed_to_the_holder() {
        let Nodes { a, b, .. } = two_nodes("http_mcp_legacy_handoff").await;
        let (mut stream, mut buffer, endpoint) = open(&a, "good-a").await;
        // The message lands on the other instance; the answer arrives on the holder's stream.
        assert_eq!(
            post(&b, &endpoint, "good-a", &initialize_body("2024-11-05")).await,
            StatusCode::ACCEPTED
        );
        let (event, data) = next_frame(&mut stream, &mut buffer).await;
        assert_eq!(event, "message");
        let init: Value = serde_json::from_str(&data).unwrap();
        assert_eq!(init["result"]["protocolVersion"], "2024-11-05");
        post(
            &b,
            &endpoint,
            "good-a",
            &json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        )
        .await;
        assert_eq!(
            post(
                &b,
                &endpoint,
                "good-a",
                &rpc_body(2, "tools/list", json!({}))
            )
            .await,
            StatusCode::ACCEPTED
        );
        let (_, data) = next_frame(&mut stream, &mut buffer).await;
        let listed: Value = serde_json::from_str(&data).unwrap();
        assert_eq!(listed["result"]["tools"][0]["name"], "echo");
    }

    #[tokio::test]
    async fn handed_off_message_of_another_owner_is_404_and_reaches_nothing() {
        let Nodes { a, b, .. } = two_nodes("http_mcp_legacy_handoff_foreign").await;
        let (_stream, _buffer, endpoint) = open(&a, "good-a").await;
        assert_eq!(
            post(&b, &endpoint, "good-b", &initialize_body("2024-11-05")).await,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            post(
                &b,
                "/mcp/sse/messages?session_id=ffffffffffffffffffffffffffffffff",
                "good-a",
                &initialize_body("2024-11-05")
            )
            .await,
            StatusCode::NOT_FOUND
        );
    }

    #[tokio::test]
    async fn handed_off_messages_are_404_once_the_holder_is_gone() {
        let Nodes { a, b, .. } = two_nodes("http_mcp_legacy_holder_gone").await;
        let (stream, _buffer, endpoint) = open(&a, "good-a").await;
        drop(stream);
        let mut status = StatusCode::ACCEPTED;
        for _ in 0..50 {
            status = post(&b, &endpoint, "good-a", &initialize_body("2024-11-05")).await;
            if status == StatusCode::NOT_FOUND {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    fn session_of(endpoint: &str) -> SessionId {
        let id = endpoint.split("session_id=").nth(1).expect("a session id");
        SessionId::new(id).expect("a valid session id")
    }

    /// The stream of a revoked session ends: nothing more is written and the body closes.
    async fn stream_ends(stream: &mut Body) -> bool {
        tokio::time::timeout(Duration::from_secs(10), async {
            while let Some(frame) = stream.frame().await {
                if frame.is_err() {
                    return true;
                }
            }
            true
        })
        .await
        .unwrap_or(false)
    }

    #[tokio::test]
    async fn forward_after_a_permission_change_is_refused() {
        let nodes = two_nodes("http_mcp_legacy_generation_forward").await;
        let (_stream, _buffer, endpoint) = open(&nodes.a, "good-a").await;
        // The receiving instance now resolves the caller at a newer permission generation.
        nodes
            .b
            .flows
            .generation
            .store(2, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(
            post(
                &nodes.b,
                &endpoint,
                "good-a",
                &initialize_body("2024-11-05")
            )
            .await,
            StatusCode::NOT_FOUND
        );
    }

    #[tokio::test]
    async fn holder_refuses_a_forward_whose_sender_is_not_the_stream_owner_and_ends_the_session() {
        let nodes = two_nodes("http_mcp_legacy_holder_checks_sender").await;
        let (mut stream, _buffer, endpoint) = open(&nodes.a, "good-a").await;
        let sid = session_of(&endpoint);
        let owner = OwnerFp::parse(&"ab".repeat(32)).unwrap();
        // A forward that bypasses the receiving side's checks: another owner, same session.
        nodes
            .events
            .publish_instance(
                &nodes.a_instance,
                &InstanceMsg::LegacyMessage {
                    sid,
                    sender: LegacySender {
                        owner,
                        principal_ref: "someone-else".to_owned(),
                        generation: 1,
                    },
                    body: rpc_body(1, "tools/list", json!({})),
                },
            )
            .await
            .unwrap();
        assert!(stream_ends(&mut stream).await, "the stale session is ended");
        assert_eq!(
            post(
                &nodes.a,
                &endpoint,
                "good-a",
                &initialize_body("2024-11-05")
            )
            .await,
            StatusCode::NOT_FOUND
        );
    }

    #[tokio::test]
    async fn holder_refuses_a_forward_resolved_at_another_permission_generation() {
        let nodes = two_nodes("http_mcp_legacy_holder_checks_generation").await;
        let (mut stream, _buffer, endpoint) = open(&nodes.a, "good-a").await;
        let sid = session_of(&endpoint);
        let record = nodes.sessions.load(&sid).await.unwrap().unwrap();
        // Owner and principal are the stream's own; only the generation differs. The receiving
        // side's record check is bypassed, so the holder's own comparison is what refuses.
        nodes
            .events
            .publish_instance(
                &nodes.a_instance,
                &InstanceMsg::LegacyMessage {
                    sid,
                    sender: LegacySender {
                        owner: record.owner_fp.clone(),
                        principal_ref: record.principal_ref.clone(),
                        generation: record.config_generation + 1,
                    },
                    body: rpc_body(1, "tools/list", json!({})),
                },
            )
            .await
            .unwrap();
        assert!(stream_ends(&mut stream).await, "the stale session is ended");
    }

    #[tokio::test]
    async fn message_after_terminate_is_refused_locally_and_remotely() {
        let nodes = two_nodes("http_mcp_legacy_terminated").await;
        let (_stream, _buffer, endpoint) = open(&nodes.a, "good-a").await;
        let sid = session_of(&endpoint);
        assert_eq!(
            post(
                &nodes.a,
                &endpoint,
                "good-a",
                &initialize_body("2024-11-05")
            )
            .await,
            StatusCode::ACCEPTED
        );
        nodes.sessions.terminate(&sid).await.unwrap();
        // The holder still has the stream open, but the store record is the fact.
        assert_eq!(
            post(
                &nodes.a,
                &endpoint,
                "good-a",
                &initialize_body("2024-11-05")
            )
            .await,
            StatusCode::NOT_FOUND,
            "local path"
        );
        assert_eq!(
            post(
                &nodes.b,
                &endpoint,
                "good-a",
                &initialize_body("2024-11-05")
            )
            .await,
            StatusCode::NOT_FOUND,
            "remote path"
        );
    }

    #[tokio::test]
    async fn holder_cancels_the_session_on_revoke() {
        let nodes = two_nodes("http_mcp_legacy_revoke").await;
        let (mut stream, _buffer, endpoint) = open(&nodes.a, "good-a").await;
        let sid = session_of(&endpoint);
        InstanceRevoker::new(nodes.sessions.clone(), nodes.events.clone())
            .revoke(&sid)
            .await;
        assert!(stream_ends(&mut stream).await, "the stream is closed");
        // The holder forgot the session: a message to it is refused, not handed to a dead service.
        assert_eq!(
            post(
                &nodes.a,
                &endpoint,
                "good-a",
                &initialize_body("2024-11-05")
            )
            .await,
            StatusCode::NOT_FOUND
        );
    }
}

#[tokio::test]
async fn a_legacy_sse_session_gets_an_elicitation_relayed_to_its_client() {
    let rig = rig();
    let (mut stream, mut buffer, endpoint) = open(&rig, "good-a").await;
    let mut initialize = initialize_body("2024-11-05");
    initialize["params"]["capabilities"] = json!({"elicitation": {}});
    assert_eq!(
        post(&rig, &endpoint, "good-a", &initialize).await,
        StatusCode::ACCEPTED
    );
    next_frame(&mut stream, &mut buffer).await;
    assert_eq!(
        post(
            &rig,
            &endpoint,
            "good-a",
            &json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )
        .await,
        StatusCode::ACCEPTED
    );
    // The tool asks its client for input; the session of the request is the stream's own id, which
    // a legacy request carries in the endpoint url and not in a header.
    assert_eq!(
        post(
            &rig,
            &endpoint,
            "good-a",
            &rpc_body(3, "tools/call", json!({"name": "ask", "arguments": {}}))
        )
        .await,
        StatusCode::ACCEPTED
    );
    let (_, data) = next_frame(&mut stream, &mut buffer).await;
    let asked: Value = serde_json::from_str(&data).unwrap();
    assert_eq!(asked["method"], "elicitation/create", "{asked}");
    assert_eq!(
        post(
            &rig,
            &endpoint,
            "good-a",
            &json!({
                "jsonrpc": "2.0",
                "id": asked["id"],
                "result": {"action": "accept", "content": {}},
            })
        )
        .await,
        StatusCode::ACCEPTED
    );
    let (_, data) = next_frame(&mut stream, &mut buffer).await;
    let called: Value = serde_json::from_str(&data).unwrap();
    assert_eq!(called["id"], 3);
    assert_eq!(called["result"]["content"][0]["text"], "accept", "{called}");
}

#[tokio::test]
async fn a_legacy_clients_own_session_header_does_not_choose_the_session_of_its_calls() {
    let rig = rig();
    let (mut stream, mut buffer, endpoint) = open(&rig, "good-a").await;
    let mut initialize = initialize_body("2024-11-05");
    initialize["params"]["capabilities"] = json!({"elicitation": {}});
    assert_eq!(
        post(&rig, &endpoint, "good-a", &initialize).await,
        StatusCode::ACCEPTED
    );
    next_frame(&mut stream, &mut buffer).await;
    assert_eq!(
        post(
            &rig,
            &endpoint,
            "good-a",
            &json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )
        .await,
        StatusCode::ACCEPTED
    );
    // A client that names another session in a header is still the session of its own stream: the
    // tool finds a client only under the stream's id, and its own header finds none.
    let call = request(
        "POST",
        &endpoint,
        Some("good-a"),
        &[("mcp-session-id", "somebody-elses-session")],
        Some(&rpc_body(
            3,
            "tools/call",
            json!({"name": "ask", "arguments": {}}),
        )),
    );
    let reply = send(&rig, call).await;
    assert_eq!(reply.status, StatusCode::ACCEPTED);
    let (_, data) = next_frame(&mut stream, &mut buffer).await;
    let asked: Value = serde_json::from_str(&data).unwrap();
    assert_eq!(
        asked["method"], "elicitation/create",
        "the request was asked of its own stream: {asked}"
    );
}

#[tokio::test]
async fn trailing_slash_sse_routes_open_a_stream_and_accept_messages() {
    let rig = rig();
    let response = rig
        .router
        .clone()
        .oneshot(request("GET", "/mcp/sse/", Some("good-a"), &[], None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    let mut stream = response.into_body();
    let mut buffer = String::new();
    let (event, endpoint) = next_frame(&mut stream, &mut buffer).await;
    assert_eq!(event, "endpoint");
    let slashed = endpoint.replacen("/mcp/sse/messages?", "/mcp/sse/messages/?", 1);
    assert_ne!(slashed, endpoint, "{endpoint}");
    assert_eq!(
        post(&rig, &slashed, "good-a", &initialize_body("2024-11-05")).await,
        StatusCode::ACCEPTED
    );
    let (event, data) = next_frame(&mut stream, &mut buffer).await;
    assert_eq!(event, "message");
    let init: Value = serde_json::from_str(&data).unwrap();
    assert_eq!(init["result"]["protocolVersion"], "2024-11-05");
    // The slashed forms refuse like the plain ones: no credential, and another owner's session.
    let anonymous = send(&rig, request("GET", "/mcp/sse/", None, &[], None)).await;
    assert_eq!(anonymous.status, StatusCode::UNAUTHORIZED);
    assert_eq!(
        post(&rig, &slashed, "good-b", &initialize_body("2024-11-05")).await,
        StatusCode::NOT_FOUND
    );
    let unauthenticated = send(
        &rig,
        request(
            "POST",
            &slashed,
            None,
            &[],
            Some(&initialize_body("2024-11-05")),
        ),
    )
    .await;
    assert_eq!(unauthenticated.status, StatusCode::UNAUTHORIZED);
}
