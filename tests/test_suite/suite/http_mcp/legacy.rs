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
