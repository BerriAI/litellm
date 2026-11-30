//! `/mcp-rest/tools/*` (plan P7 Task 22).

use std::sync::atomic::Ordering;

use http::StatusCode;
use serde_json::json;

use super::{request, rig, send};

#[tokio::test]
async fn tools_list_and_call_use_the_same_use_cases() {
    let rig = rig();
    let listed = send(
        &rig,
        request("GET", "/mcp-rest/tools/list", Some("good-a"), &[], None),
    )
    .await;
    assert_eq!(listed.status, StatusCode::OK);
    assert_eq!(listed.messages[0]["tools"][0]["name"], "echo");
    assert_eq!(listed.messages[0]["nextCursor"], "page-2");
    let next = send(
        &rig,
        request(
            "GET",
            "/mcp-rest/tools/list?cursor=page-2",
            Some("good-a"),
            &[],
            None,
        ),
    )
    .await;
    assert_eq!(next.messages[0]["tools"][0]["name"], "second");

    let called = send(
        &rig,
        request(
            "POST",
            "/mcp-rest/tools/call",
            Some("good-a"),
            &[],
            Some(&json!({"name": "echo", "arguments": {"text": "rest"}})),
        ),
    )
    .await;
    assert_eq!(called.status, StatusCode::OK);
    assert_eq!(called.messages[0]["content"][0]["text"], "rest");
    assert_eq!(rig.flows.seen.calls.load(Ordering::SeqCst), 1);
    assert_eq!(rig.flows.seen.sources.lock().unwrap().as_slice(), ["Rest"]);
}

#[tokio::test]
async fn rest_errors_map_to_the_documented_statuses() {
    let rig = rig();
    let call = |name: &'static str| {
        request(
            "POST",
            "/mcp-rest/tools/call",
            Some("good-a"),
            &[],
            Some(&json!({"name": name})),
        )
    };
    let setup = send(&rig, call("fail-setup")).await;
    assert_eq!(setup.status, StatusCode::PRECONDITION_FAILED);
    assert_eq!(setup.messages[0]["error"]["code"], "setup_required");
    let auth = send(&rig, call("fail-auth")).await;
    assert_eq!(auth.status, StatusCode::UNAUTHORIZED);
    assert_eq!(auth.messages[0]["error"]["code"], "authorization_required");
    let unknown = send(&rig, call("fail-unknown")).await;
    assert_eq!(unknown.status, StatusCode::NOT_FOUND);
    let malformed = send(
        &rig,
        request(
            "POST",
            "/mcp-rest/tools/call",
            Some("good-a"),
            &[],
            Some(&json!({"arguments": {}})),
        ),
    )
    .await;
    assert_eq!(malformed.status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn rest_requires_authentication_and_the_same_checks() {
    let rig = rig();
    let anonymous = send(
        &rig,
        request("GET", "/mcp-rest/tools/list", None, &[], None),
    )
    .await;
    assert_eq!(anonymous.status, StatusCode::UNAUTHORIZED);
    let cross_site = send(
        &rig,
        request(
            "POST",
            "/mcp-rest/tools/call",
            Some("good-a"),
            &[("origin", "https://evil.example")],
            Some(&json!({"name": "echo"})),
        ),
    )
    .await;
    assert_eq!(cross_site.status, StatusCode::FORBIDDEN);
    assert_eq!(rig.flows.seen.calls.load(Ordering::SeqCst), 0);
}
