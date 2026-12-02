//! Streamable HTTP downstream (plan P7 Task 21): routes, checks, session modes.

use std::collections::BTreeSet;
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

use bytes::Bytes;
use http::{Request, Response, StatusCode};
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Full};
use litellm_api_http::mcp::{Capability, ProtocolPolicy};
use serde_json::{Value, json};
use tower::{Layer, Service};

use super::{
    ALLOWED_ORIGIN, config, initialize_body, open_session, request, rig, rig_with, rpc_body, send,
};

fn list_body(id: i64) -> Value {
    rpc_body(id, "tools/list", json!({}))
}

fn tool_names(result: &Value) -> Vec<String> {
    result["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn initialize_list_call_roundtrip_stateful_and_stateless() {
    let rig = rig();
    let sid = open_session(&rig, "/mcp", "good-a").await;
    let headers = [
        ("mcp-session-id", sid.as_str()),
        ("mcp-protocol-version", "2025-06-18"),
    ];
    let listed = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &headers,
            Some(&list_body(2)),
        ),
    )
    .await;
    assert_eq!(listed.status, StatusCode::OK);
    assert_eq!(tool_names(listed.result()), ["echo", "scope", "fail-setup"]);
    let called = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &headers,
            Some(&rpc_body(
                3,
                "tools/call",
                json!({"name": "echo", "arguments": {"text": "hi"}}),
            )),
        ),
    )
    .await;
    assert_eq!(called.result()["content"][0]["text"], "hi");
    assert_eq!(called.result()["isError"], false);

    // The same calls without a session take the stateless path.
    let listed = send(
        &rig,
        request("POST", "/mcp", Some("good-a"), &[], Some(&list_body(4))),
    )
    .await;
    assert_eq!(listed.status, StatusCode::OK, "{:?}", listed.messages);
    assert_eq!(tool_names(listed.result()), ["echo", "scope", "fail-setup"]);
    let called = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &[],
            Some(&rpc_body(
                5,
                "tools/call",
                json!({"name": "echo", "arguments": {"text": "again"}}),
            )),
        ),
    )
    .await;
    assert_eq!(called.result()["content"][0]["text"], "again");
}

#[tokio::test]
async fn list_cursor_reaches_the_use_case() {
    let rig = rig();
    let reply = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &[],
            Some(&rpc_body(2, "tools/list", json!({"cursor": "page-2"}))),
        ),
    )
    .await;
    assert_eq!(tool_names(reply.result()), ["second"]);
}

#[tokio::test]
async fn all_downstream_routes_answer() {
    let rig = rig();
    for path in [
        "/mcp",
        "/mcp/",
        "/mcp/alpha",
        "/mcp/alpha/mcp",
        "/alpha/mcp",
        "/toolset/kit/mcp",
        "/mcp/proxy",
    ] {
        let reply = send(
            &rig,
            request("POST", path, Some("good-a"), &[], Some(&list_body(1))),
        )
        .await;
        assert_eq!(reply.status, StatusCode::OK, "POST {path}");
        assert!(
            !reply.result().is_null(),
            "POST {path}: {:?}",
            reply.messages
        );
        let get = send(&rig, request("GET", path, Some("good-a"), &[], None)).await;
        assert_ne!(get.status, StatusCode::NOT_FOUND, "GET {path}");
        let delete = send(&rig, request("DELETE", path, Some("good-a"), &[], None)).await;
        assert_ne!(delete.status, StatusCode::NOT_FOUND, "DELETE {path}");
    }
    let enabled = send(
        &rig,
        request("GET", "/mcp/enabled", Some("good-a"), &[], None),
    )
    .await;
    assert_eq!(enabled.status, StatusCode::OK);
    assert_eq!(enabled.messages[0], json!({"enabled": true}));
}

#[tokio::test]
async fn toolset_route_wins_over_server_route() {
    let rig = rig();
    let call = rpc_body(1, "tools/call", json!({"name": "scope", "arguments": {}}));
    let toolset = send(
        &rig,
        request("POST", "/toolset/kit/mcp", Some("good-a"), &[], Some(&call)),
    )
    .await;
    assert_eq!(toolset.result()["content"][0]["text"], "toolset:kit");
    let server = send(
        &rig,
        request("POST", "/kit/mcp", Some("good-a"), &[], Some(&call)),
    )
    .await;
    assert_eq!(server.result()["content"][0]["text"], "server:kit");
    let nested = send(
        &rig,
        request("POST", "/mcp/kit/mcp", Some("good-a"), &[], Some(&call)),
    )
    .await;
    assert_eq!(nested.result()["content"][0]["text"], "server:kit");
    let proxy = send(
        &rig,
        request("POST", "/mcp/proxy", Some("good-a"), &[], Some(&call)),
    )
    .await;
    assert_eq!(proxy.result()["content"][0]["text"], "proxy");
}

#[tokio::test]
async fn unknown_scope_is_404_without_saying_why() {
    let rig = rig();
    let reply = send(
        &rig,
        request(
            "POST",
            "/missing/mcp",
            Some("good-a"),
            &[],
            Some(&list_body(1)),
        ),
    )
    .await;
    assert_eq!(reply.status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn forged_toolset_header_never_reaches_authorization_or_the_service() {
    let rig = rig();
    let reply = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &[
                ("x-mcp-toolset-id", "stolen"),
                ("x-mcp-toolset", "stolen"),
                ("x-mcp-servers", "alpha"),
            ],
            Some(&list_body(1)),
        ),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    let seen = rig.flows.seen.headers.lock().unwrap();
    let headers = seen.last().unwrap();
    assert!(headers.get("x-mcp-toolset-id").is_none());
    assert!(headers.get("x-mcp-toolset").is_none());
    assert!(headers.get("x-mcp-servers").is_some(), "narrowing is kept");
}

#[tokio::test]
async fn host_and_origin_are_validated() {
    let rig = rig();
    let body = list_body(1);
    let mut rebinding = request("POST", "/mcp", Some("good-a"), &[], Some(&body));
    rebinding
        .headers_mut()
        .insert("host", "evil.example".parse().unwrap());
    assert_eq!(send(&rig, rebinding).await.status, StatusCode::FORBIDDEN);
    let cross_site = request(
        "POST",
        "/mcp",
        Some("good-a"),
        &[("origin", "https://evil.example")],
        Some(&body),
    );
    assert_eq!(send(&rig, cross_site).await.status, StatusCode::FORBIDDEN);
    let allowed = request(
        "POST",
        "/mcp",
        Some("good-a"),
        &[("origin", ALLOWED_ORIGIN)],
        Some(&body),
    );
    assert_eq!(send(&rig, allowed).await.status, StatusCode::OK);
    let no_origin = request("POST", "/mcp", Some("good-a"), &[], Some(&body));
    assert_eq!(send(&rig, no_origin).await.status, StatusCode::OK);
    let mut empty = config();
    empty.host_origin.allowed_hosts.clear();
    let closed = rig_with(empty, tower::layer::util::Identity::new());
    let refused = send(
        &closed,
        request("POST", "/mcp", Some("good-a"), &[], Some(&body)),
    )
    .await;
    assert_eq!(
        refused.status,
        StatusCode::FORBIDDEN,
        "an empty allowlist admits nothing"
    );
}

#[tokio::test]
async fn unsupported_protocol_version_is_400() {
    let rig = rig();
    let reply = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &[("mcp-protocol-version", "1999-01-01")],
            Some(&list_body(1)),
        ),
    )
    .await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    let mut narrow = config();
    narrow.protocol = ProtocolPolicy {
        versions: BTreeSet::from(["2025-11-25".to_owned()]),
        ..ProtocolPolicy::default()
    };
    let narrow = rig_with(narrow, tower::layer::util::Identity::new());
    let reply = send(
        &narrow,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &[("mcp-protocol-version", "2024-11-05")],
            Some(&list_body(1)),
        ),
    )
    .await;
    assert_eq!(
        reply.status,
        StatusCode::BAD_REQUEST,
        "a known version that is switched off"
    );
}

#[tokio::test]
async fn disabled_capability_is_32601_and_absent_from_initialize() {
    let mut cfg = config();
    cfg.protocol.disabled_capabilities = BTreeSet::from([Capability::Prompts]);
    let rig = rig_with(cfg, tower::layer::util::Identity::new());
    let init = send(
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
    let capabilities = &init.result()["capabilities"];
    assert!(capabilities.get("prompts").is_none(), "{capabilities}");
    assert!(capabilities.get("tools").is_some());
    let sid = init
        .headers
        .get("mcp-session-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &[
                ("mcp-session-id", &sid),
                ("mcp-protocol-version", "2025-06-18"),
            ],
            Some(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"})),
        ),
    )
    .await;
    let prompts = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &[
                ("mcp-session-id", &sid),
                ("mcp-protocol-version", "2025-06-18"),
            ],
            Some(&rpc_body(2, "prompts/list", json!({}))),
        ),
    )
    .await;
    assert_eq!(prompts.error_code(), Some(-32601));
}

#[tokio::test]
async fn client_supplied_session_id_is_ignored() {
    let rig = rig();
    let reply = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &[("mcp-session-id", "attacker-chosen")],
            Some(&initialize_body("2025-06-18")),
        ),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{:?}", reply.messages);
    let sid = reply
        .headers
        .get("mcp-session-id")
        .unwrap()
        .to_str()
        .unwrap();
    assert_ne!(sid, "attacker-chosen");
}

#[tokio::test]
async fn oversized_message_is_rejected_with_413() {
    let rig = rig();
    let big = json!({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "echo", "arguments": {"text": "x".repeat(32 * 1024)}},
    });
    let reply = send(
        &rig,
        request("POST", "/mcp", Some("good-a"), &[], Some(&big)),
    )
    .await;
    assert_eq!(reply.status, StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn unauthenticated_request_gets_401_with_resource_metadata_challenge() {
    let rig = rig();
    let none = send(
        &rig,
        request("POST", "/mcp", None, &[], Some(&list_body(1))),
    )
    .await;
    assert_eq!(none.status, StatusCode::UNAUTHORIZED);
    assert_eq!(
        none.headers["www-authenticate"],
        "Bearer resource_metadata=\"https://gateway.test/.well-known/oauth-protected-resource/mcp\""
    );
    let bad = send(
        &rig,
        request("POST", "/kit/mcp", Some("bad"), &[], Some(&list_body(1))),
    )
    .await;
    assert_eq!(bad.status, StatusCode::UNAUTHORIZED);
    assert_eq!(
        bad.headers["www-authenticate"],
        "Bearer resource_metadata=\"https://gateway.test/.well-known/oauth-protected-resource/kit/mcp\""
    );
    assert_eq!(
        rig.flows
            .seen
            .calls
            .load(std::sync::atomic::Ordering::SeqCst),
        0
    );
}

#[tokio::test]
async fn session_mode_selection_matches_legacy_rules() {
    let rig = rig();
    // No session and not an initialize: served without a session.
    let stateless = send(
        &rig,
        request("POST", "/mcp", Some("good-a"), &[], Some(&list_body(1))),
    )
    .await;
    assert_eq!(stateless.status, StatusCode::OK);
    assert!(stateless.headers.get("mcp-session-id").is_none());
    // A session id selects the stateful path, where an unknown id is 404.
    let unknown = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &[("mcp-session-id", "no-such-session")],
            Some(&list_body(2)),
        ),
    )
    .await;
    assert_eq!(unknown.status, StatusCode::NOT_FOUND);
    // An initialize opens a session.
    let init = send(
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
    assert!(init.headers.get("mcp-session-id").is_some());
    // A 2026-07-28 request is served without a session.
    let modern = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &[("mcp-protocol-version", "2026-07-28")],
            Some(&list_body(3)),
        ),
    )
    .await;
    assert!(
        modern.headers.get("mcp-session-id").is_none(),
        "{:?}",
        modern.messages
    );
}

/// A layer standing for a session store that is down: every stateful request is answered 503.
#[derive(Clone)]
struct StoreDown;

#[derive(Clone)]
struct StoreDownService;

impl<S> Layer<S> for StoreDown {
    type Service = StoreDownService;

    fn layer(&self, _inner: S) -> StoreDownService {
        StoreDownService
    }
}

impl Service<Request<Full<Bytes>>> for StoreDownService {
    type Response = Response<BoxBody<Bytes, Infallible>>;
    type Error = Infallible;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Infallible>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Infallible>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _request: Request<Full<Bytes>>) -> Self::Future {
        Box::pin(async {
            let mut response = Response::new(Full::new(Bytes::from_static(b"down")).boxed());
            *response.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
            Ok(response)
        })
    }
}

#[tokio::test]
async fn stateless_calls_survive_a_session_store_outage() {
    let rig = rig_with(config(), StoreDown);
    let init = send(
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
    assert_eq!(init.status, StatusCode::SERVICE_UNAVAILABLE);
    let listed = send(
        &rig,
        request("POST", "/mcp", Some("good-a"), &[], Some(&list_body(2))),
    )
    .await;
    assert_eq!(listed.status, StatusCode::OK);
    assert_eq!(tool_names(listed.result()), ["echo", "scope", "fail-setup"]);
}

#[tokio::test]
async fn resume_with_an_invalid_continuation_is_32602_and_never_reaches_the_pipeline() {
    let rig = rig();
    let call = |state: &str| {
        let mut body = rpc_body(
            1,
            "tools/call",
            json!({"name": "echo", "arguments": {"text": "x"}}),
        );
        body["params"]["requestState"] = json!(state);
        body
    };
    let bad = send(
        &rig,
        request("POST", "/mcp", Some("good-a"), &[], Some(&call("forged"))),
    )
    .await;
    assert_eq!(bad.error_code(), Some(-32602), "{:?}", bad.messages);
    assert_eq!(
        rig.flows
            .seen
            .calls
            .load(std::sync::atomic::Ordering::SeqCst),
        0
    );
    let good = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &[],
            Some(&call("sealed-by-this-gateway")),
        ),
    )
    .await;
    assert_eq!(
        good.result()["content"][0]["text"],
        "x",
        "{:?}",
        good.messages
    );
}

#[tokio::test]
async fn cancel_propagates_and_releases_permit() {
    let rig = rig();
    let sid = open_session(&rig, "/mcp", "good-a").await;
    let headers = [
        ("mcp-session-id", sid.as_str()),
        ("mcp-protocol-version", "2025-06-18"),
    ];
    let hold = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some("good-a"),
            &headers,
            Some(&rpc_body(9, "tools/call", json!({"name": "hold"}))),
        ),
    );
    let cancel = async {
        let started = std::time::Instant::now();
        while rig.flows.held.load(std::sync::atomic::Ordering::SeqCst) == 0 {
            assert!(
                started.elapsed() < std::time::Duration::from_secs(5),
                "the call never started"
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        let notice = json!({
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {"requestId": 9, "reason": "user"},
        });
        let reply = send(
            &rig,
            request("POST", "/mcp", Some("good-a"), &headers, Some(&notice)),
        )
        .await;
        assert_eq!(reply.status, StatusCode::ACCEPTED);
        let started = std::time::Instant::now();
        while rig
            .flows
            .cancelled
            .load(std::sync::atomic::Ordering::SeqCst)
            == 0
        {
            assert!(
                started.elapsed() < std::time::Duration::from_secs(5),
                "the cancel never reached the call"
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    };
    let (_answered, ()) = tokio::join!(
        async {
            tokio::time::timeout(std::time::Duration::from_secs(10), hold)
                .await
                .ok()
        },
        cancel
    );
    // The call ended by cancellation and the slot it held is free again.
    assert_eq!(
        rig.flows
            .cancelled
            .load(std::sync::atomic::Ordering::SeqCst),
        1
    );
    assert_eq!(rig.flows.held.load(std::sync::atomic::Ordering::SeqCst), 0);
}

async fn call_with_debug_header(token: &str, debug: Option<&str>) -> super::StubFlowsMeta {
    let rig = rig();
    let sid = open_session(&rig, "/mcp", token).await;
    let mut headers = vec![
        ("mcp-session-id", sid.as_str()),
        ("mcp-protocol-version", "2025-06-18"),
    ];
    if let Some(value) = debug {
        headers.push(("x-litellm-mcp-debug", value));
    }
    let reply = send(
        &rig,
        request(
            "POST",
            "/mcp",
            Some(token),
            &headers,
            Some(&rpc_body(
                3,
                "tools/call",
                json!({
                    "name": "echo",
                    "arguments": {"text": "hi"},
                    "_meta": {"traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"},
                }),
            )),
        ),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.result()["content"][0]["text"], "hi");
    let meta = rig
        .flows
        .seen
        .metas
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .last()
        .cloned()
        .flatten();
    super::StubFlowsMeta {
        debug: meta.as_ref().is_some_and(|m| m.debug),
        traced: meta.as_ref().is_some_and(|m| m.trace.is_some()),
        body: reply.messages,
    }
}

#[tokio::test]
async fn debug_header_is_honoured_only_with_admin_read() {
    let admin = call_with_debug_header("good-admin-1", Some("true")).await;
    assert!(admin.debug);
    // The client's trace context reaches the pipeline either way.
    assert!(admin.traced);
    let plain = call_with_debug_header("good-a", Some("true")).await;
    assert!(!plain.debug);
    assert!(plain.traced);
    let unasked = call_with_debug_header("good-admin-2", None).await;
    assert!(!unasked.debug);
    let off = call_with_debug_header("good-admin-3", Some("false")).await;
    assert!(!off.debug);
}

#[tokio::test]
async fn debug_header_without_permission_is_ignored_not_an_error_leak() {
    let without = call_with_debug_header("good-a", Some("true")).await;
    let without_header = call_with_debug_header("good-b", None).await;
    // Same answer with and without the header: nothing says the header was seen.
    assert_eq!(
        without.body.iter().find_map(|m| m.get("result")),
        without_header.body.iter().find_map(|m| m.get("result"))
    );
    assert!(!without.debug && !without_header.debug);
}

mod session_features {
    //! `resources/subscribe`, `logging/setLevel` and a pushed update through the real handler, the
    //! real rmcp services and the real streamable HTTP routes. The use case behind the three is a
    //! recording `SessionFlows`: what is under test is that the handler advertises the
    //! capabilities only when the flows are wired, hands them the session, the route and the
    //! client of the request, and that a notification sent through that client reaches the
    //! client's stream.

    use std::sync::{Arc, Mutex, PoisonError};
    use std::time::Duration;

    use futures_util::future::BoxFuture;
    use http_body_util::BodyExt;
    use litellm_app::mcp::features::{
        DownstreamPeer, ListenCtx, RESOURCE_UPDATED, SessionCtx, SessionFeatureError, SessionFlows,
    };
    use serde_json::{Value, json};
    use tokio_util::sync::CancellationToken;
    use tower::ServiceExt;
    use tower::layer::util::Identity;

    use super::*;

    #[derive(Default)]
    struct Recording {
        subscribed: Mutex<Vec<(String, String)>>,
        levels: Mutex<Vec<String>>,
        peer: Mutex<Option<Arc<dyn DownstreamPeer>>>,
    }

    impl std::fmt::Debug for Recording {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("Recording").finish_non_exhaustive()
        }
    }

    fn held<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
        mutex.lock().unwrap_or_else(PoisonError::into_inner)
    }

    impl SessionFlows for Recording {
        fn subscribe<'a>(
            &'a self,
            session: SessionCtx,
            uri: &'a str,
        ) -> BoxFuture<'a, Result<(), SessionFeatureError>> {
            Box::pin(async move {
                held(&self.subscribed).push((session.sid.as_str().to_owned(), uri.to_owned()));
                *held(&self.peer) = Some(session.peer);
                Ok(())
            })
        }

        fn unsubscribe<'a>(
            &'a self,
            _session: SessionCtx,
            _uri: &'a str,
        ) -> BoxFuture<'a, Result<(), SessionFeatureError>> {
            Box::pin(async { Ok(()) })
        }

        fn set_level<'a>(
            &'a self,
            _session: SessionCtx,
            level: &'a str,
        ) -> BoxFuture<'a, Result<(), SessionFeatureError>> {
            Box::pin(async move {
                held(&self.levels).push(level.to_owned());
                Ok(())
            })
        }

        fn listen<'a>(
            &'a self,
            _session: ListenCtx,
            _uris: Vec<String>,
            cancel: CancellationToken,
        ) -> BoxFuture<'a, Result<(), SessionFeatureError>> {
            Box::pin(async move {
                cancel.cancelled().await;
                Ok(())
            })
        }
    }

    fn rig_with_sessions(flows: &Arc<Recording>) -> super::super::Rig {
        let mut config = config();
        config.sessions = Some(flows.clone());
        rig_with(config, Identity::new())
    }

    async fn initialized(rig: &super::super::Rig) -> (String, Value) {
        let reply = send(
            rig,
            request(
                "POST",
                "/mcp",
                Some("good-a"),
                &[],
                Some(&initialize_body("2025-06-18")),
            ),
        )
        .await;
        let sid = reply
            .headers
            .get("mcp-session-id")
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let capabilities = reply.result()["capabilities"].clone();
        let acknowledged = send(
            rig,
            request(
                "POST",
                "/mcp",
                Some("good-a"),
                &[
                    ("mcp-session-id", &sid),
                    ("mcp-protocol-version", "2025-06-18"),
                ],
                Some(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"})),
            ),
        )
        .await;
        assert_eq!(acknowledged.status, StatusCode::ACCEPTED);
        (sid, capabilities)
    }

    #[tokio::test]
    async fn the_methods_exist_and_are_advertised_only_when_the_flows_are_wired() {
        let rig = rig();
        let (sid, capabilities) = initialized(&rig).await;
        assert!(capabilities.get("logging").is_none());
        assert!(capabilities["resources"].get("subscribe").is_none());
        let headers = [
            ("mcp-session-id", sid.as_str()),
            ("mcp-protocol-version", "2025-06-18"),
        ];
        for (id, method, params) in [
            (2, "resources/subscribe", json!({"uri": "file:///a"})),
            (3, "logging/setLevel", json!({"level": "warning"})),
        ] {
            let reply = send(
                &rig,
                request(
                    "POST",
                    "/mcp",
                    Some("good-a"),
                    &headers,
                    Some(&rpc_body(id, method, params)),
                ),
            )
            .await;
            assert_eq!(reply.error_code(), Some(-32601), "{method}");
        }
    }

    #[tokio::test]
    async fn subscribe_set_level_and_a_pushed_update_reach_the_use_case_and_the_clients_stream() {
        let flows = Arc::new(Recording::default());
        let rig = rig_with_sessions(&flows);
        let (sid, capabilities) = initialized(&rig).await;
        assert_eq!(capabilities["resources"]["subscribe"], true);
        assert!(capabilities.get("logging").is_some());
        let headers = [
            ("mcp-session-id", sid.as_str()),
            ("mcp-protocol-version", "2025-06-18"),
        ];
        // The client's stream is open before anything is pushed.
        let stream = rig
            .router
            .clone()
            .oneshot(request("GET", "/mcp", Some("good-a"), &headers, None))
            .await
            .unwrap();
        assert_eq!(stream.status(), StatusCode::OK);
        let mut body = stream.into_body();

        let subscribed = send(
            &rig,
            request(
                "POST",
                "/mcp",
                Some("good-a"),
                &headers,
                Some(&rpc_body(
                    2,
                    "resources/subscribe",
                    json!({"uri": "file:///a"}),
                )),
            ),
        )
        .await;
        assert_eq!(
            subscribed.status,
            StatusCode::OK,
            "{:?}",
            subscribed.messages
        );
        assert_eq!(subscribed.error_code(), None);
        let level = send(
            &rig,
            request(
                "POST",
                "/mcp",
                Some("good-a"),
                &headers,
                Some(&rpc_body(
                    3,
                    "logging/setLevel",
                    json!({"level": "warning"}),
                )),
            ),
        )
        .await;
        assert_eq!(level.error_code(), None, "{:?}", level.messages);
        assert_eq!(
            *held(&flows.subscribed),
            vec![(sid.clone(), "file:///a".to_owned())]
        );
        assert_eq!(*held(&flows.levels), vec!["warning".to_owned()]);

        // An update pushed through the client the handler gave the use case arrives on the stream.
        let peer = held(&flows.peer)
            .clone()
            .expect("the subscribe carried the client");
        peer.notify(RESOURCE_UPDATED, json!({"uri": "file:///a"}))
            .await
            .unwrap();
        let mut seen = String::new();
        let arrived = tokio::time::timeout(Duration::from_secs(5), async {
            while let Some(frame) = body.frame().await {
                if let Some(data) = frame.unwrap().data_ref() {
                    seen.push_str(&String::from_utf8_lossy(data));
                    if seen.contains("notifications/resources/updated") {
                        return true;
                    }
                }
            }
            false
        })
        .await
        .unwrap_or(false);
        assert!(arrived, "{seen}");
        assert!(seen.contains("file:///a"));
    }

    #[tokio::test]
    async fn an_invalid_log_level_is_refused_before_the_use_case() {
        let flows = Arc::new(Recording::default());
        let rig = rig_with_sessions(&flows);
        let (sid, _) = initialized(&rig).await;
        let headers = [
            ("mcp-session-id", sid.as_str()),
            ("mcp-protocol-version", "2025-06-18"),
        ];
        let reply = send(
            &rig,
            request(
                "POST",
                "/mcp",
                Some("good-a"),
                &headers,
                Some(&rpc_body(2, "logging/setLevel", json!({"level": "loud"}))),
            ),
        )
        .await;
        assert!(reply.error_code().is_some());
        assert!(held(&flows.levels).is_empty());
    }
    fn wide_filter() -> rmcp::model::SubscriptionFilter {
        let mut filter = rmcp::model::SubscriptionFilter::default();
        filter.tools_list_changed = Some(true);
        filter.prompts_list_changed = Some(true);
        filter.resources_list_changed = Some(true);
        filter.resource_subscriptions = Some(vec!["file:///a".to_owned()]);
        filter
    }

    fn without(capabilities: &[Capability]) -> ProtocolPolicy {
        ProtocolPolicy {
            disabled_capabilities: capabilities.iter().copied().collect(),
            ..ProtocolPolicy::default()
        }
    }

    #[test]
    fn listen_filter_drops_every_class_whose_capability_is_off() {
        use litellm_api_http::mcp::handler::subscription_filter;
        let requested = wide_filter();
        // Everything enabled: nothing is dropped.
        assert_eq!(
            subscription_filter(&ProtocolPolicy::default(), &requested),
            requested
        );
        let filtered = subscription_filter(&without(&[Capability::Resources]), &requested);
        assert_eq!(filtered.tools_list_changed, Some(true));
        assert_eq!(filtered.prompts_list_changed, Some(true));
        assert_eq!(filtered.resources_list_changed, None);
        assert_eq!(filtered.resource_subscriptions, None);
        let filtered = subscription_filter(
            &without(&[Capability::Tools, Capability::Prompts]),
            &requested,
        );
        assert_eq!(filtered.tools_list_changed, None);
        assert_eq!(filtered.prompts_list_changed, None);
        assert_eq!(filtered.resources_list_changed, Some(true));
        assert_eq!(
            filtered.resource_subscriptions,
            Some(vec!["file:///a".to_owned()])
        );
    }

    #[test]
    fn a_listen_naming_resources_is_refused_without_the_resources_capability() {
        use litellm_api_http::mcp::handler::check_listen;
        let requested = wide_filter();
        assert!(check_listen(&without(&[Capability::Resources]), &requested).is_err());
        assert!(check_listen(&ProtocolPolicy::default(), &requested).is_ok());
        // Naming no resource needs no resources capability: the list classes are filtered instead.
        let mut only_tools = rmcp::model::SubscriptionFilter::default();
        only_tools.tools_list_changed = Some(true);
        assert!(check_listen(&without(&[Capability::Resources]), &only_tools).is_ok());
    }
}

#[tokio::test]
async fn the_mcp_mcp_mount_is_scoped_to_the_server_named_mcp_and_needs_authentication() {
    let rig = rig();
    let call = rpc_body(1, "tools/call", json!({"name": "scope", "arguments": {}}));
    let served = send(
        &rig,
        request("POST", "/mcp/mcp", Some("good-a"), &[], Some(&call)),
    )
    .await;
    assert_eq!(served.status, StatusCode::OK, "{:?}", served.messages);
    assert_eq!(
        served.result()["content"][0]["text"],
        "server:mcp",
        "/mcp/mcp is the nested server route with the server name `mcp`, not the aggregate"
    );
    let anonymous = send(&rig, request("POST", "/mcp/mcp", None, &[], Some(&call))).await;
    assert_eq!(anonymous.status, StatusCode::UNAUTHORIZED);
    let unknown = send(
        &rig,
        request("POST", "/mcp/missing/mcp", Some("good-a"), &[], Some(&call)),
    )
    .await;
    assert_eq!(unknown.status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn the_toolset_route_refuses_every_method_before_the_service_runs_a_tool() {
    let rig = rig();
    for method in ["GET", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"] {
        let anonymous = send(&rig, request(method, "/toolset/kit/mcp", None, &[], None)).await;
        assert_eq!(anonymous.status, StatusCode::UNAUTHORIZED, "{method}");
        let challenge = anonymous.headers["www-authenticate"].to_str().unwrap();
        assert!(
            challenge.contains("/.well-known/oauth-protected-resource/toolset/kit/mcp"),
            "{method}: the challenge names the toolset resource: {challenge}"
        );
        let cross_site = send(
            &rig,
            request(
                method,
                "/toolset/kit/mcp",
                Some("good-a"),
                &[("origin", "https://evil.example")],
                None,
            ),
        )
        .await;
        assert_eq!(cross_site.status, StatusCode::FORBIDDEN, "{method}");
        let served = send(
            &rig,
            request(method, "/toolset/kit/mcp", Some("good-a"), &[], None),
        )
        .await;
        assert!(
            served.status != StatusCode::NOT_FOUND
                && served.status != StatusCode::UNAUTHORIZED
                && !served.status.is_server_error(),
            "{method}: {}",
            served.status
        );
    }
    assert_eq!(
        rig.flows
            .seen
            .calls
            .load(std::sync::atomic::Ordering::SeqCst),
        0,
        "no tool ran"
    );
}
