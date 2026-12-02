use std::net::{IpAddr, Ipv4Addr};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use futures_util::StreamExt;
use ipnet::IpNet;
use litellm_domain::ids::AgentId;
use litellm_domain::platform::agent::headers::{AgentCfg, CallerFacts, outbound};
use litellm_infra_a2a::{A2aLimits, HttpA2aClient};
use litellm_infra_http::{HttpClients, HttpConfig, Lookup, NameResolver};
use litellm_ports::a2a::{
    A2aClient, A2aError, AgentBackend, DEFAULT_AGENT_TIMEOUT, RpcCall, SseEvent,
};
use litellm_ports::platform::NetworkScope;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use litellm_test_suite::recording_server::{RecordingServer, Reply};

const SECRET: &str = "agent-secret-token-4f9c";

fn loopback() -> Vec<IpNet> {
    vec!["127.0.0.0/8".parse().unwrap()]
}

fn client_with(limits: A2aLimits) -> HttpA2aClient {
    let clients = HttpClients::new(HttpConfig::default()).unwrap();
    HttpA2aClient::new(Arc::new(clients), loopback(), limits)
}

fn client() -> HttpA2aClient {
    client_with(A2aLimits::default())
}

fn backend(url: &str, network: NetworkScope) -> AgentBackend {
    AgentBackend {
        url: Url::parse(url).unwrap(),
        network,
        headers: vec![(
            "authorization".to_owned(),
            SecretValue::new(format!("Bearer {SECRET}")),
        )],
        timeout: Duration::from_secs(5),
        binding: "agent-1".to_owned(),
    }
}

fn local(server: &RecordingServer) -> AgentBackend {
    backend(&server.base_url(), NetworkScope::PrivateAllowed)
}

fn call(method: &str) -> RpcCall {
    RpcCall {
        id: json!(7),
        method: method.to_owned(),
        params: json!({"message": {"role": "user"}}),
    }
}

fn card() -> Value {
    json!({"name": "agent", "url": "http://localhost:1/"})
}

fn rpc_ok() -> Reply {
    Reply::json(
        200,
        &json!({"jsonrpc": "2.0", "id": 7, "result": {"kind": "message"}}),
    )
}

#[tokio::test]
async fn card_url_to_a_metadata_address_or_private_range_is_refused() {
    let client = client();
    for (url, network) in [
        ("http://169.254.169.254/", NetworkScope::PrivateAllowed),
        ("http://169.254.169.254/", NetworkScope::PublicOnly),
        ("http://10.0.0.5/", NetworkScope::PublicOnly),
        ("http://127.0.0.1:9/", NetworkScope::PublicOnly),
        (
            "http://metadata.google.internal/",
            NetworkScope::PrivateAllowed,
        ),
    ] {
        let result = client.fetch_card(&backend(url, network)).await;
        assert_eq!(result, Err(A2aError::Refused), "{url}");
    }
}

#[tokio::test]
async fn redirect_to_an_internal_host_is_not_followed() {
    let internal = RecordingServer::start().await.unwrap();
    let origin = RecordingServer::start().await.unwrap();
    origin.queue(
        Reply::json(302, &json!({}))
            .with_header("location", &format!("{}/steal", internal.base_url())),
    );
    let client = client();
    let result = client.fetch_card(&local(&origin)).await;
    assert_eq!(result, Err(A2aError::Status { status: 302 }));
    let endpoint = Url::parse(&origin.base_url()).unwrap();
    let result = client
        .send(&local(&origin), &endpoint, &call("message/send"))
        .await;
    assert_eq!(result, Err(A2aError::Status { status: 302 }));
    assert!(internal.requests().is_empty());
}

struct Rebinding {
    internal: Arc<AtomicBool>,
}

impl NameResolver for Rebinding {
    fn lookup(&self, _host: &str) -> Lookup {
        let ip = if self.internal.load(Ordering::SeqCst) {
            IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254))
        } else {
            IpAddr::V4(Ipv4Addr::LOCALHOST)
        };
        Box::pin(async move { Ok(vec![ip]) })
    }
}

#[tokio::test]
async fn dns_rebinding_between_card_fetch_and_call_is_refused() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &card()));
    server.queue(rpc_ok());
    let port = Url::parse(&server.base_url()).unwrap().port().unwrap();
    let internal = Arc::new(AtomicBool::new(false));
    let clients = HttpClients::with_resolver(
        HttpConfig::default(),
        Arc::new(Rebinding {
            internal: Arc::clone(&internal),
        }),
    )
    .unwrap();
    let client = HttpA2aClient::new(Arc::new(clients), loopback(), A2aLimits::default());
    let agent = backend(
        &format!("http://agent.test:{port}/"),
        NetworkScope::PrivateAllowed,
    );
    assert!(client.fetch_card(&agent).await.is_ok());
    internal.store(true, Ordering::SeqCst);
    let result = client.send(&agent, &agent.url, &call("message/send")).await;
    assert_eq!(result, Err(A2aError::Refused));
    assert_eq!(server.requests().len(), 1);
}

#[tokio::test]
async fn an_endpoint_outside_the_registered_origin_is_refused_before_any_connection() {
    let server = RecordingServer::start().await.unwrap();
    let other = RecordingServer::start().await.unwrap();
    let client = client();
    let endpoint = Url::parse(&format!("{}/rpc", other.base_url())).unwrap();
    let agent = local(&server);
    for result in [
        client
            .send(&agent, &endpoint, &call("message/send"))
            .await
            .map(|_| ()),
        client
            .forward(
                &agent,
                &endpoint,
                &call("tasks/get"),
                Duration::from_secs(5),
            )
            .await
            .map(|_| ()),
        client
            .stream(&agent, &endpoint, &call("message/stream"))
            .await
            .map(|_| ()),
    ] {
        assert_eq!(result, Err(A2aError::Refused));
    }
    assert!(other.requests().is_empty());
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn oversized_card_response_is_refused() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(200, &json!({"name": "x".repeat(500)})));
    let client = client_with(A2aLimits {
        card_bytes: 128,
        ..A2aLimits::default()
    });
    let result = client.fetch_card(&local(&server)).await;
    assert_eq!(result, Err(A2aError::TooLarge));
    assert_eq!(server.requests().len(), 1);
}

#[tokio::test]
async fn oversized_rpc_response_is_refused() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(
        200,
        &json!({"jsonrpc": "2.0", "id": 7, "result": "x".repeat(500)}),
    ));
    let client = client_with(A2aLimits {
        response_bytes: 128,
        ..A2aLimits::default()
    });
    let agent = local(&server);
    let result = client.send(&agent, &agent.url, &call("message/send")).await;
    assert_eq!(result, Err(A2aError::TooLarge));
}

#[tokio::test]
async fn sse_event_over_the_cap_ends_the_stream_with_an_error_event() {
    let server = RecordingServer::start().await.unwrap();
    let big = "y".repeat(200);
    server.queue(Reply::sse(&["small", &big, "after"]));
    let client = client_with(A2aLimits {
        sse_event_bytes: 64,
        ..A2aLimits::default()
    });
    let agent = local(&server);
    let items: Vec<_> = client
        .stream(&agent, &agent.url, &call("message/stream"))
        .await
        .unwrap()
        .collect()
        .await;
    assert_eq!(
        items,
        vec![
            Ok(SseEvent {
                event: None,
                data: "small".to_owned()
            }),
            Err(A2aError::TooLarge),
        ]
    );
}

#[tokio::test]
async fn sse_events_arrive_in_order_with_their_names_and_split_chunks() {
    let server = RecordingServer::start().await.unwrap();
    let body = "event: status\r\ndata: one\r\ndata: two\r\n\r\n: keepalive\n\ndata: three\n\nevent: dangling\n";
    server.queue(Reply::bytes("text/event-stream", body.as_bytes()));
    let client = client();
    let agent = local(&server);
    let items: Vec<_> = client
        .stream(&agent, &agent.url, &call("message/stream"))
        .await
        .unwrap()
        .collect()
        .await;
    assert_eq!(
        items,
        vec![
            Ok(SseEvent {
                event: Some("status".to_owned()),
                data: "one\ntwo".to_owned()
            }),
            Ok(SseEvent {
                event: None,
                data: "three".to_owned()
            }),
        ]
    );
    let sent = server.requests();
    assert_eq!(sent[0].header("accept"), Some("text/event-stream"));
    assert_eq!(sent[0].json()["method"], "message/stream");
}

#[tokio::test]
async fn stream_with_a_non_success_status_fails_before_any_event() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(500, &json!({})));
    let client = client();
    let agent = local(&server);
    let result = client
        .stream(&agent, &agent.url, &call("message/stream"))
        .await;
    assert_eq!(result.err(), Some(A2aError::Status { status: 500 }));
}

#[tokio::test]
async fn foundry_card_path_is_tried_after_the_standard_paths() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(404, &json!({})));
    server.queue(Reply::json(404, &json!({})));
    server.queue(Reply::json(200, &card()));
    let client = client();
    let agent = backend(
        &format!("{}/a2a/x/", server.base_url()),
        NetworkScope::PrivateAllowed,
    );
    assert_eq!(client.fetch_card(&agent).await, Ok(card()));
    let paths: Vec<_> = server.requests().into_iter().map(|r| r.path).collect();
    assert_eq!(
        paths,
        vec![
            "/a2a/x/.well-known/agent-card.json",
            "/a2a/x/.well-known/agent.json",
            "/a2a/x/agentCard/v1.0",
        ]
    );
}

#[tokio::test]
async fn card_fetch_reports_the_first_status_that_is_not_not_found() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(404, &json!({})));
    server.queue(Reply::json(503, &json!({})));
    server.queue(Reply::json(404, &json!({})));
    let client = client();
    assert_eq!(
        client.fetch_card(&local(&server)).await,
        Err(A2aError::Status { status: 503 })
    );
    let other = RecordingServer::start().await.unwrap();
    other.queue(Reply::json(404, &json!({})));
    assert_eq!(
        client.fetch_card(&local(&other)).await,
        Err(A2aError::Status { status: 404 })
    );
    let bad = RecordingServer::start().await.unwrap();
    bad.queue(Reply::bytes("application/json", b"[1,2]"));
    bad.queue(Reply::bytes("application/json", b"not json"));
    bad.queue(Reply::bytes("application/json", b"{}"));
    assert_eq!(client.fetch_card(&local(&bad)).await, Ok(json!({})));
}

#[tokio::test]
async fn default_timeout_is_6000s_and_per_agent_override_applies() {
    assert_eq!(DEFAULT_AGENT_TIMEOUT, Duration::from_secs(6000));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let _hold = tokio::spawn(async move {
        let mut open = Vec::new();
        while let Ok((socket, _)) = listener.accept().await {
            open.push(socket);
        }
    });
    let client = client();
    let mut agent = backend(
        &format!("http://127.0.0.1:{port}/"),
        NetworkScope::PrivateAllowed,
    );
    agent.timeout = Duration::from_millis(300);
    let started = std::time::Instant::now();
    let result = client.send(&agent, &agent.url, &call("message/send")).await;
    assert_eq!(result, Err(A2aError::Timeout));
    assert!(started.elapsed() < Duration::from_secs(5));
    let forwarded = client
        .forward(
            &agent,
            &agent.url,
            &call("tasks/get"),
            Duration::from_millis(200),
        )
        .await;
    assert_eq!(forwarded, Err(A2aError::Timeout));
}

#[tokio::test]
async fn forward_uses_its_own_timeout_not_the_agents() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let _hold = tokio::spawn(async move {
        let mut open = Vec::new();
        while let Ok((socket, _)) = listener.accept().await {
            open.push(socket);
        }
    });
    let client = client();
    let agent = backend(
        &format!("http://127.0.0.1:{port}/"),
        NetworkScope::PrivateAllowed,
    );
    let started = std::time::Instant::now();
    let result = client
        .forward(
            &agent,
            &agent.url,
            &call("tasks/get"),
            Duration::from_millis(300),
        )
        .await;
    assert_eq!(result, Err(A2aError::Timeout));
    assert!(started.elapsed() < Duration::from_secs(4));
}

#[tokio::test]
async fn outbound_requests_never_carry_the_callers_authorization_or_cookies() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(rpc_ok());
    let agent_cfg = AgentCfg {
        id: AgentId::new(Ulid::from_parts(1_793_491_200_000, 1)),
        name: "agent".to_owned(),
        static_headers: vec![("Authorization".to_owned(), format!("Bearer {SECRET}"))],
        passthrough_headers: vec!["x-tenant".to_owned()],
    };
    let client_headers = vec![
        (
            "Authorization".to_owned(),
            "Bearer caller-key-sk-123".to_owned(),
        ),
        ("Cookie".to_owned(), "session=caller-cookie".to_owned()),
        ("x-tenant".to_owned(), "acme".to_owned()),
    ];
    let headers = outbound(&agent_cfg, &client_headers, &CallerFacts::default());
    let mut agent = local(&server);
    agent.headers = headers
        .into_iter()
        .map(|(name, value)| (name, SecretValue::new(value)))
        .collect();
    let client = client();
    client
        .send(&agent, &agent.url, &call("message/send"))
        .await
        .unwrap();
    let sent = &server.requests()[0];
    assert_eq!(
        sent.header("authorization"),
        Some(format!("Bearer {SECRET}").as_str())
    );
    assert_eq!(sent.header("cookie"), None);
    assert_eq!(sent.header("x-tenant"), Some("acme"));
    let everything = format!("{:?}", sent.headers);
    assert!(!everything.contains("caller-key-sk-123"));
    assert!(!everything.contains("caller-cookie"));
}

#[tokio::test]
async fn a_jsonrpc_error_object_is_an_answer_and_a_non_rpc_body_is_malformed() {
    let server = RecordingServer::start().await.unwrap();
    let error = json!({"jsonrpc": "2.0", "id": 7, "error": {"code": -32001, "message": "no task"}});
    server.queue(Reply::json(200, &error));
    server.queue(Reply::json(200, &json!({"hello": "world"})));
    server.queue(Reply::bytes("application/json", b"nope"));
    let client = client();
    let agent = local(&server);
    assert_eq!(
        client.send(&agent, &agent.url, &call("tasks/get")).await,
        Ok(error)
    );
    for _ in 0..2 {
        assert_eq!(
            client.send(&agent, &agent.url, &call("tasks/get")).await,
            Err(A2aError::Malformed)
        );
    }
    let body = server.requests()[0].json();
    assert_eq!(body["jsonrpc"], "2.0");
    assert_eq!(body["id"], 7);
    assert_eq!(body["method"], "tasks/get");
    assert_eq!(body["params"], json!({"message": {"role": "user"}}));
}

#[tokio::test]
async fn token_and_static_header_secrets_never_appear_in_errors() {
    let server = RecordingServer::start().await.unwrap();
    server.queue(Reply::json(500, &json!({"echo": SECRET})));
    let client = client();
    let agent = local(&server);
    let error = client
        .send(&agent, &agent.url, &call("message/send"))
        .await
        .unwrap_err();
    let shown = format!("{error} {error:?}");
    assert!(!shown.contains(SECRET));
    let refused = client
        .fetch_card(&backend(
            "http://169.254.169.254/",
            NetworkScope::PrivateAllowed,
        ))
        .await
        .unwrap_err();
    assert!(!format!("{refused} {refused:?}").contains("169.254"));
    assert!(!format!("{:?}", SecretValue::new(SECRET)).contains(SECRET));
}
