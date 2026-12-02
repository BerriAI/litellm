use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use bytes::Bytes;
use futures_util::{StreamExt, stream};
use ipnet::IpNet;
use litellm_domain::ids::OrgId;
use litellm_domain::mcp::auth::UpstreamAuth;
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, ProtocolVersion, UpstreamTransport,
    Visibility,
};
use litellm_domain::mcp::session::UpstreamRef;
use litellm_infra_http::{Egress, HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_mcp::connector::credential_fingerprint;
use litellm_infra_mcp::{
    BackendCredential, BackendLimits, ConnectorConfig, GatewayHttpBackend, McpUpstreamConnector,
};
use litellm_ports::mcp::{
    CallContext, CallerScope, ConnectError, CredentialSource, OutboundHeaders, ResolvedCredential,
    UpstreamClient, UpstreamConnector,
};
use litellm_test_suite::http_fixture::StaticResolver;
use litellm_test_suite::live;
use litellm_test_suite::mcp_fixture::{FakeMcpConfig, FakeMcpUpstream, ServedRouter};
use litellm_util::secret::SecretValue;
use rmcp::model::ClientJsonRpcMessage;
use rmcp::transport::streamable_http_client::StreamableHttpClient;
use tokio_util::sync::CancellationToken;
use url::Url;

const SECRET: &str = "Bearer very-secret-token-4711";

pub(crate) fn loopback() -> UrlPolicy {
    let net: IpNet = "127.0.0.0/8".parse().unwrap();
    UrlPolicy::with_allowed(vec![net])
}

fn limits() -> BackendLimits {
    BackendLimits {
        max_response_bytes: 1 << 20,
        max_sse_event_bytes: 64 << 10,
        request_timeout: Duration::from_secs(3),
        connect_timeout: Duration::from_secs(2),
    }
}

pub(crate) fn config(global: UrlPolicy) -> ConnectorConfig {
    ConnectorConfig {
        global_policy: global,
        org_policy: UrlPolicy::public_only(),
        limits: limits(),
        max_pooled: 64,
        idle_ttl: Duration::from_secs(60),
    }
}

pub(crate) fn connector(global: UrlPolicy) -> McpUpstreamConnector {
    McpUpstreamConnector::new(
        HttpClients::new(HttpConfig::default()).unwrap(),
        config(global),
    )
}

pub(crate) fn def(url: &str, transport: UpstreamTransport, protocol: ProtocolPin) -> McpServerDef {
    McpServerDef {
        owner_org: None,
        name: "fake".to_owned(),
        alias: None,
        short_prefix: None,
        transport,
        url: Some(Url::parse(url).unwrap()),
        protocol,
        stdio_spec: None,
        openapi_spec: None,
        auth: UpstreamAuth::None,
        static_headers: BTreeMap::new(),
        forward_headers: Vec::new(),
        visibility: Visibility::AllKeys,
        network_exposure: NetworkExposure::Public,
        approval_status: ApprovalStatus::Active,
    }
}

pub(crate) fn pinned() -> ProtocolPin {
    ProtocolPin::Fixed(ProtocolVersion::V2025_11_25)
}

pub(crate) fn bearer(token: &str, kind: CredentialSource) -> ResolvedCredential {
    ResolvedCredential {
        headers: OutboundHeaders::new(BTreeMap::from([(
            "authorization".to_owned(),
            SecretValue::new(format!("Bearer {token}")),
        )])),
        kind,
        signer: None,
    }
}

pub(crate) fn anonymous() -> ResolvedCredential {
    ResolvedCredential {
        headers: OutboundHeaders::default(),
        kind: CredentialSource::None,
        signer: None,
    }
}

pub(crate) fn ctx() -> CallContext {
    CallContext {
        request_id: "r1".to_owned(),
        principal_ref: None,
        deadline: Duration::from_secs(5),
        cancel: CancellationToken::new(),
        caller: CallerScope::default(),
        server_requests: None,
    }
}

async fn text_of_call(client: &Arc<dyn UpstreamClient>, tool: &str, text: &str) -> String {
    let cancel = CancellationToken::new();
    let value = client
        .call_tool(
            tool,
            Some(serde_json::json!({ "text": text })),
            None,
            &cancel,
        )
        .await
        .unwrap();
    value["content"][0]["text"].as_str().unwrap().to_owned()
}

fn upstream_ref(session: &str, cred: &ResolvedCredential) -> UpstreamRef {
    UpstreamRef {
        upstream_session_id: session.to_owned(),
        credential_fp: credential_fingerprint(cred),
        config_version: 1,
    }
}

pub(crate) async fn counting_router() -> (
    ServedRouter,
    Arc<AtomicUsize>,
    Arc<std::sync::Mutex<Vec<String>>>,
) {
    let hits = Arc::new(AtomicUsize::new(0));
    let auths = Arc::new(std::sync::Mutex::new(Vec::new()));
    let (h, a) = (Arc::clone(&hits), Arc::clone(&auths));
    let handler = move |headers: HeaderMap| {
        let (h, a) = (Arc::clone(&h), Arc::clone(&a));
        async move {
            h.fetch_add(1, Ordering::SeqCst);
            if let Some(v) = headers
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
            {
                a.lock().unwrap().push(v.to_owned());
            }
            StatusCode::OK
        }
    };
    let router = Router::new()
        .route("/steal", post(handler.clone()).get(handler.clone()))
        .route("/post", post(handler.clone()).get(handler));
    (ServedRouter::start(router).await.unwrap(), hits, auths)
}

fn is_sse(body: Body) -> axum::response::Response {
    ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
}

#[tokio::test]
async fn http_list_and_call_roundtrip_against_fake_upstream() {
    let fake = FakeMcpUpstream::start(FakeMcpConfig {
        required_authorization: Some(SECRET.to_owned()),
        stateful: true,
    })
    .await
    .unwrap();
    let cred = ResolvedCredential {
        headers: OutboundHeaders::new(BTreeMap::from([(
            "authorization".to_owned(),
            SecretValue::new(SECRET),
        )])),
        kind: CredentialSource::Platform,
        signer: None,
    };
    let connector = connector(loopback());
    let server = def(
        fake.url().unwrap().as_str(),
        UpstreamTransport::Http,
        pinned(),
    );
    let client = connector
        .connect(&server, &cred, None, &ctx())
        .await
        .unwrap();
    let cancel = CancellationToken::new();
    let page = client.list_tools(None, &cancel).await.unwrap();
    let names: Vec<_> = page.tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["echo", "whoami"]);
    assert_eq!(text_of_call(&client, "echo", "hello").await, "hello");
    assert!(client.session_id().is_some());
    assert_eq!(fake.initialize_count(), 1);
}

#[tokio::test]
async fn upstream_without_the_required_credential_is_auth_rejected() {
    let fake = FakeMcpUpstream::start(FakeMcpConfig {
        required_authorization: Some(SECRET.to_owned()),
        stateful: true,
    })
    .await
    .unwrap();
    let server = def(
        fake.url().unwrap().as_str(),
        UpstreamTransport::Http,
        pinned(),
    );
    let wrong = bearer("not-it", CredentialSource::Platform);
    let err = connector(loopback())
        .connect(&server, &wrong, None, &ctx())
        .await
        .err()
        .unwrap();
    assert_eq!(err, ConnectError::AuthRejected);
}

#[tokio::test]
async fn upstream_url_to_private_range_is_refused() {
    let fake = FakeMcpUpstream::start(FakeMcpConfig {
        stateful: true,
        ..Default::default()
    })
    .await
    .unwrap();
    let public_only = connector(UrlPolicy::public_only());
    for url in [
        fake.url().unwrap().to_string(),
        "http://169.254.169.254/mcp".to_owned(),
    ] {
        let server = def(&url, UpstreamTransport::Http, pinned());
        let err = public_only
            .connect(&server, &anonymous(), None, &ctx())
            .await
            .err()
            .unwrap();
        assert_eq!(err, ConnectError::Blocked, "{url}");
    }
    assert_eq!(fake.initialize_count(), 0);

    let mut org_server = def(
        fake.url().unwrap().as_str(),
        UpstreamTransport::Http,
        pinned(),
    );
    org_server.owner_org = Some(OrgId::new(ulid::Ulid::new()));
    let err = connector(loopback())
        .connect(&org_server, &anonymous(), None, &ctx())
        .await
        .err()
        .unwrap();
    assert_eq!(err, ConnectError::Blocked);
    assert_eq!(fake.initialize_count(), 0);
}

#[tokio::test]
async fn dns_rebinding_to_internal_ip_is_refused_at_connect() {
    let fake = FakeMcpUpstream::start(FakeMcpConfig {
        stateful: true,
        ..Default::default()
    })
    .await
    .unwrap();
    let port = fake.url().unwrap().port().unwrap();
    let resolver = StaticResolver::new(&[("mcp.example.test", &["127.0.0.1".parse().unwrap()])]);
    let clients = HttpClients::with_resolver(HttpConfig::default(), Arc::new(resolver)).unwrap();
    let connector = McpUpstreamConnector::new(clients, config(UrlPolicy::public_only()));
    let server = def(
        &format!("http://mcp.example.test:{port}/mcp"),
        UpstreamTransport::Http,
        pinned(),
    );
    let err = connector
        .connect(&server, &anonymous(), None, &ctx())
        .await
        .err()
        .unwrap();
    assert_eq!(err, ConnectError::Blocked);
    assert_eq!(fake.initialize_count(), 0);
}

#[tokio::test]
async fn credentialed_request_never_follows_redirect() {
    let (other, hits, auths) = counting_router().await;
    let target = other.url("/steal").unwrap().to_string();
    let upstream = ServedRouter::start(Router::new().route(
        "/mcp",
        post(move || {
            let target = target.clone();
            async move { (StatusCode::FOUND, [(header::LOCATION, target)]) }
        }),
    ))
    .await
    .unwrap();
    let server = def(
        upstream.url("/mcp").unwrap().as_str(),
        UpstreamTransport::Http,
        pinned(),
    );
    let cred = bearer("redirect-secret", CredentialSource::Platform);
    let result = connector(loopback())
        .connect(&server, &cred, None, &ctx())
        .await;
    assert!(result.is_err());
    assert_eq!(hits.load(Ordering::SeqCst), 0);
    assert!(auths.lock().unwrap().is_empty());
}

#[tokio::test]
async fn sse_endpoint_event_must_stay_on_origin() {
    let (other, hits, _) = counting_router().await;
    let foreign = other.url("/post").unwrap().to_string();
    let upstream = ServedRouter::start(Router::new().route(
        "/sse",
        get(move || {
            let event = format!("event: endpoint\ndata: {foreign}\n\n");
            async move {
                is_sse(Body::from_stream(
                    stream::once(async move { Ok::<_, Infallible>(Bytes::from(event)) })
                        .chain(stream::pending()),
                ))
            }
        }),
    ))
    .await
    .unwrap();
    let server = def(
        upstream.url("/sse").unwrap().as_str(),
        UpstreamTransport::Sse,
        pinned(),
    );
    let cred = bearer("sse-secret", CredentialSource::Platform);
    let err = connector(loopback())
        .connect(&server, &cred, None, &ctx())
        .await
        .err()
        .unwrap();
    assert_eq!(err, ConnectError::Blocked);
    assert_eq!(hits.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn oversized_sse_event_is_rejected() {
    let upstream = ServedRouter::start(Router::new().route(
        "/mcp",
        post(|| async {
            let giant = format!("data: {}\n\n", "a".repeat(256 << 10));
            is_sse(Body::from(giant))
        }),
    ))
    .await
    .unwrap();
    let server = def(
        upstream.url("/mcp").unwrap().as_str(),
        UpstreamTransport::Http,
        pinned(),
    );
    let err = connector(loopback())
        .connect(&server, &anonymous(), None, &ctx())
        .await
        .err()
        .unwrap();
    assert!(matches!(err, ConnectError::Protocol(_)), "{err:?}");
}

#[tokio::test]
async fn oversized_json_response_is_rejected_without_buffering_all() {
    const CHUNK: usize = 64 << 10;
    const CHUNKS: usize = 512;
    let sent = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&sent);
    let upstream = ServedRouter::start(Router::new().route(
        "/mcp",
        post(move || {
            let counter = Arc::clone(&counter);
            async move {
                let body = stream::unfold(0usize, move |i| {
                    let counter = Arc::clone(&counter);
                    async move {
                        if i >= CHUNKS {
                            return None;
                        }
                        counter.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(1)).await;
                        Some((Ok::<_, Infallible>(Bytes::from(vec![b'x'; CHUNK])), i + 1))
                    }
                });
                (
                    [(header::CONTENT_TYPE, "application/json")],
                    Body::from_stream(body),
                )
            }
        }),
    ))
    .await
    .unwrap();
    let server = def(
        upstream.url("/mcp").unwrap().as_str(),
        UpstreamTransport::Http,
        pinned(),
    );
    let err = connector(loopback())
        .connect(&server, &anonymous(), None, &ctx())
        .await
        .err()
        .unwrap();
    assert!(matches!(err, ConnectError::Protocol(_)), "{err:?}");
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        sent.load(Ordering::SeqCst) < CHUNKS / 4,
        "the whole body was produced: {}",
        sent.load(Ordering::SeqCst)
    );
}

#[tokio::test]
async fn upstream_session_id_is_not_reused_across_credential_fingerprints() {
    let fake = FakeMcpUpstream::start(FakeMcpConfig {
        stateful: true,
        ..Default::default()
    })
    .await
    .unwrap();
    let connector = connector(loopback());
    let server = def(
        fake.url().unwrap().as_str(),
        UpstreamTransport::Http,
        pinned(),
    );
    let cred_a = bearer(
        "A",
        CredentialSource::User(litellm_domain::ids::UserId::new(ulid::Ulid::new())),
    );
    let cred_b = bearer("B", CredentialSource::Platform);

    let a1 = connector
        .connect(&server, &cred_a, None, &ctx())
        .await
        .unwrap();
    let session_a = a1.session_id().unwrap();
    let reference = upstream_ref(&session_a, &cred_a);
    let a2 = connector
        .connect(&server, &cred_a, Some(&reference), &ctx())
        .await
        .unwrap();
    assert_eq!(a2.session_id(), Some(session_a.clone()));
    assert_eq!(fake.initialize_count(), 1, "a pooled client is reused");

    let b = connector
        .connect(&server, &cred_b, Some(&reference), &ctx())
        .await
        .unwrap();
    assert_eq!(
        fake.initialize_count(),
        2,
        "credential B opens its own session"
    );
    assert_ne!(b.session_id().unwrap(), session_a);
    assert_eq!(text_of_call(&b, "whoami", "").await, "Bearer B");
    assert_eq!(text_of_call(&a2, "whoami", "").await, "Bearer A");
    assert_eq!(fake.initialize_count(), 2);
}

#[tokio::test]
async fn pooled_client_is_not_served_for_a_changed_server_definition() {
    let fake = FakeMcpUpstream::start(FakeMcpConfig {
        stateful: true,
        ..Default::default()
    })
    .await
    .unwrap();
    let connector = connector(loopback());
    let mut server = def(
        fake.url().unwrap().as_str(),
        UpstreamTransport::Http,
        pinned(),
    );
    let cred = bearer("A", CredentialSource::Platform);
    let first = connector
        .connect(&server, &cred, None, &ctx())
        .await
        .unwrap();
    let reference = upstream_ref(&first.session_id().unwrap(), &cred);
    server
        .static_headers
        .insert("x-tenant".to_owned(), "b".to_owned());
    connector
        .connect(&server, &cred, Some(&reference), &ctx())
        .await
        .unwrap();
    assert_eq!(fake.initialize_count(), 2);
}

#[tokio::test]
async fn org_private_server_never_uses_platform_credentials() {
    let fake = FakeMcpUpstream::start(FakeMcpConfig {
        stateful: true,
        ..Default::default()
    })
    .await
    .unwrap();
    let org = OrgId::new(ulid::Ulid::new());
    let other = OrgId::new(ulid::Ulid::new());
    let mut server = def(
        fake.url().unwrap().as_str(),
        UpstreamTransport::Http,
        pinned(),
    );
    server.owner_org = Some(org);
    let connector = connector(loopback());
    for cred in [
        bearer("platform", CredentialSource::Platform),
        bearer("foreign", CredentialSource::Org(other)),
    ] {
        let err = connector
            .connect(&server, &cred, None, &ctx())
            .await
            .err()
            .unwrap();
        assert_eq!(err, ConnectError::AuthRejected);
    }
    assert!(fake.authorizations().is_empty());
    assert_eq!(fake.initialize_count(), 0);
}

fn credentialed_backend(
    configured: &Url,
    clients: HttpClients,
    policy: UrlPolicy,
) -> GatewayHttpBackend {
    let headers = OutboundHeaders::new(BTreeMap::from([(
        "authorization".to_owned(),
        SecretValue::new(SECRET),
    )]));
    GatewayHttpBackend::new(
        clients,
        configured,
        policy,
        Egress::Configured,
        BackendCredential {
            pool_key: Some("credential-1".to_owned()),
            headers: &headers,
            signer: None,
        },
        limits(),
    )
    .unwrap()
}

fn initialized_notification() -> ClientJsonRpcMessage {
    serde_json::from_value(serde_json::json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    }))
    .unwrap()
}

#[tokio::test]
async fn a_credentialed_backend_refuses_every_origin_but_its_configured_one() {
    let first = FakeMcpUpstream::start(FakeMcpConfig::default())
        .await
        .unwrap();
    let second = FakeMcpUpstream::start(FakeMcpConfig::default())
        .await
        .unwrap();
    let (p1, p2) = (
        first.url().unwrap().port().unwrap(),
        second.url().unwrap().port().unwrap(),
    );
    let backend = credentialed_backend(
        &first.url().unwrap(),
        HttpClients::new(HttpConfig::default()).unwrap(),
        loopback(),
    );
    let post = |uri: String| {
        let backend = backend.clone();
        async move {
            let uri: Arc<str> = Arc::from(uri.as_str());
            backend
                .post_message(
                    uri,
                    initialized_notification(),
                    None,
                    None,
                    Default::default(),
                )
                .await
        }
    };
    for foreign in [
        second.url().unwrap().to_string(),
        format!("http://127.0.0.1:{p1}@127.0.0.1:{p2}/mcp"),
        format!("http://localhost:{p1}/mcp"),
        format!("https://127.0.0.1:{p1}/mcp"),
        format!("http://127.0.0.1:{}/mcp", p1.wrapping_add(1)),
    ] {
        let err = post(foreign.clone()).await.err().unwrap();
        assert!(
            matches!(
                err,
                rmcp::transport::streamable_http_client::StreamableHttpError::Client(
                    litellm_infra_mcp::BackendError::Http(
                        litellm_infra_http::HttpError::OriginMismatch { .. }
                    )
                )
            ),
            "{foreign}: {err:?}"
        );
    }
    assert!(second.authorizations().is_empty());
    assert!(first.authorizations().is_empty());
    post(format!("http://127.0.0.1:{p1}/mcp")).await.unwrap();
    assert_eq!(first.authorizations(), [Some(SECRET.to_owned())]);
    assert!(second.authorizations().is_empty());
}

#[tokio::test]
async fn origin_comparison_ignores_case_and_default_port() {
    let resolver = StaticResolver::new(&[("example.test", &["10.0.0.5".parse().unwrap()])]);
    let clients = HttpClients::with_resolver(HttpConfig::default(), Arc::new(resolver)).unwrap();
    let backend = credentialed_backend(
        &Url::parse("https://example.test/mcp").unwrap(),
        clients,
        UrlPolicy::public_only(),
    );
    for same in ["https://EXAMPLE.test:443/x", "HTTPS://example.TEST/mcp?q=1"] {
        let uri: Arc<str> = Arc::from(same);
        let err = backend
            .post_message(
                uri,
                initialized_notification(),
                None,
                None,
                Default::default(),
            )
            .await
            .err()
            .unwrap();
        assert!(
            !matches!(
                err,
                rmcp::transport::streamable_http_client::StreamableHttpError::Client(
                    litellm_infra_mcp::BackendError::Http(
                        litellm_infra_http::HttpError::OriginMismatch { .. }
                    )
                )
            ),
            "{same}: {err:?}"
        );
    }
}

#[tokio::test]
async fn legacy_sse_post_never_reaches_a_foreign_origin_even_with_a_same_origin_looking_endpoint() {
    let (other, hits, _) = counting_router().await;
    let foreign_port = other.url("/post").unwrap().port().unwrap();
    let upstream = ServedRouter::start(Router::new().route(
        "/sse",
        get(move || {
            let event = format!(
                "event: endpoint\ndata: http://127.0.0.1:{foreign_port}@127.0.0.1:{foreign_port}/post\n\n"
            );
            async move {
                is_sse(Body::from_stream(
                    stream::once(async move { Ok::<_, Infallible>(Bytes::from(event)) })
                        .chain(stream::pending()),
                ))
            }
        }),
    ))
    .await
    .unwrap();
    let server = def(
        upstream.url("/sse").unwrap().as_str(),
        UpstreamTransport::Sse,
        pinned(),
    );
    let cred = bearer("sse-secret", CredentialSource::Platform);
    let err = connector(loopback())
        .connect(&server, &cred, None, &ctx())
        .await
        .err()
        .unwrap();
    assert_eq!(err, ConnectError::Blocked);
    assert_eq!(hits.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn upstream_timeout_maps_to_timeout_class_without_url() {
    let upstream = ServedRouter::start(Router::new().route(
        "/mcp",
        post(|| async {
            tokio::time::sleep(Duration::from_secs(30)).await;
            StatusCode::OK
        }),
    ))
    .await
    .unwrap();
    let url = upstream.url("/mcp?token=query-secret-99").unwrap();
    let mut cfg = config(loopback());
    cfg.limits.request_timeout = Duration::from_millis(300);
    let connector =
        McpUpstreamConnector::new(HttpClients::new(HttpConfig::default()).unwrap(), cfg);
    let server = def(url.as_str(), UpstreamTransport::Http, pinned());
    let mut slow_ctx = ctx();
    slow_ctx.deadline = Duration::from_secs(60);
    let err = connector
        .connect(&server, &anonymous(), None, &slow_ctx)
        .await
        .err()
        .unwrap();
    assert_eq!(err, ConnectError::Timeout);
    let shown = format!("{err:?} {err}");
    assert!(
        !shown.contains("query-secret-99") && !shown.contains("127.0.0.1"),
        "{shown}"
    );
}

#[tokio::test]
async fn debug_of_backend_and_errors_never_contains_url_userinfo_or_token() {
    let headers = OutboundHeaders::new(BTreeMap::from([(
        "authorization".to_owned(),
        SecretValue::new(SECRET),
    )]));
    let backend = GatewayHttpBackend::new(
        HttpClients::new(HttpConfig::default()).unwrap(),
        &Url::parse("http://127.0.0.1:9/mcp").unwrap(),
        loopback(),
        Egress::Configured,
        BackendCredential {
            pool_key: Some("credential-1".to_owned()),
            headers: &headers,
            signer: None,
        },
        limits(),
    )
    .unwrap();
    assert!(!format!("{backend:?}").contains("very-secret-token"));

    let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = closed.local_addr().unwrap().port();
    drop(closed);
    let connector = connector(loopback());
    for url in [
        format!("http://user:pw-hunter2@127.0.0.1:{port}/mcp?token=query-secret-99"),
        format!("http://127.0.0.1:{port}/mcp?token=query-secret-99"),
    ] {
        let server = def(&url, UpstreamTransport::Http, pinned());
        let cred = bearer("very-secret-token-4711", CredentialSource::Platform);
        let err = connector
            .connect(&server, &cred, None, &ctx())
            .await
            .err()
            .unwrap();
        let shown = format!("{err:?} {err}");
        for secret in [
            "pw-hunter2",
            "query-secret-99",
            "very-secret-token",
            "user:",
        ] {
            assert!(!shown.contains(secret), "{secret} leaked in {shown}");
        }
    }
}

#[tokio::test]
async fn live_public_server_roundtrip() {
    let Some(env) = live::require(
        "infra_mcp::upstream::live_public_server_roundtrip",
        &["LITELLM_TEST_MCP_PUBLIC_URL"],
    )
    .unwrap() else {
        return;
    };
    let server = def(
        &env["LITELLM_TEST_MCP_PUBLIC_URL"],
        UpstreamTransport::Http,
        ProtocolPin::Auto,
    );
    let client = connector(UrlPolicy::public_only())
        .connect(&server, &anonymous(), None, &ctx())
        .await
        .unwrap();
    let page = client
        .list_tools(None, &CancellationToken::new())
        .await
        .unwrap();
    assert!(!page.tools.is_empty());
}

#[test]
fn credential_fingerprint_separates_sources_with_identical_headers() {
    let org_a = OrgId::new(ulid::Ulid::new());
    let org_b = OrgId::new(ulid::Ulid::new());
    let user = litellm_domain::ids::UserId::new(ulid::Ulid::new());
    let kinds = [
        CredentialSource::None,
        CredentialSource::Platform,
        CredentialSource::Org(org_a),
        CredentialSource::Org(org_b),
        CredentialSource::User(user),
        CredentialSource::Passthrough,
    ];
    let prints: std::collections::BTreeSet<_> = kinds
        .iter()
        .map(|kind| credential_fingerprint(&bearer("same", *kind)))
        .collect();
    assert_eq!(prints.len(), kinds.len());
    assert_eq!(
        credential_fingerprint(&bearer("same", CredentialSource::Platform)),
        credential_fingerprint(&bearer("same", CredentialSource::Platform))
    );
    assert_ne!(
        credential_fingerprint(&bearer("same", CredentialSource::Platform)),
        credential_fingerprint(&bearer("other", CredentialSource::Platform))
    );
}

#[test]
fn reserved_credential_headers_are_refused() {
    for name in [
        "mcp-session-id",
        "Accept",
        "content-type",
        "host",
        "last-event-id",
    ] {
        let headers =
            OutboundHeaders::new(BTreeMap::from([(name.to_owned(), SecretValue::new("x"))]));
        let result = GatewayHttpBackend::new(
            HttpClients::new(HttpConfig::default()).unwrap(),
            &Url::parse("http://127.0.0.1:9/mcp").unwrap(),
            loopback(),
            Egress::Configured,
            BackendCredential {
                pool_key: Some("c".to_owned()),
                headers: &headers,
                signer: None,
            },
            limits(),
        );
        assert!(result.is_err(), "{name}");
    }
}

#[tokio::test]
async fn upstream_forbidden_with_scope_challenge_maps_to_insufficient_scope() {
    let upstream = ServedRouter::start(Router::new().route(
        "/mcp",
        post(|| async {
            (
                StatusCode::FORBIDDEN,
                [(
                    header::WWW_AUTHENTICATE,
                    "Bearer error=\"insufficient_scope\", scope=\"files.read files.write\"",
                )],
            )
        }),
    ))
    .await
    .unwrap();
    let server = def(
        upstream.url("/mcp").unwrap().as_str(),
        UpstreamTransport::Http,
        pinned(),
    );
    let err = connector(loopback())
        .connect(
            &server,
            &bearer("t", CredentialSource::Platform),
            None,
            &ctx(),
        )
        .await
        .err()
        .unwrap();
    assert_eq!(
        err,
        ConnectError::InsufficientScope {
            scope: Some("files.read files.write".to_owned())
        }
    );
}

#[tokio::test]
async fn expired_upstream_session_maps_to_session_expired() {
    let upstream = ServedRouter::start(Router::new().route(
        "/mcp",
        post(|headers: HeaderMap, body: Bytes| async move {
            let request: serde_json::Value = serde_json::from_slice(&body).unwrap();
            match request["method"].as_str().unwrap() {
                "initialize" => {
                    let reply = serde_json::json!({
                        "jsonrpc": "2.0",
                        "id": request["id"],
                        "result": {
                            "protocolVersion": "2025-11-25",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "scripted", "version": "1"}
                        }
                    });
                    (
                        StatusCode::OK,
                        [
                            (header::CONTENT_TYPE, "application/json"),
                            (axum::http::HeaderName::from_static("mcp-session-id"), "s-1"),
                        ],
                        reply.to_string(),
                    )
                        .into_response()
                }
                _ if headers.contains_key("mcp-session-id") && request.get("id").is_none() => {
                    StatusCode::ACCEPTED.into_response()
                }
                _ => StatusCode::NOT_FOUND.into_response(),
            }
        }),
    ))
    .await
    .unwrap();
    let server = def(
        upstream.url("/mcp").unwrap().as_str(),
        UpstreamTransport::Http,
        pinned(),
    );
    let client = connector(loopback())
        .connect(&server, &anonymous(), None, &ctx())
        .await
        .unwrap();
    assert_eq!(client.session_id().as_deref(), Some("s-1"));
    let err = client
        .list_tools(None, &CancellationToken::new())
        .await
        .err()
        .unwrap();
    assert_eq!(err, litellm_ports::mcp::UpstreamError::SessionExpired);
}

// ---------------------------------------------------------------------------------------------
// Spec-backed servers (design §8.10.14).
// ---------------------------------------------------------------------------------------------

use futures_util::future::BoxFuture;
use litellm_domain::ids::McpOpenapiSpecId;
use litellm_domain::mcp::openapi::{OpenApiSpec, SpecError, SpecLimits, sanitize_tool_name};
use litellm_infra_mcp::{OpenApiConfig, OpenApiConnector, OpenApiSpecSource, SpecLoadError};
use litellm_ports::mcp_server_ops::StoredOpenApiSpec;

type Seen = Arc<std::sync::Mutex<Vec<SeenRequest>>>;

#[derive(Debug, Clone)]
struct SeenRequest {
    target: String,
    authorization: Option<String>,
    trace: Option<String>,
}

struct FixedSpecs {
    content: String,
    fetched: Arc<AtomicUsize>,
}

impl OpenApiSpecSource for FixedSpecs {
    fn load(
        &self,
        id: McpOpenapiSpecId,
    ) -> BoxFuture<'_, Result<Option<StoredOpenApiSpec>, SpecLoadError>> {
        Box::pin(async move {
            Ok(Some(StoredOpenApiSpec {
                id,
                owner_org: None,
                name: "spec".to_owned(),
                source_url: Some("http://127.0.0.1:9/never-fetched.yaml".to_owned()),
                content: self.content.clone(),
                content_sha256: [0; 32],
                fetched_at: None,
                version: 1,
            }))
        })
    }
}

fn spec_document(server: &str) -> String {
    format!(
        r##"
openapi: 3.0.3
servers:
  - url: "{server}"
paths:
  /pets/{{petId}}:
    parameters:
      - name: petId
        in: path
        required: true
        schema: {{type: string}}
    get:
      operationId: "Pets/Get"
      summary: Read a pet
      parameters:
        - {{name: limit, in: query, schema: {{type: integer}}}}
        - {{name: X-Trace, in: header, schema: {{type: string}}}}
    delete:
      operationId: removePet
  /pets:
    post:
      operationId: createPet
      requestBody:
        required: true
        content:
          application/json:
            schema:
              $ref: "#/components/schemas/Pet"
components:
  schemas:
    Pet:
      type: object
      properties:
        name: {{type: string}}
"##
    )
}

fn spec_connector(content: &str, policy: UrlPolicy, max_redirects: u8) -> OpenApiConnector {
    OpenApiConnector::new(
        HttpClients::new(HttpConfig::default()).unwrap(),
        Arc::new(FixedSpecs {
            content: content.to_owned(),
            fetched: Arc::new(AtomicUsize::new(0)),
        }),
        OpenApiConfig {
            global_policy: policy,
            org_policy: UrlPolicy::public_only(),
            spec_limits: SpecLimits::default(),
            max_response_bytes: 1 << 20,
            request_timeout: Duration::from_secs(3),
            connect_timeout: Duration::from_secs(2),
            max_redirects,
            spec_ttl: Duration::from_secs(60),
            max_cached_specs: 8,
        },
    )
}

fn spec_def(url: Option<&str>) -> McpServerDef {
    let mut server = def(
        url.unwrap_or("http://placeholder.invalid"),
        UpstreamTransport::Openapi,
        ProtocolPin::Auto,
    );
    server.url = url.map(|raw| Url::parse(raw).unwrap());
    server.openapi_spec = Some(McpOpenapiSpecId::new(ulid::Ulid::new()));
    server
}

async fn recording_upstream(status: StatusCode, body: &'static str) -> (ServedRouter, Seen) {
    let seen: Seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let router = Router::new().fallback(move |uri: axum::http::Uri, headers: HeaderMap| {
        let log = Arc::clone(&log);
        async move {
            log.lock().unwrap().push(SeenRequest {
                target: uri
                    .path_and_query()
                    .map(|p| p.as_str().to_owned())
                    .unwrap_or_default(),
                authorization: headers
                    .get(header::AUTHORIZATION)
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned),
                trace: headers
                    .get("x-trace")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned),
            });
            (status, [(header::CONTENT_TYPE, "application/json")], body)
        }
    });
    (ServedRouter::start(router).await.unwrap(), seen)
}

async fn call_spec_tool(
    client: &Arc<dyn UpstreamClient>,
    tool: &str,
    arguments: serde_json::Value,
) -> serde_json::Value {
    client
        .call_tool(tool, Some(arguments), None, &CancellationToken::new())
        .await
        .unwrap()
}

fn result_text(result: &serde_json::Value) -> String {
    result["content"][0]["text"].as_str().unwrap().to_owned()
}

#[tokio::test]
async fn openapi_generates_one_tool_per_operation_with_merged_schema() {
    let spec = OpenApiSpec::parse(
        spec_document("https://api.example.com").as_bytes(),
        SpecLimits::default(),
    )
    .unwrap();
    let tools = spec.tools();
    let names: Vec<_> = tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names.len(), 3);
    for expected in ["pets_get", "removepet", "createpet"] {
        assert!(names.contains(&expected), "{expected} in {names:?}");
    }
    let get = tools.iter().find(|t| t.name == "pets_get").unwrap();
    let schema = &get.input_schema;
    for property in ["petId", "limit", "X-Trace"] {
        assert!(schema["properties"].get(property).is_some(), "{property}");
    }
    assert_eq!(schema["required"], serde_json::json!(["petId"]));
    assert_eq!(get.description.as_deref(), Some("Read a pet"));
    let create = tools.iter().find(|t| t.name == "createpet").unwrap();
    assert_eq!(
        create.input_schema["properties"]["body"]["properties"]["name"]["type"],
        "string"
    );
    assert_eq!(create.input_schema["required"], serde_json::json!(["body"]));
    assert_eq!(spec.server_url(), Some("https://api.example.com"));
    let (upstream, _) = recording_upstream(StatusCode::OK, "{}").await;
    let base = upstream.url("").unwrap();
    let client = spec_connector(&spec_document(base.as_str()), loopback(), 0)
        .connect(&spec_def(None), &anonymous(), None, &ctx())
        .await
        .unwrap();
    let page = client
        .list_tools(None, &CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(page.tools.len(), 3);
    assert!(page.next_cursor.is_none());
}

#[test]
fn openapi_tool_name_sanitization_matches_legacy_cases() {
    assert_eq!(
        sanitize_tool_name("actions/download-job-logs-for-workflow-run"),
        "actions_download-job-logs-for-workflow-run"
    );
    assert_eq!(sanitize_tool_name("foo.bar:baz qux"), "foo_bar_baz_qux");
    assert_eq!(sanitize_tool_name("Pulls/List-Files"), "pulls_list-files");
    assert_eq!(sanitize_tool_name("plain-tool_name"), "plain-tool_name");
    assert_eq!(sanitize_tool_name(""), "");
    assert!(sanitize_tool_name(&"a/".repeat(200)).len() <= 128);
}

#[tokio::test]
async fn openapi_base_url_must_be_in_credential_origins() {
    let (upstream, seen) = recording_upstream(StatusCode::OK, "{}").await;
    let base = upstream.url("").unwrap();
    let connector = spec_connector(&spec_document(base.as_str()), loopback(), 0);
    // The credential was built for the origin of the server's own url; a server without one has
    // no origin to bind it to, so the spec's address never receives it.
    let refused = connector
        .connect(
            &spec_def(None),
            &bearer("tok", CredentialSource::Platform),
            None,
            &ctx(),
        )
        .await
        .err()
        .unwrap();
    assert_eq!(refused, ConnectError::Blocked);
    assert!(seen.lock().unwrap().is_empty());
    let client = connector
        .connect(
            &spec_def(Some(base.as_str())),
            &bearer("tok", CredentialSource::Platform),
            None,
            &ctx(),
        )
        .await
        .unwrap();
    call_spec_tool(&client, "removepet", serde_json::json!({"petId": "7"})).await;
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].authorization.as_deref(), Some("Bearer tok"));
    assert_eq!(seen[0].target, "/pets/7");
}

#[tokio::test]
async fn openapi_path_parameter_rejects_dot_dot_and_slash() {
    let (upstream, seen) = recording_upstream(StatusCode::OK, "{}").await;
    let base = upstream.url("").unwrap();
    let client = spec_connector(&spec_document(base.as_str()), loopback(), 0)
        .connect(&spec_def(None), &anonymous(), None, &ctx())
        .await
        .unwrap();
    for bad in ["..", ".", "a/b", "a\\b", "../x"] {
        let result = call_spec_tool(&client, "pets_get", serde_json::json!({"petId": bad})).await;
        assert_eq!(result["isError"], true, "{bad}");
        assert!(
            result_text(&result).starts_with("Invalid arguments"),
            "{bad}"
        );
    }
    let missing = call_spec_tool(&client, "pets_get", serde_json::json!({})).await;
    assert_eq!(missing["isError"], true);
    assert!(
        seen.lock().unwrap().is_empty(),
        "nothing reached the upstream"
    );
    let ok = call_spec_tool(
        &client,
        "pets_get",
        serde_json::json!({"petId": "a b", "limit": 5, "X-Trace": "t1"}),
    )
    .await;
    assert_eq!(ok["isError"], false);
    let seen = seen.lock().unwrap();
    assert_eq!(seen[0].target, "/pets/a%20b?limit=5");
    assert_eq!(seen[0].trace.as_deref(), Some("t1"));
}

#[test]
fn openapi_yaml_alias_bomb_is_rejected() {
    let mut document = String::from(
        "openapi: 3.0.0\npaths: {}\nx-a: &a [\"lol\",\"lol\",\"lol\",\"lol\",\"lol\",\"lol\",\"lol\",\"lol\",\"lol\"]\n",
    );
    let mut previous = 'a';
    for next in 'b'..='j' {
        let items: Vec<String> = (0..9).map(|_| format!("*{previous}")).collect();
        document.push_str(&format!("x-{next}: &{next} [{}]\n", items.join(",")));
        previous = next;
    }
    let error = OpenApiSpec::parse(document.as_bytes(), SpecLimits::default()).unwrap_err();
    assert!(
        matches!(error, SpecError::TooManyNodes | SpecError::Syntax),
        "{error:?}"
    );
}

#[test]
fn openapi_ref_depth_cap_and_oversize_spec_are_rejected() {
    let mut chain = String::new();
    for index in 0..20 {
        chain.push_str(&format!(
            "    S{index}:\n      $ref: \"#/components/schemas/S{}\"\n",
            index + 1
        ));
    }
    chain.push_str("    S20: {type: string}\n");
    let deep = format!(
        "openapi: 3.0.0\npaths:\n  /x:\n    get:\n      operationId: x\n      parameters:\n        - name: q\n          in: query\n          schema:\n            $ref: \"#/components/schemas/S0\"\ncomponents:\n  schemas:\n{chain}"
    );
    assert_eq!(
        OpenApiSpec::parse(deep.as_bytes(), SpecLimits::default()).unwrap_err(),
        SpecError::RefDepth
    );
    let cyclic = "openapi: 3.0.0\npaths:\n  /x:\n    post:\n      operationId: x\n      requestBody:\n        content:\n          application/json:\n            schema:\n              $ref: \"#/components/schemas/Node\"\ncomponents:\n  schemas:\n    Node:\n      type: object\n      properties:\n        next:\n          $ref: \"#/components/schemas/Node\"\n";
    let spec = OpenApiSpec::parse(cyclic.as_bytes(), SpecLimits::default()).unwrap();
    assert_eq!(
        spec.tools()[0].input_schema["properties"]["body"]["properties"]["next"],
        serde_json::json!({})
    );
    let small = SpecLimits {
        max_bytes: 64,
        ..SpecLimits::default()
    };
    assert_eq!(
        OpenApiSpec::parse(spec_document("https://a.example").as_bytes(), small).unwrap_err(),
        SpecError::TooLarge
    );
}

#[tokio::test]
async fn openapi_cross_origin_redirect_strips_credentials_and_default_is_no_follow() {
    let (target, target_seen) = recording_upstream(StatusCode::OK, "{}").await;
    let landing = target.url("/landing").unwrap().to_string();
    let seen: Seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let origin = ServedRouter::start(Router::new().fallback(
        move |uri: axum::http::Uri, headers: HeaderMap| {
            let (log, landing) = (Arc::clone(&log), landing.clone());
            async move {
                let path = uri.path().to_owned();
                log.lock().unwrap().push(SeenRequest {
                    target: path.clone(),
                    authorization: headers
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_owned),
                    trace: None,
                });
                match path.as_str() {
                    "/pets/cross" => {
                        (StatusCode::FOUND, [(header::LOCATION, landing)]).into_response()
                    }
                    "/pets/same" => (
                        StatusCode::FOUND,
                        [(header::LOCATION, "/pets/landing".to_owned())],
                    )
                        .into_response(),
                    _ => StatusCode::OK.into_response(),
                }
            }
        },
    ))
    .await
    .unwrap();
    let base = origin.url("").unwrap();
    let document = spec_document(base.as_str());
    let credential = bearer("tok", CredentialSource::Platform);
    let server = spec_def(Some(base.as_str()));

    let no_follow = spec_connector(&document, loopback(), 0)
        .connect(&server, &credential, None, &ctx())
        .await
        .unwrap();
    let result = call_spec_tool(
        &no_follow,
        "removepet",
        serde_json::json!({"petId": "cross"}),
    )
    .await;
    assert_eq!(result["isError"], true);
    assert!(
        target_seen.lock().unwrap().is_empty(),
        "no redirect is followed by default"
    );

    let follow = spec_connector(&document, loopback(), 3)
        .connect(&server, &credential, None, &ctx())
        .await
        .unwrap();
    call_spec_tool(&follow, "removepet", serde_json::json!({"petId": "cross"})).await;
    {
        let landed = target_seen.lock().unwrap();
        assert_eq!(landed.len(), 1);
        assert_eq!(
            landed[0].authorization, None,
            "credential stripped across origins"
        );
    }
    call_spec_tool(&follow, "removepet", serde_json::json!({"petId": "same"})).await;
    let hops = seen.lock().unwrap();
    let landed_same = hops.iter().find(|h| h.target == "/pets/landing").unwrap();
    assert_eq!(landed_same.authorization.as_deref(), Some("Bearer tok"));
}

#[tokio::test]
async fn openapi_http_errors_map_to_is_error_without_body_leak() {
    for status in [StatusCode::NOT_FOUND, StatusCode::INTERNAL_SERVER_ERROR] {
        let (upstream, _) =
            recording_upstream(status, r#"{"error":"internal-stack-trace-9f3"}"#).await;
        let base = upstream.url("").unwrap();
        let client = spec_connector(&spec_document(base.as_str()), loopback(), 0)
            .connect(&spec_def(None), &anonymous(), None, &ctx())
            .await
            .unwrap();
        let result = call_spec_tool(&client, "removepet", serde_json::json!({"petId": "1"})).await;
        assert_eq!(result["isError"], true);
        let text = result_text(&result);
        assert!(text.contains(&status.as_u16().to_string()));
        assert!(!text.contains("internal-stack-trace"), "{text}");
    }
    let (upstream, _) = recording_upstream(StatusCode::OK, r#"{"name":"rex"}"#).await;
    let base = upstream.url("").unwrap();
    let client = spec_connector(&spec_document(base.as_str()), loopback(), 0)
        .connect(&spec_def(None), &anonymous(), None, &ctx())
        .await
        .unwrap();
    let ok = call_spec_tool(&client, "removepet", serde_json::json!({"petId": "1"})).await;
    assert_eq!(ok["isError"], false);
    assert_eq!(ok["structuredContent"]["name"], "rex");
}

#[tokio::test]
async fn openapi_spec_url_fetch_goes_through_url_policy_and_only_in_the_refresh_task() {
    let (upstream, seen) = recording_upstream(StatusCode::OK, "{}").await;
    let base = upstream.url("").unwrap();
    let connector = spec_connector(&spec_document(base.as_str()), loopback(), 0);
    // The stored spec names an address (`source_url`); connecting, listing and calling read the
    // stored document only and never that address.
    let client = connector
        .connect(&spec_def(None), &anonymous(), None, &ctx())
        .await
        .unwrap();
    client
        .list_tools(None, &CancellationToken::new())
        .await
        .unwrap();
    call_spec_tool(&client, "removepet", serde_json::json!({"petId": "1"})).await;
    assert_eq!(seen.lock().unwrap().len(), 1, "only the tool call went out");
    // An organization's spec call is made under the public-only policy: a loopback base is refused.
    let mut org_server = spec_def(Some(base.as_str()));
    org_server.owner_org = Some(OrgId::new(ulid::Ulid::new()));
    let refused = connector
        .connect(&org_server, &anonymous(), None, &ctx())
        .await
        .err()
        .unwrap();
    assert_eq!(refused, ConnectError::Blocked);
}

#[test]
fn embedded_registries_parse_and_carry_no_credentials() {
    for (name, text) in [
        (
            "mcp_servers",
            include_str!("../../../../crates/app/src/mcp/embedded_catalog/mcp_servers.json"),
        ),
        (
            "openapi_specs",
            include_str!("../../../../crates/app/src/mcp/embedded_catalog/openapi_specs.json"),
        ),
    ] {
        let entries: Vec<serde_json::Value> = serde_json::from_str(text).unwrap();
        assert!(!entries.is_empty(), "{name}");
        for entry in entries {
            for (key, value) in entry.as_object().unwrap() {
                let lower = key.to_ascii_lowercase();
                for forbidden in ["secret", "token", "password", "authorization", "api_key"] {
                    assert!(!lower.contains(forbidden), "{name}: key {key}");
                }
                if let Some(text) = value.as_str() {
                    assert!(!text.contains("Bearer "), "{name}: {key}");
                    assert!(!text.contains('@') || key == "description", "{name}: {key}");
                }
            }
        }
    }
}
