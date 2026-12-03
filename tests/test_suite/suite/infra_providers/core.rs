use std::collections::BTreeSet;
use std::net::IpAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_util::{StreamExt, stream};
use http::HeaderMap;
use ipnet::IpNet;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId, RequestId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint, UnsupportedPolicy};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_infra_http::record::{
    AttemptTag, ExchangeRecord, ExchangeRecorder, REDACTED, RecordConfig,
};
use litellm_infra_http::{
    Egress, HttpClients, HttpConfig, HttpError, OrgHostnameTargets, PolicyViolation, PoolKey,
    TlsProfile, UrlPolicy,
};
use litellm_infra_providers_core::deadline::{attempt_deadline, complete_by, stream_by};
use litellm_infra_providers_core::error::{ErrorRule, classify};
use litellm_infra_providers_core::retry_after::{MAX_RETRY_AFTER, retry_after};
use litellm_infra_providers_core::stream::{
    Frame, MAX_NDJSON_LINE_BYTES, aws_event_frames, ndjson_frames, sse_frames,
};
use litellm_infra_providers_core::transport::{PodRoute, Transport};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    DeploymentView, ParamMatrix, ResolvedCredentials, UnsupportedParam, UpstreamError,
    within_request,
};
use litellm_test_suite::dist_dir;
use litellm_test_suite::faults::{Fault, FaultProxy};
use litellm_test_suite::http_fixture::{CHUNK_COUNT, HttpFixture, StaticResolver, chunk};
use litellm_util::secret::SecretValue;
use ulid::Ulid;
use url::Url;

fn row(owner_org: Option<OrgId>, base_url: &str) -> DeploymentRow {
    DeploymentRow {
        id: DeploymentId::new(Ulid::new()),
        model_group_id: ModelGroupId::new(Ulid::new()),
        owner_org,
        provider: "mistral".to_owned(),
        endpoint: Endpoint::Url {
            base_url: Url::parse(base_url).unwrap(),
        },
        upstream_model: "mistral-small".to_owned(),
        protocol: None,
        weight: 1,
        region: None,
        tags: Vec::new(),
        params: DeploymentParams::default(),
        credential_id: None,
        enabled: true,
        version: 1,
        rpm: None,
        tpm: None,
        ptu_count: None,
        cost_per_ptu_per_hour: None,
        subscription_account: None,

        lar1_type: None,
    }
}

fn base_url(row: &DeploymentRow) -> Url {
    match &row.endpoint {
        Endpoint::Url { base_url } => base_url.clone(),
        Endpoint::K8sService(_) => panic!("url endpoint expected"),
    }
}

const NO_SESSION: PodRoute<'static> = PodRoute {
    session: None,
    attempt_index: 0,
};

fn loopback() -> UrlPolicy {
    let net: IpNet = "127.0.0.0/8".parse().unwrap();
    UrlPolicy::with_allowed(vec![net])
}

fn get(url: &str) -> http::Request<Bytes> {
    http::Request::get(url).body(Bytes::new()).unwrap()
}

async fn send(
    http: HttpClients,
    global_policy: UrlPolicy,
    row: &DeploymentRow,
    path: &str,
) -> Result<litellm_infra_http::OutboundResponse, UpstreamError> {
    let base = base_url(row);
    let view = DeploymentView {
        row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let transport = Transport::new(http, global_policy, &view, NO_SESSION)?;
    let url = base.join(path).unwrap();
    transport
        .send(get(url.as_str()), &Timeouts::default())
        .await
        .map(|sent| sent.response)
}

#[test]
fn classify_default_table() {
    use UpstreamErrorClass::*;
    let table = [
        (401, Auth),
        (403, Auth),
        (402, PaymentRequired),
        (404, NotFound),
        (408, Timeout),
        (413, BadRequest),
        (400, BadRequest),
        (429, RateLimited),
        (500, Server),
        (502, Server),
        (503, Overloaded),
        (529, Overloaded),
        (504, Timeout),
        (422, BadRequest),
        (501, Server),
    ];
    for (status, class) in table {
        assert_eq!(classify(status, b"{}", &[]), class, "status {status}");
    }
}

#[test]
fn classify_rules_take_precedence() {
    let rules = [ErrorRule {
        status: Some(400),
        body_contains: "context_length".to_owned(),
        class: UpstreamErrorClass::ContextWindow,
    }];
    let body = br#"{"error":{"code":"context_length_exceeded"}}"#;
    assert_eq!(
        classify(400, body, &rules),
        UpstreamErrorClass::ContextWindow
    );
    assert_eq!(
        classify(400, br#"{"error":{"code":"invalid"}}"#, &rules),
        UpstreamErrorClass::BadRequest
    );
    assert_eq!(classify(500, body, &rules), UpstreamErrorClass::Server);
    let any_status = [ErrorRule {
        status: None,
        body_contains: "overloaded_error".to_owned(),
        class: UpstreamErrorClass::Overloaded,
    }];
    assert_eq!(
        classify(500, br#"{"type":"overloaded_error"}"#, &any_status),
        UpstreamErrorClass::Overloaded
    );
}

#[test]
fn retry_after_seconds_and_http_date() {
    let now: Timestamp = "2026-11-03T08:00:00Z".parse().unwrap();
    let headers = |pairs: &[(&'static str, &str)]| {
        let mut map = HeaderMap::new();
        for (name, value) in pairs {
            map.append(*name, value.parse().unwrap());
        }
        map
    };
    let names = ["x-ratelimit-reset-requests", "retry-after"];
    assert_eq!(
        retry_after(&headers(&[("retry-after", "7")]), &names, now),
        Some(Duration::from_secs(7))
    );
    assert_eq!(
        retry_after(&headers(&[("retry-after", "1.5")]), &names, now),
        Some(Duration::from_millis(1500))
    );
    let later = jiff::fmt::rfc2822::DateTimePrinter::new()
        .timestamp_to_rfc9110_string(&(now + SignedDuration::from_secs(30)))
        .unwrap();
    assert_eq!(
        retry_after(&headers(&[("retry-after", &later)]), &names, now),
        Some(Duration::from_secs(30))
    );
    let earlier = jiff::fmt::rfc2822::DateTimePrinter::new()
        .timestamp_to_rfc9110_string(&(now - SignedDuration::from_secs(30)))
        .unwrap();
    assert_eq!(
        retry_after(&headers(&[("retry-after", &earlier)]), &names, now),
        Some(Duration::ZERO)
    );
    assert_eq!(
        retry_after(&headers(&[("retry-after", "-3")]), &names, now),
        Some(Duration::ZERO)
    );
    assert_eq!(
        retry_after(
            &headers(&[("retry-after", "9"), ("x-ratelimit-reset-requests", "2")]),
            &names,
            now
        ),
        Some(Duration::from_secs(2))
    );
    assert_eq!(
        retry_after(
            &headers(&[("retry-after", "4"), ("x-ratelimit-reset-requests", "soon")]),
            &names,
            now
        ),
        Some(Duration::from_secs(4))
    );
    assert_eq!(retry_after(&headers(&[]), &names, now), None);
    assert_eq!(
        retry_after(&headers(&[("retry-after", "1e12")]), &names, now),
        Some(MAX_RETRY_AFTER)
    );
    assert_eq!(
        retry_after(&headers(&[("retry-after", "later")]), &names, now),
        None
    );
}

#[test]
fn param_matrix_never_drops_n() {
    let matrix = ParamMatrix {
        supported: BTreeSet::from(["model".to_owned(), "messages".to_owned()]),
    };
    assert_eq!(
        matrix.check(&["model", "n", "logit_bias"], UnsupportedPolicy::Drop),
        Err(UnsupportedParam {
            name: "n".to_owned()
        })
    );
    assert_eq!(
        matrix.check(&["model", "logit_bias", "seed"], UnsupportedPolicy::Drop),
        Ok(vec!["logit_bias".to_owned(), "seed".to_owned()])
    );
    assert_eq!(
        matrix.check(&["model", "logit_bias"], UnsupportedPolicy::Reject),
        Err(UnsupportedParam {
            name: "logit_bias".to_owned()
        })
    );
    assert_eq!(
        matrix.check(&["model", "messages"], UnsupportedPolicy::Reject),
        Ok(Vec::new())
    );
}

#[tokio::test]
async fn connect_refused_is_connection_not_sent() {
    let closed_port = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    };
    let http = HttpClients::new(HttpConfig::default()).unwrap();
    let row = row(None, &format!("http://127.0.0.1:{closed_port}/v1/"));
    let err = send(http, loopback(), &row, "chat/completions")
        .await
        .unwrap_err();
    assert_eq!(err.class, UpstreamErrorClass::Connection);
    assert!(!err.sent, "{err:?}");
    assert_eq!(err.status, None);
}

#[tokio::test]
async fn org_deployment_private_address_refused() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let http = HttpClients::new(HttpConfig::default()).unwrap();
    let url = format!("http://127.0.0.1:{}/", fixture.port());
    let global = send(http.clone(), loopback(), &row(None, &url), "")
        .await
        .unwrap();
    assert_eq!(global.status, http::StatusCode::OK);
    let before = fixture.connections();

    let org = row(Some(OrgId::new(Ulid::new())), &url);
    let err = send(http, loopback(), &org, "").await.unwrap_err();
    assert_eq!(err.class, UpstreamErrorClass::Connection);
    assert!(!err.sent, "{err:?}");
    assert_eq!(fixture.connections(), before);
}

#[tokio::test]
async fn deployment_redirect_not_followed_through_the_proxy() {
    let fixture = HttpFixture::start(Some("http://127.0.0.1:9/".to_owned()))
        .await
        .unwrap();
    let (proxy, http) = behind_proxy(&fixture).await;
    let global = row(None, "http://upstream.example/");
    let resp = send(http, loopback(), &global, "redirect").await.unwrap();
    assert_eq!(resp.status, http::StatusCode::FOUND);
    assert_eq!(fixture.connections(), 1);
    drop(proxy);
}

#[tokio::test]
async fn idle_timeout_fires() {
    let first: Result<u32, UpstreamError> = Ok(1);
    let source = stream::iter([first]).chain(stream::pending());
    let started = Instant::now();
    let first_by = started + Duration::from_secs(5);
    let items: Vec<_> = stream_by(source, first_by, Duration::from_millis(200), |_| true)
        .collect()
        .await;
    assert!(started.elapsed() >= Duration::from_millis(200));
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "idle limit, not ttft, must apply"
    );
    assert_eq!(items.len(), 2, "{items:?}");
    assert_eq!(items[0].as_ref().unwrap(), &1);
    let err = items[1].as_ref().unwrap_err();
    assert_eq!(err.class, UpstreamErrorClass::Timeout);
    assert!(err.sent);
}

#[test]
fn credentials_and_errors_never_print_secrets() {
    let secret = "SECRET-cred-42";
    let creds = [
        ResolvedCredentials::Header {
            name: http::header::AUTHORIZATION,
            value: SecretValue::new(format!("Bearer {secret}")),
        },
        ResolvedCredentials::Query {
            name: "key".to_owned(),
            value: SecretValue::new(secret),
        },
        ResolvedCredentials::GcpToken(SecretValue::new(secret)),
        ResolvedCredentials::AzureAd(SecretValue::new(secret)),
        ResolvedCredentials::None,
    ];
    for cred in &creds {
        let text = format!("{cred:?}");
        assert!(!text.contains(secret), "{text}");
    }
    let err = UpstreamError {
        class: UpstreamErrorClass::Auth,
        status: Some(401),
        provider_code: Some("invalid_api_key".to_owned()),
        retry_after: None,
        sent: true,
    };
    assert!(format!("{err} {err:?}").contains("auth"));
}

const PUBLIC_IP: &str = "93.184.216.34";

fn resolver() -> Arc<StaticResolver> {
    let public: IpAddr = PUBLIC_IP.parse().unwrap();
    let loopback: IpAddr = "127.0.0.1".parse().unwrap();
    Arc::new(StaticResolver::new(&[
        ("upstream.example", &[public]),
        ("private.example", &[loopback]),
        ("mixed.example", &[public, loopback]),
    ]))
}

/// Clients sending through a passthrough `FaultProxy` (the outbound proxy) to `fixture`.
async fn behind_proxy(fixture: &HttpFixture) -> (FaultProxy, HttpClients) {
    let target = format!("127.0.0.1:{}", fixture.port()).parse().unwrap();
    let proxy = FaultProxy::start(target, Fault::Passthrough).await.unwrap();
    let cfg = HttpConfig {
        proxy: Some(Url::parse(&format!("http://{}", proxy.addr())).unwrap()),
        ..HttpConfig::default()
    };
    let http = HttpClients::with_resolver(cfg, resolver()).unwrap();
    (proxy, http)
}

fn assert_refused(err: &UpstreamError) {
    assert_eq!(err.class, UpstreamErrorClass::Connection, "{err:?}");
    assert!(!err.sent, "{err:?}");
}

#[tokio::test]
async fn org_hostname_resolving_to_private_address_refused() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let http = HttpClients::with_resolver(HttpConfig::default(), resolver()).unwrap();
    let url = format!("http://private.example:{}/", fixture.port());
    let global = send(http.clone(), loopback(), &row(None, &url), "")
        .await
        .unwrap();
    assert_eq!(global.status, http::StatusCode::OK);
    let before = fixture.connections();

    let org = row(Some(OrgId::new(Ulid::new())), &url);
    assert_refused(&send(http, loopback(), &org, "").await.unwrap_err());
    assert_eq!(fixture.connections(), before);
}

#[tokio::test]
async fn org_target_is_checked_behind_an_outbound_proxy() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let (proxy, http) = behind_proxy(&fixture).await;
    let org = Some(OrgId::new(Ulid::new()));
    for host in ["private.example", "mixed.example", "unresolvable.example"] {
        let row = row(org, &format!("http://{host}/"));
        let err = send(http.clone(), loopback(), &row, "").await.unwrap_err();
        assert_refused(&err);
    }
    assert_eq!(fixture.connections(), 0);

    let global = send(http, loopback(), &row(None, "http://private.example/"), "")
        .await
        .unwrap();
    assert_eq!(global.status, http::StatusCode::OK);
    assert_eq!(fixture.connections(), 1);
    drop(proxy);
}

#[tokio::test]
async fn provider_stream_outlives_the_client_request_timeout() {
    let cfg = HttpConfig {
        request_timeout: Duration::from_millis(300),
        ..HttpConfig::default()
    };
    let http = HttpClients::new(cfg).unwrap();
    let slow_gap = Duration::from_millis(700);

    let plain = HttpFixture::start(None).await.unwrap();
    let client = http
        .client(
            PoolKey {
                purpose: "test".to_owned(),
                origin: "http://127.0.0.1:0".to_owned(),
                tls: TlsProfile::Default,
                credential: None,
            },
            loopback(),
        )
        .unwrap();
    plain.release_chunks(1);
    let url = format!("http://127.0.0.1:{}/chunks", plain.port());
    let mut cut = Box::pin(client.send(get(&url)).await.unwrap().into_stream());
    assert_eq!(cut.next().await.unwrap().unwrap(), chunk(0));
    tokio::time::sleep(slow_gap).await;
    plain.release_chunks(CHUNK_COUNT);
    assert!(matches!(cut.next().await, Some(Err(HttpError::Timeout))));

    let fixture = HttpFixture::start(None).await.unwrap();
    fixture.release_chunks(1);
    let row = row(None, &format!("http://127.0.0.1:{}/", fixture.port()));
    let resp = send(http, loopback(), &row, "chunks").await.unwrap();
    let mut body = Box::pin(resp.into_stream());
    assert_eq!(body.next().await.unwrap().unwrap(), chunk(0));
    tokio::time::sleep(slow_gap).await;
    fixture.release_chunks(CHUNK_COUNT);
    for i in 1..CHUNK_COUNT {
        assert_eq!(body.next().await.unwrap().unwrap(), chunk(i));
    }
    assert!(body.next().await.is_none());
}

#[test]
fn base_url_without_origin_is_a_server_error() {
    let row = row(None, "http://127.0.0.1:1/");
    let base = Url::parse("data:text/plain,x").unwrap();
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let http = HttpClients::new(HttpConfig::default()).unwrap();
    let err = Transport::new(http, loopback(), &view, NO_SESSION).unwrap_err();
    assert_eq!(err.class, UpstreamErrorClass::Server);
    assert!(!err.sent);
}

#[tokio::test]
async fn malformed_outbound_request_is_a_server_error() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let row = row(None, &format!("http://127.0.0.1:{}/", fixture.port()));
    let base = base_url(&row);
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let http = HttpClients::new(HttpConfig::default()).unwrap();
    let transport = Transport::new(http, loopback(), &view, NO_SESSION).unwrap();
    let err = transport
        .send(get("/relative/only"), &Timeouts::default())
        .await
        .unwrap_err();
    assert_eq!(err.class, UpstreamErrorClass::Server);
    assert!(!err.sent);
    assert_eq!(fixture.connections(), 0);
}

#[test]
fn attempt_deadline_is_clamped_to_the_request_budget() {
    let started = Instant::now();
    let limit = Duration::from_secs(10);
    let budget = started + Duration::from_secs(2);
    assert_eq!(attempt_deadline(started, limit, budget), budget);
    let roomy = started + Duration::from_secs(60);
    assert_eq!(attempt_deadline(started, limit, roomy), started + limit);
}

#[tokio::test]
async fn total_non_stream_deadline_fires() {
    let deadline = Instant::now() + Duration::from_millis(150);
    let late = complete_by(
        std::future::pending::<Result<u8, UpstreamError>>(),
        deadline,
    )
    .await;
    let err = late.unwrap_err();
    assert_eq!(err.class, UpstreamErrorClass::Timeout);
    assert!(err.sent);
    assert!(Instant::now() >= deadline);
    let on_time = complete_by(async { Ok::<_, UpstreamError>(5) }, deadline).await;
    assert_eq!(on_time.unwrap(), 5);
}

#[tokio::test]
async fn ttft_deadline_bounds_the_first_item_only() {
    let first_by = Instant::now() + Duration::from_millis(150);
    let silent = stream::pending::<Result<u8, UpstreamError>>();
    let items: Vec<_> = stream_by(silent, first_by, Duration::from_secs(30), |_| true)
        .collect()
        .await;
    assert_eq!(items.len(), 1);
    assert_eq!(
        items[0].as_ref().unwrap_err().class,
        UpstreamErrorClass::Timeout
    );
    assert!(Instant::now() >= first_by);
    assert!(
        Instant::now() < first_by + Duration::from_secs(2),
        "ttft, not the idle limit, must apply to the first item"
    );

    let spaced = stream::iter([1u8, 2, 3]).then(|i| async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        Ok::<_, UpstreamError>(i)
    });
    let first_by = Instant::now() + Duration::from_millis(150);
    let items: Vec<_> = stream_by(spaced, first_by, Duration::from_millis(150), |_| true)
        .collect()
        .await;
    let values: Vec<u8> = items.into_iter().map(Result::unwrap).collect();
    assert_eq!(values, [1, 2, 3]);
}

#[tokio::test]
async fn ttft_waits_for_content_not_for_the_first_event() {
    let first_by = Instant::now() + Duration::from_millis(300);
    let pings = stream::iter([0u8, 0, 0]).then(|i| async move {
        tokio::time::sleep(Duration::from_millis(150)).await;
        Ok::<_, UpstreamError>(i)
    });
    let started = Instant::now();
    let items: Vec<_> = stream_by(
        pings.chain(stream::pending()),
        first_by,
        Duration::from_secs(30),
        |item| *item != 0,
    )
    .collect()
    .await;
    let err = items.last().unwrap().as_ref().unwrap_err();
    assert_eq!(err.class, UpstreamErrorClass::Timeout);
    assert!(items.len() <= 3, "{items:?}");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "pings must not switch the stream to the idle limit"
    );

    let first_by = Instant::now() + Duration::from_millis(400);
    let late_content = stream::iter([0u8, 7]).then(|i| async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        Ok::<_, UpstreamError>(i)
    });
    let items: Vec<_> = stream_by(late_content, first_by, Duration::from_millis(50), |item| {
        *item != 0
    })
    .collect()
    .await;
    let values: Vec<u8> = items.into_iter().map(Result::unwrap).collect();
    assert_eq!(
        values,
        [0, 7],
        "the ping before the content is covered by the ttft limit"
    );
}

fn cut(head: &'static [u8]) -> impl futures_util::Stream<Item = Result<Bytes, HttpError>> + Send {
    stream::iter([
        Ok(Bytes::from_static(head)),
        Err(HttpError::Transport("connection reset".to_owned())),
    ])
}

fn whole(body: Vec<u8>) -> impl futures_util::Stream<Item = Result<Bytes, HttpError>> + Send {
    stream::iter([Ok::<_, HttpError>(Bytes::from(body))])
}

fn assert_cut(item: &Result<Frame, UpstreamError>) {
    let err = item.as_ref().unwrap_err();
    assert_eq!(err.class, UpstreamErrorClass::Connection, "{err:?}");
    assert!(err.sent);
}

fn assert_malformed(items: &[Result<Frame, UpstreamError>]) {
    let err = items.last().unwrap().as_ref().unwrap_err();
    assert_eq!(err.class, UpstreamErrorClass::Server, "{err:?}");
    assert!(err.sent);
}

#[tokio::test]
async fn ndjson_frames_end_with_connection_when_the_proxy_cuts() {
    let fixture = HttpFixture::start(None).await.unwrap();
    fixture.release_chunks(CHUNK_COUNT);
    let target = format!("127.0.0.1:{}", fixture.port()).parse().unwrap();
    let proxy = FaultProxy::start(target, Fault::CutAfterFrames(2))
        .await
        .unwrap();
    let client = HttpClients::new(HttpConfig::default())
        .unwrap()
        .client(
            PoolKey {
                purpose: "test".to_owned(),
                origin: "http://127.0.0.1:0".to_owned(),
                tls: TlsProfile::Default,
                credential: None,
            },
            loopback(),
        )
        .unwrap();
    let url = format!("http://{}/chunks", proxy.addr());
    let resp = client.send(get(&url)).await.unwrap();
    let items: Vec<_> = ndjson_frames(resp.into_stream()).collect().await;
    assert_eq!(items.len(), 3, "{items:?}");
    let lines: Vec<String> = items[..2]
        .iter()
        .map(|item| match item {
            Ok(Frame::Line(line)) => line.clone(),
            other => panic!("line expected, got {other:?}"),
        })
        .collect();
    assert_eq!(lines, ["chunk-0", "chunk-1"]);
    assert_cut(&items[2]);
}

#[tokio::test]
async fn ndjson_frames_skip_blank_lines_and_reject_oversized_ones() {
    let body = b"{\"a\":1}\n\n  \r\n{\"b\":2}\r\n".to_vec();
    let items: Vec<_> = ndjson_frames(whole(body)).collect().await;
    let lines: Vec<String> = items
        .into_iter()
        .map(|item| match item {
            Ok(Frame::Line(line)) => line,
            other => panic!("line expected, got {other:?}"),
        })
        .collect();
    assert_eq!(lines, [r#"{"a":1}"#, r#"{"b":2}"#]);

    let mut long = vec![b'a'; MAX_NDJSON_LINE_BYTES + 1];
    long.push(b'\n');
    let items: Vec<_> = ndjson_frames(whole(long)).collect().await;
    assert_malformed(&items);
}

#[tokio::test]
async fn sse_frames_map_cuts_and_malformed_events() {
    let items: Vec<_> = sse_frames(cut(b"data: one\n\ndata: tw")).collect().await;
    assert_eq!(items.len(), 2, "{items:?}");
    assert!(matches!(&items[0], Ok(Frame::Sse(event)) if event.data == "one"));
    assert_cut(&items[1]);

    let items: Vec<_> = sse_frames(whole(b"data: \xff\xfe\n\n".to_vec()))
        .collect()
        .await;
    assert_malformed(&items);
}

#[tokio::test]
async fn aws_event_frames_map_cuts_and_malformed_frames() {
    use litellm_util::framer::aws_event_stream::{AwsEventStreamCodec, Message};
    use tokio_util::codec::Encoder;

    let mut encoded = bytes::BytesMut::new();
    AwsEventStreamCodec
        .encode(Message::new(Bytes::from_static(b"{}")), &mut encoded)
        .unwrap();
    let body = stream::iter([
        Ok(encoded.freeze()),
        Err(HttpError::Transport("connection reset".to_owned())),
    ]);
    let items: Vec<_> = aws_event_frames(body).collect().await;
    assert_eq!(items.len(), 2, "{items:?}");
    assert!(matches!(&items[0], Ok(Frame::Event(message)) if message.payload().as_ref() == b"{}"));
    assert_cut(&items[1]);

    let mut bad = 5u32.to_be_bytes().to_vec();
    bad.extend_from_slice(&[0; 16]);
    let items: Vec<_> = aws_event_frames(whole(bad)).collect().await;
    assert_malformed(&items);
}

/// An adapter identity only: every call fails before sending, it never answers for a provider.
struct Unreachable(&'static str);

impl litellm_ports::provider::Provider for Unreachable {
    fn id(&self) -> litellm_ports::provider::ProviderId {
        litellm_ports::provider::ProviderId(self.0.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> litellm_ports::provider::Capabilities {
        litellm_ports::provider::Capabilities {
            native: litellm_ports::provider::ProtocolSet::EMPTY,
            params: ParamMatrix::default(),
            usage_source: Default::default(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

impl litellm_ports::provider::ChatProvider for Unreachable {
    fn chat<'a>(
        &'a self,
        _: litellm_ports::provider::Call<'a, litellm_protocol::chat::Request>,
    ) -> litellm_ports::provider::CallResult<
        'a,
        litellm_protocol::chat::Response,
        litellm_protocol::chat::Chunk,
    > {
        Box::pin(async {
            Err(UpstreamError {
                class: UpstreamErrorClass::Connection,
                status: None,
                provider_code: None,
                retry_after: None,
                sent: false,
            })
        })
    }
}

impl litellm_ports::provider::CostBoundProvider for Unreachable {
    fn bound(
        &self,
        _: &DeploymentView<'_>,
        _: &litellm_ports::provider::FrozenRequest,
        _: &litellm_domain::cost::version::PriceVersion,
    ) -> Result<litellm_domain::cost::bound::UpperBound, litellm_domain::cost::bound::Unboundable>
    {
        Err(litellm_domain::cost::bound::Unboundable {
            unit: "requests",
            reason: "missing_input",
        })
    }
}

fn ports(
    chat: Option<&'static str>,
    bound: &'static str,
) -> litellm_ports::provider::ProviderPorts {
    litellm_ports::provider::ProviderPorts {
        chat: chat
            .map(|id| Arc::new(Unreachable(id)) as Arc<dyn litellm_ports::provider::ChatProvider>),
        messages: None,
        responses: None,
        completions: None,
        embeddings: None,
        count_tokens: None,
        models: None,
        families: litellm_ports::provider::FamilyPorts::default(),
        bound: Arc::new(Unreachable(bound)),
    }
}

#[test]
fn registry_rejects_duplicates_and_mixed_ports() {
    use litellm_ports::provider::{ProviderId, ProviderRegistry, RegistryError};
    let id = |s: &str| ProviderId(s.to_owned());

    let registry =
        ProviderRegistry::new([ports(Some("mistral"), "mistral"), ports(None, "groq")]).unwrap();
    assert!(registry.get(&id("mistral")).unwrap().chat.is_some());
    assert!(registry.get(&id("groq")).is_some());
    assert!(registry.get(&id("openai")).is_none());

    assert_eq!(
        ProviderRegistry::new([ports(None, "groq"), ports(None, "groq")]).err(),
        Some(RegistryError::Duplicate(id("groq")))
    );
    assert_eq!(
        ProviderRegistry::new([ports(Some("openai"), "mistral")]).err(),
        Some(RegistryError::MixedPorts {
            expected: id("mistral"),
            found: id("openai"),
        })
    );
}

/// Answers `PUBLIC_UNREACHABLE` on the first lookup and `127.0.0.1` on every later one (a DNS
/// rebinding attacker), counting lookups.
#[derive(Default)]
struct RebindingResolver {
    lookups: std::sync::atomic::AtomicUsize,
}

/// A public address with nothing listening on the discard port.
const PUBLIC_UNREACHABLE: &str = "1.2.3.4";

impl litellm_infra_http::NameResolver for RebindingResolver {
    fn lookup(&self, _host: &str) -> litellm_infra_http::Lookup {
        let previous = self
            .lookups
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let ip: IpAddr = if previous == 0 {
            PUBLIC_UNREACHABLE.parse().unwrap()
        } else {
            "127.0.0.1".parse().unwrap()
        };
        Box::pin(async move { Ok(vec![ip]) })
    }
}

#[tokio::test]
async fn org_deployment_connects_directly_with_the_checked_answer() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let target = format!("127.0.0.1:{}", fixture.port()).parse().unwrap();
    let proxy = FaultProxy::start(target, Fault::Passthrough).await.unwrap();
    let resolver = Arc::new(RebindingResolver::default());
    let cfg = HttpConfig {
        proxy: Some(Url::parse(&format!("http://{}", proxy.addr())).unwrap()),
        ..HttpConfig::default()
    };
    let http = HttpClients::with_resolver(cfg, resolver.clone()).unwrap();
    let org = row(Some(OrgId::new(Ulid::new())), "http://rebind.example:9/");
    let base = base_url(&org);
    let view = DeploymentView {
        row: &org,
        captured_model: None,
        base_url: &base,
        provider_params: &org.params.provider,
        flags: None,
    };
    let transport = Transport::new(http, loopback(), &view, NO_SESSION).unwrap();
    let timeouts = Timeouts {
        connect: Duration::from_millis(200),
        ..Timeouts::default()
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    let err = complete_by(transport.send(get(base.as_str()), &timeouts), deadline)
        .await
        .unwrap_err();
    assert_refused(&err);
    assert_eq!(fixture.connections(), 0);
    assert_eq!(
        resolver.lookups.load(std::sync::atomic::Ordering::SeqCst),
        1
    );
}

#[tokio::test]
async fn org_hostname_targets_refused_behind_a_required_proxy() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let target = format!("127.0.0.1:{}", fixture.port()).parse().unwrap();
    let proxy = FaultProxy::start(target, Fault::Passthrough).await.unwrap();
    let proxy_url = Url::parse(&format!("http://{}", proxy.addr())).unwrap();
    let resolver = Arc::new(RebindingResolver::default());
    let required = HttpClients::with_resolver(
        HttpConfig {
            proxy: Some(proxy_url.clone()),
            org_hostname_targets: OrgHostnameTargets::Refuse,
            ..HttpConfig::default()
        },
        resolver.clone(),
    )
    .unwrap();

    let ip_literal = Url::parse(&format!("http://{PUBLIC_UNREACHABLE}:9/")).unwrap();
    assert_eq!(required.org_egress(&ip_literal).unwrap(), Egress::Direct);
    let hostname = Url::parse("http://Rebind.Example/").unwrap();
    assert!(matches!(
        required.org_egress(&hostname),
        Err(HttpError::Policy(PolicyViolation::HostnameBehindProxy(host))) if host == "rebind.example"
    ));

    let org = row(Some(OrgId::new(Ulid::new())), "http://rebind.example/");
    let err = send(required, loopback(), &org, "").await.unwrap_err();
    assert_refused(&err);
    assert_eq!(
        resolver.lookups.load(std::sync::atomic::Ordering::SeqCst),
        0
    );
    assert_eq!(fixture.connections(), 0);

    let default = HttpClients::new(HttpConfig {
        proxy: Some(proxy_url),
        ..HttpConfig::default()
    })
    .unwrap();
    assert_eq!(default.org_egress(&hostname).unwrap(), Egress::Direct);
}

const TENANT_SECRET: &str = "tenant-secret-eee555";
const RECORDED_ATTEMPT: u16 = 3;

/// One GET through a `Transport` of a loopback deployment at attempt `RECORDED_ATTEMPT`, carrying a
/// credential header whose name no redaction list knows and a plain header.
async fn send_credentialed(http: HttpClients, scope: Option<RequestId>) -> DeploymentRow {
    let fixture = HttpFixture::start(None).await.unwrap();
    let row = row(None, &format!("http://127.0.0.1:{}", fixture.port()));
    let base = base_url(&row);
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let route = PodRoute {
        session: None,
        attempt_index: RECORDED_ATTEMPT,
    };
    let transport = Transport::new(http, loopback(), &view, route).unwrap();
    let mut req = http::Request::get(base.join("/v1/models").unwrap().as_str())
        .header("x-custom", "kept")
        .body(Bytes::new())
        .unwrap();
    let mut secret = http::HeaderValue::from_static(TENANT_SECRET);
    secret.set_sensitive(true);
    req.headers_mut().insert("x-tenant-token", secret);
    let timeouts = Timeouts::default();
    let sent = transport.send(req, &timeouts);
    let sent = match scope {
        Some(request_id) => within_request(request_id, sent).await,
        None => sent.await,
    };
    assert_eq!(sent.unwrap().response.status, 200);
    row
}

#[tokio::test]
async fn recorded_exchange_carries_request_deployment_and_attempt_and_no_credential() {
    let dir = dist_dir("providers_core_record_tagged").unwrap();
    let http = HttpClients::new(HttpConfig::default())
        .unwrap()
        .with_recorder(ExchangeRecorder::new(RecordConfig { dir: dir.clone() }));
    let request_id = RequestId::from_ulid(Ulid::new());
    let row = send_credentialed(http, Some(request_id)).await;

    let path = dir.join(format!(
        "exchange-{request_id}-{RECORDED_ATTEMPT}-000000.json"
    ));
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(
        !text.contains(TENANT_SECRET),
        "a credential reached the file"
    );
    let record: ExchangeRecord = serde_json::from_str(&text).unwrap();
    assert_eq!(record.request_id, request_id.to_string());
    assert_eq!(record.attempt_index, u32::from(RECORDED_ATTEMPT));
    assert_eq!(record.deployment, row.id.to_string());
    assert_eq!(record.request.path, "/v1/models");
    assert_eq!(record.response.map(|response| response.status), Some(200));
    let header = |name: &str| {
        record
            .request
            .headers
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    };
    assert_eq!(header("x-tenant-token"), Some(REDACTED));
    assert_eq!(header("x-custom"), Some("kept"));
}

#[tokio::test]
async fn nothing_is_recorded_without_a_recorder() {
    let http = HttpClients::new(HttpConfig::default()).unwrap();
    let tag = AttemptTag {
        request_id: RequestId::from_ulid(Ulid::new()),
        attempt_index: 0,
        deployment: DeploymentId::new(Ulid::new()),
    };
    assert!(http.recording(tag).is_none());
    send_credentialed(http, Some(RequestId::from_ulid(Ulid::new()))).await;
}

/// Every exchange record in `dir`, in file-name order.
fn recorded_exchanges(dir: &std::path::Path) -> Vec<ExchangeRecord> {
    let mut names: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .collect();
    names.sort();
    names
        .iter()
        .map(|path| serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap())
        .collect()
}

#[tokio::test]
async fn a_call_outside_a_gateway_request_is_recorded_under_a_fresh_id_each_time() {
    let dir = dist_dir("providers_core_record_unscoped").unwrap();
    let http = HttpClients::new(HttpConfig::default())
        .unwrap()
        .with_recorder(ExchangeRecorder::new(RecordConfig { dir: dir.clone() }));
    send_credentialed(http.clone(), None).await;
    send_credentialed(http, None).await;

    let records = recorded_exchanges(&dir);
    assert_eq!(records.len(), 2);
    for record in &records {
        assert!(record.request_id.parse::<RequestId>().is_ok());
        assert_eq!(record.attempt_index, u32::from(RECORDED_ATTEMPT));
        assert_eq!(record.sequence, 0);
        assert!(
            !serde_json::to_string(record)
                .unwrap()
                .contains(TENANT_SECRET)
        );
    }
    assert_ne!(records[0].request_id, records[1].request_id);
}

#[tokio::test]
async fn sends_of_one_request_and_attempt_keep_every_exchange_in_send_order() {
    let dir = dist_dir("providers_core_record_polls").unwrap();
    let http = HttpClients::new(HttpConfig::default())
        .unwrap()
        .with_recorder(ExchangeRecorder::new(RecordConfig { dir: dir.clone() }));
    let request_id = RequestId::from_ulid(Ulid::new());
    for _ in 0..3 {
        send_credentialed(http.clone(), Some(request_id)).await;
    }

    let records = recorded_exchanges(&dir);
    assert_eq!(records.len(), 3, "a later send overwrote an earlier one");
    let sequences: Vec<u32> = records.iter().map(|record| record.sequence).collect();
    assert_eq!(sequences, [0, 1, 2]);
    assert!(
        records
            .iter()
            .all(|record| record.request_id == request_id.to_string())
    );
}

/// One GET through the vendor-URL transport of a loopback deployment to `path_and_query`, within
/// `request_id`.
async fn send_to_vendor_url(http: HttpClients, request_id: RequestId, path_and_query: &str) {
    let fixture = HttpFixture::start(None).await.unwrap();
    let row = row(None, &format!("http://127.0.0.1:{}", fixture.port()));
    let base = base_url(&row);
    let view = DeploymentView {
        row: &row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let url = base.join(path_and_query).unwrap();
    let transport =
        Transport::for_vendor_url(http, loopback(), &view, RECORDED_ATTEMPT, &url).unwrap();
    let req = http::Request::get(url.as_str()).body(Bytes::new()).unwrap();
    let sent = within_request(request_id, transport.send(req, &Timeouts::default())).await;
    assert_eq!(sent.unwrap().response.status, 200);
}

#[tokio::test]
async fn a_vendor_url_exchange_is_recorded_beside_the_attempt_with_its_signature_redacted() {
    let dir = dist_dir("providers_core_record_vendor_url").unwrap();
    let http = HttpClients::new(HttpConfig::default())
        .unwrap()
        .with_recorder(ExchangeRecorder::new(RecordConfig { dir: dir.clone() }));
    let request_id = RequestId::from_ulid(Ulid::new());
    send_credentialed(http.clone(), Some(request_id)).await;
    send_to_vendor_url(
        http,
        request_id,
        "/result?uploadType=media&X-Goog-Signature=sig-fff666",
    )
    .await;

    let records = recorded_exchanges(&dir);
    assert_eq!(records.len(), 2);
    assert_eq!(records[1].sequence, 1);
    assert_eq!(records[1].request.path, "/result");
    assert_eq!(
        records[1].request.query,
        [
            ("uploadType".to_owned(), "media".to_owned()),
            ("X-Goog-Signature".to_owned(), REDACTED.to_owned()),
        ]
    );
    for record in &records {
        assert!(
            !serde_json::to_string(record)
                .unwrap()
                .contains("sig-fff666")
        );
    }
}
