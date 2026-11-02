use std::collections::BTreeSet;
use std::time::Duration;

use bytes::Bytes;
use futures_util::{StreamExt, stream};
use http::HeaderMap;
use ipnet::IpNet;
use jiff::{SignedDuration, Timestamp};
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint, UnsupportedPolicy};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_providers_core::error::{ErrorRule, classify};
use litellm_infra_providers_core::retry_after::retry_after;
use litellm_infra_providers_core::stream::idle_timeout;
use litellm_infra_providers_core::transport::Transport;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    DeploymentView, ParamMatrix, ResolvedCredentials, UnsupportedParam, UpstreamError,
};
use litellm_test_suite::faults::{Fault, FaultProxy};
use litellm_test_suite::http_fixture::HttpFixture;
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
    }
}

fn base_url(row: &DeploymentRow) -> Url {
    match &row.endpoint {
        Endpoint::Url { base_url } => base_url.clone(),
        Endpoint::K8sService(_) => panic!("url endpoint expected"),
    }
}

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
    };
    let transport = Transport::new(http, global_policy, &view)?;
    let url = base.join(path).unwrap();
    transport
        .send(get(url.as_str()), &Timeouts::default())
        .await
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
async fn org_deployment_redirect_not_followed() {
    let fixture = HttpFixture::start(Some("http://127.0.0.1:9/".to_owned()))
        .await
        .unwrap();
    let target = format!("127.0.0.1:{}", fixture.port()).parse().unwrap();
    let proxy = FaultProxy::start(target, Fault::Passthrough).await.unwrap();
    let http = HttpClients::new(HttpConfig {
        proxy: Some(Url::parse(&format!("http://{}", proxy.addr())).unwrap()),
        ..HttpConfig::default()
    })
    .unwrap();
    let org = row(Some(OrgId::new(Ulid::new())), "http://upstream.example/");
    let resp = send(http, UrlPolicy::public_only(), &org, "redirect")
        .await
        .unwrap();
    assert_eq!(resp.status, http::StatusCode::FOUND);
    assert_eq!(fixture.connections(), 1);
}

#[tokio::test]
async fn idle_timeout_fires() {
    let first: Result<u32, UpstreamError> = Ok(1);
    let source = stream::iter([first]).chain(stream::pending());
    let started = tokio::time::Instant::now();
    let items: Vec<_> = idle_timeout(source, Duration::from_millis(200))
        .collect()
        .await;
    assert!(started.elapsed() >= Duration::from_millis(200));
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
