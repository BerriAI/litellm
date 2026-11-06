//! The destination egress, the response classification and the request signing (design
//! §8.19.5, §8.19.9, plan D4, D15): which addresses a destination may reach, that every send
//! connects afresh to an address checked for that send, how answers are counted and how bodies
//! are signed.

use std::io;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;
use http::HeaderMap;
use http::header::RETRY_AFTER;
use jiff::Timestamp;
use litellm_domain::identity::webhook::{WebhookSigError, verify_signature};
use litellm_domain::ids::{ApiKeyId, CredentialId, EventId, OrgId, TeamId};
use litellm_domain::integrations::{DeliveryError, IntegrationScope};
use litellm_infra_http::{HttpClients, HttpConfig, Lookup, NameResolver};
use litellm_infra_integrations_core::sink::{self, EVENT_ID, IDEMPOTENCY_KEY, SIGNATURE};
use litellm_infra_integrations_core::{EgressConfig, EgressFactory, RESPONSE_LIMIT, classify};
use litellm_ports::egress::{EgressError, EgressProvider, EgressResponse, EndpointPolicy};
use litellm_test_suite::http_fixture::{HttpFixture, StaticResolver};
use litellm_util::secret::SecretValue;
use ulid::Ulid;
use url::Url;

fn org() -> IntegrationScope {
    IntegrationScope::Org(OrgId::new(Ulid::new()))
}

fn team() -> IntegrationScope {
    IntegrationScope::Team {
        org: OrgId::new(Ulid::new()),
        team: TeamId::new(Ulid::new()),
    }
}

fn key() -> IntegrationScope {
    IntegrationScope::Key {
        org: OrgId::new(Ulid::new()),
        team: TeamId::new(Ulid::new()),
        key: ApiKeyId::new(Ulid::new()),
    }
}

fn tenant_scopes() -> [(&'static str, IntegrationScope); 3] {
    [("org", org()), ("team", team()), ("key", key())]
}

fn factory(resolver: Arc<dyn NameResolver>, allow: &[&str]) -> EgressFactory {
    EgressFactory::new(
        Arc::new(HttpClients::with_resolver(HttpConfig::default(), resolver).unwrap()),
        EgressConfig {
            allow_private: allow.iter().map(|net| net.parse().unwrap()).collect(),
            request_timeout: Duration::from_secs(10),
        },
    )
}

fn plain_factory(allow: &[&str]) -> EgressFactory {
    factory(Arc::new(StaticResolver::default()), allow)
}

fn url(text: &str) -> Url {
    Url::parse(text).unwrap()
}

fn get(target: &str) -> http::Request<Bytes> {
    http::Request::get(target).body(Bytes::new()).unwrap()
}

fn ip(text: &str) -> IpAddr {
    text.parse().unwrap()
}

#[tokio::test]
async fn org_destination_to_private_range_is_refused() {
    let literals = [
        "https://10.0.0.5/",
        "https://172.16.0.1/",
        "https://192.168.1.1/",
        "https://100.64.0.1/",
        "https://127.0.0.1/",
        "https://[::1]/",
        "https://169.254.169.254/",
        "https://100.100.100.200/",
        "https://0.0.0.0/",
        "https://[::ffff:127.0.0.1]/",
        "https://[::ffff:10.0.0.1]/",
        "https://[::ffff:169.254.169.254]/",
        "https://[fd00:ec2::254]/",
        "https://[fe80::1]/",
        "https://[fc00::1]/",
        "https://2130706433/",
        "https://0x7f000001/",
        "https://0177.0.0.1/",
        "https://127.1/",
        "https://metadata.google.internal/",
        "https://METADATA.GOOGLE.INTERNAL./",
        "https://user:secret@example.com/",
        "ftp://example.com/",
    ];
    let everything = ["10.0.0.0/8", "127.0.0.0/8", "169.254.0.0/16", "::/0"];
    let factory = plain_factory(&everything);
    for (name, scope) in tenant_scopes() {
        for target in literals {
            let refused = factory.egress_for(&scope, &url(target), None);
            assert_eq!(
                refused.err(),
                Some(EgressError::Policy),
                "{name} destination {target} must be refused whatever the platform allows"
            );
            assert_eq!(
                factory.check_endpoint(&scope, &url(target), None),
                Err(EgressError::Policy),
                "the write-time check agrees for {name} {target}"
            );
        }
    }
}

#[tokio::test]
async fn hostname_resolving_to_a_private_address_is_refused_at_connect() {
    let resolver = StaticResolver::new(&[
        ("private.test", &[ip("10.0.0.1")]),
        ("mapped.test", &[ip("::ffff:127.0.0.1")]),
        ("metadata.test", &[ip("::ffff:169.254.169.254")]),
        ("mixed.test", &[ip("8.8.8.8"), ip("169.254.169.254")]),
    ]);
    let factory = factory(Arc::new(resolver), &[]);
    for (name, scope) in tenant_scopes() {
        for host in ["private.test", "mapped.test", "metadata.test", "mixed.test"] {
            let target = format!("https://{host}/");
            let egress = factory.egress_for(&scope, &url(&target), None).unwrap();
            let sent = egress.send(get(&target)).await;
            assert_eq!(
                sent.err(),
                Some(EgressError::Policy),
                "{name} {host} must be refused at connect, one bad answer refuses the name"
            );
        }
    }
}

#[tokio::test]
async fn global_destination_may_use_platform_allowlist_but_org_may_not() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let target = format!("http://127.0.0.1:{}/", fixture.port());
    let factory = plain_factory(&["127.0.0.0/8"]);

    let global = factory
        .egress_for(&IntegrationScope::Global, &url(&target), None)
        .unwrap();
    assert_eq!(global.send(get(&target)).await.unwrap().status, 200);
    assert_eq!(fixture.connections(), 1);

    for (name, scope) in tenant_scopes() {
        assert_eq!(
            factory.egress_for(&scope, &url(&target), None).err(),
            Some(EgressError::Policy),
            "{name} destination must not use the platform exception"
        );
    }
    assert_eq!(fixture.connections(), 1, "no tenant connection arrived");
}

#[tokio::test]
async fn platform_allowlist_never_lifts_link_local_or_metadata() {
    let factory = plain_factory(&["169.254.0.0/16", "100.100.100.200/32", "0.0.0.0/8", "::/0"]);
    for target in [
        "http://169.254.169.254/latest/meta-data/",
        "http://[::ffff:169.254.169.254]/",
        "http://100.100.100.200/",
        "http://0.0.0.0/",
        "http://[fe80::1]/",
        "http://[fd00:ec2::254]/",
        "http://metadata.google.internal/",
    ] {
        assert_eq!(
            factory
                .egress_for(&IntegrationScope::Global, &url(target), None)
                .err(),
            Some(EgressError::Policy),
            "{target}"
        );
    }
}

#[tokio::test]
async fn redirect_to_metadata_address_is_not_followed() {
    let target = HttpFixture::start(None).await.unwrap();
    let redirecting = HttpFixture::start(Some(format!("http://127.0.0.1:{}/", target.port())))
        .await
        .unwrap();
    let start = format!("http://127.0.0.1:{}/redirect", redirecting.port());
    let factory = plain_factory(&["127.0.0.0/8"]);
    let egress = factory
        .egress_for(&IntegrationScope::Global, &url(&start), None)
        .unwrap();

    let answer = egress.send(get(&start)).await.unwrap();

    assert_eq!(answer.status, 302);
    assert_eq!(target.connections(), 0, "the redirect was not followed");
    assert_eq!(
        classify::outcome(&answer, Timestamp::now()),
        Err(DeliveryError::PermanentBatch {
            reason: "redirect_refused"
        })
    );
}

struct Rebinding {
    calls: AtomicUsize,
    first: IpAddr,
    afterwards: IpAddr,
}

impl NameResolver for Rebinding {
    fn lookup(&self, _host: &str) -> Lookup {
        let answer = if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            self.first
        } else {
            self.afterwards
        };
        Box::pin(async move { Ok::<_, io::Error>(vec![answer]) })
    }
}

#[tokio::test]
async fn rebinding_after_validation_is_refused() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let resolver = Rebinding {
        calls: AtomicUsize::new(0),
        first: ip("127.0.0.1"),
        afterwards: ip("10.0.0.1"),
    };
    let factory = factory(Arc::new(resolver), &["127.0.0.0/8"]);
    let target = format!("http://rebind.test:{}/", fixture.port());
    let egress = factory
        .egress_for(&IntegrationScope::Global, &url(&target), None)
        .unwrap();

    assert_eq!(egress.send(get(&target)).await.unwrap().status, 200);
    let second = egress.send(get(&target)).await;

    assert_eq!(second.err(), Some(EgressError::Policy));
    assert_eq!(
        fixture.connections(),
        1,
        "the second send neither reused the first connection nor reached the new address"
    );
}

#[tokio::test]
async fn every_send_connects_afresh() {
    let fixture = HttpFixture::start(None).await.unwrap();
    let target = format!("http://127.0.0.1:{}/", fixture.port());
    let factory = plain_factory(&["127.0.0.0/8"]);
    let scope = IntegrationScope::Global;

    let first = factory.egress_for(&scope, &url(&target), None).unwrap();
    first.send(get(&target)).await.unwrap();
    first.send(get(&target)).await.unwrap();
    assert_eq!(fixture.connections(), 2, "one handle, two sends");

    let second = factory.egress_for(&scope, &url(&target), None).unwrap();
    second.send(get(&target)).await.unwrap();
    assert_eq!(
        fixture.connections(),
        3,
        "a retry gets a connection of its own"
    );
}

#[tokio::test]
async fn credential_requires_https_and_the_default_port() {
    let factory = plain_factory(&[]);
    let credential = Some(CredentialId::new(Ulid::new()));
    let scope = org();
    for (target, allowed) in [
        ("https://hooks.example.com/ingest", true),
        ("https://hooks.example.com:443/ingest", true),
        ("https://hooks.example.com:8443/ingest", false),
        ("http://hooks.example.com/ingest", false),
        ("http://hooks.example.com:443/ingest", false),
    ] {
        assert_eq!(
            factory
                .check_endpoint(&scope, &url(target), credential)
                .is_ok(),
            allowed,
            "{target}"
        );
        assert_eq!(
            factory.egress_for(&scope, &url(target), credential).is_ok(),
            allowed,
            "{target}"
        );
    }
    assert!(
        factory
            .check_endpoint(&scope, &url("https://hooks.example.com:8443/x"), None)
            .is_ok(),
        "without a credential another port is only subject to the address policy"
    );
}

#[tokio::test]
async fn credential_bound_egress_sends_only_to_its_origin() {
    let other = HttpFixture::start(None).await.unwrap();
    let factory = plain_factory(&["127.0.0.0/8"]);
    let credential = Some(CredentialId::new(Ulid::new()));
    let egress = factory
        .egress_for(
            &IntegrationScope::Global,
            &url("https://hooks.example.com/ingest"),
            credential,
        )
        .unwrap();

    let sent = egress
        .send(get(&format!("http://127.0.0.1:{}/", other.port())))
        .await;

    assert_eq!(sent.err(), Some(EgressError::Policy));
    assert_eq!(other.connections(), 0);
}

async fn serve(len: usize) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .unwrap();
    let addr = listener.local_addr().unwrap();
    let app = axum::Router::new().route(
        "/",
        axum::routing::get(move || async move { vec![b'x'; len] }),
    );
    let task = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (addr, task)
}

#[tokio::test]
async fn response_body_is_capped_at_one_mib() {
    let factory = plain_factory(&["127.0.0.0/8"]);
    for (len, fits) in [(RESPONSE_LIMIT, true), (RESPONSE_LIMIT + 1, false)] {
        let (addr, task) = serve(len).await;
        let target = format!("http://{addr}/");
        let egress = factory
            .egress_for(&IntegrationScope::Global, &url(&target), None)
            .unwrap();
        let answer = egress.send(get(&target)).await;
        match (fits, answer) {
            (true, Ok(answer)) => assert_eq!(answer.body.len(), RESPONSE_LIMIT),
            (false, Err(error)) => assert_eq!(error, EgressError::TooLarge),
            (fits, other) => panic!("fits={fits}: {other:?}"),
        }
        task.abort();
    }
}

fn now() -> Timestamp {
    "2026-11-07T12:00:00Z".parse().unwrap()
}

fn headers(retry_after: &str) -> HeaderMap {
    let mut map = HeaderMap::new();
    map.insert(RETRY_AFTER, retry_after.parse().unwrap());
    map
}

#[test]
fn classification_table() {
    let wait = Some(Duration::from_secs(7));
    let retry = |retry_after| DeliveryError::Retryable { retry_after };
    let batch = |reason| DeliveryError::PermanentBatch { reason };
    let event = |index| DeliveryError::PermanentEvent { index };
    let cases: [(u16, &[u8], DeliveryError); 30] = [
        (408, b"", retry(wait)),
        (429, b"", retry(wait)),
        (500, b"", retry(wait)),
        (502, b"", retry(wait)),
        (503, b"", retry(wait)),
        (599, b"", retry(wait)),
        (401, b"", batch("destination_unauthorized")),
        (403, b"", batch("destination_unauthorized")),
        (404, b"", batch("destination_not_found")),
        (301, b"", batch("redirect_refused")),
        (302, b"", batch("redirect_refused")),
        (307, b"", batch("redirect_refused")),
        (308, b"", batch("redirect_refused")),
        (400, br#"{"index": 3}"#, event(Some(3))),
        (400, b"{}", event(None)),
        (400, b"not json", event(None)),
        (400, br#"{"index": "3"}"#, event(None)),
        (400, br#"{"index": -1}"#, event(None)),
        (413, br#"{"index": 0}"#, event(Some(0))),
        (422, b"", event(None)),
        (402, b"", batch("destination_rejected")),
        (405, b"", batch("destination_rejected")),
        (409, b"", batch("destination_rejected")),
        (410, b"", batch("destination_rejected")),
        (451, b"", batch("destination_rejected")),
        (100, b"", batch("destination_rejected")),
        (199, b"", batch("destination_rejected")),
        (600, b"", batch("destination_rejected")),
        (200, b"", batch("destination_rejected")),
        (204, b"", batch("destination_rejected")),
    ];
    for (status, body, expected) in cases {
        assert_eq!(classify::response(status, wait, body), expected, "{status}");
    }
    for status in [200, 201, 204, 299] {
        let answer = EgressResponse {
            status,
            headers: HeaderMap::new(),
            body: Bytes::new(),
        };
        assert_eq!(classify::outcome(&answer, now()), Ok(()), "{status}");
    }
    let throttled = EgressResponse {
        status: 429,
        headers: headers("120"),
        body: Bytes::new(),
    };
    assert_eq!(
        classify::outcome(&throttled, now()),
        Err(retry(Some(Duration::from_secs(120))))
    );
}

#[test]
fn retry_after_reads_seconds_and_dates_and_ignores_the_rest() {
    let at = |value: &str| classify::retry_after(&headers(value), now());
    assert_eq!(at("120"), Some(Duration::from_secs(120)));
    assert_eq!(at(" 7 "), Some(Duration::from_secs(7)));
    assert_eq!(at("0"), Some(Duration::ZERO));
    assert_eq!(
        at("Sat, 07 Nov 2026 12:02:00 GMT"),
        Some(Duration::from_secs(120))
    );
    for ignored in [
        "Sat, 07 Nov 2026 11:59:00 GMT",
        "Sat, 07 Nov 2026 12:00:00 GMT",
        "-5",
        "1.5",
        "+5",
        "abc",
        "",
        "5 seconds",
        "Sat 07 Nov 2026",
        "2026-11-07T12:02:00Z",
    ] {
        assert_eq!(at(ignored), None, "{ignored:?}");
    }
    assert_eq!(classify::retry_after(&HeaderMap::new(), now()), None);
}

const SECRET: &str = "whsec-test-0123456789abcdef";
const NEXT: &str = "whsec-next-fedcba9876543210";
const BODY: &[u8] = br#"[{"seq":1}]"#;
const TOLERANCE: i64 = 300;

fn values(headers: &[(http::HeaderName, String)]) -> Vec<&str> {
    headers
        .iter()
        .filter(|(name, _)| *name == SIGNATURE)
        .map(|(_, value)| value.as_str())
        .collect()
}

#[test]
fn signature_roundtrip_and_stale_timestamp() {
    let signed = sink::sign(&SecretValue::new(SECRET), None, 1_000, BODY).unwrap();
    let [header] = values(&signed)[..] else {
        panic!("exactly one signature outside a rotation");
    };
    assert_eq!(
        verify_signature(SECRET.as_bytes(), header, BODY, 1_000, TOLERANCE),
        Ok(())
    );
    assert_eq!(
        verify_signature(
            SECRET.as_bytes(),
            header,
            BODY,
            1_000 + TOLERANCE,
            TOLERANCE
        ),
        Ok(())
    );
    assert_eq!(
        verify_signature(
            SECRET.as_bytes(),
            header,
            BODY,
            1_000 + TOLERANCE + 1,
            TOLERANCE
        ),
        Err(WebhookSigError::Stale)
    );
    assert_eq!(
        verify_signature(
            SECRET.as_bytes(),
            header,
            b"[{\"seq\":2}]",
            1_000,
            TOLERANCE
        ),
        Err(WebhookSigError::Mismatch)
    );
    assert_eq!(
        verify_signature(b"another-secret", header, BODY, 1_000, TOLERANCE),
        Err(WebhookSigError::Mismatch)
    );
    assert_eq!(
        sink::sign(&SecretValue::new(""), None, 1_000, BODY).err(),
        Some(WebhookSigError::EmptySecret),
        "a body is never sent unsigned"
    );
    assert_eq!(
        sink::sign(
            &SecretValue::new(SECRET),
            Some(&SecretValue::new("")),
            1_000,
            BODY
        )
        .err(),
        Some(WebhookSigError::EmptySecret)
    );
}

#[test]
fn two_secrets_verify_during_rotation() {
    let signed = sink::sign(
        &SecretValue::new(SECRET),
        Some(&SecretValue::new(NEXT)),
        2_000,
        BODY,
    )
    .unwrap();
    let all = values(&signed);
    assert_eq!(all.len(), 2, "one value per live secret");
    let accepts = |secret: &str| {
        all.iter()
            .any(|value| verify_signature(secret.as_bytes(), value, BODY, 2_000, TOLERANCE).is_ok())
    };
    assert!(accepts(SECRET), "a receiver still on the old secret");
    assert!(accepts(NEXT), "a receiver already on the new secret");
    assert!(!accepts("a-third-secret"));
}

#[test]
fn events_carry_stable_idempotency_headers() {
    let id = EventId::new(Ulid::new());
    let first = sink::event_headers(id);
    let again = sink::event_headers(id);
    assert_eq!(first, again, "a redelivery carries the same values");
    let find = |name: &http::HeaderName| {
        first
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, value)| value.clone())
    };
    assert_eq!(find(&IDEMPOTENCY_KEY), Some(id.to_string()));
    assert_eq!(find(&EVENT_ID), Some(id.to_string()));
    assert_ne!(
        sink::event_headers(EventId::new(Ulid::new())),
        first,
        "another event, another key"
    );
}
