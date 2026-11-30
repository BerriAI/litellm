use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::net::IpAddr;
use std::sync::Arc;

use bytes::Bytes;
use ipnet::IpNet;
use litellm_infra_http::{
    ClientIdentity, HttpClients, HttpConfig, HttpError, OutboundClient, PolicyViolation, PoolKey,
    TlsProfile, TrustRoots, UrlPolicy,
};
use litellm_test_suite::http_fixture::{
    BIG_BODY_LEN, HttpFixture, StaticResolver, generate_identity,
};
use litellm_test_suite::{dist_dir, live};
use litellm_util::secret::SecretValue;

fn loopback_v4() -> UrlPolicy {
    let net: IpNet = "127.0.0.0/8".parse().unwrap();
    UrlPolicy::with_allowed(vec![net])
}

fn key(origin: &str, credential: Option<&str>) -> PoolKey {
    PoolKey {
        purpose: "test".to_owned(),
        origin: origin.to_owned(),
        tls: TlsProfile::Default,
        credential: credential.map(str::to_owned),
    }
}

fn client(clients: &HttpClients, policy: UrlPolicy) -> OutboundClient {
    clients
        .client(key("http://127.0.0.1:0", None), policy)
        .unwrap()
}

fn get(uri: &str) -> http::Request<Bytes> {
    http::Request::get(uri).body(Bytes::new()).unwrap()
}

fn hash_of(k: &PoolKey) -> u64 {
    let mut h = DefaultHasher::new();
    k.hash(&mut h);
    h.finish()
}

#[test]
fn pool_keys_with_same_identity_share_a_client() {
    let dir = dist_dir("infra_http_pool_keys").unwrap();
    let (cert_a, key_a) = generate_identity(&dir, "a").unwrap();
    let (cert_b, key_b) = generate_identity(&dir, "b").unwrap();
    let identity = |cert: &[u8], key: &str| {
        Arc::new(ClientIdentity::from_pem(cert, &SecretValue::new(key)).unwrap())
    };
    let pool_key = |id: Arc<ClientIdentity>| PoolKey {
        tls: TlsProfile::ClientIdentity(id),
        ..key("https://example.com:443", Some("c1"))
    };
    let a1 = identity(&cert_a, &key_a);
    let a2 = identity(&cert_a, &key_a);
    assert_eq!(a1.fingerprint(), a2.fingerprint());
    assert!(!format!("{a1:?}").contains("PRIVATE KEY"));
    let k1 = pool_key(a1);
    let k2 = pool_key(a2);
    assert_eq!(k1, k2);
    assert_eq!(hash_of(&k1), hash_of(&k2));
    let kb = pool_key(identity(&cert_b, &key_b));
    assert_ne!(k1, kb);
    assert_ne!(k1, key("https://example.com:443", Some("c1")));
    assert!(matches!(
        ClientIdentity::from_pem(b"not a pem", &SecretValue::new("nor this")),
        Err(HttpError::Tls(_))
    ));
}

#[tokio::test]
async fn resolver_rejects_names_resolving_to_private_ips() {
    let server = HttpFixture::start(None).await.unwrap();
    let clients = HttpClients::new(HttpConfig::default()).unwrap();
    let err = client(&clients, UrlPolicy::public_only())
        .send(get(&format!("http://localhost:{}/", server.port())))
        .await
        .unwrap_err();
    assert!(
        matches!(err, HttpError::Policy(PolicyViolation::PrivateAddress(_))),
        "{err:?}"
    );
    assert_eq!(server.connections(), 0);
}

#[tokio::test]
async fn ip_literal_internal_url_is_rejected_before_connecting() {
    let server = HttpFixture::start(None).await.unwrap();
    let clients = HttpClients::new(HttpConfig::default()).unwrap();
    let err = client(&clients, UrlPolicy::public_only())
        .send(get(&format!("http://127.0.0.1:{}/", server.port())))
        .await
        .unwrap_err();
    assert!(
        matches!(err, HttpError::Policy(PolicyViolation::PrivateAddress(_))),
        "{err:?}"
    );
    assert_eq!(server.connections(), 0);
}

#[tokio::test]
async fn permitted_address_is_reached() {
    let server = HttpFixture::start(None).await.unwrap();
    let clients = HttpClients::new(HttpConfig::default()).unwrap();
    let resp = client(&clients, loopback_v4())
        .send(get(&format!("http://127.0.0.1:{}/", server.port())))
        .await
        .unwrap();
    assert_eq!(resp.status, http::StatusCode::OK);
    assert_eq!(
        resp.bytes_limited(64).await.unwrap(),
        Bytes::from_static(b"ok")
    );
    assert_eq!(server.connections(), 1);
}

#[tokio::test]
async fn connection_is_pinned_to_the_checked_answer() {
    // `pinned.test` has no system DNS answer: reaching the server proves the socket used the
    // address the policy resolver checked, with no second resolution.
    let server = HttpFixture::start(None).await.unwrap();
    let loopback: IpAddr = "127.0.0.1".parse().unwrap();
    let resolver = StaticResolver::new(&[("pinned.test", &[loopback])]);
    let clients = HttpClients::with_resolver(HttpConfig::default(), Arc::new(resolver)).unwrap();
    let resp = client(&clients, loopback_v4())
        .send(get(&format!("http://pinned.test:{}/", server.port())))
        .await
        .unwrap();
    assert_eq!(resp.status, http::StatusCode::OK);
    assert_eq!(server.connections(), 1);
}

#[tokio::test]
async fn one_internal_answer_rejects_the_whole_name() {
    let server = HttpFixture::start(None).await.unwrap();
    let loopback: IpAddr = "127.0.0.1".parse().unwrap();
    let internal: IpAddr = "10.0.0.1".parse().unwrap();
    let resolver =
        StaticResolver::new(&[("mixed.test", &[loopback, internal]), ("empty.test", &[])]);
    let clients = HttpClients::with_resolver(HttpConfig::default(), Arc::new(resolver)).unwrap();
    let outbound = client(&clients, loopback_v4());
    let err = outbound
        .send(get(&format!("http://mixed.test:{}/", server.port())))
        .await
        .unwrap_err();
    assert!(
        matches!(err, HttpError::Policy(PolicyViolation::PrivateAddress(ip)) if ip == internal),
        "{err:?}"
    );
    let err = outbound
        .send(get(&format!("http://empty.test:{}/", server.port())))
        .await
        .unwrap_err();
    assert!(
        matches!(err, HttpError::Policy(PolicyViolation::NoAddresses)),
        "{err:?}"
    );
    assert_eq!(server.connections(), 0);
}

#[tokio::test]
async fn redirects_are_not_followed() {
    let target = HttpFixture::start(None).await.unwrap();
    let origin = HttpFixture::start(Some(format!("http://127.0.0.1:{}/", target.port())))
        .await
        .unwrap();
    let clients = HttpClients::new(HttpConfig::default()).unwrap();
    let resp = client(&clients, loopback_v4())
        .send(get(&format!("http://127.0.0.1:{}/redirect", origin.port())))
        .await
        .unwrap();
    assert_eq!(resp.status, http::StatusCode::FOUND);
    assert_eq!(origin.connections(), 1);
    assert_eq!(target.connections(), 0);
}

#[tokio::test]
async fn credential_bound_client_refuses_other_origin() {
    let a = HttpFixture::start(None).await.unwrap();
    let b = HttpFixture::start(None).await.unwrap();
    let clients = HttpClients::new(HttpConfig::default()).unwrap();
    let origin_a = format!("http://127.0.0.1:{}", a.port());
    let bound = clients
        .client(key(&origin_a, Some("c1")), loopback_v4())
        .unwrap();
    let err = bound
        .send(get(&format!("http://127.0.0.1:{}/", b.port())))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, HttpError::OriginMismatch { expected, .. } if *expected == origin_a),
        "{err:?}"
    );
    assert_eq!(b.connections(), 0);
    let resp = bound.send(get(&format!("{origin_a}/"))).await.unwrap();
    assert_eq!(resp.status, http::StatusCode::OK);
}

#[tokio::test]
async fn userinfo_url_is_rejected_before_connecting() {
    let server = HttpFixture::start(None).await.unwrap();
    let clients = HttpClients::new(HttpConfig::default()).unwrap();
    let err = client(&clients, loopback_v4())
        .send(get(&format!("http://u:p@127.0.0.1:{}/", server.port())))
        .await
        .unwrap_err();
    assert!(
        matches!(err, HttpError::Policy(PolicyViolation::Userinfo)),
        "{err:?}"
    );
    assert_eq!(server.connections(), 0);
}

#[tokio::test]
async fn body_limit_is_enforced() {
    let server = HttpFixture::start(None).await.unwrap();
    let clients = HttpClients::new(HttpConfig::default()).unwrap();
    let outbound = client(&clients, loopback_v4());
    let uri = format!("http://127.0.0.1:{}/big", server.port());
    let err = outbound
        .send(get(&uri))
        .await
        .unwrap()
        .bytes_limited(1024)
        .await
        .unwrap_err();
    assert!(
        matches!(err, HttpError::BodyTooLarge { max: 1024 }),
        "{err:?}"
    );
    let body = outbound
        .send(get(&uri))
        .await
        .unwrap()
        .bytes_limited(BIG_BODY_LEN)
        .await
        .unwrap();
    assert_eq!(body.len(), BIG_BODY_LEN);
}

#[tokio::test]
async fn public_https_request_succeeds() {
    if live::require(
        "infra_http::client::public_https_request_succeeds",
        &["LITELLM_TEST_NETWORK"],
    )
    .unwrap()
    .is_none()
    {
        return;
    }
    let clients = HttpClients::new(HttpConfig::default()).unwrap();
    let resp = clients
        .client(
            key("https://example.com:443", None),
            UrlPolicy::public_only(),
        )
        .unwrap()
        .send(get("https://example.com/"))
        .await
        .unwrap();
    assert_eq!(resp.status, http::StatusCode::OK);
}

fn proxied(proxy: &str, resolver: StaticResolver) -> HttpClients {
    let cfg = HttpConfig {
        proxy: Some(url::Url::parse(proxy).unwrap()),
        ..HttpConfig::default()
    };
    HttpClients::with_resolver(cfg, Arc::new(resolver)).unwrap()
}

#[tokio::test]
async fn proxy_mode_still_rejects_internal_literals_and_denied_names() {
    let proxy = HttpFixture::start(None).await.unwrap();
    let clients = proxied(
        &format!("http://127.0.0.1:{}", proxy.port()),
        StaticResolver::default(),
    );
    let outbound = client(&clients, UrlPolicy::public_only());
    for uri in [
        "http://10.0.0.1/",
        "http://[::1]/",
        "http://metadata/",
        "http://metadata.google.internal/",
        "http://instance-data/",
    ] {
        let err = outbound.send(get(uri)).await.unwrap_err();
        assert!(matches!(err, HttpError::Policy(_)), "{uri}: {err:?}");
    }
    assert_eq!(proxy.connections(), 0);
}

#[tokio::test]
async fn proxy_mode_leaves_target_resolution_to_the_proxy() {
    // `unknown.test` has no answer anywhere and `proxy.test` resolves to loopback: the request
    // reaching the proxy proves the target was not resolved locally and the proxy host is
    // exempt from the policy (D19).
    let proxy = HttpFixture::start(None).await.unwrap();
    let loopback: IpAddr = "127.0.0.1".parse().unwrap();
    let clients = proxied(
        &format!("http://proxy.test:{}", proxy.port()),
        StaticResolver::new(&[("proxy.test", &[loopback])]),
    );
    client(&clients, UrlPolicy::public_only())
        .send(get("http://unknown.test/"))
        .await
        .unwrap();
    assert_eq!(proxy.connections(), 1);
}

const CHILD_TARGET_VAR: &str = "LITELLM_TEST_INFRA_HTTP_CHILD_TARGET";

#[tokio::test]
async fn environment_proxy_variables_are_ignored() {
    // Child role: runs with HTTP_PROXY etc. set by the parent and sends one direct request.
    if let Ok(target) = std::env::var(CHILD_TARGET_VAR) {
        let clients = HttpClients::new(HttpConfig::default()).unwrap();
        let resp = client(&clients, loopback_v4())
            .send(get(&format!("{target}/")))
            .await
            .unwrap();
        assert_eq!(resp.status, http::StatusCode::OK);
        return;
    }
    // Parent role: the environment is per process, so the child gets the proxy variables
    // without mutating this test process.
    let proxy = HttpFixture::start(None).await.unwrap();
    let target = HttpFixture::start(None).await.unwrap();
    let proxy_url = format!("http://127.0.0.1:{}", proxy.port());
    let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
    child
        .args([
            "infra_http::client::environment_proxy_variables_are_ignored",
            "--exact",
            "--nocapture",
        ])
        .env(
            CHILD_TARGET_VAR,
            format!("http://127.0.0.1:{}", target.port()),
        )
        .env_remove("NO_PROXY")
        .env_remove("no_proxy")
        .kill_on_drop(true);
    for var in [
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ] {
        child.env(var, &proxy_url);
    }
    let out = tokio::time::timeout(std::time::Duration::from_secs(60), child.output())
        .await
        .expect("child test process timed out after 60s")
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "child failed: {stdout}");
    assert!(stdout.contains("1 passed"), "{stdout}");
    assert_eq!(proxy.connections(), 0);
    assert_eq!(target.connections(), 1);
}

#[tokio::test]
async fn equal_keys_reuse_the_pooled_connection() {
    let server = HttpFixture::start(None).await.unwrap();
    let clients = HttpClients::new(HttpConfig::default()).unwrap();
    let uri = format!("http://127.0.0.1:{}/", server.port());
    for _ in 0..2 {
        let resp = client(&clients, loopback_v4())
            .send(get(&uri))
            .await
            .unwrap();
        assert_eq!(
            resp.bytes_limited(64).await.unwrap(),
            Bytes::from_static(b"ok")
        );
    }
    assert_eq!(server.connections(), 1);
}

#[test]
fn non_canonical_pool_origins_are_rejected() {
    let clients = HttpClients::new(HttpConfig::default()).unwrap();
    for origin in [
        "not a url",
        "http://example.com",
        "HTTP://example.com:80",
        "http://example.com:80/",
        "http://user@example.com:80",
        "file:///etc",
    ] {
        let result = clients.client(key(origin, Some("c1")), UrlPolicy::public_only());
        assert!(matches!(result, Err(HttpError::Build(_))), "{origin}");
    }
    assert!(
        clients
            .client(key("http://[::1]:8080", None), UrlPolicy::public_only())
            .is_ok()
    );
}

#[tokio::test]
async fn caller_supplied_host_header_is_rejected() {
    let server = HttpFixture::start(None).await.unwrap();
    let clients = HttpClients::new(HttpConfig::default()).unwrap();
    let req = http::Request::get(format!("http://127.0.0.1:{}/", server.port()))
        .header(http::header::HOST, "SECRET-HOST.internal")
        .body(Bytes::new())
        .unwrap();
    let err = client(&clients, loopback_v4()).send(req).await.unwrap_err();
    assert!(matches!(err, HttpError::Request(_)), "{err:?}");
    assert!(!format!("{err} {err:?}").contains("SECRET-HOST"));
    assert_eq!(server.connections(), 0);
}

fn assert_no_secret(text: String) {
    assert!(!text.contains("SECRET-123"), "leaked: {text}");
}

#[tokio::test]
async fn errors_and_responses_never_contain_the_request_url() {
    let closed_port = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    };
    let clients = HttpClients::new(HttpConfig::default()).unwrap();
    let outbound = client(&clients, loopback_v4());
    let err = outbound
        .send(get(&format!(
            "http://127.0.0.1:{closed_port}/x?key=SECRET-123#SECRET-123"
        )))
        .await
        .unwrap_err();
    assert!(matches!(err, HttpError::Connect(_)), "{err:?}");
    assert_no_secret(format!("{err} {err:?}"));
    for uri in ["/x?key=SECRET-123", "http://u:SECRET-123@127.0.0.1:1/"] {
        let err = outbound.send(get(uri)).await.unwrap_err();
        assert_no_secret(format!("{err} {err:?}"));
    }
    let server = HttpFixture::start(None).await.unwrap();
    let resp = outbound
        .send(get(&format!(
            "http://127.0.0.1:{}/?key=SECRET-123",
            server.port()
        )))
        .await
        .unwrap();
    assert_no_secret(format!("{resp:?}"));
}

#[test]
fn proxy_userinfo_is_rejected_without_echo() {
    let cfg = HttpConfig {
        proxy: Some(url::Url::parse("http://user:SECRET-PW@127.0.0.1:3128").unwrap()),
        ..HttpConfig::default()
    };
    let err = HttpClients::new(cfg).unwrap_err();
    assert!(matches!(err, HttpError::Build(_)), "{err:?}");
    let text = format!("{err} {err:?}");
    assert!(
        !text.contains("SECRET-PW") && !text.contains("user:"),
        "{text}"
    );
}

#[test]
fn config_debug_prints_only_the_proxy_origin() {
    let cfg = HttpConfig {
        proxy: Some(
            url::Url::parse("http://user:SECRET-PW@proxy.example:3128/path?q=SECRET-Q#SECRET-F")
                .unwrap(),
        ),
        ..HttpConfig::default()
    };
    let text = format!("{cfg:?}");
    assert!(text.contains("http://proxy.example:3128"), "{text}");
    for leaked in ["SECRET", "user:", "/path"] {
        assert!(!text.contains(leaked), "{leaked} in {text}");
    }
}

#[test]
fn extra_trust_roots_key_the_pool_by_their_content() {
    let dir = dist_dir("infra_http_trust_roots").unwrap();
    let (cert_a, _) = generate_identity(&dir, "root-a").unwrap();
    let (cert_b, _) = generate_identity(&dir, "root-b").unwrap();
    let roots = |pem: &[u8]| Arc::new(TrustRoots::from_pem(pem).unwrap());
    let pool_key = |roots: Arc<TrustRoots>| PoolKey {
        tls: TlsProfile::ExtraRoots(roots),
        ..key("https://gigachat.example:443", Some("c1"))
    };
    let k1 = pool_key(roots(&cert_a));
    let k2 = pool_key(roots(&cert_a));
    assert_eq!(k1, k2);
    assert_eq!(hash_of(&k1), hash_of(&k2));
    assert_ne!(k1, pool_key(roots(&cert_b)));
    assert_ne!(k1, key("https://gigachat.example:443", Some("c1")));
    assert!(!format!("{:?}", roots(&cert_a)).contains("BEGIN CERTIFICATE"));
}

#[test]
fn trust_roots_refuse_what_is_not_a_bounded_bundle_of_certificates() {
    let dir = dist_dir("infra_http_trust_roots_refused").unwrap();
    let (cert, key_pem) = generate_identity(&dir, "root").unwrap();
    assert!(TrustRoots::from_pem(&cert).is_ok());
    let mut bundle = cert.clone();
    bundle.extend_from_slice(&cert);
    assert!(TrustRoots::from_pem(&bundle).is_ok());
    for pem in [
        Vec::new(),
        b"not a pem".to_vec(),
        key_pem.into_bytes(),
        vec![b'#'; TrustRoots::MAX_PEM_BYTES + 1],
    ] {
        assert!(
            matches!(TrustRoots::from_pem(&pem), Err(HttpError::Tls(_))),
            "{} bytes",
            pem.len()
        );
    }
    let mut exact = cert.clone();
    exact.resize(TrustRoots::MAX_PEM_BYTES, b'\n');
    assert!(TrustRoots::from_pem(&exact).is_ok());
    let mut padded = cert;
    padded.resize(TrustRoots::MAX_PEM_BYTES + 1, b'\n');
    assert!(matches!(
        TrustRoots::from_pem(&padded),
        Err(HttpError::Tls(_))
    ));
}
