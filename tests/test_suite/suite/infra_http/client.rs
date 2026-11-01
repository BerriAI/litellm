use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::net::IpAddr;
use std::sync::Arc;

use bytes::Bytes;
use ipnet::IpNet;
use litellm_infra_http::{
    ClientIdentity, HttpClients, HttpConfig, HttpError, OutboundClient, PolicyViolation, PoolKey,
    TlsProfile, UrlPolicy,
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
