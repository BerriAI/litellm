//! `api_http::auth::credentials` and `api_http::client_ip::request_context` (plan Task 9′, D4,
//! R-5).

use std::net::{IpAddr, SocketAddr};

use http::{HeaderMap, HeaderValue, Request};
use litellm_api_http::auth::credentials;
use litellm_api_http::client_ip::{TrustedProxies, request_context};
use litellm_app::auth::{AuthError, Credentials};
use litellm_util::secret::SecretValue;

const KEY_A: &str = "sk-aaaaaaaa-0123456789abcdef0123456789abcdef";
const KEY_B: &str = "sk-bbbbbbbb-0123456789abcdef0123456789abcdef";

fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
    let mut map = HeaderMap::new();
    for (name, value) in pairs {
        map.append(
            http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
            HeaderValue::from_str(value).unwrap(),
        );
    }
    map
}

fn bearer(token: &str) -> Credentials {
    Credentials::Bearer(SecretValue::new(token))
}

#[test]
fn conflicting_key_headers_are_rejected() {
    let both = headers(&[
        ("authorization", &format!("Bearer {KEY_A}")),
        ("x-litellm-api-key", KEY_B),
    ]);
    assert_eq!(credentials(&both), Err(AuthError::Unauthenticated));
    let same = headers(&[
        ("authorization", &format!("Bearer {KEY_A}")),
        ("x-litellm-api-key", KEY_A),
        ("x-api-key", KEY_A),
    ]);
    assert_eq!(credentials(&same), Ok(Some(bearer(KEY_A))));
    assert_eq!(credentials(&HeaderMap::new()), Ok(None));
    let api_vs_litellm = headers(&[("x-api-key", KEY_A), ("x-litellm-api-key", KEY_B)]);
    assert_eq!(
        credentials(&api_vs_litellm),
        Err(AuthError::Unauthenticated)
    );
    let repeated = headers(&[("x-api-key", KEY_A), ("x-api-key", KEY_B)]);
    assert_eq!(credentials(&repeated), Err(AuthError::Unauthenticated));
}

#[test]
fn each_key_header_is_read_on_its_own() {
    assert_eq!(
        credentials(&headers(&[("authorization", &format!("bearer  {KEY_A} "))])),
        Ok(Some(bearer(KEY_A)))
    );
    assert_eq!(
        credentials(&headers(&[("x-api-key", KEY_A)])),
        Ok(Some(Credentials::XApiKey(SecretValue::new(KEY_A))))
    );
    assert_eq!(
        credentials(&headers(&[("x-litellm-api-key", KEY_A)])),
        Ok(Some(Credentials::XLitellmApiKey(SecretValue::new(KEY_A))))
    );
    for malformed in [
        headers(&[("authorization", &format!("Basic {KEY_A}"))]),
        headers(&[("authorization", "Bearer ")]),
        headers(&[("authorization", "Bearer")]),
        headers(&[("x-api-key", "  ")]),
    ] {
        assert_eq!(credentials(&malformed), Err(AuthError::Unauthenticated));
    }
}

fn parts(pairs: &[(&str, &str)]) -> http::request::Parts {
    let mut builder = Request::builder().uri("/v1/chat/completions");
    for (name, value) in pairs {
        builder = builder.header(*name, *value);
    }
    builder.body(()).unwrap().into_parts().0
}

fn proxies() -> TrustedProxies {
    TrustedProxies {
        cidrs: vec!["10.0.0.0/8".parse().unwrap()],
        xff_hops: 1,
    }
}

fn names() -> Vec<String> {
    vec![
        "X-Forwarded-User".to_owned(),
        "x-forwarded-email".to_owned(),
    ]
}

#[test]
fn untrusted_peer_gets_no_identity_headers() {
    let peer = SocketAddr::from(([198, 51, 100, 7], 51_000));
    let ctx = request_context(
        &parts(&[
            ("x-forwarded-user", "alice"),
            ("x-forwarded-for", "203.0.113.9"),
        ]),
        peer,
        &proxies(),
        "/v1/chat/completions",
        &names(),
        &[],
    );
    assert!(ctx.identity_headers.is_empty());
    assert!(!ctx.trusted_peer);
    assert_eq!(ctx.client_ip, peer.ip());
    assert_eq!(ctx.peer, peer.ip());
    assert_eq!(ctx.route, "/v1/chat/completions");
}

#[test]
fn trusted_peer_forwards_client_ip_and_identity_headers() {
    let peer = SocketAddr::from(([10, 0, 0, 2], 51_000));
    let ctx = request_context(
        &parts(&[
            ("x-forwarded-user", "alice"),
            ("x-forwarded-email", "a@example.com"),
            ("x-forwarded-email", "b@example.com"),
            ("x-forwarded-groups", "admins"),
            ("x-forwarded-for", "1.2.3.4, 203.0.113.9"),
        ]),
        peer,
        &proxies(),
        "/v1/models",
        &names(),
        &[],
    );
    assert!(ctx.trusted_peer);
    assert_eq!(ctx.client_ip, IpAddr::from([203, 0, 113, 9]));
    // Only configured names, and a header sent twice is ambiguous and dropped.
    assert_eq!(
        ctx.identity_headers.into_iter().collect::<Vec<_>>(),
        vec![("x-forwarded-user".to_owned(), "alice".to_owned())]
    );
    let mapped = SocketAddr::new("::ffff:10.0.0.2".parse().unwrap(), 51_000);
    let ctx = request_context(
        &parts(&[("x-forwarded-for", "203.0.113.9")]),
        mapped,
        &proxies(),
        "/v1/models",
        &names(),
        &[],
    );
    assert!(ctx.trusted_peer);
    assert_eq!(ctx.peer, IpAddr::from([10, 0, 0, 2]));
    assert_eq!(ctx.client_ip, IpAddr::from([203, 0, 113, 9]));
}

#[test]
fn secrets_never_reach_debug_output() {
    let creds = credentials(&headers(&[("x-api-key", KEY_A)])).unwrap();
    assert!(!format!("{creds:?}").contains(KEY_A));
    let token = "oauth2-proxy-access-token-value";
    let ctx = request_context(
        &parts(&[("x-forwarded-access-token", token)]),
        SocketAddr::from(([10, 0, 0, 2], 51_000)),
        &proxies(),
        "/v1/models",
        &["x-forwarded-access-token".to_owned()],
        &[],
    );
    assert_eq!(ctx.identity_headers.len(), 1);
    let shown = format!("{ctx:?}");
    assert!(shown.contains("x-forwarded-access-token"), "{shown}");
    assert!(!shown.contains(token), "{shown}");
}

#[test]
fn webhook_headers_and_method_are_collected_from_any_peer() {
    let mut builder = Request::builder()
        .method("PUT")
        .uri("/v1/models")
        .header("x-tenant", "acme")
        .header("x-other", "once")
        .header("x-other", "twice")
        .header("x-unlisted", "no");
    builder = builder.header("x-forwarded-user", "alice");
    let request_parts = builder.body(()).unwrap().into_parts().0;
    let ctx = request_context(
        &request_parts,
        SocketAddr::from(([198, 51, 100, 7], 51_000)),
        &proxies(),
        "/v1/models",
        &names(),
        &["X-Tenant".to_owned(), "x-other".to_owned()],
    );
    assert!(!ctx.trusted_peer);
    assert!(ctx.identity_headers.is_empty());
    assert_eq!(ctx.method, "PUT");
    assert_eq!(
        ctx.webhook_headers.into_iter().collect::<Vec<_>>(),
        vec![("x-tenant".to_owned(), "acme".to_owned())],
        "an unlisted header is not collected and a header sent twice is ambiguous"
    );
}
