use std::collections::BTreeSet;

use litellm_domain::controls::is_never_forwarded;
use litellm_domain::passthrough::headers::{
    ProviderHeaderDecl, UpstreamHeaders, content_type, request_headers, response_headers,
};
use litellm_util::secret::SecretValue;

fn h(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(n, v)| ((*n).to_owned(), (*v).to_owned()))
        .collect()
}

fn names(headers: &UpstreamHeaders) -> Vec<&str> {
    headers.forwarded.iter().map(|(n, _)| n.as_str()).collect()
}

fn allow(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|n| (*n).to_owned()).collect()
}

#[test]
fn client_auth_headers_never_reach_upstream() {
    let inbound = h(&[
        ("Authorization", "Bearer gw-secret"),
        ("x-api-key", "gw-secret"),
        ("api-key", "gw-secret"),
        ("Cookie", "sid=1"),
        ("proxy-authorization", "x"),
        ("x-forwarded-for", "1.2.3.4"),
        ("forwarded", "for=1.2.3.4"),
        ("via", "1.1 proxy"),
        ("host", "gateway"),
        ("connection", "x-custom"),
        ("x-custom", "listed by connection"),
        ("transfer-encoding", "chunked"),
        ("x-trace", "kept only when allowed"),
    ]);
    let out = request_headers(
        &inbound,
        &ProviderHeaderDecl::default(),
        &allow(&[]),
        &[],
        0,
    );
    assert!(out.forwarded.is_empty(), "{:?}", names(&out));
}

#[test]
fn allowlisted_header_cannot_override_client_credential_floor() {
    let inbound = h(&[
        ("authorization", "Bearer gw-secret"),
        ("cookie", "sid=1"),
        ("x-forwarded-host", "gateway"),
        ("x-custom", "ok"),
        ("connection", "x-hop"),
        ("x-hop", "no"),
    ]);
    let decl = ProviderHeaderDecl::new(&["authorization", "x-hop"], &["x-forwarded-"]);
    let allowed = allow(&[
        "authorization",
        "cookie",
        "x-forwarded-host",
        "x-custom",
        "x-hop",
    ]);
    let out = request_headers(&inbound, &decl, &allowed, &[], 0);
    assert_eq!(names(&out), vec!["x-custom"]);
}

#[test]
fn provider_declared_signing_headers_pass_through() {
    let inbound = h(&[
        ("x-goog-api-client", "a"),
        ("X-Amz-Date", "20250101T000000Z"),
        ("x-ms-version", "2024"),
        ("anthropic-version", "2023-06-01"),
        ("x-undeclared", "dropped"),
    ]);
    let decl = ProviderHeaderDecl::new(&["anthropic-version"], &["x-goog-", "x-amz-", "x-ms-"]);
    let out = request_headers(&inbound, &decl, &allow(&[]), &[], 0);
    assert_eq!(
        names(&out),
        vec![
            "x-goog-api-client",
            "x-amz-date",
            "x-ms-version",
            "anthropic-version"
        ]
    );
    assert!(
        is_never_forwarded("x-goog-api-client") && is_never_forwarded("x-amz-date"),
        "the P3 floor strips signing headers, so a passthrough must not reuse it"
    );
}

#[test]
fn content_type_is_rederived_and_multipart_boundary_kept() {
    let inbound = h(&[
        (
            "content-type",
            "multipart/form-data; boundary=----abc123; foo=bar",
        ),
        ("content-length", "999999"),
    ]);
    let out = request_headers(
        &inbound,
        &ProviderHeaderDecl::default(),
        &allow(&[]),
        &[],
        42,
    );
    assert_eq!(
        out.forwarded,
        h(&[
            ("content-type", "multipart/form-data; boundary=----abc123"),
            ("content-length", "42")
        ])
    );
    assert_eq!(
        content_type("Application/JSON; charset=utf-8; evil=1").as_deref(),
        Some("application/json; charset=utf-8")
    );
    assert_eq!(content_type("multipart/form-data"), None);
    assert_eq!(content_type("multipart/form-data; boundary=a\r\nb"), None);
    assert_eq!(content_type("not a type"), None);
    let none = request_headers(
        &h(&[("content-length", "5")]),
        &ProviderHeaderDecl::default(),
        &allow(&[]),
        &[],
        0,
    );
    assert!(none.forwarded.is_empty());
}

#[test]
fn set_cookie_and_hop_by_hop_response_headers_are_stripped() {
    let upstream = h(&[
        ("Set-Cookie", "sid=up"),
        ("connection", "x-private"),
        ("x-private", "listed"),
        ("keep-alive", "timeout=5"),
        ("transfer-encoding", "chunked"),
        ("server", "nginx"),
        ("X-Powered-By", "php"),
        ("content-length", "10"),
        ("content-type", "application/json"),
        ("x-request-id", "abc"),
    ]);
    assert_eq!(
        response_headers(&upstream),
        h(&[
            ("content-type", "application/json"),
            ("x-request-id", "abc")
        ])
    );
}

#[test]
fn injected_credential_overrides_a_same_named_client_header() {
    let inbound = h(&[
        ("x-api-key", "client"),
        ("anthropic-beta", "b"),
        ("x-custom", "c"),
    ]);
    let decl = ProviderHeaderDecl::new(&["x-api-key", "anthropic-beta"], &[]);
    let injected = [(
        "X-Api-Key".to_owned(),
        SecretValue::new("gateway-credential"),
    )];
    let out = request_headers(&inbound, &decl, &allow(&["x-custom"]), &injected, 0);
    assert_eq!(names(&out), vec!["anthropic-beta", "x-custom"]);
    assert_eq!(out.injected.len(), 1);
    assert_eq!(out.injected[0].0, "x-api-key");
    assert_eq!(out.injected[0].1.expose(), "gateway-credential");
    assert!(!format!("{out:?}").contains("gateway-credential"));
}

#[test]
fn every_credential_header_the_edge_accepts_stays_at_the_gateway() {
    use axum::http::{HeaderMap, HeaderName, HeaderValue};
    use litellm_domain::passthrough::headers::INBOUND_CREDENTIAL_HEADERS;

    let read = |name: &str| {
        let mut map = HeaderMap::new();
        let value = if name == "authorization" {
            "Bearer tok"
        } else {
            "tok"
        };
        map.insert(
            HeaderName::from_bytes(name.as_bytes()).unwrap(),
            HeaderValue::from_static(value),
        );
        litellm_api_http::auth::credentials(&map).unwrap().is_some()
    };
    for name in INBOUND_CREDENTIAL_HEADERS {
        assert!(
            read(name),
            "{name} is on the list but the edge does not read it"
        );
    }
    for candidate in [
        "authorization",
        "x-api-key",
        "x-litellm-api-key",
        "x-goog-api-key",
        "api-key",
        "anthropic-api-key",
        "ocp-apim-subscription-key",
        "cookie",
    ] {
        assert!(
            !read(candidate) || INBOUND_CREDENTIAL_HEADERS.contains(&candidate),
            "the edge reads {candidate} as a credential but the passthrough floor does not know it"
        );
    }

    let decls = [
        ProviderHeaderDecl::default(),
        ProviderHeaderDecl::new(&[], &["x-goog-"]),
        ProviderHeaderDecl::new(&[], &["x-"]),
        ProviderHeaderDecl::new(&[], &[""]),
    ];
    for name in INBOUND_CREDENTIAL_HEADERS {
        let inbound = h(&[(name, "client-secret"), ("x-goog-user-project", "p")]);
        for decl in decls.iter().chain([&ProviderHeaderDecl::new(&[name], &[])]) {
            for allowed in [allow(&[]), allow(&[name])] {
                let out = request_headers(&inbound, decl, &allowed, &[], 0);
                assert!(
                    !out.forwarded.iter().any(|(n, _)| n == name),
                    "{name} left the gateway: {:?}",
                    names(&out)
                );
            }
        }
    }
    let goog = request_headers(
        &h(&[("x-goog-api-key", "k"), ("x-goog-user-project", "p")]),
        &ProviderHeaderDecl::new(&[], &["x-goog-"]),
        &allow(&[]),
        &[],
        0,
    );
    assert_eq!(names(&goog), vec!["x-goog-user-project"]);
}

#[test]
fn gateway_response_headers_never_cross_the_passthrough() {
    let upstream = h(&[
        ("X-LiteLLM-Deployment", "01ARZ3NDEKTSV4RRFFQ69G5FAV"),
        ("x-litellm-response-cost", "0.000001"),
        ("x-litellm-fallback", "true"),
        ("x-other", "kept"),
    ]);
    assert_eq!(response_headers(&upstream), h(&[("x-other", "kept")]));
}
