use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::ids::{McpServerId, OAuthClientId};
use litellm_domain::mcp::name::Prefix;
use litellm_domain::mcp::session::RouteScope;
use litellm_domain::oauth::client::{
    ClientKind, RegistrationInvalid, RegistrationRequest, cimd_client_id_valid,
    validate_registration,
};
use litellm_domain::oauth::device::{
    PollVerdict, UserCode, expires_in, slow_down, user_code_alphabet,
};
use litellm_domain::oauth::grant::{
    AUTH_CODE_TTL, GrantKind, GrantRow, MANUAL_CODE_TTL, RefreshOutcome, access_ttl,
    classify_refresh, refresh_ttl,
};
use litellm_domain::oauth::pkce::{
    challenge_s256, valid_challenge_method, valid_verifier, verify_s256,
};
use litellm_domain::oauth::redirect::{
    OriginPattern, RedirectInvalid, RedirectPolicy, exact_match, is_trusted, validate_shape,
};
use litellm_domain::oauth::scope::{
    OAuthScope, audience_for, audience_ok, encode_upstream, minimize,
};
use ulid::Ulid;
use url::Url;

fn at(secs: i64) -> Timestamp {
    Timestamp::from_second(1_793_491_200 + secs).unwrap()
}

fn policy() -> RedirectPolicy {
    RedirectPolicy {
        gateway_origin: Url::parse("https://gw.example.com").unwrap(),
        trusted_https: [
            "app.example.org",
            "*.corp.example.net",
            "tools.example.io:8443",
        ]
        .iter()
        .map(|p| OriginPattern::parse(p).unwrap())
        .collect(),
        native_callbacks: vec!["cursor://anysphere.cursor-mcp/oauth/callback".to_owned()],
    }
}

fn trusted(raw: &str) -> bool {
    validate_shape(raw)
        .map(|url| is_trusted(&policy(), raw, &url))
        .unwrap_or(false)
}

#[test]
fn redirect_uri_must_match_registration_exactly() {
    let registered = vec!["https://app.example.org/cb".to_owned()];
    assert!(exact_match(&registered, "https://app.example.org/cb"));
    for near in [
        "https://app.example.org/cb/",
        "https://App.example.org/cb",
        "https://app.example.org:443/cb",
        "https://app.example.org:8443/cb",
        "https://app.example.org/cb?x=1",
        "https://app.example.org/CB",
        "http://app.example.org/cb",
        "",
    ] {
        assert!(!exact_match(&registered, near), "`{near}` must not match");
    }
    assert!(!exact_match(&[], "https://app.example.org/cb"));
}

#[test]
fn redirect_shape_rejects_fragment_userinfo_backslash_and_missing_host() {
    let cases: [(&str, RedirectInvalid); 10] = [
        ("https://app.example.org/cb#frag", RedirectInvalid::Fragment),
        ("https://user@app.example.org/cb", RedirectInvalid::UserInfo),
        (
            "https://user:pw@app.example.org/cb",
            RedirectInvalid::UserInfo,
        ),
        (
            "https://app.example.org\\@evil.example/cb",
            RedirectInvalid::Backslash,
        ),
        ("https:\\\\app.example.org/cb", RedirectInvalid::Backslash),
        ("javascript:alert(1)", RedirectInvalid::MissingHost),
        ("data:text/html,x", RedirectInvalid::MissingHost),
        ("", RedirectInvalid::Malformed),
        ("https://app.example.org/\ncb", RedirectInvalid::Malformed),
        ("not a url", RedirectInvalid::Malformed),
    ];
    for (raw, want) in cases {
        assert_eq!(validate_shape(raw).unwrap_err(), want, "`{raw:?}`");
    }
    let too_long = format!("https://app.example.org/{}", "a".repeat(2_100));
    assert_eq!(
        validate_shape(&too_long).unwrap_err(),
        RedirectInvalid::Malformed
    );
    let prefix = "https://app.example.org/";
    assert!(validate_shape(&format!("{prefix}{}", "a".repeat(2_048 - prefix.len()))).is_ok());
    assert_eq!(
        validate_shape(&format!("{prefix}{}", "a".repeat(2_049 - prefix.len()))).unwrap_err(),
        RedirectInvalid::Malformed
    );
    assert_eq!(
        validate_shape("https://app.example.org/a b").unwrap_err(),
        RedirectInvalid::Malformed
    );
    assert_eq!(
        validate_shape("https://:pw@app.example.org/cb").unwrap_err(),
        RedirectInvalid::UserInfo
    );
    assert!(validate_shape("https://app.example.org/cb?x=1").is_ok());
    assert!(validate_shape("cursor://anysphere.cursor-mcp/oauth/callback").is_ok());
}

#[test]
fn loopback_allows_any_port_but_not_lookalike_hosts() {
    for ok in [
        "http://127.0.0.1/cb",
        "http://127.0.0.1:53124/cb",
        "http://[::1]:8080/cb",
        "http://localhost:3000/callback",
        "https://localhost/cb",
    ] {
        assert!(trusted(ok), "`{ok}` is loopback");
    }
    for bad in [
        "http://127.0.0.1.evil.example/cb",
        "http://localhost.evil.example/cb",
        "http://evil.example/127.0.0.1",
        "http://127.0.0.2/cb",
        "http://0.0.0.0/cb",
        "ftp://127.0.0.1/cb",
        "http://[::2]/cb",
    ] {
        assert!(!trusted(bad), "`{bad}` is not loopback");
    }
}

#[test]
fn trusted_origin_wildcard_matches_suffix_only() {
    assert!(
        trusted("https://gw.example.com/anything"),
        "same origin as the gateway"
    );
    assert!(
        !trusted("http://gw.example.com/anything"),
        "scheme is part of the origin"
    );
    assert!(
        !trusted("https://gw.example.com:8443/anything"),
        "port is part of the origin"
    );
    assert!(trusted("https://app.example.org/cb"));
    assert!(trusted("https://app.example.org:443/cb"));
    assert!(!trusted("https://app.example.org:8443/cb"));
    assert!(!trusted("http://app.example.org/cb"));
    assert!(
        !trusted("http://app.example.org:443/cb"),
        "the scheme must be https whatever the port"
    );
    assert!(!trusted("https://evil.app.example.org/cb"));

    assert!(trusted("https://a.corp.example.net/cb"));
    assert!(trusted("https://a.b.corp.example.net/cb"));
    assert!(
        !trusted("https://corp.example.net/cb"),
        "the bare suffix is not a subdomain"
    );
    assert!(
        !trusted("https://evilcorp.example.net/cb"),
        "the dot is part of the suffix"
    );
    assert!(
        !trusted("https://.corp.example.net/cb"),
        "an empty label is no subdomain"
    );
    assert!(!trusted("https://a.corp.example.net.evil.example/cb"));
    assert!(!trusted("http://a.corp.example.net/cb"));

    assert!(trusted("https://tools.example.io:8443/cb"));
    assert!(!trusted("https://tools.example.io/cb"));
    assert!(trusted("cursor://anysphere.cursor-mcp/oauth/callback"));
    assert!(!trusted("cursor://anysphere.cursor-mcp/oauth/callback2"));
    assert!(!trusted("cursor://anysphere.cursor-mcp/oauth/callback?x=1"));
    assert!(!trusted("other://anysphere.cursor-mcp/oauth/callback"));
}

#[test]
fn origin_pattern_parse_refuses_non_origins() {
    for bad in [
        "",
        "*",
        "*.com",
        "*.",
        "https://app.example.org",
        "app.example.org/path",
        "user@app.example.org",
        "app.example.org?x",
        "a*b.example.org",
        "127.0.0.1",
        "app.example.org:notaport",
    ] {
        assert!(
            OriginPattern::parse(bad).is_none(),
            "`{bad}` is not a pattern"
        );
    }
    assert!(OriginPattern::parse("app.example.org").is_some());
    assert!(OriginPattern::parse("*.example.org:8443").is_some());
}

#[test]
fn pkce_s256_known_vector_and_plain_rejected() {
    let verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
    let challenge = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM";
    assert!(verify_s256(verifier, challenge), "RFC 7636 appendix B");
    assert_eq!(challenge_s256(verifier), challenge);
    assert!(!verify_s256(verifier, verifier), "plain is never accepted");
    assert!(!verify_s256(
        verifier,
        "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cN"
    ));
    assert!(!verify_s256(verifier, ""));
    assert!(
        !verify_s256("abc", "ungWv48Bz-pBQUDeXa4iI7ADYaOWF3qctBD_YfIAFa0"),
        "a verifier shorter than 43 characters is refused even when its hash matches"
    );
    assert!(!verify_s256(&verifier.replace('d', "e"), challenge));
    assert!(valid_challenge_method("S256"));
    for m in ["plain", "s256", "", "S256 "] {
        assert!(!valid_challenge_method(m), "`{m}`");
    }
}

#[test]
fn verifier_length_bounds_43_to_128() {
    assert!(!valid_verifier(&"a".repeat(42)));
    assert!(valid_verifier(&"a".repeat(43)));
    assert!(valid_verifier(&"a".repeat(128)));
    assert!(!valid_verifier(&"a".repeat(129)));
    assert!(valid_verifier(&format!("{}-._~Z9", "a".repeat(40))));
    for c in [' ', '+', '/', '=', '\n', 'é'] {
        assert!(
            !valid_verifier(&format!("{}{c}", "a".repeat(43))),
            "`{c:?}` is outside the unreserved set"
        );
    }
}

fn client_id() -> OAuthClientId {
    OAuthClientId::new(Ulid::from_parts(1_793_491_200_000, 1))
}

fn request(uris: &[&str]) -> RegistrationRequest {
    RegistrationRequest {
        redirect_uris: uris.iter().map(|u| (*u).to_owned()).collect(),
        client_name: Some("Inspector".into()),
        software_id: Some("sw-1".into()),
    }
}

#[test]
fn registration_caps_four_uris_256_chars() {
    let ok = validate_registration(
        client_id(),
        request(&[
            "http://127.0.0.1:1/cb",
            "http://127.0.0.1:2/cb",
            "http://127.0.0.1:3/cb",
            "http://127.0.0.1:4/cb",
        ]),
        &policy(),
    )
    .unwrap();
    assert_eq!(ok.redirect_uris.len(), 4);
    assert_eq!(ok.kind, ClientKind::Public);
    assert_eq!(ok.client_id, client_id());
    assert_eq!(ok.client_name.as_deref(), Some("Inspector"));

    assert_eq!(
        validate_registration(client_id(), request(&[]), &policy()).unwrap_err(),
        RegistrationInvalid::NoRedirectUri
    );
    assert_eq!(
        validate_registration(
            client_id(),
            request(&[
                "http://127.0.0.1:1/cb",
                "http://127.0.0.1:2/cb",
                "http://127.0.0.1:3/cb",
                "http://127.0.0.1:4/cb",
                "http://127.0.0.1:5/cb",
            ]),
            &policy()
        )
        .unwrap_err(),
        RegistrationInvalid::TooManyRedirectUris
    );

    let exactly = format!(
        "https://app.example.org/{}",
        "a".repeat(256 - "https://app.example.org/".len())
    );
    assert_eq!(exactly.chars().count(), 256);
    assert!(validate_registration(client_id(), request(&[&exactly]), &policy()).is_ok());
    let longer = format!("{exactly}a");
    assert_eq!(
        validate_registration(client_id(), request(&[&longer]), &policy()).unwrap_err(),
        RegistrationInvalid::RedirectUriTooLong
    );
}

#[test]
fn registration_refuses_untrusted_malformed_and_duplicate_uris() {
    assert_eq!(
        validate_registration(
            client_id(),
            request(&["https://evil.example/cb"]),
            &policy()
        )
        .unwrap_err(),
        RegistrationInvalid::UntrustedRedirectUri
    );
    assert_eq!(
        validate_registration(
            client_id(),
            request(&["https://app.example.org/cb#x"]),
            &policy()
        )
        .unwrap_err(),
        RegistrationInvalid::RedirectShape(RedirectInvalid::Fragment)
    );
    assert_eq!(
        validate_registration(
            client_id(),
            request(&["http://127.0.0.1:1/cb", "http://127.0.0.1:1/cb"]),
            &policy()
        )
        .unwrap_err(),
        RegistrationInvalid::DuplicateRedirectUri
    );
    for (name, software) in [
        (Some("x".repeat(129)), None),
        (Some("bad\nname".to_owned()), None),
        (None, Some("x".repeat(129))),
        (None, Some("bad\u{7}id".to_owned())),
    ] {
        let mut req = request(&["http://127.0.0.1:1/cb"]);
        req.client_name = name;
        req.software_id = software;
        assert!(matches!(
            validate_registration(client_id(), req, &policy()),
            Err(RegistrationInvalid::BadText(_))
        ));
    }
    let mut named = request(&["http://127.0.0.1:1/cb"]);
    named.client_name = Some("x".repeat(128));
    named.software_id = None;
    assert!(validate_registration(client_id(), named, &policy()).is_ok());
}

#[test]
fn cimd_client_id_needs_https_path_and_no_userinfo_or_fragment() {
    for ok in [
        "https://client.example.org/metadata.json",
        "https://client.example.org/a/b",
    ] {
        assert!(cimd_client_id_valid(&Url::parse(ok).unwrap()), "`{ok}`");
    }
    for bad in [
        "http://client.example.org/metadata.json",
        "https://client.example.org",
        "https://client.example.org/",
        "https://user@client.example.org/m.json",
        "https://user:pw@client.example.org/m.json",
        "https://:pw@client.example.org/m.json",
        "https://client.example.org/m.json#f",
    ] {
        assert!(!cimd_client_id_valid(&Url::parse(bad).unwrap()), "`{bad}`");
    }
}

fn hash(n: u8) -> [u8; 32] {
    [n; 32]
}

fn row() -> GrantRow {
    GrantRow {
        current_refresh_hash: hash(3),
        retired_refresh_hashes: vec![hash(1), hash(2)],
        revoked: false,
        refresh_expires_at: at(1_000),
    }
}

#[test]
fn refresh_reuse_is_detected_by_hash_and_family() {
    assert_eq!(
        classify_refresh(&hash(3), &row(), at(10)),
        RefreshOutcome::Rotated
    );
    assert_eq!(
        classify_refresh(&hash(2), &row(), at(10)),
        RefreshOutcome::ReuseDetected,
        "a retired token of the family"
    );
    assert_eq!(
        classify_refresh(&hash(1), &row(), at(10)),
        RefreshOutcome::ReuseDetected
    );
    assert_eq!(
        classify_refresh(&hash(9), &row(), at(10)),
        RefreshOutcome::ReuseDetected,
        "an unknown token never rotates"
    );
    let mut revoked = row();
    revoked.revoked = true;
    assert_eq!(
        classify_refresh(&hash(3), &revoked, at(10)),
        RefreshOutcome::ReuseDetected,
        "the current token of a revoked family does not rotate"
    );
    assert_eq!(
        classify_refresh(&hash(3), &row(), at(999)),
        RefreshOutcome::Rotated
    );
    assert_eq!(
        classify_refresh(&hash(3), &row(), at(1_000)),
        RefreshOutcome::Expired
    );
}

#[test]
fn grant_lifetimes_follow_the_design() {
    assert_eq!(access_ttl(GrantKind::Mcp), Duration::from_secs(3_600));
    assert_eq!(access_ttl(GrantKind::Cli), Duration::from_secs(900));
    assert_eq!(
        refresh_ttl(GrantKind::Mcp),
        Duration::from_secs(14 * 86_400)
    );
    assert_eq!(
        refresh_ttl(GrantKind::Cli),
        Duration::from_secs(30 * 86_400)
    );
    assert_eq!(AUTH_CODE_TTL, Duration::from_secs(120));
    assert_eq!(MANUAL_CODE_TTL, Duration::from_secs(300));
    for kind in [GrantKind::Mcp, GrantKind::Cli] {
        assert_eq!(kind.name().parse::<GrantKind>().unwrap(), kind);
    }
}

fn sid(n: u128) -> McpServerId {
    McpServerId::new(Ulid::from_parts(1_793_491_200_000, n))
}

#[test]
fn scope_minimization_never_adds_admin_for_mcp_client() {
    let user_allowed = vec![
        OAuthScope::Mcp,
        OAuthScope::AdminRead,
        OAuthScope::AdminWrite,
        OAuthScope::LitellmMcp,
        OAuthScope::McpByok(sid(1)),
    ];
    let granted = minimize(
        &[
            OAuthScope::AdminWrite,
            OAuthScope::Mcp,
            OAuthScope::AdminRead,
            OAuthScope::LitellmMcp,
            OAuthScope::Mcp,
        ],
        ClientKind::Public,
        &user_allowed,
    );
    assert_eq!(granted, vec![OAuthScope::Mcp, OAuthScope::LitellmMcp]);

    assert_eq!(
        minimize(
            &[OAuthScope::LitellmLlm, OAuthScope::McpByok(sid(2))],
            ClientKind::Public,
            &user_allowed
        ),
        Vec::new(),
        "a scope the user may not hold is dropped, never added"
    );
    assert_eq!(
        minimize(&[], ClientKind::Public, &user_allowed),
        vec![OAuthScope::Mcp],
        "an empty request means plain mcp"
    );
    assert_eq!(
        minimize(&[], ClientKind::Public, &[OAuthScope::LitellmMcp]),
        Vec::new()
    );
    assert_eq!(
        minimize(
            &[OAuthScope::McpByok(sid(1))],
            ClientKind::Public,
            &user_allowed
        ),
        vec![OAuthScope::McpByok(sid(1))]
    );
}

#[test]
fn scope_wire_names_roundtrip_and_reject_garbage() {
    for scope in [
        OAuthScope::Mcp,
        OAuthScope::AdminRead,
        OAuthScope::AdminWrite,
        OAuthScope::LitellmMcp,
        OAuthScope::LitellmLlm,
        OAuthScope::McpByok(sid(7)),
        OAuthScope::UpstreamIncremental(sid(8), "read:files".to_owned()),
    ] {
        assert_eq!(
            scope.wire().parse::<OAuthScope>(),
            Ok(scope.clone()),
            "{scope:?}"
        );
    }
    assert_eq!(OAuthScope::Mcp.wire(), "mcp");
    assert_eq!(OAuthScope::AdminRead.wire(), "admin:read");
    assert_eq!(OAuthScope::LitellmLlm.wire(), "litellm:llm");
    for bad in [
        "",
        "MCP",
        "admin",
        "mcp:byok:",
        "mcp:byok:not-a-ulid",
        "litellm:mcp_scope:",
        "litellm:mcp_scope:nope:x",
    ] {
        assert!(bad.parse::<OAuthScope>().is_err(), "`{bad}`");
    }
    let id = sid(9);
    assert!(
        format!("litellm:mcp_scope:{id}:")
            .parse::<OAuthScope>()
            .is_err()
    );
    assert!(
        format!("litellm:mcp_scope:{id}:a b")
            .parse::<OAuthScope>()
            .is_err()
    );
    assert_eq!(
        encode_upstream(&Prefix::new("github").unwrap(), "repo:read"),
        "litellm:mcp_scope:github:repo:read"
    );
}

#[test]
fn audience_rule_follows_od7_matrix() {
    let base = Url::parse("https://gw.example.com").unwrap();
    let aggregate = RouteScope::Aggregate;
    let alpha = RouteScope::Server("alpha".into());
    let beta = RouteScope::Server("beta".into());
    let ts = RouteScope::Toolset("ops".into());
    let proxy = RouteScope::Proxy;

    let resource = |route: &RouteScope| audience_for(route, &base).unwrap();
    assert_eq!(resource(&aggregate).as_str(), "https://gw.example.com/mcp");
    assert_eq!(resource(&proxy).as_str(), "https://gw.example.com/mcp");
    assert_eq!(
        resource(&alpha).as_str(),
        "https://gw.example.com/alpha/mcp"
    );
    assert_eq!(
        resource(&ts).as_str(),
        "https://gw.example.com/toolset/ops/mcp"
    );
    assert_eq!(
        audience_for(&alpha, &Url::parse("https://gw.example.com/api/").unwrap())
            .unwrap()
            .as_str(),
        "https://gw.example.com/api/alpha/mcp"
    );

    let routes = [&aggregate, &proxy, &alpha, &beta, &ts];
    let expected = |token_for: &RouteScope, route: &RouteScope| {
        let narrowing = matches!(route, RouteScope::Server(_) | RouteScope::Toolset(_));
        resource(token_for) == resource(route)
            || (resource(token_for) == resource(&aggregate) && narrowing)
    };
    for token_for in routes {
        for route in routes {
            assert_eq!(
                audience_ok(&resource(token_for), route, &base),
                expected(token_for, route),
                "token for {token_for:?} used on {route:?}"
            );
        }
    }
    assert!(audience_ok(&resource(&aggregate), &alpha, &base));
    assert!(
        !audience_ok(&resource(&alpha), &aggregate, &base),
        "a narrow token never widens"
    );
    assert!(
        !audience_ok(&resource(&alpha), &beta, &base),
        "no lateral use"
    );
    assert!(!audience_ok(&resource(&ts), &alpha, &base));
    assert!(!audience_ok(
        &Url::parse("https://evil.example/mcp").unwrap(),
        &aggregate,
        &base
    ));
    assert!(!audience_ok(
        &Url::parse("https://gw.example.com/").unwrap(),
        &aggregate,
        &base
    ));
}

#[test]
fn device_user_code_uses_unambiguous_consonants() {
    let alphabet = user_code_alphabet();
    assert_eq!(alphabet.len(), 20);
    assert!(
        alphabet
            .chars()
            .all(|c| c.is_ascii_uppercase() && !"AEIOUY".contains(c))
    );
    let code = UserCode::parse("bcdf-ghjk").unwrap();
    assert_eq!(code.canonical(), "BCDFGHJK");
    assert_eq!(code.display(), "BCDF-GHJK");
    assert_eq!(UserCode::parse("BCDF GHJK"), Some(code.clone()));
    assert_eq!(UserCode::parse("bcdfghjk"), Some(code.clone()));
    for bad in [
        "BCDFGHJ",
        "BCDFGHJKL",
        "BCDF-GHJA",
        "BCDF-GHJ1",
        "BCDF-GHJ0",
        "",
    ] {
        assert!(UserCode::parse(bad).is_none(), "`{bad}`");
    }
    assert_eq!(
        UserCode::from_indices([0, 1, 2, 3, 4, 5, 6, 7])
            .unwrap()
            .canonical(),
        "BCDFGHJK"
    );
    assert!(UserCode::from_indices([0, 1, 2, 3, 4, 5, 6, 19]).is_some());
    assert!(UserCode::from_indices([0, 1, 2, 3, 4, 5, 6, 20]).is_none());
    assert_eq!(expires_in(), Duration::from_secs(600));
}

#[test]
fn device_poll_slow_down_follows_rfc8628() {
    let interval = Duration::from_secs(5);
    assert_eq!(slow_down(interval, at(100), at(105)), PollVerdict::Proceed);
    assert_eq!(slow_down(interval, at(100), at(200)), PollVerdict::Proceed);
    assert_eq!(
        slow_down(interval, at(100), at(104)),
        PollVerdict::SlowDown {
            new_interval: Duration::from_secs(10)
        }
    );
    assert_eq!(
        slow_down(interval, at(100), at(100)),
        PollVerdict::SlowDown {
            new_interval: Duration::from_secs(10)
        },
        "an immediate repeat is too fast"
    );
    assert_eq!(
        slow_down(interval, at(100), at(90)),
        PollVerdict::SlowDown {
            new_interval: Duration::from_secs(10)
        },
        "a clock that went backwards counts as too fast"
    );
}
