//! The rules of UI plugins (design §8.23.21): names, roots, the proxy's header policy, where a
//! proxied path lands and when a claim holds.

use litellm_domain::platform::ui_plugin::{
    IdentityClaim, PLUGIN_CLAIM_HEADER, TargetRefusal, UrlRefusal, check_plugin_url, proxy_target,
    rewrite_response_headers, strip_request_headers, valid_name,
};
use url::Url;

const LIFETIME: i64 = 30;

fn url(text: &str) -> Url {
    Url::parse(text).unwrap()
}

fn pairs(names: &[&str]) -> Vec<(String, String)> {
    names
        .iter()
        .map(|name| ((*name).to_owned(), "v".to_owned()))
        .collect()
}

fn names(headers: &[(String, String)]) -> Vec<&str> {
    headers.iter().map(|(name, _)| name.as_str()).collect()
}

#[test]
fn names_are_path_segments_of_lowercase_letters_digits_dash_and_underscore() {
    for good in ["a", "litellm-platform-plugin", "p_1", "0plugin"] {
        assert!(valid_name(good), "{good}");
    }
    let long = "a".repeat(65);
    for bad in [
        "",
        "-a",
        "_a",
        "A",
        "a b",
        "a/b",
        "a.b",
        "a%2fb",
        long.as_str(),
    ] {
        assert!(!valid_name(bad), "{bad}");
    }
}

#[test]
fn a_root_on_the_console_origin_is_refused_and_an_unknown_console_origin_refuses_everything() {
    let console = url("https://console.example.com");
    assert_eq!(
        check_plugin_url(&url("https://console.example.com/plugins"), Some(&console)),
        Err(UrlRefusal::ConsoleOrigin)
    );
    assert_eq!(
        check_plugin_url(&url("https://console.example.com:443/x"), Some(&console)),
        Err(UrlRefusal::ConsoleOrigin),
        "the default port is the same origin"
    );
    assert!(check_plugin_url(&url("https://plugin.example.com/app"), Some(&console)).is_ok());
    assert!(check_plugin_url(&url("https://console.example.com:8443/"), Some(&console)).is_ok());
    assert_eq!(
        check_plugin_url(&url("https://plugin.example.com/app"), None),
        Err(UrlRefusal::ConsoleOriginUnknown)
    );
}

#[test]
fn a_root_must_be_http_or_https_without_credentials_query_or_fragment() {
    let console = url("https://console.example.com");
    for (text, refusal) in [
        ("ftp://plugin.example.com/", UrlRefusal::Scheme),
        ("https://user:pw@plugin.example.com/", UrlRefusal::Parts),
        ("https://plugin.example.com/?k=v", UrlRefusal::Parts),
        ("https://plugin.example.com/#top", UrlRefusal::Parts),
    ] {
        assert_eq!(
            check_plugin_url(&url(text), Some(&console)),
            Err(refusal),
            "{text}"
        );
    }
}

#[test]
fn the_request_strip_list_covers_every_gateway_credential_header_and_the_mcp_routing_headers() {
    let sent = pairs(&[
        "Host",
        "Connection",
        "Transfer-Encoding",
        "TE",
        "Trailers",
        "Upgrade",
        "Cookie",
        "Authorization",
        "api-key",
        "X-API-Key",
        "x-goog-api-key",
        "ocp-apim-subscription-key",
        "x-litellm-api-key",
        "x-mcp-auth",
        "x-mcp-servers",
        "x-mcp-access-groups",
        "x-litellm-user-id",
        "x-litellm-user-role",
        "X-Litellm-Plugin-Claim",
        "X-Deployment-Key",
        "accept",
        "x-plugin-trace",
    ]);
    let kept = strip_request_headers(&sent, &["x-deployment-key".to_owned()]);
    assert_eq!(
        names(&kept),
        ["accept"],
        "user ruling 122: a header outside the allowlist (x-plugin-trace) stays at the gateway"
    );
}

#[test]
fn ui_plugin_proxy_forwards_only_allowlisted_headers() {
    let sent = pairs(&[
        "Accept-Language",
        "Content-Type",
        "If-None-Match",
        "x-forwarded-for",
        "origin",
        "referer",
    ]);
    assert_eq!(
        names(&strip_request_headers(&sent, &[])),
        ["Accept-Language", "Content-Type", "If-None-Match"]
    );
    let named_key = strip_request_headers(&pairs(&["accept"]), &["accept".to_owned()]);
    assert!(names(&named_key).is_empty(), "a configured key header never goes on");
}

#[test]
fn the_response_security_headers_override_the_plugins_own_and_cookies_and_encodings_go() {
    let mut headers = vec![
        (
            "Content-Security-Policy".to_owned(),
            "default-src *".to_owned(),
        ),
        ("x-content-type-options".to_owned(), "".to_owned()),
        ("Set-Cookie".to_owned(), "a=b".to_owned()),
        ("content-encoding".to_owned(), "gzip".to_owned()),
        ("transfer-encoding".to_owned(), "chunked".to_owned()),
        ("content-length".to_owned(), "10".to_owned()),
        ("content-type".to_owned(), "text/html".to_owned()),
    ];
    rewrite_response_headers(&mut headers);
    assert_eq!(
        headers,
        [
            ("content-type".to_owned(), "text/html".to_owned()),
            ("content-security-policy".to_owned(), "sandbox".to_owned()),
            ("x-content-type-options".to_owned(), "nosniff".to_owned()),
        ]
    );
}

#[test]
fn a_proxied_path_is_appended_to_the_root_with_its_query() {
    let root = url("https://plugin.example.com/app/");
    let target = proxy_target(&root, "static/main.js", Some("v=2&x=%20")).unwrap();
    assert_eq!(
        target.as_str(),
        "https://plugin.example.com/app/static/main.js?v=2&x=%20"
    );
    let bare = proxy_target(&url("https://plugin.example.com"), "", None).unwrap();
    assert_eq!(bare.as_str(), "https://plugin.example.com/");
}

#[test]
fn a_path_that_climbs_or_hides_a_separator_is_refused() {
    let root = url("https://plugin.example.com/app");
    for path in [
        "../admin",
        "a/../../admin",
        "./x",
        "%2e%2e/admin",
        "%2E%2E/admin",
        ".%2e/admin",
        "a%2fb",
        "a%5cb",
        "a\\b",
        "a%00b",
        "bad%zz",
    ] {
        assert_eq!(
            proxy_target(&root, path, None),
            Err(TargetRefusal::Path),
            "{path}"
        );
    }
}

#[test]
fn a_path_that_looks_like_another_host_stays_on_the_plugins_origin() {
    let root = url("https://plugin.example.com/app");
    for path in [
        "@evil.example.com/x",
        "//evil.example.com/x",
        "evil.example.com:80/x",
    ] {
        let target = proxy_target(&root, path, None).unwrap();
        assert_eq!(target.host_str(), Some("plugin.example.com"), "{path}");
        assert!(target.path().starts_with("/app/"), "{path}");
    }
}

#[test]
fn a_claim_holds_for_its_plugin_until_it_expires_and_never_for_a_longer_lifetime() {
    let claim = IdentityClaim {
        plugin: "pl".to_owned(),
        user_id: "u".to_owned(),
        user_role: "platform_admin".to_owned(),
        exp: 1_000 + LIFETIME,
    };
    assert!(claim.holds_for("pl", 1_000, LIFETIME));
    assert!(claim.holds_for("pl", 1_000 + LIFETIME - 1, LIFETIME));
    assert!(!claim.holds_for("pl", 1_000 + LIFETIME, LIFETIME));
    assert!(!claim.holds_for("other", 1_000, LIFETIME));
    assert!(
        !claim.holds_for("pl", 1_000 - 1, LIFETIME),
        "an expiry further away than the lifetime is not one the gateway issues"
    );
}

#[test]
fn a_shorter_configured_lifetime_refuses_a_claim_with_a_longer_expiry() {
    let claim = IdentityClaim {
        plugin: "pl".to_owned(),
        user_id: "u".to_owned(),
        user_role: String::new(),
        exp: 1_000 + 30,
    };
    assert!(claim.holds_for("pl", 1_000, 30));
    assert!(!claim.holds_for("pl", 1_000, 10));
}

#[test]
fn the_claim_header_is_never_sent_on() {
    assert_eq!(PLUGIN_CLAIM_HEADER, "x-litellm-plugin-claim");
    let kept = strip_request_headers(&pairs(&[PLUGIN_CLAIM_HEADER, "accept"]), &[]);
    assert_eq!(names(&kept), ["accept"]);
}
