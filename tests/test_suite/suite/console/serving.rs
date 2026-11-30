//! The console's static hosting (plan P10 Task 35; D11, D12): the router in process over a
//! directory of fixture assets, then the real server process with `[console]` configured.

use std::path::PathBuf;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use http::{Method, Request, Response, StatusCode};
use litellm_api_http::console::{
    Asset, AssetSource, ConsoleConfig, content_security_policy, router,
};
use serde_json::Value;
use serial_test::serial;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tower::ServiceExt;

use super::fixture;
use crate::server::p6_wiring::{ADMIN_EMAIL, MASTER, with_master_key};
use crate::server::{Fixture, STARTUP, set};

/// Assets read from a fixture directory; the content types are the ones a build produces.
struct Dir(PathBuf);

impl AssetSource for Dir {
    fn get(&self, path: &str) -> Option<Asset> {
        let bytes = std::fs::read(self.0.join(path)).ok()?;
        let content_type = match path.rsplit('.').next()? {
            "html" => "text/html; charset=utf-8",
            "js" => "text/javascript; charset=utf-8",
            "css" => "text/css; charset=utf-8",
            "json" => "application/json",
            "ico" => "image/x-icon",
            _ => "application/octet-stream",
        };
        let etag = format!(
            "\"{:x}\"",
            bytes
                .iter()
                .fold(0u64, |h, b| h.wrapping_mul(31).wrapping_add(u64::from(*b)))
        );
        Some(Asset {
            bytes,
            content_type: content_type.to_owned(),
            etag,
        })
    }
}

struct Missing;

impl AssetSource for Missing {
    fn get(&self, _: &str) -> Option<Asset> {
        None
    }
}

fn app(cfg: ConsoleConfig) -> Router {
    router(Arc::new(Dir(fixture("dist_min"))), cfg)
}

async fn send(app: &Router, method: Method, uri: &str, headers: &[(&str, &str)]) -> Response<Body> {
    let mut request = Request::builder().method(method).uri(uri);
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    app.clone()
        .oneshot(request.body(Body::empty()).unwrap())
        .await
        .unwrap()
}

async fn get(app: &Router, uri: &str) -> Response<Body> {
    send(app, Method::GET, uri, &[]).await
}

async fn text(resp: Response<Body>) -> String {
    String::from_utf8(
        axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap()
}

fn header_of<'a>(resp: &'a Response<Body>, name: &str) -> &'a str {
    resp.headers()
        .get(name)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
}

const DEFAULT_CSP: &str = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'self'; frame-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; object-src 'none'";

#[tokio::test]
async fn csp_header_has_no_unsafe_inline_or_unsafe_eval() {
    let resp = get(&app(ConsoleConfig::default()), "/ui").await;
    let csp = header_of(&resp, "content-security-policy");
    assert_eq!(csp, DEFAULT_CSP);
    assert!(!csp.contains("unsafe-inline") && !csp.contains("unsafe-eval"));
    let split = ConsoleConfig {
        data_plane_url: "https://dp.example.test:8443/base".to_owned(),
        frame_origins: vec!["https://plugins.example.test".to_owned()],
        ..ConsoleConfig::default()
    };
    let csp = content_security_policy(&split);
    assert!(csp.contains("connect-src 'self' https://dp.example.test:8443;"));
    assert!(csp.contains("frame-src https://plugins.example.test;"));
}

#[tokio::test]
async fn security_headers_are_present_on_every_console_response() {
    let secure = ConsoleConfig {
        secure: true,
        ..ConsoleConfig::default()
    };
    for (cfg, hsts) in [(ConsoleConfig::default(), false), (secure, true)] {
        let app = app(cfg);
        for path in [
            "/ui",
            "/ui/assets/app.12345678.js",
            "/ui/missing.js",
            "/ui/v1/config",
            "/ui/teams",
            "/",
            "/robots.txt",
            "/swagger",
        ] {
            let resp = get(&app, path).await;
            assert_eq!(
                header_of(&resp, "content-security-policy"),
                DEFAULT_CSP,
                "{path}"
            );
            assert_eq!(
                header_of(&resp, "x-content-type-options"),
                "nosniff",
                "{path}"
            );
            assert_eq!(header_of(&resp, "referrer-policy"), "no-referrer", "{path}");
            assert_eq!(
                header_of(&resp, "cross-origin-opener-policy"),
                "same-origin",
                "{path}"
            );
            assert_eq!(
                resp.headers().contains_key("strict-transport-security"),
                hsts,
                "{path}"
            );
        }
    }
}

#[tokio::test]
async fn index_is_no_cache_with_etag_and_304_and_assets_are_immutable() {
    let app = app(ConsoleConfig::default());
    let index = get(&app, "/ui").await;
    assert_eq!(index.status(), StatusCode::OK);
    assert_eq!(header_of(&index, "cache-control"), "no-cache");
    let etag = header_of(&index, "etag").to_owned();
    assert!(etag.starts_with('"'));
    let again = send(&app, Method::GET, "/ui", &[("if-none-match", &etag)]).await;
    assert_eq!(again.status(), StatusCode::NOT_MODIFIED);
    assert_eq!(header_of(&again, "etag"), etag);
    let js = get(&app, "/ui/assets/app.12345678.js").await;
    assert_eq!(
        header_of(&js, "cache-control"),
        "public, max-age=31536000, immutable"
    );
}

#[tokio::test]
async fn spa_fallback_serves_index_for_deep_links_but_not_for_missing_assets() {
    let app = app(ConsoleConfig::default());
    let index = text(get(&app, "/ui").await).await;
    for deep in ["/ui/teams", "/ui/chat/api-keys", "/ui/mcp/oauth/callback"] {
        let resp = get(&app, deep).await;
        assert_eq!(resp.status(), StatusCode::OK, "{deep}");
        assert_eq!(text(resp).await, index);
    }
    for missing in ["/ui/assets/gone.js", "/ui/nope.css"] {
        assert_eq!(
            get(&app, missing).await.status(),
            StatusCode::NOT_FOUND,
            "{missing}"
        );
    }
}

#[tokio::test]
async fn path_traversal_and_encoded_dot_segments_are_rejected() {
    let app = app(ConsoleConfig::default());
    for hostile in [
        "/ui/../Cargo.toml",
        "/ui/%2e%2e/%2e%2e/etc/passwd",
        "/ui/assets/..%2findex.html",
        "/ui/assets/%2e%2e%2f%2e%2e%2fCargo.toml",
        "/ui/a%5cb",
        "/ui/.%2e/x",
    ] {
        let resp = get(&app, hostile).await;
        assert!(
            matches!(
                resp.status(),
                StatusCode::NOT_FOUND | StatusCode::BAD_REQUEST
            ),
            "{hostile} answered {}",
            resp.status()
        );
        assert!(!text(resp).await.contains("[workspace]"), "{hostile}");
    }
}

#[tokio::test]
async fn disabled_console_has_no_routes() {
    let app = app(ConsoleConfig {
        enabled: false,
        ..ConsoleConfig::default()
    });
    for path in ["/ui", "/ui/v1/config", "/", "/swagger", "/robots.txt"] {
        assert_eq!(
            get(&app, path).await.status(),
            StatusCode::NOT_FOUND,
            "{path}"
        );
    }
}

#[tokio::test]
async fn missing_dist_returns_503_console_not_built() {
    let app = router(Arc::new(Missing), ConsoleConfig::default());
    for path in ["/ui", "/ui/teams"] {
        let resp = get(&app, path).await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE, "{path}");
        let body: Value = serde_json::from_str(&text(resp).await).unwrap();
        assert_eq!(body["error"]["code"], "console_not_built");
    }
    assert_eq!(get(&app, "/ui/v1/config").await.status(), StatusCode::OK);
}

#[tokio::test]
async fn root_swagger_redoc_redirects_and_next_prefixes_are_404() {
    let app = app(ConsoleConfig::default());
    for (from, to) in [
        ("/", "/ui"),
        ("/swagger", "/ui/api-reference"),
        ("/redoc", "/ui/api-reference"),
    ] {
        let resp = get(&app, from).await;
        assert_eq!(resp.status(), StatusCode::FOUND, "{from}");
        assert_eq!(header_of(&resp, "location"), to);
    }
    for path in [
        "/_next/static/x.js",
        "/litellm-asset-prefix/_next/static/x.js",
    ] {
        assert_eq!(
            get(&app, path).await.status(),
            StatusCode::NOT_FOUND,
            "{path}"
        );
    }
    let robots = get(&app, "/robots.txt").await;
    assert_eq!(text(robots).await, "User-agent: *\nDisallow: /\n");
}

#[tokio::test]
async fn content_types_for_js_css_json_ico_are_correct_and_head_options_work() {
    let app = app(ConsoleConfig::default());
    for (path, expected) in [
        ("/ui/assets/app.12345678.js", "text/javascript"),
        ("/ui/assets/app.12345678.css", "text/css"),
        ("/ui/assets/app.12345678.json", "application/json"),
        ("/ui/assets/icon.12345678.ico", "image/x-icon"),
    ] {
        let resp = get(&app, path).await;
        assert!(
            header_of(&resp, "content-type").starts_with(expected),
            "{path}"
        );
    }
    let head = send(&app, Method::HEAD, "/ui/assets/app.12345678.js", &[]).await;
    assert_eq!(head.status(), StatusCode::OK);
    assert!(text(head).await.is_empty());
    let options = send(&app, Method::OPTIONS, "/ui", &[]).await;
    assert_eq!(options.status(), StatusCode::NO_CONTENT);
    assert_eq!(header_of(&options, "allow"), "GET, HEAD, OPTIONS");
}

#[tokio::test]
async fn frame_src_lists_only_configured_plugin_origins() {
    let cfg = ConsoleConfig {
        frame_origins: vec![
            "https://a.example.test".to_owned(),
            "https://b.example.test".to_owned(),
        ],
        ..ConsoleConfig::default()
    };
    let resp = get(&app(cfg), "/ui").await;
    let csp = header_of(&resp, "content-security-policy");
    assert!(csp.contains("frame-src https://a.example.test https://b.example.test;"));
    assert!(!csp.contains("frame-src 'none'"));
}

#[tokio::test]
async fn config_route_reports_the_data_plane_base() {
    let cfg = ConsoleConfig {
        data_plane_url: "https://dp.example.test/".to_owned(),
        ..ConsoleConfig::default()
    };
    let resp = get(&app(cfg), "/ui/v1/config").await;
    assert_eq!(header_of(&resp, "cache-control"), "no-cache");
    let body: Value = serde_json::from_str(&text(resp).await).unwrap();
    assert_eq!(body["data_plane_base_url"], "https://dp.example.test");
    let same_origin = get(&app(ConsoleConfig::default()), "/ui/v1/config").await;
    let body: Value = serde_json::from_str(&text(same_origin).await).unwrap();
    assert_eq!(body["data_plane_base_url"], "");
}

/// One HTTP/1.1 request on a fresh connection: status, lower-cased headers and body.
async fn raw(
    server: &litellm_test_suite::server::ServerProcess,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> (u16, Vec<(String, String)>, String) {
    let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", server.port()))
        .await
        .unwrap();
    let extra: String = headers
        .iter()
        .map(|(n, v)| format!("{n}: {v}\r\n"))
        .collect();
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n{extra}Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let mut lines = head.lines();
    let status = lines
        .next()
        .and_then(|l| l.split(' ').nth(1))
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    let headers = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(n, v)| (n.trim().to_ascii_lowercase(), v.trim().to_owned()))
        .collect();
    (status, headers, body.to_owned())
}

fn header_value<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.as_str())
}

fn with_console(fx: &Fixture, dist: Option<&str>) -> toml::Table {
    let mut config = with_master_key(fx);
    if let Some(dir) = dist {
        set(
            &mut config,
            "console.dist_dir",
            toml::Value::String(dir.to_owned()),
        );
    }
    config
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn server_serves_the_built_console_from_dist_dir_and_503_without_it() {
    let fx = Fixture::new("console_serving_dist");
    let dist = fixture("dist_min");
    let server = fx.spawn(
        "console_serving_dist",
        &with_console(&fx, dist.to_str()),
        &[],
    );
    server.wait_ready(STARTUP).await.unwrap();
    let (status, headers, body) = raw(&server, "GET", "/ui/assets/app.12345678.js", &[], "").await;
    assert_eq!(status, 200);
    assert!(
        header_value(&headers, "content-type")
            .unwrap_or_default()
            .starts_with("text/javascript")
    );
    assert!(body.contains("answer"));
    let (status, headers, _) = raw(&server, "GET", "/ui/teams", &[], "").await;
    assert_eq!(status, 200);
    assert_eq!(header_value(&headers, "cache-control"), Some("no-cache"));
    assert_eq!(
        header_value(&headers, "content-security-policy"),
        Some(DEFAULT_CSP)
    );
    let (status, _, _) = raw(&server, "GET", "/ui/../Cargo.toml", &[], "").await;
    assert!(status == 404 || status == 400);
    drop(server);

    let fx = Fixture::new("console_serving_unbuilt");
    let server = fx.spawn("console_serving_unbuilt", &with_console(&fx, Some("/nonexistent/console-dist")), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let (status, _, body) = raw(&server, "GET", "/ui", &[], "").await;
    assert_eq!(status, 503);
    assert!(body.contains("console_not_built"));
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn server_without_console_serves_no_ui_routes() {
    let fx = Fixture::new("console_serving_off");
    let mut config = with_console(&fx, None);
    set(&mut config, "console.enabled", toml::Value::Boolean(false));
    let server = fx.spawn("console_serving_off", &config, &[]);
    server.wait_ready(STARTUP).await.unwrap();
    for path in ["/ui", "/", "/robots.txt"] {
        let (status, _, _) = raw(&server, "GET", path, &[], "").await;
        assert_eq!(status, 404, "{path}");
    }
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn session_cookie_cannot_call_inference_and_admin_replies_are_no_store() {
    let fx = Fixture::new("console_serving_cookie");
    let server = fx.spawn("console_serving_cookie", &with_console(&fx, None), &[]);
    server.wait_ready(STARTUP).await.unwrap();
    let auth = format!("Bearer {MASTER}");
    let json = ("Content-Type", "application/json");
    let (status, headers, _) = raw(
        &server,
        "POST",
        "/admin/v1/bootstrap",
        &[("Authorization", auth.as_str()), json],
        &serde_json::json!({"email": ADMIN_EMAIL, "password": "initial-admin-password"})
            .to_string(),
    )
    .await;
    assert_eq!(status, 201);
    assert_eq!(header_value(&headers, "cache-control"), Some("no-store"));
    let (status, headers, _) = raw(
        &server,
        "POST",
        "/auth/v1/local/login",
        &[json],
        &serde_json::json!({"email": ADMIN_EMAIL, "password": "initial-admin-password"})
            .to_string(),
    )
    .await;
    assert_eq!(status, 200);
    let cookies: Vec<String> = headers
        .iter()
        .filter(|(n, _)| n == "set-cookie")
        .filter_map(|(_, v)| v.split(';').next().map(str::to_owned))
        .collect();
    assert!(!cookies.is_empty());
    let cookie = cookies.join("; ");
    let body = serde_json::json!({"model": "any", "messages": [{"role": "user", "content": "hi"}]})
        .to_string();
    let (status, _, _) = raw(
        &server,
        "POST",
        "/v1/chat/completions",
        &[("Cookie", cookie.as_str()), json],
        &body,
    )
    .await;
    assert_eq!(
        status, 401,
        "a session cookie is not a data-plane credential"
    );
    let (status, _, _) = raw(
        &server,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", auth.as_str()), json],
        &body,
    )
    .await;
    assert_eq!(status, 401, "the master key is not a data-plane credential");
    let (status, headers, _) = raw(
        &server,
        "GET",
        "/admin/v1/me",
        &[("Cookie", cookie.as_str())],
        "",
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(header_value(&headers, "cache-control"), Some("no-store"));
}
