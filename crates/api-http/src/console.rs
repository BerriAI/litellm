//! The console's static hosting (design §8.25.1, §4.1; plan P10 Task 35, D11, D12): the built
//! single-page app under `/ui`, with the security and cache headers the page relies on, and the
//! few public routes around it (`/ui/v1/config`, the root and API-docs redirects, `robots.txt`).
//!
//! The assets come from an injected [`AssetSource`]; this module never touches a file system.
//! Only a path the source knows is served, a deep link without a file extension falls back to
//! `index.html`, and anything with a dot segment is refused before the source is asked.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use serde_json::json;

/// One file of the built console.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Asset {
    pub bytes: Vec<u8>,
    pub content_type: String,
    /// The quoted entity tag, e.g. `"3f2a..."`.
    pub etag: String,
}

/// Where the built console comes from; `path` is relative to the build root, without a leading
/// slash (`index.html`, `assets/app.1234.js`).
pub trait AssetSource: Send + Sync + 'static {
    fn get(&self, path: &str) -> Option<Asset>;
}

/// How the console is mounted.
#[derive(Debug, Clone)]
pub struct ConsoleConfig {
    /// `false` removes every route of this module.
    pub enabled: bool,
    /// Where `GET /` goes.
    pub root_redirect: String,
    /// The origins of the UI plugins the console may frame (`frame-src`); empty frames nothing.
    pub frame_origins: Vec<String>,
    /// The data plane's base URL when it is served from another origin (split deployment); empty
    /// means the same origin as the console.
    pub data_plane_url: String,
    /// `Strict-Transport-Security` is sent only when the gateway is reached over https.
    pub secure: bool,
    pub default_language: String,
}

impl Default for ConsoleConfig {
    fn default() -> Self {
        ConsoleConfig {
            enabled: true,
            root_redirect: "/ui".to_owned(),
            frame_origins: Vec::new(),
            data_plane_url: String::new(),
            secure: false,
            default_language: "en".to_owned(),
        }
    }
}

struct Shared {
    assets: Arc<dyn AssetSource>,
    cfg: ConsoleConfig,
    csp: HeaderValue,
}

const INDEX: &str = "index.html";
const IMMUTABLE: &str = "public, max-age=31536000, immutable";
const API_REFERENCE: &str = "/ui/api-reference";

/// The origin (`scheme://host[:port]`) of a URL, for `connect-src`; `None` for anything that is
/// not an absolute http(s) URL.
fn origin_of(url: &str) -> Option<String> {
    let (scheme, rest) = url.split_once("://")?;
    if scheme != "http" && scheme != "https" {
        return None;
    }
    let authority = rest.split(['/', '?', '#']).next()?;
    (!authority.is_empty()).then(|| format!("{scheme}://{authority}"))
}

/// The `Content-Security-Policy` of the console (D12): same-origin scripts, styles, images and
/// fonts, no inline code, no framing of the console, frames only for the listed plugin origins.
pub fn content_security_policy(cfg: &ConsoleConfig) -> String {
    let connect = match origin_of(&cfg.data_plane_url) {
        Some(origin) => format!("'self' {origin}"),
        None => "'self'".to_owned(),
    };
    let frames = if cfg.frame_origins.is_empty() {
        "'none'".to_owned()
    } else {
        cfg.frame_origins.join(" ")
    };
    format!(
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; \
         font-src 'self'; connect-src {connect}; frame-src {frames}; frame-ancestors 'none'; \
         base-uri 'none'; form-action 'self'; object-src 'none'"
    )
}

/// The routes of the console. With `cfg.enabled == false` the router is empty.
pub fn router(assets: Arc<dyn AssetSource>, cfg: ConsoleConfig) -> Router {
    if !cfg.enabled {
        return Router::new();
    }
    let csp = HeaderValue::from_str(&content_security_policy(&cfg))
        .unwrap_or_else(|_| HeaderValue::from_static("default-src 'none'"));
    let redirect = cfg.root_redirect.clone();
    let shared = Arc::new(Shared { assets, cfg, csp });
    Router::new()
        .route("/ui", get(index).options(allow))
        .route("/ui/", get(index).options(allow))
        .route("/ui/v1/config", get(config).options(allow))
        .route("/ui/v1/logo", get(not_found))
        .route("/ui/v1/favicon", get(not_found))
        .route("/ui/{*path}", get(asset).options(allow))
        .route("/", get(move || async move { found(&redirect) }))
        .route("/swagger", get(|| async { found(API_REFERENCE) }))
        .route("/redoc", get(|| async { found(API_REFERENCE) }))
        .route("/robots.txt", get(robots))
        .with_state(Arc::clone(&shared))
        .layer(middleware::from_fn_with_state(shared, secure_headers))
}

fn found(to: &str) -> Response {
    let mut resp = StatusCode::FOUND.into_response();
    if let Ok(value) = HeaderValue::from_str(to) {
        resp.headers_mut().insert(header::LOCATION, value);
    }
    resp
}

fn error(status: StatusCode, code: &str, message: &str) -> Response {
    let body = json!({"error": {"code": code, "message": message, "details": null}});
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

async fn not_found() -> Response {
    error(StatusCode::NOT_FOUND, "not_found", "not found")
}

async fn allow() -> Response {
    let mut resp = StatusCode::NO_CONTENT.into_response();
    resp.headers_mut().insert(
        header::ALLOW,
        HeaderValue::from_static("GET, HEAD, OPTIONS"),
    );
    resp
}

async fn robots() -> Response {
    (
        [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
        "User-agent: *\nDisallow: /\n",
    )
        .into_response()
}

async fn config(State(st): State<Arc<Shared>>) -> Response {
    let body = json!({
        "data_plane_base_url": st.cfg.data_plane_url.trim_end_matches('/'),
        "default_language": st.cfg.default_language,
    });
    (
        [
            (header::CONTENT_TYPE, "application/json"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        body.to_string(),
    )
        .into_response()
}

async fn index(State(st): State<Arc<Shared>>, headers: HeaderMap) -> Response {
    serve(&st, INDEX, &headers, "no-cache")
}

async fn asset(
    State(st): State<Arc<Shared>>,
    Path(path): Path<String>,
    headers: HeaderMap,
) -> Response {
    if path
        .split('/')
        .any(|segment| matches!(segment, "." | "..") || segment.contains(['\\', '\0']))
        || path.starts_with('/')
    {
        return error(StatusCode::NOT_FOUND, "not_found", "not found");
    }
    if let Some(found) = st.assets.get(&path) {
        let cache = if path.starts_with("assets/") {
            IMMUTABLE
        } else {
            "no-cache"
        };
        return reply(found, &headers, cache);
    }
    let last = path.rsplit('/').next().unwrap_or_default();
    if last.contains('.') {
        return error(StatusCode::NOT_FOUND, "not_found", "not found");
    }
    serve(&st, INDEX, &headers, "no-cache")
}

fn serve(st: &Shared, path: &str, headers: &HeaderMap, cache: &str) -> Response {
    match st.assets.get(path) {
        Some(found) => reply(found, headers, cache),
        None => error(
            StatusCode::SERVICE_UNAVAILABLE,
            "console_not_built",
            "the console has not been built",
        ),
    }
}

fn reply(asset: Asset, request: &HeaderMap, cache: &str) -> Response {
    let unchanged = request
        .get(header::IF_NONE_MATCH)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|tags| tags.split(',').any(|tag| tag.trim() == asset.etag));
    let mut resp = if unchanged {
        StatusCode::NOT_MODIFIED.into_response()
    } else {
        asset.bytes.into_response()
    };
    let headers = resp.headers_mut();
    if !unchanged {
        if let Ok(value) = HeaderValue::from_str(&asset.content_type) {
            headers.insert(header::CONTENT_TYPE, value);
        }
    }
    if let Ok(value) = HeaderValue::from_str(&asset.etag) {
        headers.insert(header::ETAG, value);
    }
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_str(cache).unwrap_or_else(|_| HeaderValue::from_static("no-cache")),
    );
    resp
}

/// The security headers of every response of the console (D12).
async fn secure_headers(State(st): State<Arc<Shared>>, req: Request, next: Next) -> Response {
    let mut resp = next.run(req).await;
    let headers = resp.headers_mut();
    headers.insert(header::CONTENT_SECURITY_POLICY, st.csp.clone());
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(
        HeaderName::from_static("cross-origin-opener-policy"),
        HeaderValue::from_static("same-origin"),
    );
    if st.cfg.secure {
        headers.insert(
            header::STRICT_TRANSPORT_SECURITY,
            HeaderValue::from_static("max-age=31536000; includeSubDomains"),
        );
    }
    resp
}
