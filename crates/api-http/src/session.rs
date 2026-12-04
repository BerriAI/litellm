//! What the public identity surfaces share (design §8.21.14, §8.1, plan D4, D12): the session and
//! CSRF cookies, the request context of an unauthenticated route, and the JSON replies.
//!
//! A session cookie is `HttpOnly`, `SameSite=Strict`, `Path=/` and, over TLS, `Secure`; its name
//! carries the `__Host-` prefix unless a cookie domain is configured, which that prefix forbids.
//! The CSRF cookie is readable by the page, which echoes it in `X-CSRF-Token`.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::extract::ConnectInfo;
use axum::response::{IntoResponse, Response};
use cookie::time::Duration;
use cookie::{Cookie, SameSite};
use http::header::{CACHE_CONTROL, CONTENT_TYPE, COOKIE, InvalidHeaderValue, LOCATION, SET_COOKIE};
use http::request::Parts;
use http::{HeaderMap, HeaderValue, StatusCode};
use litellm_app::auth::RequestContext;
use litellm_app::identity::sessions::IssuedSession;
use litellm_util::secret::SecretValue;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::client_ip::{TrustedProxies, request_context};

const SESSION_COOKIE: &str = "litellm_session";
const HOST_SESSION_COOKIE: &str = "__Host-litellm_session";
const CSRF_COOKIE: &str = "litellm_csrf";
/// The header a page echoes its CSRF cookie in.
pub const CSRF_HEADER: &str = "x-csrf-token";

/// Cookie attributes of the bootstrap configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CookieConfig {
    /// `false` only for plain-http development; production serves over TLS.
    pub secure: bool,
    pub domain: Option<String>,
}

impl CookieConfig {
    fn session_cookie_name(&self) -> &'static str {
        if self.secure && self.domain.is_none() {
            HOST_SESSION_COOKIE
        } else {
            SESSION_COOKIE
        }
    }
}

/// The session id and the CSRF token a request carries in cookies.
#[derive(Debug, Clone, Default)]
pub struct SessionCookies {
    pub session: Option<SecretValue>,
    pub csrf: Option<SecretValue>,
}

/// The value of the cookie `name` when the request carries it exactly once; a repeated name is
/// ambiguous (a sibling domain may have set the second one) and counts as absent.
pub(crate) fn single_cookie(headers: &HeaderMap, name: &str) -> Option<SecretValue> {
    let mut found = headers
        .get_all(COOKIE)
        .iter()
        .filter_map(|line| line.to_str().ok())
        .flat_map(Cookie::split_parse)
        .filter_map(|parsed| parsed.ok())
        .filter(|cookie| cookie.name() == name);
    let first = found.next()?;
    if found.next().is_some() {
        return None;
    }
    Some(SecretValue::new(first.value()))
}

pub fn read_cookies(headers: &HeaderMap, cfg: &CookieConfig) -> SessionCookies {
    SessionCookies {
        session: single_cookie(headers, cfg.session_cookie_name()),
        csrf: single_cookie(headers, CSRF_COOKIE),
    }
}

pub(crate) fn append_cookie(
    resp: &mut Response,
    cookie: &Cookie<'_>,
) -> Result<(), InvalidHeaderValue> {
    resp.headers_mut()
        .append(SET_COOKIE, HeaderValue::try_from(cookie.to_string())?);
    Ok(())
}

fn session_cookie(
    cfg: &CookieConfig,
    name: &'static str,
    value: &str,
    http_only: bool,
) -> Cookie<'static> {
    let mut cookie = Cookie::build((name, value.to_owned()))
        .http_only(http_only)
        .secure(cfg.secure)
        .same_site(SameSite::Strict)
        .path("/")
        .build();
    if let Some(domain) = &cfg.domain {
        cookie.set_domain(domain.clone());
    }
    cookie
}

pub fn set_session_cookies(
    resp: &mut Response,
    issued: &IssuedSession,
    cfg: &CookieConfig,
) -> Result<(), InvalidHeaderValue> {
    let session = session_cookie(
        cfg,
        cfg.session_cookie_name(),
        issued.session_id.expose(),
        true,
    );
    let csrf = session_cookie(cfg, CSRF_COOKIE, issued.csrf.expose(), false);
    append_cookie(resp, &session)?;
    append_cookie(resp, &csrf)
}

pub(crate) fn expire(mut cookie: Cookie<'static>) -> Cookie<'static> {
    cookie.set_value("");
    cookie.set_max_age(Duration::ZERO);
    cookie
}

pub fn clear_session_cookies(
    resp: &mut Response,
    cfg: &CookieConfig,
) -> Result<(), InvalidHeaderValue> {
    append_cookie(
        resp,
        &expire(session_cookie(cfg, cfg.session_cookie_name(), "", true)),
    )?;
    append_cookie(resp, &expire(session_cookie(cfg, CSRF_COOKIE, "", false)))
}

/// What every public route needs from the deployment.
#[derive(Debug, Clone)]
pub struct PublicEdge {
    pub trusted_proxies: TrustedProxies,
    pub cookies: CookieConfig,
}

/// The state of one group of routes: the service behind them and the deployment settings.
pub(crate) struct Surface<T> {
    pub(crate) service: Arc<T>,
    pub(crate) edge: PublicEdge,
}

impl<T> Clone for Surface<T> {
    fn clone(&self) -> Self {
        Surface {
            service: Arc::clone(&self.service),
            edge: self.edge.clone(),
        }
    }
}

/// A reply that ends the request early; boxed so that the error side of a `Result` stays small.
pub(crate) type Early = Box<Response>;

pub(crate) fn early(resp: Response) -> Early {
    Box::new(resp)
}

/// The context of the request in `parts` for `route`. A request that did not come through a
/// listener that records its peer is refused: without the peer there is no client address to
/// apply the allowlists and throttles to.
pub(crate) fn public_context(
    parts: &Parts,
    edge: &PublicEdge,
    route: &str,
) -> Result<RequestContext, Early> {
    context_with_headers(parts, edge, route, &[], &[])
}

/// Like [`public_context`], collecting the identity headers a trusted proxy sets and the headers
/// the authentication webhook may receive.
pub(crate) fn context_with_headers(
    parts: &Parts,
    edge: &PublicEdge,
    route: &str,
    identity_header_names: &[String],
    webhook_header_names: &[String],
) -> Result<RequestContext, Early> {
    let Some(ConnectInfo(peer)) = parts.extensions.get::<ConnectInfo<SocketAddr>>() else {
        tracing::error!(route, "the request carries no peer address");
        return Err(early(error_reply(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
        )));
    };
    Ok(request_context(
        parts,
        *peer,
        &edge.trusted_proxies,
        route,
        identity_header_names,
        webhook_header_names,
    ))
}

/// A JSON reply that no cache may keep.
pub(crate) fn json_reply(status: StatusCode, body: &Value) -> Response {
    let mut resp = (
        status,
        [(CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response();
    resp.headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

/// `{"code": "<code>"}`, the failure body of the public routes (the registry, the hub, the sign-in
/// routes): a short machine readable reason.
#[derive(serde::Serialize, utoipa::ToSchema)]
pub struct CodeReply {
    pub code: String,
}

pub(crate) fn error_reply(status: StatusCode, code: &str) -> Response {
    json_reply(
        status,
        &crate::admin::shape(&CodeReply {
            code: code.to_owned(),
        }),
    )
}

pub(crate) fn internal_error(error: &InvalidHeaderValue) -> Response {
    tracing::error!(%error, "a response header could not be built");
    error_reply(StatusCode::INTERNAL_SERVER_ERROR, "internal_error")
}

/// A redirect to `target`; a target that is not a valid header value is replaced by `/`, so a
/// reply never carries a location the caller did not mean.
pub(crate) fn redirect(status: StatusCode, target: &str) -> Response {
    let mut resp = Response::new(Body::empty());
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        LOCATION,
        HeaderValue::from_str(target).unwrap_or_else(|_| HeaderValue::from_static("/")),
    );
    resp.headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

/// The request body as bytes, or the reply to send when it is larger than `limit`.
pub(crate) async fn read_body(body: Body, limit: usize) -> Result<axum::body::Bytes, Early> {
    to_bytes(body, limit).await.map_err(|_| {
        early(error_reply(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
        ))
    })
}

pub(crate) fn is_json(headers: &HeaderMap) -> bool {
    headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(';').next())
        .is_some_and(|media| media.trim().eq_ignore_ascii_case("application/json"))
}

/// A JSON request body of at most `limit` bytes. A page's form cannot send `application/json`,
/// so requiring it keeps a forged cross-site form from reaching the handler.
pub(crate) async fn read_json<T: DeserializeOwned>(
    headers: &HeaderMap,
    body: Body,
    limit: usize,
) -> Result<T, Early> {
    if !is_json(headers) {
        return Err(early(error_reply(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "unsupported_media_type",
        )));
    }
    let bytes = read_body(body, limit).await?;
    serde_json::from_slice(&bytes)
        .map_err(|_| early(error_reply(StatusCode::BAD_REQUEST, "invalid_request")))
}

/// The decoded `name=value` pairs of a query string or form body.
pub(crate) fn form_pairs(raw: &[u8]) -> Vec<(String, String)> {
    url::form_urlencoded::parse(raw)
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect()
}

/// The value of `name` when it appears exactly once.
pub(crate) fn only<'a>(pairs: &'a [(String, String)], name: &str) -> Option<&'a str> {
    let mut found = pairs.iter().filter(|(k, _)| k == name);
    let first = found.next()?;
    found.next().is_none().then_some(first.1.as_str())
}

/// Whole seconds a client should wait, at least one.
pub(crate) fn retry_seconds(wait: std::time::Duration) -> u64 {
    (wait.as_secs() + u64::from(wait.subsec_nanos() > 0)).max(1)
}
