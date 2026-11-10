//! `/auth/v1/*`: the sign-in surface of the console (design §8.21.14, §8.21.4, §8.21.10; plan
//! Task 28, D12, D30, E-T20-1, E-T21-2).
//!
//! Browser flows (`oidc`, `saml`) end in a redirect: to the path the user asked for on success,
//! to `/ui/login?error=<code>` on failure, where the code is one of `login_failed` and
//! `license_required` and says no more than the sign-in page may show. A flow's binding secret
//! travels in a cookie of its own (`HttpOnly`, path-limited, ten minutes) and is cleared when the
//! flow ends. The SAML response reaches the ACS by a cross-site POST, which a `SameSite=Lax`
//! cookie does not accompany, so that one cookie is `SameSite=None; Secure`. Local logins and
//! logout are JSON. Every reply is `Cache-Control: no-store`.

use std::sync::Arc;

use axum::Router;
use axum::extract::{Path, Request, State};
use axum::response::Response;
use axum::routing::{get, post};
use cookie::time::Duration;
use cookie::{Cookie, SameSite};
use http::header::{CONTENT_TYPE, RETRY_AFTER};
use http::request::Parts;
use http::{HeaderMap, HeaderValue, StatusCode};
use litellm_app::auth::AuthError;
use litellm_app::identity::local::{LocalFlows, LoginError, LoginResult};
use litellm_app::identity::sessions::{IssuedSession, SessionFlows};
use litellm_app::identity::sso::{SsoError, SsoFlows, same_origin_path};
use litellm_domain::ids::IdentityProviderId;
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::session::{
    CSRF_HEADER, Early, PublicEdge, Surface, append_cookie, clear_session_cookies, early,
    error_reply, expire, form_pairs, internal_error, json_reply, only, public_context, read_body,
    read_cookies, read_json, redirect, retry_seconds, set_session_cookies, single_cookie,
};

const LOGIN_PAGE: &str = "/ui/login";
const OIDC_BINDING_COOKIE: &str = "litellm_oidc_binding";
const OIDC_BINDING_PATH: &str = "/auth/v1/oidc";
const SAML_BINDING_COOKIE: &str = "litellm_saml_binding";
const SAML_BINDING_PATH: &str = "/auth/v1/saml";
const BINDING_MAX_AGE_S: i64 = 600;
/// The most a SAML response form may carry (a response itself is limited to 256 KiB before its
/// base64 form).
const SAML_BODY_LIMIT: usize = 384 * 1024;
const LOGIN_BODY_LIMIT: usize = 16 * 1024;
const FORM_MEDIA_TYPE: &str = "application/x-www-form-urlencoded";

/// The services behind `/auth/v1`.
pub struct AuthV1State<A, B, C> {
    pub sso: Arc<A>,
    pub local: Arc<B>,
    pub sessions: Arc<C>,
    pub edge: PublicEdge,
}

pub fn router<A, B, C>(state: AuthV1State<A, B, C>) -> Router
where
    A: SsoFlows,
    B: LocalFlows,
    C: SessionFlows,
{
    let browser = Router::new()
        .route("/auth/v1/providers", get(providers::<A>))
        .route("/auth/v1/oidc/callback", get(oidc_callback::<A>))
        .route("/auth/v1/oidc/{provider_id}/login", get(oidc_login::<A>))
        .route("/auth/v1/saml/{provider_id}/login", get(saml_login::<A>))
        .route("/auth/v1/saml/{provider_id}/acs", post(saml_acs::<A>))
        .route(
            "/auth/v1/saml/{provider_id}/metadata",
            get(saml_metadata::<A>),
        )
        .with_state(Surface {
            service: state.sso,
            edge: state.edge.clone(),
        });
    let local = Router::new()
        .route("/auth/v1/local/login", post(local_login::<B>))
        .route("/auth/v1/local/exchange", post(local_exchange::<B>))
        .with_state(Surface {
            service: state.local,
            edge: state.edge.clone(),
        });
    let logout = Router::new()
        .route("/auth/v1/logout", post(logout::<C>))
        .with_state(Surface {
            service: state.sessions,
            edge: state.edge,
        });
    browser.merge(local).merge(logout)
}

fn sso_code(error: &SsoError) -> &'static str {
    match error {
        SsoError::LicenseRequired(_) | SsoError::LicenseLimit => "license_required",
        SsoError::UnknownProvider
        | SsoError::InvalidReturnTo
        | SsoError::AddressNotAllowed
        | SsoError::UnknownState
        | SsoError::Idp(_)
        | SsoError::Refused
        | SsoError::Saml(_)
        | SsoError::Unavailable => "login_failed",
    }
}

fn failure_target(code: &str) -> String {
    format!("{LOGIN_PAGE}?error={code}")
}

/// A flow's binding cookie: where it is kept and with which `SameSite`.
struct Binding {
    name: &'static str,
    path: &'static str,
    same_site: SameSite,
}

impl Binding {
    fn oidc() -> Binding {
        Binding {
            name: OIDC_BINDING_COOKIE,
            path: OIDC_BINDING_PATH,
            same_site: SameSite::Lax,
        }
    }

    fn saml(edge: &PublicEdge) -> Binding {
        Binding {
            name: SAML_BINDING_COOKIE,
            path: SAML_BINDING_PATH,
            same_site: if edge.cookies.secure {
                SameSite::None
            } else {
                SameSite::Lax
            },
        }
    }

    fn cookie(&self, edge: &PublicEdge, value: &str) -> Cookie<'static> {
        Cookie::build((self.name, value.to_owned()))
            .http_only(true)
            .secure(edge.cookies.secure)
            .same_site(self.same_site)
            .path(self.path)
            .max_age(Duration::seconds(BINDING_MAX_AGE_S))
            .build()
    }

    fn clear(&self, resp: &mut Response, edge: &PublicEdge) -> Result<(), Early> {
        append_cookie(resp, &expire(self.cookie(edge, ""))).map_err(|e| early(internal_error(&e)))
    }
}

fn ended_with_error(
    status: StatusCode,
    code: &str,
    binding: &Binding,
    edge: &PublicEdge,
) -> Response {
    let mut resp = redirect(status, &failure_target(code));
    match binding.clear(&mut resp, edge) {
        Ok(()) => resp,
        Err(failed) => *failed,
    }
}

fn ended_with_session(
    status: StatusCode,
    return_to: &str,
    issued: &IssuedSession,
    binding: &Binding,
    edge: &PublicEdge,
) -> Response {
    let target = if same_origin_path(return_to) {
        return_to
    } else {
        "/"
    };
    let mut resp = redirect(status, target);
    if let Err(error) = set_session_cookies(&mut resp, issued, &edge.cookies) {
        return internal_error(&error);
    }
    match binding.clear(&mut resp, edge) {
        Ok(()) => resp,
        Err(failed) => *failed,
    }
}

fn provider_id(raw: &str) -> Option<IdentityProviderId> {
    raw.parse().ok()
}

fn requested_return_to(parts: &Parts) -> Option<String> {
    let pairs = form_pairs(parts.uri.query().unwrap_or("").as_bytes());
    only(&pairs, "return_to")
        .filter(|path| same_origin_path(path))
        .map(str::to_owned)
}

async fn providers<A: SsoFlows>(State(st): State<Surface<A>>) -> Response {
    let listed: Vec<Value> = st
        .service
        .login_providers()
        .into_iter()
        .map(|p| json!({"id": p.id.to_string(), "name": p.name, "kind": p.kind.name()}))
        .collect();
    json_reply(StatusCode::OK, &json!({"providers": listed}))
}

async fn oidc_login<A: SsoFlows>(
    State(st): State<Surface<A>>,
    Path(raw): Path<String>,
    parts: Parts,
) -> Response {
    let ctx = match public_context(&parts, &st.edge, "/auth/v1/oidc/{provider_id}/login") {
        Ok(ctx) => ctx,
        Err(refused) => return *refused,
    };
    let binding = Binding::oidc();
    let Some(provider) = provider_id(&raw) else {
        return ended_with_error(StatusCode::FOUND, "login_failed", &binding, &st.edge);
    };
    let return_to = requested_return_to(&parts);
    match st
        .service
        .oidc_start(provider, return_to.as_deref(), &ctx)
        .await
    {
        Ok(started) => started_redirect(
            started.authorize_url.as_str(),
            &started.binding,
            &binding,
            &st.edge,
        ),
        Err(error) => ended_with_error(StatusCode::FOUND, sso_code(&error), &binding, &st.edge),
    }
}

fn started_redirect(
    target: &str,
    secret: &SecretValue,
    binding: &Binding,
    edge: &PublicEdge,
) -> Response {
    let mut resp = redirect(StatusCode::FOUND, target);
    match append_cookie(&mut resp, &binding.cookie(edge, secret.expose())) {
        Ok(()) => resp,
        Err(error) => internal_error(&error),
    }
}

async fn oidc_callback<A: SsoFlows>(State(st): State<Surface<A>>, parts: Parts) -> Response {
    let ctx = match public_context(&parts, &st.edge, "/auth/v1/oidc/callback") {
        Ok(ctx) => ctx,
        Err(refused) => return *refused,
    };
    let binding = Binding::oidc();
    let pairs = form_pairs(parts.uri.query().unwrap_or("").as_bytes());
    let (Some(state), Some(code), None) = (
        only(&pairs, "state"),
        only(&pairs, "code"),
        only(&pairs, "error"),
    ) else {
        return ended_with_error(StatusCode::FOUND, "login_failed", &binding, &st.edge);
    };
    let held = single_cookie(&parts.headers, binding.name).unwrap_or_else(|| SecretValue::new(""));
    match st
        .service
        .oidc_callback(state, SecretValue::new(code), &held, &ctx)
        .await
    {
        Ok((issued, return_to)) => {
            ended_with_session(StatusCode::FOUND, &return_to, &issued, &binding, &st.edge)
        }
        Err(error) => ended_with_error(StatusCode::FOUND, sso_code(&error), &binding, &st.edge),
    }
}

async fn saml_login<A: SsoFlows>(
    State(st): State<Surface<A>>,
    Path(raw): Path<String>,
    parts: Parts,
) -> Response {
    let ctx = match public_context(&parts, &st.edge, "/auth/v1/saml/{provider_id}/login") {
        Ok(ctx) => ctx,
        Err(refused) => return *refused,
    };
    let binding = Binding::saml(&st.edge);
    let Some(provider) = provider_id(&raw) else {
        return ended_with_error(StatusCode::FOUND, "login_failed", &binding, &st.edge);
    };
    let return_to = requested_return_to(&parts);
    match st
        .service
        .saml_start(provider, return_to.as_deref(), &ctx)
        .await
    {
        Ok(started) => started_redirect(
            started.redirect_url.as_str(),
            &started.binding,
            &binding,
            &st.edge,
        ),
        Err(error) => ended_with_error(StatusCode::FOUND, sso_code(&error), &binding, &st.edge),
    }
}

fn is_form(headers: &HeaderMap) -> bool {
    headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(';').next())
        .is_some_and(|media| media.trim().eq_ignore_ascii_case(FORM_MEDIA_TYPE))
}

async fn saml_acs<A: SsoFlows>(
    State(st): State<Surface<A>>,
    Path(raw): Path<String>,
    req: Request,
) -> Response {
    let (parts, body) = req.into_parts();
    let ctx = match public_context(&parts, &st.edge, "/auth/v1/saml/{provider_id}/acs") {
        Ok(ctx) => ctx,
        Err(refused) => return *refused,
    };
    if !is_form(&parts.headers) {
        return error_reply(StatusCode::UNSUPPORTED_MEDIA_TYPE, "unsupported_media_type");
    }
    let bytes = match read_body(body, SAML_BODY_LIMIT).await {
        Ok(bytes) => bytes,
        Err(too_large) => return *too_large,
    };
    let binding = Binding::saml(&st.edge);
    let pairs = form_pairs(&bytes);
    let (Some(provider), Some(response)) = (provider_id(&raw), only(&pairs, "SAMLResponse")) else {
        return ended_with_error(StatusCode::SEE_OTHER, "login_failed", &binding, &st.edge);
    };
    let held = single_cookie(&parts.headers, binding.name);
    let outcome = st
        .service
        .saml_acs(
            provider,
            SecretValue::new(response),
            only(&pairs, "RelayState"),
            held.as_ref(),
            &ctx,
        )
        .await;
    match outcome {
        Ok((issued, return_to)) => ended_with_session(
            StatusCode::SEE_OTHER,
            &return_to,
            &issued,
            &binding,
            &st.edge,
        ),
        Err(error) => ended_with_error(StatusCode::SEE_OTHER, sso_code(&error), &binding, &st.edge),
    }
}

async fn saml_metadata<A: SsoFlows>(
    State(st): State<Surface<A>>,
    Path(raw): Path<String>,
) -> Response {
    let Some(provider) = provider_id(&raw) else {
        return error_reply(StatusCode::NOT_FOUND, "not_found");
    };
    match st.service.saml_metadata(provider).await {
        Ok(xml) => {
            let mut resp = Response::new(axum::body::Body::from(xml));
            resp.headers_mut().insert(
                CONTENT_TYPE,
                HeaderValue::from_static("application/samlmetadata+xml"),
            );
            resp
        }
        Err(SsoError::UnknownProvider) => error_reply(StatusCode::NOT_FOUND, "not_found"),
        Err(SsoError::LicenseRequired(_)) => error_reply(StatusCode::FORBIDDEN, "license_required"),
        Err(_) => error_reply(StatusCode::SERVICE_UNAVAILABLE, "unavailable"),
    }
}

#[derive(Deserialize)]
struct LoginBody {
    email: String,
    password: SecretValue,
    response: Option<String>,
}

#[derive(Deserialize)]
struct ExchangeBody {
    code: SecretValue,
}

fn login_error_reply(error: LoginError) -> Response {
    match error {
        LoginError::InvalidCredentials => {
            error_reply(StatusCode::UNAUTHORIZED, "invalid_credentials")
        }
        LoginError::Throttled { retry_after } => {
            let mut resp = error_reply(StatusCode::TOO_MANY_REQUESTS, "throttled");
            resp.headers_mut()
                .insert(RETRY_AFTER, HeaderValue::from(retry_seconds(retry_after)));
            resp
        }
        LoginError::Disabled => error_reply(StatusCode::FORBIDDEN, "account_disabled"),
        LoginError::PolicyRequiresSso => error_reply(StatusCode::FORBIDDEN, "sso_required"),
        LoginError::IpNotAllowed => error_reply(StatusCode::FORBIDDEN, "ip_not_allowed"),
        LoginError::PasswordRejected(_) | LoginError::Breached => {
            error_reply(StatusCode::BAD_REQUEST, "password_rejected")
        }
        LoginError::Unavailable => error_reply(StatusCode::SERVICE_UNAVAILABLE, "unavailable"),
    }
}

fn session_reply(issued: &IssuedSession, edge: &PublicEdge) -> Response {
    let mut resp = json_reply(
        StatusCode::OK,
        &json!({"expires_at": issued.absolute_expires_at.to_string()}),
    );
    match set_session_cookies(&mut resp, issued, &edge.cookies) {
        Ok(()) => resp,
        Err(error) => internal_error(&error),
    }
}

async fn local_login<B: LocalFlows>(State(st): State<Surface<B>>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    let ctx = match public_context(&parts, &st.edge, "/auth/v1/local/login") {
        Ok(ctx) => ctx,
        Err(refused) => return *refused,
    };
    let login: LoginBody = match read_json(&parts.headers, body, LOGIN_BODY_LIMIT).await {
        Ok(login) => login,
        Err(refused) => return *refused,
    };
    let want_code = match login.response.as_deref() {
        None => false,
        Some("code") => true,
        Some(_) => return error_reply(StatusCode::BAD_REQUEST, "invalid_request"),
    };
    match st
        .service
        .login(&login.email, login.password, &ctx, want_code)
        .await
    {
        Ok(LoginResult::Session(issued)) => session_reply(&issued, &st.edge),
        Ok(LoginResult::Code(code)) => json_reply(StatusCode::OK, &json!({"code": code.expose()})),
        Err(error) => login_error_reply(error),
    }
}

async fn local_exchange<B: LocalFlows>(State(st): State<Surface<B>>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    let ctx = match public_context(&parts, &st.edge, "/auth/v1/local/exchange") {
        Ok(ctx) => ctx,
        Err(refused) => return *refused,
    };
    let exchange: ExchangeBody = match read_json(&parts.headers, body, LOGIN_BODY_LIMIT).await {
        Ok(exchange) => exchange,
        Err(refused) => return *refused,
    };
    match st.service.exchange(exchange.code, &ctx).await {
        Ok(issued) => session_reply(&issued, &st.edge),
        Err(error) => login_error_reply(error),
    }
}

pub(crate) fn csrf_header(headers: &HeaderMap) -> Option<SecretValue> {
    let mut values = headers.get_all(CSRF_HEADER).iter();
    match (values.next(), values.next()) {
        (Some(value), None) => value.to_str().ok().map(SecretValue::new),
        _ => None,
    }
}

fn with_cleared_cookies(mut resp: Response, edge: &PublicEdge) -> Response {
    match clear_session_cookies(&mut resp, &edge.cookies) {
        Ok(()) => resp,
        Err(error) => internal_error(&error),
    }
}

/// Ends the session of the cookie. The CSRF check applies as to any unsafe request, so a page of
/// another origin cannot sign the user out. A session that is already gone is answered 401 with
/// the cookies cleared.
async fn logout<C: SessionFlows>(State(st): State<Surface<C>>, parts: Parts) -> Response {
    let ctx = match public_context(&parts, &st.edge, "/auth/v1/logout") {
        Ok(ctx) => ctx,
        Err(refused) => return *refused,
    };
    let cookies = read_cookies(&parts.headers, &st.edge.cookies);
    let Some(session) = cookies.session else {
        return with_cleared_cookies(
            error_reply(StatusCode::UNAUTHORIZED, "unauthenticated"),
            &st.edge,
        );
    };
    let header = csrf_header(&parts.headers);
    let checked = st
        .service
        .authenticate(&session, header.as_ref(), cookies.csrf.as_ref(), true, &ctx)
        .await;
    match checked {
        Ok(_) => {}
        Err(AuthError::Unauthenticated) => {
            return with_cleared_cookies(
                error_reply(StatusCode::UNAUTHORIZED, "unauthenticated"),
                &st.edge,
            );
        }
        Err(AuthError::CsrfFailed) => return error_reply(StatusCode::FORBIDDEN, "csrf_failed"),
        Err(_) => return error_reply(StatusCode::SERVICE_UNAVAILABLE, "unavailable"),
    }
    match st.service.logout(&session).await {
        Ok(end_session) => {
            let body = match end_session {
                Some(url) => json!({"redirect": url.as_str()}),
                None => json!({}),
            };
            with_cleared_cookies(json_reply(StatusCode::OK, &body), &st.edge)
        }
        Err(_) => error_reply(StatusCode::SERVICE_UNAVAILABLE, "unavailable"),
    }
}
