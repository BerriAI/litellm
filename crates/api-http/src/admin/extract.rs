//! What every management handler reads from its request (design §8.11): who calls, the
//! idempotency key, the version precondition and the page.

use std::future::Future;
use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::extract::FromRequestParts;
use axum::response::Response;
use futures_util::future::BoxFuture;
use http::request::Parts;
use http::{HeaderMap, Method, StatusCode};
use litellm_app::admin::Actor;
use litellm_app::admin::idempotent::principal_id;
use litellm_app::admin::throttle::{AdminCallClass, AdminRateGate};
use litellm_app::auth::{AuthError, RequestContext};
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::identity::sessions::SessionFlows;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use super::error::AdminError;
use crate::auth::credentials;
use crate::auth_v1::csrf_header;
use crate::inference::AuthHeaderNames;
use crate::session::{
    PublicEdge, context_with_headers, form_pairs, is_json, json_reply, only, read_cookies,
};

const BODY_LIMIT: usize = 1024 * 1024;
const IDEMPOTENCY_KEY_HEADER: &str = "idempotency-key";
const IDEMPOTENCY_KEY_MAX: usize = 255;
const DEFAULT_LIMIT: usize = 50;
const MAX_LIMIT: usize = 200;

/// The caller of a management request with the context it came in: its actor (the roles it holds
/// now) and where the request came from.
pub struct AdminCaller {
    pub actor: Actor,
    pub ctx: RequestContext,
}

/// Authenticates a management request: a key presented in a header (`Authorization: Bearer`, an
/// API key header) is checked by the API authentication chain; without one, the session cookie
/// is, and an unsafe method then also needs the CSRF token. A request with neither is
/// unauthenticated.
pub trait AdminAuthority: Clone + Send + Sync + 'static {
    fn authenticate(
        &self,
        parts: &Parts,
    ) -> impl Future<Output = Result<AdminCaller, AdminError>> + Send;

    /// [`AdminAuthority::authenticate`] where a session-authenticated unsafe request may carry
    /// `substitute` instead of the CSRF token: only that one check changes. The method, the
    /// throttle class and every other check stay those of the real request. An authority that
    /// has no CSRF check of its own ignores it.
    fn authenticate_with(
        &self,
        parts: &Parts,
        _substitute: Option<&dyn CsrfSubstitute>,
    ) -> impl Future<Output = Result<AdminCaller, AdminError>> + Send {
        self.authenticate(parts)
    }
}

/// What a request carries in place of the CSRF token: a proof about the actor the session
/// authenticated as. The request is refused with a CSRF failure unless the proof holds.
pub trait CsrfSubstitute: Send + Sync {
    fn proves<'a>(&'a self, actor: &'a Actor) -> BoxFuture<'a, bool>;
}

pub struct AdminAuth<A, S> {
    authenticator: Arc<A>,
    sessions: Arc<S>,
    edge: PublicEdge,
    throttle: Option<Arc<dyn AdminRateGate>>,
    header_names: Option<Arc<dyn AuthHeaderNames>>,
}

impl<A, S> AdminAuth<A, S> {
    pub fn new(authenticator: Arc<A>, sessions: Arc<S>, edge: PublicEdge) -> Self {
        AdminAuth {
            authenticator,
            sessions,
            edge,
            throttle: None,
            header_names: None,
        }
    }

    /// Counts every authenticated call against the principal's per-minute limits.
    pub fn with_throttle(mut self, gate: Arc<dyn AdminRateGate>) -> Self {
        self.throttle = Some(gate);
        self
    }

    /// The header names the trusted-proxy and webhook methods read, as the identity providers
    /// configure them now. Without them only keys, JWTs and sessions authenticate a call.
    pub fn with_header_names(mut self, names: Arc<dyn AuthHeaderNames>) -> Self {
        self.header_names = Some(names);
        self
    }
}

impl<A, S> Clone for AdminAuth<A, S> {
    fn clone(&self) -> Self {
        AdminAuth {
            authenticator: Arc::clone(&self.authenticator),
            sessions: Arc::clone(&self.sessions),
            edge: self.edge.clone(),
            throttle: self.throttle.clone(),
            header_names: self.header_names.clone(),
        }
    }
}

/// Routes whose last path segment names a bulk, export, erasure, manual-check or invitation resend
/// operation.
const EXPENSIVE_SEGMENTS: [&str; 7] = [
    "bulk",
    "bulk-update",
    "bulk-create",
    "erasure",
    "exports",
    "health-checks",
    "resend",
];

/// The throttle class of a call: reads count apart from writes, and the expensive operations are
/// writes with a stricter limit.
fn call_class(method: &Method, path: &str) -> AdminCallClass {
    let last = path.trim_end_matches('/').rsplit('/').next().unwrap_or("");
    match (is_unsafe(method), EXPENSIVE_SEGMENTS.contains(&last)) {
        (true, true) => AdminCallClass::Expensive,
        (true, false) => AdminCallClass::Write,
        (false, _) => AdminCallClass::Read,
    }
}

fn is_unsafe(method: &Method) -> bool {
    !matches!(
        *method,
        Method::GET | Method::HEAD | Method::OPTIONS | Method::TRACE
    )
}

impl<A, S> AdminAuth<A, S>
where
    A: ApiAuthentication + 'static,
    S: SessionFlows,
{
    /// A call without a credential header. Identity headers a trusted proxy set (only collected
    /// from a trusted peer) go through the authentication chain first, as they do for inference;
    /// when the chain cannot name a user from them, the session cookie decides. The proxy's own
    /// login cookie travels with a cross-site request, so such a `POST` must declare
    /// `application/json`, which a forged form cannot: the same defence the session path gets from
    /// its CSRF token.
    async fn authenticate_ambient(
        &self,
        parts: &Parts,
        ctx: &RequestContext,
        substitute: Option<&dyn CsrfSubstitute>,
    ) -> Result<Actor, AdminError> {
        if !ctx.identity_headers.is_empty() {
            match self.authenticator.authenticate_admin(None, ctx).await {
                Ok(actor) => {
                    if parts.method == Method::POST && !is_json(&parts.headers) {
                        return Err(AdminError::new(
                            StatusCode::UNSUPPORTED_MEDIA_TYPE,
                            "unsupported_media_type",
                            "the body must be application/json",
                        ));
                    }
                    return Ok(actor);
                }
                Err(AuthError::Unauthenticated) => {}
                Err(other) => return Err(other.into()),
            }
        }
        let cookies = read_cookies(&parts.headers, &self.edge.cookies);
        let session = cookies.session.ok_or(AuthError::Unauthenticated)?;
        let header = csrf_header(&parts.headers);
        let actor = self
            .sessions
            .authenticate(
                &session,
                header.as_ref(),
                cookies.csrf.as_ref(),
                is_unsafe(&parts.method) && substitute.is_none(),
                ctx,
            )
            .await?;
        if let Some(proof) = substitute
            && !proof.proves(&actor).await
        {
            return Err(AuthError::CsrfFailed.into());
        }
        Ok(actor)
    }
}

impl<A, S> AdminAuthority for AdminAuth<A, S>
where
    A: ApiAuthentication + 'static,
    S: SessionFlows,
{
    async fn authenticate(&self, parts: &Parts) -> Result<AdminCaller, AdminError> {
        self.authenticate_with(parts, None).await
    }

    async fn authenticate_with(
        &self,
        parts: &Parts,
        substitute: Option<&dyn CsrfSubstitute>,
    ) -> Result<AdminCaller, AdminError> {
        let (identity, webhook) = match &self.header_names {
            Some(names) => (names.identity(), names.webhook()),
            None => (Vec::new(), Vec::new()),
        };
        let ctx = context_with_headers(parts, &self.edge, parts.uri.path(), &identity, &webhook)
            .map_err(|_| AdminError::internal(&"the request carries no peer address"))?;
        let actor = match credentials(&parts.headers)? {
            Some(creds) => {
                self.authenticator
                    .authenticate_admin(Some(&creds), &ctx)
                    .await?
            }
            None => self.authenticate_ambient(parts, &ctx, substitute).await?,
        };
        if let Some(gate) = &self.throttle {
            gate.check(
                &principal_id(&actor),
                call_class(&parts.method, parts.uri.path()),
            )
            .await
            .map_err(AdminError::from)?;
        }
        Ok(AdminCaller { actor, ctx })
    }
}

/// The state of one group of management routes: the authentication and the service behind them.
pub(crate) struct Group<Au, T> {
    pub(crate) auth: Au,
    pub(crate) service: Arc<T>,
    pub(crate) edge: PublicEdge,
}

impl<Au: Clone, T> Clone for Group<Au, T> {
    fn clone(&self) -> Self {
        Group {
            auth: self.auth.clone(),
            service: Arc::clone(&self.service),
            edge: self.edge.clone(),
        }
    }
}

/// A JSON request body of at most 1 MiB; a page's form cannot send `application/json`, so
/// requiring it keeps a forged cross-site form from reaching a handler.
pub(crate) async fn json_body<T: DeserializeOwned>(
    headers: &HeaderMap,
    body: Body,
) -> Result<T, AdminError> {
    if !is_json(headers) {
        return Err(AdminError::new(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "unsupported_media_type",
            "the body must be application/json",
        ));
    }
    let bytes = to_bytes(body, BODY_LIMIT).await.map_err(|_| {
        AdminError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            "the body is too large",
        )
    })?;
    serde_json::from_slice(&bytes)
        .map_err(|_| AdminError::bad_request("the body is not a valid request"))
}

impl<Au, T> FromRequestParts<Group<Au, T>> for AdminCaller
where
    Au: AdminAuthority,
    T: Send + Sync + 'static,
{
    type Rejection = AdminError;

    async fn from_request_parts(
        parts: &mut Parts,
        state: &Group<Au, T>,
    ) -> Result<AdminCaller, AdminError> {
        state.auth.authenticate(parts).await
    }
}

/// The `Idempotency-Key` header: absent, or exactly one value of 1 to 255 visible ASCII bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdempotencyKey(pub Option<String>);

impl IdempotencyKey {
    /// The key of a request that must carry one.
    pub fn require(self) -> Result<String, AdminError> {
        self.0.ok_or_else(|| {
            AdminError::new(
                StatusCode::BAD_REQUEST,
                "idempotency_key_required",
                "the `Idempotency-Key` header is required",
            )
        })
    }
}

fn idempotency_key(headers: &HeaderMap) -> Result<IdempotencyKey, AdminError> {
    let mut values = headers.get_all(IDEMPOTENCY_KEY_HEADER).iter();
    let (Some(value), None) = (values.next(), values.next()) else {
        return match headers.contains_key(IDEMPOTENCY_KEY_HEADER) {
            true => Err(AdminError::bad_request("`Idempotency-Key` was sent twice")),
            false => Ok(IdempotencyKey(None)),
        };
    };
    match value.to_str() {
        Ok(text) if !text.is_empty() && text.len() <= IDEMPOTENCY_KEY_MAX => {
            Ok(IdempotencyKey(Some(text.to_owned())))
        }
        _ => Err(AdminError::bad_request(
            "`Idempotency-Key` must be 1 to 255 visible ASCII bytes",
        )),
    }
}

impl<St: Send + Sync> FromRequestParts<St> for IdempotencyKey {
    type Rejection = AdminError;

    async fn from_request_parts(
        parts: &mut Parts,
        _state: &St,
    ) -> Result<IdempotencyKey, AdminError> {
        idempotency_key(&parts.headers)
    }
}

/// The `If-Match` header: the version of the resource the caller last read, as the number, quoted
/// or not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IfMatch(pub Option<u64>);

impl IfMatch {
    /// The version of a request that must carry one.
    pub fn require(self) -> Result<u64, AdminError> {
        self.0.ok_or_else(|| {
            AdminError::new(
                StatusCode::PRECONDITION_REQUIRED,
                "precondition_required",
                "the `If-Match` header is required",
            )
        })
    }
}

fn if_match(headers: &HeaderMap) -> Result<IfMatch, AdminError> {
    let mut values = headers.get_all(http::header::IF_MATCH).iter();
    let (Some(value), None) = (values.next(), values.next()) else {
        return match headers.contains_key(http::header::IF_MATCH) {
            true => Err(AdminError::bad_request("`If-Match` was sent twice")),
            false => Ok(IfMatch(None)),
        };
    };
    // A version is compared exactly: a weak tag (`W/"3"`) or `*` names no version (D4).
    let text = value.to_str().unwrap_or("").trim();
    text.trim_matches('"')
        .parse::<u64>()
        .map(|version| IfMatch(Some(version)))
        .map_err(|_| AdminError::bad_request("`If-Match` must be a version number"))
}

impl<St: Send + Sync> FromRequestParts<St> for IfMatch {
    type Rejection = AdminError;

    async fn from_request_parts(parts: &mut Parts, _state: &St) -> Result<IfMatch, AdminError> {
        if_match(&parts.headers)
    }
}

/// `?cursor=&limit=`: a page of at most `limit` items after the item `cursor` names. A list is
/// ordered by id, so the cursor is the id of the last item of the previous page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Page {
    pub cursor: Option<String>,
    pub limit: usize,
}

impl Page {
    /// The page of `items` as a reply `{"items": [...], "next_cursor": ...}`.
    pub fn reply<T>(
        &self,
        mut items: Vec<T>,
        id: impl Fn(&T) -> String,
        render: impl Fn(&T) -> Value,
    ) -> Response {
        items.sort_by_key(&id);
        let mut rest: Vec<T> = match &self.cursor {
            Some(cursor) => items
                .into_iter()
                .filter(|item| id(item) > *cursor)
                .collect(),
            None => items,
        };
        let more = rest.len() > self.limit;
        rest.truncate(self.limit);
        let next_cursor = if more { rest.last().map(&id) } else { None };
        let body = json!({
            "items": rest.iter().map(&render).collect::<Vec<_>>(),
            "next_cursor": next_cursor,
        });
        json_reply(StatusCode::OK, &body)
    }
}

fn page(parts: &Parts) -> Result<Page, AdminError> {
    let pairs = form_pairs(parts.uri.query().unwrap_or("").as_bytes());
    let limit = match only(&pairs, "limit") {
        None => DEFAULT_LIMIT,
        Some(text) => match text.parse::<usize>() {
            Ok(limit) if (1..=MAX_LIMIT).contains(&limit) => limit,
            _ => {
                return Err(AdminError::bad_request(&format!(
                    "`limit` must be a number from 1 to {MAX_LIMIT}"
                )));
            }
        },
    };
    Ok(Page {
        cursor: only(&pairs, "cursor").map(str::to_owned),
        limit,
    })
}

impl<St: Send + Sync> FromRequestParts<St> for Page {
    type Rejection = AdminError;

    async fn from_request_parts(parts: &mut Parts, _state: &St) -> Result<Page, AdminError> {
        page(parts)
    }
}
