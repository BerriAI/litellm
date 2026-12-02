//! Credential extraction (design §4.3, R-5): the one reading of the API key headers, used by
//! every HTTP surface. `Authorization: Bearer <token>`, `x-api-key` and `x-litellm-api-key` may
//! each be sent; all values present must be the same token, otherwise the request is
//! `Unauthenticated`. A present but malformed header (another scheme, an empty token, a value
//! that is not visible ASCII) is `Unauthenticated` as well.

use http::header::{AUTHORIZATION, COOKIE};
use http::{HeaderMap, HeaderName, HeaderValue};
use litellm_app::auth::{ApiCredentials, AuthError, CredentialMode, Credentials};
use litellm_domain::passthrough::headers::{
    AUTHORIZATION as AUTHORIZATION_NAME, INBOUND_CREDENTIAL_HEADERS, X_API_KEY, X_GOOG_API_KEY,
    X_LITELLM_API_KEY,
};
use litellm_util::secret::SecretValue;

/// The presented credentials, `Authorization` first; `None` when no key header is sent.
pub fn credentials(headers: &HeaderMap) -> Result<Option<Credentials>, AuthError> {
    credentials_for(headers, CredentialMode::Standard).map(|read| read.gateway)
}

/// The credential headers of a request read for `mode`. In [`CredentialMode::OAuthDelegate`] a
/// request with `x-litellm-api-key` carries the gateway credential there and the upstream's in
/// `Authorization`. Without it `Authorization` is the gateway credential and nothing is meant
/// for the upstream, so a gateway key is never forwarded as an upstream credential.
pub fn credentials_for(
    headers: &HeaderMap,
    mode: CredentialMode,
) -> Result<ApiCredentials, AuthError> {
    match mode {
        CredentialMode::OAuthDelegate if headers.contains_key(X_LITELLM_API_KEY) => {
            let gateway = read_gateway(headers, &[X_API_KEY, X_LITELLM_API_KEY, X_GOOG_API_KEY])?;
            Ok(ApiCredentials {
                upstream: upstream_bearer(headers)?,
                ..gateway
            })
        }
        CredentialMode::OAuthDelegate => read_gateway(headers, &INBOUND_CREDENTIAL_HEADERS),
        CredentialMode::Standard => {
            let mut read = read_gateway(headers, &INBOUND_CREDENTIAL_HEADERS)?;
            read.consumed.insert(COOKIE);
            Ok(read)
        }
    }
}

fn read_gateway(headers: &HeaderMap, names: &[&str]) -> Result<ApiCredentials, AuthError> {
    let presented = names
        .iter()
        .map(|name| named_credentials(headers, name))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    let mut all = presented.iter();
    let gateway = match all.next() {
        None => None,
        Some((_, first)) if all.any(|(_, other)| other.token() != first.token()) => {
            return Err(AuthError::Unauthenticated);
        }
        Some((_, first)) => Some(first.clone()),
    };
    Ok(ApiCredentials {
        gateway,
        upstream: None,
        consumed: presented.into_iter().map(|(name, _)| name).collect(),
    })
}

fn named_credentials(
    headers: &HeaderMap,
    name: &str,
) -> Result<Vec<(HeaderName, Credentials)>, AuthError> {
    let header = HeaderName::from_bytes(name.as_bytes()).map_err(|_| AuthError::Unauthenticated)?;
    headers
        .get_all(&header)
        .iter()
        .map(|value| {
            let creds = match name {
                AUTHORIZATION_NAME => bearer_token(value).map(Credentials::Bearer),
                X_API_KEY => plain_token(value).map(Credentials::XApiKey),
                X_LITELLM_API_KEY => plain_token(value).map(Credentials::XLitellmApiKey),
                _ => plain_token(value).map(Credentials::XGoogApiKey),
            };
            creds.map(|creds| (header.clone(), creds))
        })
        .collect()
}

fn upstream_bearer(headers: &HeaderMap) -> Result<Option<SecretValue>, AuthError> {
    let tokens = headers
        .get_all(AUTHORIZATION)
        .iter()
        .map(bearer_token)
        .collect::<Result<Vec<_>, _>>()?;
    let mut all = tokens.into_iter();
    let Some(first) = all.next() else {
        return Ok(None);
    };
    if all.any(|other| other != first) {
        return Err(AuthError::Unauthenticated);
    }
    Ok(Some(first))
}

fn bearer_token(value: &HeaderValue) -> Result<SecretValue, AuthError> {
    let raw = value.to_str().map_err(|_| AuthError::Unauthenticated)?;
    match raw.trim().split_once(' ') {
        Some((scheme, token)) if scheme.eq_ignore_ascii_case("bearer") => non_empty(token),
        _ => Err(AuthError::Unauthenticated),
    }
}

fn plain_token(value: &HeaderValue) -> Result<SecretValue, AuthError> {
    non_empty(value.to_str().map_err(|_| AuthError::Unauthenticated)?)
}

fn non_empty(token: &str) -> Result<SecretValue, AuthError> {
    match token.trim() {
        "" => Err(AuthError::Unauthenticated),
        token => Ok(SecretValue::new(token)),
    }
}

const SEC_WEBSOCKET_PROTOCOL: &str = "sec-websocket-protocol";
/// The subprotocol token the official SDKs carry an API key in (a browser WebSocket cannot set
/// headers): `openai-insecure-api-key.<key>`.
const KEY_SUBPROTOCOL_PREFIX: &str = "openai-insecure-api-key.";

fn subprotocol_tokens(headers: &HeaderMap) -> impl Iterator<Item = &str> {
    headers
        .get_all(SEC_WEBSOCKET_PROTOCOL)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(str::trim)
}

/// The credentials of a WebSocket upgrade: the key headers as for any request, and only when
/// there are none, the key of an `openai-insecure-api-key.` subprotocol token. Other tokens are
/// ignored, an empty key or two different keys are `Unauthenticated`, and a header key always
/// wins.
pub fn websocket_credentials(headers: &HeaderMap) -> Result<Option<Credentials>, AuthError> {
    if let Some(from_headers) = credentials(headers)? {
        return Ok(Some(from_headers));
    }
    let mut keys =
        subprotocol_tokens(headers).filter_map(|token| token.strip_prefix(KEY_SUBPROTOCOL_PREFIX));
    let Some(first) = keys.next() else {
        return Ok(None);
    };
    if first.is_empty() || keys.any(|other| other != first) {
        return Err(AuthError::Unauthenticated);
    }
    Ok(Some(Credentials::Bearer(SecretValue::new(first))))
}

/// Whether the request asks for a WebSocket upgrade.
pub(crate) fn is_websocket_upgrade(headers: &HeaderMap) -> bool {
    headers
        .get(http::header::UPGRADE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.eq_ignore_ascii_case("websocket"))
}

/// The `Sec-WebSocket-Protocol` tokens a client offered, without the key-bearing one: what may
/// be selected in the handshake and passed on to an upstream. The key never is.
pub fn offered_subprotocols(headers: &HeaderMap) -> Vec<String> {
    subprotocol_tokens(headers)
        .filter(|token| !token.is_empty() && !token.starts_with(KEY_SUBPROTOCOL_PREFIX))
        .map(str::to_owned)
        .collect()
}

/// What a data-plane route group holds to authenticate an inference caller: the authenticator, the
/// trusted proxies and the header names the request context reads.
pub(crate) struct InferenceAuth<'a, A> {
    pub(crate) auth: &'a A,
    pub(crate) trusted_proxies: &'a crate::client_ip::TrustedProxies,
    pub(crate) identity_header_names: &'a [String],
    pub(crate) webhook_header_names: &'a [String],
}

impl<A: litellm_app::identity::api_auth::ApiAuthentication> InferenceAuth<'_, A> {
    /// Authenticates the caller of `route` as an inference caller; a refusal is the OpenAI-shaped
    /// response to return as it is.
    pub(crate) async fn authenticate(
        &self,
        parts: &http::request::Parts,
        route: &str,
    ) -> Result<std::sync::Arc<litellm_app::auth::Principal>, Box<axum::response::Response>> {
        use litellm_app::error::AppError;
        let refused = |error: AppError| {
            Box::new(crate::inference::fail(
                &error,
                crate::error::ErrorProtocol::OpenAi,
            ))
        };
        let creds = credentials(&parts.headers).map_err(|error| refused(error.into()))?;
        let peer = parts
            .extensions
            .get::<axum::extract::ConnectInfo<std::net::SocketAddr>>()
            .map(|connected| connected.0)
            .ok_or_else(|| refused(AppError::Internal("the peer address is not available")))?;
        let ctx = crate::client_ip::request_context(
            parts,
            peer,
            self.trusted_proxies,
            route,
            self.identity_header_names,
            self.webhook_header_names,
        );
        self.auth
            .authenticate_inference(creds.as_ref(), &ctx)
            .await
            .map_err(|error| refused(error.into()))
    }
}
