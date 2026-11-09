//! Credential extraction (design §4.3, R-5): the one reading of the API key headers, used by
//! every HTTP surface. `Authorization: Bearer <token>`, `x-api-key` and `x-litellm-api-key` may
//! each be sent; all values present must be the same token, otherwise the request is
//! `Unauthenticated`. A present but malformed header (another scheme, an empty token, a value
//! that is not visible ASCII) is `Unauthenticated` as well.

use http::header::AUTHORIZATION;
use http::{HeaderMap, HeaderValue};
use litellm_app::auth::{AuthError, Credentials};
use litellm_domain::passthrough::headers::{X_API_KEY, X_GOOG_API_KEY, X_LITELLM_API_KEY};
use litellm_util::secret::SecretValue;

/// The presented credentials, `Authorization` first; `None` when no key header is sent.
pub fn credentials(headers: &HeaderMap) -> Result<Option<Credentials>, AuthError> {
    let bearer = headers
        .get_all(AUTHORIZATION)
        .iter()
        .map(|v| bearer_token(v).map(Credentials::Bearer));
    let api_key = headers
        .get_all(X_API_KEY)
        .iter()
        .map(|v| plain_token(v).map(Credentials::XApiKey));
    let litellm_key = headers
        .get_all(X_LITELLM_API_KEY)
        .iter()
        .map(|v| plain_token(v).map(Credentials::XLitellmApiKey));
    let goog_key = headers
        .get_all(X_GOOG_API_KEY)
        .iter()
        .map(|v| plain_token(v).map(Credentials::XGoogApiKey));
    let presented = bearer
        .chain(api_key)
        .chain(litellm_key)
        .chain(goog_key)
        .collect::<Result<Vec<_>, _>>()?;
    let mut all = presented.into_iter();
    let Some(first) = all.next() else {
        return Ok(None);
    };
    if all.any(|other| other.token() != first.token()) {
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
