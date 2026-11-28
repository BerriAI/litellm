//! Signing of the short-lived request token the runner verifies.

use litellm_domain::sandbox::token::RequestClaims;
use litellm_util::jws::{SignError, SigningKey, sign_compact};
use litellm_util::secret::SecretValue;

pub fn sign_request_token(
    key: &SigningKey,
    kid: Option<&str>,
    claims: &RequestClaims,
) -> Result<SecretValue, SignError> {
    sign_compact(key, kid, &claims.to_map()).map(SecretValue::new)
}
