use jiff::Timestamp;
use litellm_ports::oauth::{IdClaims, IdTokenVerifier, VerifyError};
use litellm_util::jws::{Jws, JwsError, KeySet};
use litellm_util::secret::SecretValue;
use serde_json::Value;
use url::Url;

use super::{OAuthHttp, Purpose};

/// Verifies the id token of an upstream authorization server against the issuer's JWK Set, for the
/// identity binding of per-user tokens. The key set is fetched through the same URL policy as
/// every other outbound OAuth request. A token passes only when the signature holds under an
/// algorithm of the allowed list, the issuer is exactly the expected one, an expected audience is
/// listed, it has not expired, is already valid, and carries the nonce the flow started with.
pub struct JwksIdTokenVerifier {
    http: OAuthHttp,
}

impl JwksIdTokenVerifier {
    pub fn new(http: OAuthHttp) -> JwksIdTokenVerifier {
        JwksIdTokenVerifier { http }
    }

    async fn keys(&self, jwks_url: &Url) -> Result<KeySet, VerifyError> {
        let response = self
            .http
            .get(Purpose::Jwks, jwks_url)
            .await
            .map_err(|_| VerifyError::KeyUnavailable)?;
        if !response.status.is_success() {
            return Err(VerifyError::KeyUnavailable);
        }
        KeySet::parse(&response.body).ok_or(VerifyError::KeyUnavailable)
    }
}

fn timestamp(claims: &serde_json::Map<String, Value>, name: &str) -> Option<Timestamp> {
    Timestamp::from_second(claims.get(name)?.as_i64()?).ok()
}

fn audiences(claims: &serde_json::Map<String, Value>) -> Vec<String> {
    match claims.get("aud") {
        Some(Value::String(one)) => vec![one.clone()],
        Some(Value::Array(many)) => many
            .iter()
            .filter_map(|value| value.as_str().map(str::to_owned))
            .collect(),
        _ => Vec::new(),
    }
}

impl IdTokenVerifier for JwksIdTokenVerifier {
    async fn verify(
        &self,
        token: &SecretValue,
        issuer: &str,
        jwks_url: &Url,
        expected_audiences: &[String],
        nonce: Option<&str>,
        now: Timestamp,
    ) -> Result<IdClaims, VerifyError> {
        let jws = Jws::parse(token.expose()).map_err(|error| match error {
            JwsError::Algorithm => VerifyError::AlgNotAllowed,
            JwsError::Malformed | JwsError::Signature => VerifyError::Malformed,
        })?;
        let keys = self.keys(jwks_url).await?;
        jws.verify(&keys).map_err(|error| match error {
            JwsError::Algorithm => VerifyError::AlgNotAllowed,
            JwsError::Malformed | JwsError::Signature => VerifyError::BadSignature,
        })?;
        let claims = jws.claims;
        if claims.get("iss").and_then(Value::as_str) != Some(issuer) {
            return Err(VerifyError::WrongIssuer);
        }
        let audience = audiences(&claims);
        if !audience
            .iter()
            .any(|aud| expected_audiences.iter().any(|expected| expected == aud))
        {
            return Err(VerifyError::WrongAudience);
        }
        let exp = timestamp(&claims, "exp").ok_or(VerifyError::Malformed)?;
        if exp <= now {
            return Err(VerifyError::Expired);
        }
        if timestamp(&claims, "nbf").is_some_and(|nbf| nbf > now) {
            return Err(VerifyError::NotYetValid);
        }
        let token_nonce = claims.get("nonce").and_then(Value::as_str);
        if nonce.is_some_and(|expected| token_nonce != Some(expected)) {
            return Err(VerifyError::NonceMismatch);
        }
        let subject = claims
            .get("sub")
            .and_then(Value::as_str)
            .filter(|sub| !sub.is_empty())
            .ok_or(VerifyError::Malformed)?
            .to_owned();
        Ok(IdClaims {
            issuer: issuer.to_owned(),
            subject,
            email: claims
                .get("email")
                .and_then(Value::as_str)
                .map(str::to_owned),
            email_verified: claims.get("email_verified").and_then(Value::as_bool),
            audience,
            nonce: token_nonce.map(str::to_owned),
            exp,
            extra: claims,
        })
    }
}
