//! Request token verification (design §8.10.13): Ed25519 JWS, audience `sandbox-runner`,
//! lifetime at most 60 seconds, one use per `jti`.

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use litellm_domain::sandbox::token::{AUDIENCE, ClaimsInvalid, MAX_LIFETIME_SECS, RequestClaims};
use litellm_util::jws::{Algorithm, Jws, KeySet};

const CLOCK_SKEW_SECS: i64 = 5;
const MAX_TRACKED: usize = 200_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TokenError {
    #[error("the request token is malformed")]
    Malformed,
    #[error("the request token signature is not valid")]
    Signature,
    #[error("the request token has expired or is not yet valid")]
    Expired,
    #[error("the request token lives longer than {MAX_LIFETIME_SECS} seconds")]
    TooLong,
    #[error("the request token audience is not `{AUDIENCE}`")]
    Audience,
    #[error("the request token was already used")]
    Replayed,
    #[error("the replay cache is full")]
    CacheFull,
}

#[derive(Debug, Default)]
pub struct JtiCache {
    seen: Mutex<HashMap<String, i64>>,
}

impl JtiCache {
    pub fn new() -> JtiCache {
        JtiCache::default()
    }

    /// Records `id` until `until`; false when it is already recorded and still live.
    pub fn insert_once(&self, id: &str, now: i64, until: i64) -> Result<(), TokenError> {
        let mut seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
        seen.retain(|_, expires| *expires > now);
        if seen.contains_key(id) {
            return Err(TokenError::Replayed);
        }
        if seen.len() >= MAX_TRACKED {
            return Err(TokenError::CacheFull);
        }
        seen.insert(id.to_owned(), until);
        Ok(())
    }
}

pub struct RequestToken;

impl RequestToken {
    pub fn verify(
        keys: &KeySet,
        compact: &str,
        now: i64,
        cache: &JtiCache,
    ) -> Result<RequestClaims, TokenError> {
        let jws = Jws::parse(compact).map_err(|_| TokenError::Malformed)?;
        if jws.alg != Algorithm::EdDsa {
            return Err(TokenError::Malformed);
        }
        jws.verify(keys).map_err(|_| TokenError::Signature)?;
        let claims = RequestClaims::from_map(&jws.claims).map_err(|ClaimsInvalid(field)| {
            if field == "aud" {
                TokenError::Audience
            } else {
                TokenError::Malformed
            }
        })?;
        if claims.expires_at <= now || claims.issued_at > now + CLOCK_SKEW_SECS {
            return Err(TokenError::Expired);
        }
        if claims.expires_at - claims.issued_at > MAX_LIFETIME_SECS {
            return Err(TokenError::TooLong);
        }
        cache.insert_once(&claims.jti, now, claims.expires_at)?;
        Ok(claims)
    }
}
