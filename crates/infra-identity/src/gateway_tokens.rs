//! Gateway session access tokens (design §8.10.12 "网关会话 token"): EdDSA compact JWS issued by
//! the gateway as authorization server and verified by it as protected resource.
//!
//! Every byte of signing and verification goes through `util::jws`; this file only decides the
//! claim set and its checks. The algorithm list holds `EdDSA` alone, so `none`, HMAC and any other
//! family are refused before a key is looked at, and a token whose `kid` names no key of the ring
//! verifies against nothing. A token expresses identity only: the caller reloads user, team,
//! permissions and the grant on every request, so a revocation takes effect at once.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::ids::{OAuthGrantId, TeamId, UserId};
use litellm_domain::oauth::scope::OAuthScope;
use litellm_domain::secret_ref::SecretRef;
use litellm_ports::clock::{Clock, SecretRng};
use litellm_ports::oauth::{
    AccessClaims, AccessTokenSigner, AccessTokenVerifier, EnvelopeJws, SignError, VerifiedAccess,
    VerifyError,
};
use litellm_ports::secrets::SecretResolver;
use litellm_util::jws::{Algorithm, Jws, JwsError, KeySet, SigningKey, sign_compact};
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value, json};
use url::Url;

/// How far an `iat` may lie in the future before the token counts as not yet valid.
const CLOCK_LEEWAY: Duration = Duration::from_secs(60);
const JTI_BYTES: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum KeyRingError {
    #[error("the signing key ring is empty")]
    Empty,
    #[error("a signing key id is empty or used twice")]
    BadKeyId,
    #[error("signing key `{0}` is not an Ed25519 key")]
    NotEd25519(usize),
    #[error("the public key set could not be built")]
    PublicSet,
}

/// Why the signing key ring of `oauth.signing_keys` could not be loaded. Entries are named by
/// their position and key id; no variant carries a reference, a secret or key material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum KeyLoadError {
    #[error("signing key {0} could not be resolved")]
    Unresolved(usize),
    #[error("signing key {0} is not an unencrypted PEM private key")]
    NotPem(usize),
    #[error(transparent)]
    Ring(#[from] KeyRingError),
}

/// The gateway's signing keys. The last entry is the newest and signs; every entry verifies, so a
/// rotation adds a key and drops the old one once its tokens have expired.
pub struct GatewayKeys {
    signing: Vec<(String, SigningKey)>,
    public: KeySet,
    jwks: Value,
}

impl std::fmt::Debug for GatewayKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GatewayKeys(..)")
    }
}

impl GatewayKeys {
    pub fn new(keys: Vec<(String, SigningKey)>) -> Result<GatewayKeys, KeyRingError> {
        if keys.is_empty() {
            return Err(KeyRingError::Empty);
        }
        let mut kids = BTreeSet::new();
        let mut jwk = Vec::with_capacity(keys.len());
        for (index, (kid, key)) in keys.iter().enumerate() {
            if kid.is_empty() || !kids.insert(kid.as_str()) {
                return Err(KeyRingError::BadKeyId);
            }
            jwk.push(
                key.ed25519_public_jwk(kid)
                    .ok_or(KeyRingError::NotEd25519(index))?,
            );
        }
        let jwks = json!({ "keys": jwk });
        let document = serde_json::to_vec(&jwks).map_err(|_| KeyRingError::PublicSet)?;
        let public = KeySet::parse(&document).ok_or(KeyRingError::PublicSet)?;
        Ok(GatewayKeys {
            signing: keys,
            public,
            jwks,
        })
    }

    /// Resolves the ring from `oauth.signing_keys`: each `(kid, reference)` names a secret whose
    /// value is an Ed25519 private key in PEM. The order is the ring's: the last entry signs,
    /// every entry verifies. An entry that does not resolve or parse refuses the whole ring, so a
    /// gateway never starts with a key set it was not given.
    pub async fn resolve<R: SecretResolver>(
        resolver: &R,
        entries: &[(String, SecretRef)],
    ) -> Result<GatewayKeys, KeyLoadError> {
        let mut keys = Vec::with_capacity(entries.len());
        for (index, (kid, reference)) in entries.iter().enumerate() {
            let secret = resolver
                .resolve(reference)
                .await
                .map_err(|_| KeyLoadError::Unresolved(index))?;
            let key = SigningKey::from_pem(secret.expose()).ok_or(KeyLoadError::NotPem(index))?;
            keys.push((kid.clone(), key));
        }
        Ok(GatewayKeys::new(keys)?)
    }

    /// The JWK Set `GET /.well-known/jwks.json` publishes: public keys only.
    pub fn jwks(&self) -> &Value {
        &self.jwks
    }

    fn active(&self) -> Option<&(String, SigningKey)> {
        self.signing.last()
    }
}

pub struct GatewayTokenSigner {
    keys: Arc<GatewayKeys>,
    issuer: String,
    clock: Arc<dyn Clock>,
    rng: Arc<dyn SecretRng>,
}

impl GatewayTokenSigner {
    pub fn new(
        keys: Arc<GatewayKeys>,
        issuer: String,
        clock: Arc<dyn Clock>,
        rng: Arc<dyn SecretRng>,
    ) -> GatewayTokenSigner {
        GatewayTokenSigner {
            keys,
            issuer,
            clock,
            rng,
        }
    }

    fn jti(&self) -> String {
        let mut bytes = [0_u8; JTI_BYTES];
        self.rng.fill(&mut bytes);
        hex::encode(bytes)
    }
}

fn seconds(timestamp: Timestamp) -> i64 {
    timestamp.as_second()
}

fn scope_text(scopes: &BTreeSet<OAuthScope>) -> String {
    scopes
        .iter()
        .map(OAuthScope::wire)
        .collect::<Vec<_>>()
        .join(" ")
}

impl AccessTokenSigner for GatewayTokenSigner {
    fn sign(&self, claims: &AccessClaims) -> Result<SecretValue, SignError> {
        let (kid, key) = self.keys.active().ok_or(SignError::NoActiveKey)?;
        let now = self.clock.now();
        let lifetime =
            jiff::SignedDuration::try_from(claims.ttl).map_err(|_| SignError::KeyUnavailable)?;
        let expires = now
            .checked_add(lifetime)
            .map_err(|_| SignError::KeyUnavailable)?;
        let mut body = Map::new();
        body.insert("iss".to_owned(), json!(self.issuer));
        body.insert("aud".to_owned(), json!(claims.aud.as_str()));
        body.insert("sub".to_owned(), json!(claims.sub.to_string()));
        body.insert("client_id".to_owned(), json!(claims.client_id));
        body.insert("team_id".to_owned(), json!(claims.team_id.to_string()));
        body.insert("grant_id".to_owned(), json!(claims.grant_id.to_string()));
        body.insert("scope".to_owned(), json!(scope_text(&claims.scopes)));
        body.insert("jti".to_owned(), json!(self.jti()));
        body.insert("iat".to_owned(), json!(seconds(now)));
        body.insert("exp".to_owned(), json!(seconds(expires)));
        sign_compact(key, Some(kid), &body)
            .map(SecretValue::new)
            .map_err(|_| SignError::KeyUnavailable)
    }
}

pub struct GatewayTokenVerifier {
    keys: Arc<GatewayKeys>,
    issuer: String,
}

impl GatewayTokenVerifier {
    pub fn new(keys: Arc<GatewayKeys>, issuer: String) -> GatewayTokenVerifier {
        GatewayTokenVerifier { keys, issuer }
    }
}

fn text<'a>(claims: &'a Map<String, Value>, name: &str) -> Result<&'a str, VerifyError> {
    claims
        .get(name)
        .and_then(Value::as_str)
        .ok_or(VerifyError::Malformed)
}

fn instant(claims: &Map<String, Value>, name: &str) -> Result<Timestamp, VerifyError> {
    let value = claims
        .get(name)
        .and_then(Value::as_i64)
        .ok_or(VerifyError::Malformed)?;
    Timestamp::from_second(value).map_err(|_| VerifyError::Malformed)
}

impl AccessTokenVerifier for GatewayTokenVerifier {
    fn verify(&self, token: &SecretValue, now: Timestamp) -> Result<VerifiedAccess, VerifyError> {
        let jws = Jws::parse(token.expose()).map_err(|error| match error {
            JwsError::Algorithm => VerifyError::AlgNotAllowed,
            JwsError::Malformed | JwsError::Signature => VerifyError::Malformed,
        })?;
        if jws.alg != Algorithm::EdDsa {
            return Err(VerifyError::AlgNotAllowed);
        }
        if jws.kid.is_none() {
            return Err(VerifyError::Malformed);
        }
        jws.verify(&self.keys.public)
            .map_err(|_| VerifyError::BadSignature)?;
        let claims = &jws.claims;
        if text(claims, "iss")? != self.issuer {
            return Err(VerifyError::WrongIssuer);
        }
        let exp = instant(claims, "exp")?;
        if now >= exp {
            return Err(VerifyError::Expired);
        }
        let issued = instant(claims, "iat")?;
        let leeway =
            jiff::SignedDuration::try_from(CLOCK_LEEWAY).map_err(|_| VerifyError::Malformed)?;
        if issued
            > now
                .checked_add(leeway)
                .map_err(|_| VerifyError::Malformed)?
        {
            return Err(VerifyError::NotYetValid);
        }
        let aud = Url::parse(text(claims, "aud")?).map_err(|_| VerifyError::WrongAudience)?;
        let scopes = text(claims, "scope")?
            .split_whitespace()
            .map(|raw| {
                raw.parse::<OAuthScope>()
                    .map_err(|()| VerifyError::Malformed)
            })
            .collect::<Result<BTreeSet<_>, _>>()?;
        Ok(VerifiedAccess {
            sub: text(claims, "sub")?
                .parse::<UserId>()
                .map_err(|_| VerifyError::Malformed)?,
            client_id: text(claims, "client_id")?.to_owned(),
            team_id: text(claims, "team_id")?
                .parse::<TeamId>()
                .map_err(|_| VerifyError::Malformed)?,
            grant_id: text(claims, "grant_id")?
                .parse::<OAuthGrantId>()
                .map_err(|_| VerifyError::Malformed)?,
            aud,
            scopes,
            exp,
            jti: text(claims, "jti")?.to_owned(),
        })
    }
}

impl EnvelopeJws for GatewayKeys {
    fn sign(&self, claims: &Map<String, Value>) -> Result<String, SignError> {
        let (kid, key) = self.active().ok_or(SignError::NoActiveKey)?;
        sign_compact(key, Some(kid), claims).map_err(|_| SignError::KeyUnavailable)
    }

    fn verify(&self, token: &str) -> Result<Map<String, Value>, VerifyError> {
        let jws = Jws::parse(token).map_err(|error| match error {
            JwsError::Algorithm => VerifyError::AlgNotAllowed,
            JwsError::Malformed | JwsError::Signature => VerifyError::Malformed,
        })?;
        if jws.alg != Algorithm::EdDsa {
            return Err(VerifyError::AlgNotAllowed);
        }
        if jws.kid.is_none() {
            return Err(VerifyError::Malformed);
        }
        jws.verify(&self.public)
            .map_err(|_| VerifyError::BadSignature)?;
        Ok(jws.claims)
    }
}
