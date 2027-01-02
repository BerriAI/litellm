use std::{borrow::Cow, collections::HashSet, iter, time::Duration};

use jiff::{SignedDuration, Timestamp};
use jsonwebtoken::{
    Algorithm, AlgorithmFamily, DecodingKey, Header, Validation, dangerous::insecure_decode_claims,
};
use litellm_config::{JwtIssuerConfig, OneOrMany};
use serde_json::{Map, Value, json};
use spiffe::{SpiffeId, TrustDomain};
use strum::VariantArray;

use super::{JwtSettings, operator::operator_accepts};
use crate::{
    AssertionRejection, AuthHost, Error, JsonFetch, KeyError, KeyFailure, OtherJwtCryptoProvider,
    Searched, Token, TokenError, VerifyDenial,
    identity::jwt::claims::{InternalClaim, nested_value},
    value,
};

pub const ID_JAG_TYP: &str = "oauth-id-jag+jwt";
const JWKS_FETCH_ATTEMPTS: u32 = 3;
const JWKS_UNREACHABLE_BACKOFF: Duration = Duration::from_secs(30);
/// One JWKS fetch attempt: the gateway's request timeout, and the Python proxy's 5 s connect plus 5 s read.
const JWKS_FETCH_TIMEOUT: Duration = Duration::from_secs(10);
const STALE_CACHE_KEY_PREFIX: &str = "litellm_stale_";
const STALE_WRITTEN_AT_CACHE_KEY_PREFIX: &str = "litellm_stale_written_at_";
const UNREACHABLE_CACHE_KEY_PREFIX: &str = "litellm_jwks_unreachable_";
const REFRESHING_CACHE_KEY_PREFIX: &str = "litellm_jwks_refreshing_";
const REFUSED_CACHE_KEY_PREFIX: &str = "litellm_jwks_refused_";
const OIDC_DISCOVERY_PATH: &str = ".well-known/openid-configuration";
/// JWT-SVID 2.1: RS, ES and PS. ES512 is absent only because `verifier` cannot check it.
const JWT_SVID_ALGORITHMS: [Algorithm; 8] = [
    Algorithm::RS256,
    Algorithm::RS384,
    Algorithm::RS512,
    Algorithm::ES256,
    Algorithm::ES384,
    Algorithm::PS256,
    Algorithm::PS384,
    Algorithm::PS512,
];
/// JWT-SVID 2.3: the only values `typ` may have when the header sets it.
const JWT_SVID_TYPES: [&str; 2] = ["JWT", "JOSE"];

/// The JWK members the verifier reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr, strum::VariantArray)]
enum JwkField {
    #[strum(serialize = "kty")]
    Kty,
    #[strum(serialize = "kid")]
    Kid,
    #[strum(serialize = "n")]
    N,
    #[strum(serialize = "e")]
    E,
    #[strum(serialize = "x")]
    X,
    #[strum(serialize = "y")]
    Y,
    #[strum(serialize = "crv")]
    Crv,
}

/// A signing key lookup: the host failed, or the lookup found the key or why there is none.
type Lookup<T> = Result<Result<T, KeyFailure>, Error>;

#[derive(Clone, Debug, PartialEq)]
pub struct Claims(pub Map<String, Value>);

/// What the token endpoint asks of an assertion on top of the trusted issuer.
#[derive(Clone, Debug, Default)]
pub struct Expected {
    pub audience: Vec<String>,
    pub required_claims: Vec<String>,
    /// The only issuers the caller trusts, in place of the gateway's own.
    pub issuers: Option<Vec<AcceptedIssuer>>,
}

/// One issuer a caller trusts. Without a `jwks_url` its keys come from the gateway's entry for the issuer, else from
/// OIDC discovery.
#[derive(Clone, Debug)]
pub struct AcceptedIssuer {
    pub issuer: String,
    pub jwks_url: Option<String>,
}

impl KeyFailure {
    fn unreachable(url: &str) -> Self {
        Self::Unreachable {
            error: format!("TransportError fetching {url} after {JWKS_FETCH_ATTEMPTS} attempts"),
        }
    }
}

pub fn is_jwt(token: &str) -> bool {
    token.split('.').count() == 3
}

/// `get_unverified_claims`: the payload of a well-formed token, signature unchecked.
pub fn unverified_claims(token: &str) -> Option<Claims> {
    if !is_jwt(token) {
        return None;
    }
    insecure_decode_claims(token).ok().map(Claims)
}

/// Whether `token` carries every claim of `verified` that the verifier did not write itself or
/// take from OIDC UserInfo. A claim the token lacks reads as `null`, like `dict.get`.
pub fn presents_claims(token: &str, verified: &Claims) -> bool {
    let Some(presented) = unverified_claims(token) else {
        return false;
    };
    let from_userinfo: Vec<&str> = verified
        .0
        .get(<&str>::from(InternalClaim::UserinfoClaims))
        .and_then(Value::as_array)
        .map(|claims| claims.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    verified
        .0
        .iter()
        .filter(|(claim, _)| !is_internal_claim(claim) && !from_userinfo.contains(&claim.as_str()))
        .all(|(claim, value)| presented.0.get(claim).unwrap_or(&Value::Null) == value)
}

pub(super) fn is_internal_claim(claim: &str) -> bool {
    claim.parse::<InternalClaim>().is_ok()
}

/// `managed_issuer_is_trusted`
pub fn managed_issuer_is_trusted(issuer: &Value, settings: &JwtSettings) -> bool {
    let Some(issuer) = issuer.as_str() else {
        return false;
    };
    match settings
        .config
        .issuers
        .iter()
        .flatten()
        .find(|config| config.issuer == issuer)
    {
        Some(config) => {
            config.audience.as_ref().is_some_and(names_an_audience)
                && !config.disable_audience_validation
        }
        None => {
            settings.issuer.as_deref() == Some(issuer)
                && settings
                    .audience
                    .as_deref()
                    .is_some_and(|aud| !aud.is_empty())
        }
    }
}

fn names_an_audience(audience: &OneOrMany) -> bool {
    match audience {
        OneOrMany::One(audience) => !audience.is_empty(),
        OneOrMany::Many(audiences) => !audiences.is_empty(),
    }
}

/// `auth_jwt`
pub async fn verify(
    host: &impl AuthHost,
    token: &Token,
    settings: &JwtSettings,
    now: Timestamp,
) -> Result<Claims, Error> {
    verify_with_audience(host, token, settings, now, None).await
}

pub async fn verify_with_audience(
    host: &impl AuthHost,
    token: &Token,
    settings: &JwtSettings,
    now: Timestamp,
    audience_override: Option<&[String]>,
) -> Result<Claims, Error> {
    let token = token.expose();
    let header = match header(token) {
        Ok(header) => header,
        Err(error) => return Err(VerifyDenial::Malformed(error).into()),
    };
    if header.typ.as_deref() == Some(ID_JAG_TYP) {
        return Err(VerifyDenial::IdJagNotBearer.into());
    }
    let leeway = leeway(settings);

    if let Some(issuer) = configured_issuer(token, settings) {
        let key = match issuer_key(host, issuer, header.kid.as_deref(), settings, now).await? {
            Ok(key) => key,
            Err(failure) => return Err(VerifyDenial::Key(failure).into()),
        };
        let audience = match audience_override {
            Some(override_aud) => Some(override_aud),
            None => issuer.audience.as_ref().map(OneOrMany::values),
        };
        if audience.is_none() && issuer.spiffe_trust_domain.is_some() {
            return Err(VerifyDenial::Invalid(TokenError::SvidAudienceRequired).into());
        }
        if audience.is_none() && !issuer.disable_audience_validation {
            return Err(VerifyDenial::Invalid(TokenError::AudienceRequired).into());
        }
        let checks = Checks {
            audience,
            issuer: Some(&issuer.issuer),
            require: &[],
            spiffe: issuer.spiffe_trust_domain.as_ref(),
            leeway,
            now,
        };
        return decode(token, &key, &checks)
            .map(|payload| Claims(apply_issuer_claim_mappings(&payload, issuer)))
            .map_err(verify_error);
    }

    if names_an_ungoverned_spiffe_id(token, settings) {
        return Err(VerifyDenial::Invalid(TokenError::SpiffeIssuerNotMatched).into());
    }
    let key = match global_key(host, header.kid.as_deref(), settings, now).await? {
        Ok(key) => key,
        Err(failure) => return Err(VerifyDenial::Key(failure).into()),
    };
    let audience = match audience_override {
        Some(override_aud) => Some(override_aud),
        None => settings.audience.as_ref().map(std::slice::from_ref),
    };
    let checks = Checks {
        audience,
        issuer: settings.issuer.as_deref(),
        require: &[],
        spiffe: None,
        leeway,
        now,
    };
    decode(token, &key, &checks)
        .map(|payload| Claims(without_internal_claims(&payload)))
        .map_err(verify_error)
}

fn verify_error(error: TokenError) -> Error {
    match error {
        TokenError::Expired => VerifyDenial::Expired.into(),
        error => VerifyDenial::Invalid(error).into(),
    }
}

/// `decode_trusted_assertion`. A JWKS outage is the 503 on either issuer path.
pub async fn verify_assertion(
    host: &impl AuthHost,
    token: &Token,
    expected: &Expected,
    settings: &JwtSettings,
    now: Timestamp,
) -> Result<Claims, Error> {
    let token = token.expose();
    let reject = |rejection| Err(VerifyDenial::Assertion(rejection).into());
    let header = match header(token) {
        Ok(header) => header,
        Err(error) => return reject(AssertionRejection::Malformed(error)),
    };
    let claimed_issuer = unverified_claims(token).and_then(|claims| claims.0.get("iss").cloned());
    let issuer_config = match &expected.issuers {
        Some(accepted) => {
            let claimed = claimed_issuer.as_ref().and_then(Value::as_str);
            let Some(config) = accepted_issuer_config(accepted, claimed, settings) else {
                return reject(AssertionRejection::UntrustedIssuer);
            };
            Some(Cow::Owned(config))
        }
        None => configured_issuer(token, settings).map(Cow::Borrowed),
    };
    let issuer_config = issuer_config.as_deref();
    let trusted_issuer = issuer_config
        .map(|config| config.issuer.as_str())
        .or(settings.issuer.as_deref())
        .filter(|issuer| {
            !issuer.is_empty() && claimed_issuer.as_ref().and_then(Value::as_str) == Some(*issuer)
        });
    let Some(trusted_issuer) = trusted_issuer else {
        return reject(AssertionRejection::UntrustedIssuer);
    };
    if issuer_config.is_none() && names_an_ungoverned_spiffe_id(token, settings) {
        return reject(AssertionRejection::Invalid(
            TokenError::SpiffeIssuerNotMatched,
        ));
    }

    let key = match issuer_config {
        Some(config) => issuer_key(host, config, header.kid.as_deref(), settings, now).await?,
        None => global_key(host, header.kid.as_deref(), settings, now).await?,
    };
    let key = match key {
        Ok(key) => key,
        Err(failure @ KeyFailure::Unreachable { .. }) => {
            return Err(VerifyDenial::Key(failure).into());
        }
        // A caller's own issuer publishing no keys is its outage, not a bad token.
        Err(failure @ KeyFailure::NoJwksUri { .. }) if expected.issuers.is_some() => {
            return Err(VerifyDenial::Key(failure).into());
        }
        Err(failure) => return reject(AssertionRejection::NoSigningKey(failure)),
    };
    let checks = Checks {
        audience: Some(&expected.audience),
        issuer: Some(trusted_issuer),
        require: &expected.required_claims,
        spiffe: issuer_config.and_then(|config| config.spiffe_trust_domain.as_ref()),
        leeway: leeway(settings),
        now,
    };
    let payload = match decode(token, &key, &checks) {
        Ok(payload) => payload,
        Err(error) => return reject(AssertionRejection::Invalid(error)),
    };
    let verified = match issuer_config {
        Some(config) => apply_issuer_claim_mappings(&payload, config),
        None => without_internal_claims(&payload),
    };
    if !operator_accepts(host, &verified, settings).await? {
        return reject(AssertionRejection::CustomValidate);
    }
    Ok(Claims(verified))
}

/// Whether a token no configured issuer claims names a SPIFFE ID while some issuer is a SPIFFE trust domain. The
/// global keys check no trust domain, so accepting it would let a wrong or missing `iss` skip every JWT-SVID rule.
fn names_an_ungoverned_spiffe_id(token: &str, settings: &JwtSettings) -> bool {
    settings
        .config
        .issuers
        .iter()
        .flatten()
        .any(|issuer| issuer.spiffe_trust_domain.is_some())
        && unverified_claims(token).is_some_and(|claims| {
            claims
                .0
                .get("sub")
                .and_then(Value::as_str)
                .and_then(|sub| sub.split_once("://"))
                .is_some_and(|(scheme, _)| scheme.eq_ignore_ascii_case("spiffe"))
        })
}

fn configured_issuer<'s>(token: &str, settings: &'s JwtSettings) -> Option<&'s JwtIssuerConfig> {
    let issuers = settings
        .config
        .issuers
        .as_deref()
        .filter(|issuers| !issuers.is_empty())?;
    let claims = unverified_claims(token)?;
    let issuer = claims
        .0
        .get("iss")?
        .as_str()
        .filter(|issuer| !issuer.is_empty())?;
    issuers.iter().find(|config| config.issuer == issuer)
}

/// The config that verifies a token against a caller's own issuers: the listed issuer equal to `iss`, on top of the
/// gateway's entry for it when there is one, so its trust domain and claim mappings still apply.
fn accepted_issuer_config(
    accepted: &[AcceptedIssuer],
    claimed: Option<&str>,
    settings: &JwtSettings,
) -> Option<JwtIssuerConfig> {
    let listed = accepted
        .iter()
        .find(|accepted| Some(accepted.issuer.as_str()) == claimed)?;
    let configured = settings
        .config
        .issuers
        .iter()
        .flatten()
        .find(|config| config.issuer == listed.issuer);
    let base = configured.cloned().unwrap_or_else(|| JwtIssuerConfig {
        issuer: listed.issuer.clone(),
        ..JwtIssuerConfig::default()
    });
    Some(JwtIssuerConfig {
        jwks_url: listed.jwks_url.clone().or_else(|| base.jwks_url.clone()),
        ..base
    })
}

fn jwks_url_for_issuer(issuer: &JwtIssuerConfig) -> String {
    match issuer.jwks_url.as_deref().filter(|url| !url.is_empty()) {
        Some(url) => url.to_owned(),
        None => format!(
            "{}/{OIDC_DISCOVERY_PATH}",
            issuer.issuer.trim_end_matches('/')
        ),
    }
}

fn without_internal_claims(payload: &Map<String, Value>) -> Map<String, Value> {
    payload
        .iter()
        .filter(|(claim, _)| !is_internal_claim(claim))
        .map(|(claim, value)| (claim.clone(), value.clone()))
        .collect()
}

/// Claims that gained names after they were verified, mapped again by the issuer that signed the token.
pub(super) fn with_issuer_claim_mappings(
    token: &Token,
    settings: &JwtSettings,
    claims: Map<String, Value>,
) -> Map<String, Value> {
    match configured_issuer(token.expose(), settings) {
        Some(issuer) => apply_issuer_claim_mappings(&claims, issuer),
        None => claims,
    }
}

/// `_apply_issuer_claim_mappings`: the issuer's own claim names normalized into `_litellm_*`.
fn apply_issuer_claim_mappings(
    payload: &Map<String, Value>,
    issuer: &JwtIssuerConfig,
) -> Map<String, Value> {
    let mappings = [
        (&issuer.user_id_jwt_field, InternalClaim::UserId),
        (&issuer.user_email_jwt_field, InternalClaim::UserEmail),
        (&issuer.team_id_jwt_field, InternalClaim::TeamId),
        (&issuer.team_ids_jwt_field, InternalClaim::TeamIds),
        (&issuer.org_id_jwt_field, InternalClaim::OrgId),
        (&issuer.end_user_id_jwt_field, InternalClaim::EndUserId),
        (
            &issuer.customer_org_alias_jwt_field,
            InternalClaim::CustomerOrgAlias,
        ),
        (
            &issuer.customer_member_id_jwt_field,
            InternalClaim::CustomerMemberId,
        ),
        (
            &issuer.customer_team_id_jwt_field,
            InternalClaim::CustomerTeamId,
        ),
    ];
    let mapped = mappings.into_iter().filter_map(|(field, claim)| {
        let value = nested_value(payload, field.as_ref()?)?;
        let present = !value.is_null() && value.as_str() != Some("");
        present.then(|| (<&str>::from(claim).to_owned(), value.clone()))
    });
    without_internal_claims(payload)
        .into_iter()
        .chain(iter::once((
            <&str>::from(InternalClaim::Issuer).to_owned(),
            Value::String(issuer.issuer.clone()),
        )))
        .chain(mapped)
        .collect()
}

async fn issuer_key(
    host: &impl AuthHost,
    issuer: &JwtIssuerConfig,
    kid: Option<&str>,
    settings: &JwtSettings,
    now: Timestamp,
) -> Lookup<Map<String, Value>> {
    let usable = match issuer.spiffe_trust_domain {
        Some(_) => verifies_jwt_svids,
        None => any_key,
    };
    key_from_jwks_url(
        host,
        &jwks_url_for_issuer(issuer),
        kid,
        usable,
        settings,
        now,
    )
    .await
}

fn any_key(_: &Map<String, Value>) -> bool {
    true
}

/// SPIFFE bundle 4.2.2 names a JWT-SVID key `jwt-svid`, and an OIDC JWKS (RFC 7517 4.2) a signing key `sig` or no
/// `use` at all, as SPIRE's OIDC Discovery Provider publishes it. Any other use, such as an `x509-svid` CA, is skipped.
fn verifies_jwt_svids(key: &Map<String, Value>) -> bool {
    match key.get("use") {
        None => true,
        Some(Value::String(key_use)) => key_use == "jwt-svid" || key_use == "sig",
        Some(_) => false,
    }
}

/// `get_public_key`: the first of the global JWKS endpoints (`litellm_jwtauth.public_key_url`, else
/// `JWT_PUBLIC_KEY_URL`) that holds the kid.
async fn global_key(
    host: &impl AuthHost,
    kid: Option<&str>,
    settings: &JwtSettings,
    now: Timestamp,
) -> Lookup<Map<String, Value>> {
    let urls: Vec<&str> = settings
        .public_key_urls
        .iter()
        .map(|url| url.trim())
        .filter(|url| !url.is_empty())
        .collect();
    if urls.is_empty() {
        return Ok(Err(KeyFailure::MissingUrl));
    }
    for url in &urls {
        match key_from_jwks_url(host, url, kid, any_key, settings, now).await? {
            Err(KeyFailure::NoMatch { .. }) => continue,
            found => return Ok(found),
        }
    }
    Ok(Err(KeyFailure::NoMatch {
        keys: Searched::Urls(urls.into_iter().map(str::to_owned).collect()),
        kid: kid.map(str::to_owned),
    }))
}

/// `_get_public_key_from_jwks_url`
async fn key_from_jwks_url(
    host: &impl AuthHost,
    url: &str,
    kid: Option<&str>,
    usable: fn(&Map<String, Value>) -> bool,
    settings: &JwtSettings,
    now: Timestamp,
) -> Lookup<Map<String, Value>> {
    let found = if url.contains(OIDC_DISCOVERY_PATH) {
        keys_through_discovery(host, url, settings, now).await?
    } else {
        keys_at(host, url.to_owned(), settings, now).await?
    };
    let (jwks_url, keys) = match found {
        Ok(found) => found,
        Err(failure) => return Ok(Err(failure)),
    };
    Ok(parse_keys(&keys, kid, usable)
        .cloned()
        .ok_or_else(|| KeyFailure::NoMatch {
            keys: Searched::Url(jwks_url),
            kid: kid.map(str::to_owned),
        }))
}

async fn keys_at(
    host: &impl AuthHost,
    jwks_url: String,
    settings: &JwtSettings,
    now: Timestamp,
) -> Lookup<(String, Value)> {
    let cache_key = jwks_cache_key(&jwks_url);
    Ok(
        cached_with_stale_fallback(host, &cache_key, Source::Jwks(&jwks_url), settings, now)
            .await?
            .map(|keys| (jwks_url, keys)),
    )
}

fn jwks_cache_key(jwks_url: &str) -> String {
    format!("litellm_jwt_auth_keys_{jwks_url}")
}

/// A stale discovery document is only used while its keys need no fetch, since the IdP may have moved `jwks_uri`.
async fn keys_through_discovery(
    host: &impl AuthHost,
    url: &str,
    settings: &JwtSettings,
    now: Timestamp,
) -> Lookup<(String, Value)> {
    let cache_key = format!("litellm_oidc_discovery_{url}");
    let refreshing = match held_copy(host, &cache_key, settings, now).await? {
        Held::Cached(jwks_uri) => {
            return keys_at(host, value::display(&jwks_uri), settings, now).await;
        }
        Held::Graced(jwks_uri) => {
            let jwks_url = value::display(&jwks_uri);
            match held_copy(host, &jwks_cache_key(&jwks_url), settings, now).await? {
                Held::Cached(keys) | Held::Graced(keys) => return Ok(Ok((jwks_url, keys))),
                Held::Missing { .. } => true,
            }
        }
        Held::Missing { refreshing } => refreshing,
    };
    match refresh_or_serve_stale(
        host,
        &cache_key,
        Source::Discovery(url),
        settings,
        now,
        refreshing,
    )
    .await?
    {
        Ok(jwks_uri) => keys_at(host, value::display(&jwks_uri), settings, now).await,
        Err(failure) => Ok(Err(failure)),
    }
}

/// `parse_keys`: a lone key matches when its kid does or the token names none; among several,
/// the last whose kid equals the token's. Not `JwkSet::find`, which takes the first, and only after every key in
/// the set has parsed.
fn parse_keys<'k>(
    keys: &'k Value,
    kid: Option<&str>,
    usable: fn(&Map<String, Value>) -> bool,
) -> Option<&'k Map<String, Value>> {
    let kid_matches = |key: &Map<String, Value>| {
        usable(key) && (kid.is_none() || key.get("kid").and_then(Value::as_str) == kid)
    };
    match keys {
        Value::Object(key) if key.len() == 1 => kid_matches(key).then_some(key),
        Value::Array(keys) if keys.len() == 1 => {
            keys.first()?.as_object().filter(|key| kid_matches(key))
        }
        Value::Array(keys) => {
            let kid = kid?;
            keys.iter()
                .filter_map(Value::as_object)
                .rfind(|key| usable(key) && key.get("kid").and_then(Value::as_str) == Some(kid))
        }
        _ => None,
    }
}

#[derive(Clone, Copy)]
enum Source<'a> {
    Discovery(&'a str),
    Jwks(&'a str),
}

/// `_cached_with_stale_fallback` and `_refresh_or_serve_stale`. A copy taken more than
/// `public_key_ttl + public_key_stale_ttl` ago is never served, whatever its cache expiry says.
/// It is also served while another request's refresh is running, unless a refresh was refused since it was taken.
async fn cached_with_stale_fallback(
    host: &impl AuthHost,
    cache_key: &str,
    source: Source<'_>,
    settings: &JwtSettings,
    now: Timestamp,
) -> Lookup<Value> {
    match held_copy(host, cache_key, settings, now).await? {
        Held::Cached(copy) | Held::Graced(copy) => Ok(Ok(copy)),
        Held::Missing { refreshing } => {
            refresh_or_serve_stale(host, cache_key, source, settings, now, refreshing).await
        }
    }
}

enum Held {
    Cached(Value),
    Graced(Value),
    Missing { refreshing: bool },
}

/// A refreshing request reads the stale copy only after its fetch fails, as before the grace existed.
/// The marker is read as shared, so a peer keeps no copy of it past the refresh. The newer of this process's copy and
/// the shared one is served, and a refusal ends the grace unless it is older than both, since a refresh that started
/// earlier but finished later can lower the shared copy time below this process's copy.
async fn held_copy(
    host: &impl AuthHost,
    cache_key: &str,
    settings: &JwtSettings,
    now: Timestamp,
) -> Result<Held, Error> {
    if let Some(cached) = host.cached_document(cache_key).await? {
        return Ok(Held::Cached(cached));
    }
    let (ttl, stale_ttl) = (
        settings.config.public_key_ttl,
        settings.config.public_key_stale_ttl,
    );
    if stale_ttl <= 0.0 {
        return Ok(Held::Missing { refreshing: false });
    }
    let refreshing = host
        .shared_document(&format!("{REFRESHING_CACHE_KEY_PREFIX}{cache_key}"))
        .await?
        == Some(Value::Bool(true));
    if !refreshing {
        return Ok(Held::Missing { refreshing });
    }
    let copies = stale_copies(host, cache_key, ttl, stale_ttl, now).await?;
    let oldest_at = copies.iter().flatten().map(|(_, at)| *at).reduce(f64::min);
    let (Some((stale, _)), Some(copied_at)) = (newest(&copies), oldest_at) else {
        return Ok(Held::Missing { refreshing });
    };
    let refused_key = format!("{REFUSED_CACHE_KEY_PREFIX}{cache_key}");
    let refusals = [
        host.cached_document(&refused_key).await?,
        host.shared_document(&refused_key).await?,
    ];
    if refusals
        .iter()
        .flatten()
        .all(|at| at.as_f64().is_some_and(|at| at < copied_at))
    {
        Ok(Held::Graced(stale.clone()))
    } else {
        Ok(Held::Missing { refreshing })
    }
}

async fn refresh_or_serve_stale(
    host: &impl AuthHost,
    cache_key: &str,
    source: Source<'_>,
    settings: &JwtSettings,
    now: Timestamp,
    refreshing: bool,
) -> Lookup<Value> {
    let (ttl, stale_ttl) = (
        settings.config.public_key_ttl,
        settings.config.public_key_stale_ttl,
    );
    let unreachable_key = format!("{UNREACHABLE_CACHE_KEY_PREFIX}{cache_key}");
    if let Some(recent_failure) = host.cached_document(&unreachable_key).await? {
        let error = value::display(&recent_failure);
        return stale_or_unreachable(host, cache_key, ttl, stale_ttl, now, error).await;
    }
    let refreshing_key = format!("{REFRESHING_CACHE_KEY_PREFIX}{cache_key}");
    let refresh_window = self::ttl(ttl).min(JWKS_FETCH_TIMEOUT);
    let marks = stale_ttl > 0.0 && !refreshing;
    let marker = marks.then(|| RefreshMarker {
        host,
        key: &refreshing_key,
        window: refresh_window,
        settled: false,
    });
    if marks {
        host.cache_document(&refreshing_key, &Value::Bool(true), refresh_window)
            .await?;
    }
    let refreshed = refresh_or_record_outage(host, cache_key, source, ttl, stale_ttl, now).await;
    let refused =
        stale_ttl > 0.0 && !matches!(refreshed, Ok(Ok(_) | Err(KeyFailure::Unreachable { .. })));
    let recorded = if refused {
        record_refusal(host, cache_key, ttl + stale_ttl, now).await
    } else {
        Ok(())
    };
    if marks {
        host.cache_document(&refreshing_key, &Value::Bool(false), refresh_window)
            .await?;
    }
    if let Some(marker) = marker {
        marker.settle();
    }
    recorded?;
    match refreshed? {
        Err(KeyFailure::Unreachable { error }) => {
            stale_or_unreachable(host, cache_key, ttl, stale_ttl, now, error).await
        }
        refreshed => Ok(refreshed),
    }
}

/// Clears the refresh marker when the request that set it is dropped before its refresh settles, since nothing
/// refreshes after that and the requests that find the marker would serve the stale copy until it expires.
struct RefreshMarker<'a, H: AuthHost> {
    host: &'a H,
    key: &'a str,
    window: Duration,
    settled: bool,
}

impl<H: AuthHost> RefreshMarker<'_, H> {
    fn settle(mut self) {
        self.settled = true;
    }
}

impl<H: AuthHost> Drop for RefreshMarker<'_, H> {
    fn drop(&mut self) {
        if !self.settled {
            self.host
                .cache_document_detached(self.key, &Value::Bool(false), self.window);
        }
    }
}

/// Stamped no earlier than the newest copy time this process or the shared cache holds when the refusal came back, so
/// the refusal also ends the grace of a copy that a refresh started after this request wrote first.
async fn record_refusal(
    host: &impl AuthHost,
    cache_key: &str,
    lifetime: f64,
    now: Timestamp,
) -> Result<(), Error> {
    let written_at_key = format!("{STALE_WRITTEN_AT_CACHE_KEY_PREFIX}{cache_key}");
    let own_copy = host
        .cached_copy(
            &format!("{STALE_CACHE_KEY_PREFIX}{cache_key}"),
            &written_at_key,
        )
        .await?;
    let copy_times = [
        own_copy.map(|(_, written_at)| written_at),
        host.shared_document(&written_at_key).await?,
    ];
    let Some(written_at) = copy_times
        .iter()
        .flatten()
        .filter_map(Value::as_f64)
        .reduce(f64::max)
    else {
        return Ok(());
    };
    host.replace_document(
        &format!("{REFUSED_CACHE_KEY_PREFIX}{cache_key}"),
        &json!(epoch_seconds(now).max(written_at)),
        self::ttl(lifetime),
    )
    .await
}

async fn stale_or_unreachable(
    host: &impl AuthHost,
    cache_key: &str,
    ttl: f64,
    stale_ttl: f64,
    now: Timestamp,
    error: String,
) -> Lookup<Value> {
    let copies = stale_copies(host, cache_key, ttl, stale_ttl, now).await?;
    Ok(newest(&copies)
        .map(|(copy, _)| copy.clone())
        .ok_or(KeyFailure::Unreachable { error }))
}

async fn stale_copies(
    host: &impl AuthHost,
    cache_key: &str,
    ttl: f64,
    stale_ttl: f64,
    now: Timestamp,
) -> Result<[Option<(Value, f64)>; 2], Error> {
    if stale_ttl <= 0.0 {
        return Ok([None, None]);
    }
    let stale_key = format!("{STALE_CACHE_KEY_PREFIX}{cache_key}");
    let written_at_key = format!("{STALE_WRITTEN_AT_CACHE_KEY_PREFIX}{cache_key}");
    let usable = |(stale, written_at): (Value, Value)| {
        written_at
            .as_f64()
            .filter(|written_at| epoch_seconds(now) - written_at <= ttl + stale_ttl)
            .map(|written_at| (stale, written_at))
    };
    Ok([
        host.cached_copy(&stale_key, &written_at_key)
            .await?
            .and_then(usable),
        host.shared_copy(&stale_key, &written_at_key)
            .await?
            .and_then(usable),
    ])
}

fn newest(copies: &[Option<(Value, f64)>; 2]) -> Option<&(Value, f64)> {
    copies
        .iter()
        .flatten()
        .reduce(|newest, copy| if copy.1 > newest.1 { copy } else { newest })
}

/// `_refresh_or_record_outage`, once the caller has found no live backoff: an unreachable IdP starts one.
async fn refresh_or_record_outage(
    host: &impl AuthHost,
    cache_key: &str,
    source: Source<'_>,
    ttl: f64,
    stale_ttl: f64,
    now: Timestamp,
) -> Lookup<Value> {
    let refreshed = match refresh(host, source).await? {
        Ok(refreshed) => refreshed,
        Err(KeyFailure::Unreachable { error }) => {
            host.cache_document(
                &format!("{UNREACHABLE_CACHE_KEY_PREFIX}{cache_key}"),
                &Value::String(error.clone()),
                JWKS_UNREACHABLE_BACKOFF,
            )
            .await?;
            return Ok(Err(KeyFailure::Unreachable { error }));
        }
        Err(failure) => return Ok(Err(failure)),
    };
    host.cache_document(cache_key, &refreshed, self::ttl(ttl))
        .await?;
    if stale_ttl > 0.0 {
        let lifetime = self::ttl(ttl + stale_ttl);
        host.cache_document(
            &format!("{STALE_CACHE_KEY_PREFIX}{cache_key}"),
            &refreshed,
            lifetime,
        )
        .await?;
        host.cache_document(
            &format!("{STALE_WRITTEN_AT_CACHE_KEY_PREFIX}{cache_key}"),
            &json!(epoch_seconds(now)),
            lifetime,
        )
        .await?;
    }
    Ok(Ok(refreshed))
}

/// `_fetch_jwks_uri_from_discovery` and `_fetch_jwks_keys`, past the host's fetch.
async fn refresh(host: &impl AuthHost, source: Source<'_>) -> Lookup<Value> {
    let url = match source {
        Source::Discovery(url) | Source::Jwks(url) => url,
    };
    let body = match host.fetch_json(url).await? {
        JsonFetch::Document(body) => body,
        JsonFetch::TransportFailed => return Ok(Err(KeyFailure::unreachable(url))),
        JsonFetch::Unavailable(status) => {
            let endpoint = match source {
                Source::Discovery(_) => "OIDC discovery endpoint",
                Source::Jwks(_) => "JWKS endpoint",
            };
            return Ok(Err(KeyFailure::Unreachable {
                error: format!("JWT Auth: {endpoint} {url} returned status {status}"),
            }));
        }
    };
    Ok(match source {
        Source::Discovery(url) => match body.get("jwks_uri") {
            Some(Value::String(jwks_uri)) if !jwks_uri.is_empty() => {
                Ok(Value::String(jwks_uri.clone()))
            }
            _ => Err(KeyFailure::NoJwksUri {
                url: url.to_owned(),
            }),
        },
        Source::Jwks(_) => Ok(match body.get("keys") {
            Some(keys) => keys.clone(),
            None => body,
        }),
    })
}

pub(super) fn ttl(seconds: f64) -> Duration {
    Duration::try_from_secs_f64(seconds).unwrap_or(Duration::ZERO)
}

/// `jwt.get_unverified_header`, nothing verified.
fn header(token: &str) -> Result<Header, TokenError> {
    let header = jsonwebtoken::decode_header(token)?;
    reject_unprocessed_extensions(&header)?;
    Ok(header)
}

/// jsonwebtoken ignores `crit` and `b64`, but RFC 7515 4.1.11 makes a recipient refuse a critical extension it does
/// not process. PyJWT only processes `b64`, and the gateway only while the payload stays encoded.
fn reject_unprocessed_extensions(header: &Header) -> Result<(), TokenError> {
    let b64 = header.extras.inner().get("b64");
    if b64 == Some(&Value::Bool(false)) {
        return Err(TokenError::UnencodedPayload);
    }
    let Some(crit) = &header.crit else {
        return Ok(());
    };
    match crit
        .iter()
        .find(|extension| *extension != "b64" || b64.is_none())
    {
        Some(extension) => Err(TokenError::CritUnsupported(extension.clone())),
        None if crit.is_empty() => Err(TokenError::CritEmpty),
        None => Ok(()),
    }
}

fn leeway(settings: &JwtSettings) -> SignedDuration {
    SignedDuration::from_secs(i64::try_from(settings.leeway_seconds).unwrap_or(i64::MAX))
}

/// The cached `written_at` stays the float of epoch seconds `time.time()` writes.
fn epoch_seconds(time: Timestamp) -> f64 {
    time.as_duration().as_secs_f64()
}

/// The `jwt.decode` options and arguments `_decode_jwt_with_public_key` passes.
struct Checks<'a> {
    /// `None` turns `verify_aud` off.
    audience: Option<&'a [String]>,
    /// `None` turns `verify_iss` off.
    issuer: Option<&'a str>,
    require: &'a [String],
    /// The issuer's trust domain, which makes the token a JWT-SVID.
    spiffe: Option<&'a TrustDomain>,
    leeway: SignedDuration,
    now: Timestamp,
}

/// `_decode_jwt_with_public_key`: `PyJWK` from the JWK, then `jwt.decode`.
fn decode(
    token: &str,
    jwk: &Map<String, Value>,
    checks: &Checks<'_>,
) -> Result<Map<String, Value>, TokenError> {
    let (key, validation) = verifier(jwk)?;
    let validation = match checks.spiffe {
        Some(_) => Validation {
            algorithms: validation
                .algorithms
                .into_iter()
                .filter(|algorithm| JWT_SVID_ALGORITHMS.contains(algorithm))
                .collect(),
            ..validation
        },
        None => validation,
    };
    let decoded = jsonwebtoken::decode::<Map<String, Value>>(token, &key, &validation)?;
    if checks.spiffe.is_some()
        && let Some(typ) = decoded.header.typ
        && !JWT_SVID_TYPES.contains(&typ.as_str())
    {
        return Err(TokenError::NotAnSvidType(typ));
    }
    validate_claims(&decoded.claims, checks)?;
    Ok(decoded.claims)
}

/// `PyJWT._validate_claims`, in its order. Not `Validation`, which never checks `iat`, and counts an empty `aud` or a
/// `null` required claim as present.
fn validate_claims(payload: &Map<String, Value>, checks: &Checks<'_>) -> Result<(), TokenError> {
    if let Some(claim) = checks
        .require
        .iter()
        .find(|claim| payload.get(*claim).is_none_or(Value::is_null))
    {
        return Err(TokenError::MissingClaim(claim.clone()));
    }
    let date = |claim: &Value, malformed| value::numeric_date(claim).ok_or(malformed);
    if let Some(iat) = payload.get("iat")
        && date(iat, TokenError::IatNotInteger)?.duration_since(checks.now) > checks.leeway
    {
        return Err(TokenError::IssuedInFuture);
    }
    if let Some(nbf) = payload.get("nbf")
        && date(nbf, TokenError::NbfNotInteger)?.duration_since(checks.now) > checks.leeway
    {
        return Err(TokenError::NotYetValid);
    }
    if let Some(exp) = payload.get("exp")
        && checks
            .now
            .duration_since(date(exp, TokenError::ExpNotInteger)?)
            >= checks.leeway
    {
        return Err(TokenError::Expired);
    }
    if let Some(issuer) = checks.issuer {
        match payload.get("iss") {
            None => return Err(TokenError::MissingClaim("iss".to_owned())),
            Some(Value::String(iss)) if iss == issuer => {}
            Some(Value::String(_)) => return Err(TokenError::WrongIssuer),
            Some(_) => return Err(TokenError::IssuerNotString),
        }
    }
    if let Some(audience) = checks.audience {
        validate_audience(payload, audience)?;
    }
    if payload.get("sub").is_some_and(|sub| !sub.is_string()) {
        return Err(TokenError::SubjectNotString);
    }
    if payload.get("jti").is_some_and(|jti| !jti.is_string()) {
        return Err(TokenError::JtiNotString);
    }
    match checks.spiffe {
        Some(trust_domain) => validate_svid(payload, trust_domain),
        None => Ok(()),
    }
}

/// JWT-SVID 3 and 4: `sub`, `aud` and `exp` are required, and `sub` is a SPIFFE ID. SPIFFE-ID 3 makes an SVID valid
/// only when an authority of its own trust domain signed it, so the subject must be in the issuer's trust domain.
/// `SpiffeId` lowercases the scheme and trust domain, but key mappings match the raw `sub`, so only the lowercase
/// spelling is accepted.
fn validate_svid(
    payload: &Map<String, Value>,
    trust_domain: &TrustDomain,
) -> Result<(), TokenError> {
    if let Some(claim) = ["sub", "aud", "exp"]
        .into_iter()
        .find(|claim| !payload.get(*claim).is_some_and(value::is_set))
    {
        return Err(TokenError::MissingClaim(claim.to_owned()));
    }
    let subject = payload
        .get("sub")
        .and_then(Value::as_str)
        .and_then(|sub| SpiffeId::new(sub).ok().filter(|id| id.to_string() == sub))
        .ok_or(TokenError::SubjectNotSpiffeId)?;
    if subject.is_member_of(trust_domain) {
        Ok(())
    } else {
        Err(TokenError::ForeignTrustDomain)
    }
}

fn validate_audience(payload: &Map<String, Value>, audience: &[String]) -> Result<(), TokenError> {
    let claim = payload
        .get("aud")
        .filter(|aud| value::is_set(aud))
        .ok_or_else(|| TokenError::MissingClaim("aud".to_owned()))?;
    let claimed: Vec<&str> = match claim {
        Value::String(aud) => vec![aud],
        Value::Array(auds) => auds
            .iter()
            .map(Value::as_str)
            .collect::<Option<_>>()
            .ok_or(TokenError::AudienceNotStrings)?,
        _ => return Err(TokenError::AudienceNotStrings),
    };
    if audience.iter().any(|aud| claimed.contains(&aud.as_str())) {
        Ok(())
    } else {
        Err(TokenError::WrongAudience)
    }
}

/// jsonwebtoken checks the signature and algorithm, `validate_claims` every claim.
fn signature_only(validation: Validation) -> Validation {
    Validation {
        required_spec_claims: HashSet::new(),
        validate_exp: false,
        validate_aud: false,
        ..validation
    }
}

/// `PyJWK.from_dict(_get_jwk_from_public_key(key))`. Not `Jwk` and `DecodingKey::from_jwk`, which refuse the EC key
/// without `crv` that PyJWT reads as P-256.
fn verifier(key: &Map<String, Value>) -> Result<(DecodingKey, Validation), KeyError> {
    let jwk: Map<String, Value> = JwkField::VARIANTS
        .iter()
        .filter_map(|field| {
            let name: &str = field.into();
            key.get(name).map(|value| (name.to_owned(), value.clone()))
        })
        .collect();
    let member = |field: JwkField| jwk.get(<&str>::from(field));
    let field = |field: JwkField| member(field).and_then(Value::as_str);
    let malformed = |reason: &str| KeyError::Malformed {
        reason: reason.to_owned(),
    };
    let verifying = |key: jsonwebtoken::errors::Result<DecodingKey>, validation| {
        key.map(|key| (key, signature_only(validation)))
            .map_err(malformed_key)
    };
    let unverifiable = |algorithm| Err(KeyError::Unverifiable { algorithm });
    let kty = member(JwkField::Kty)
        .filter(|kty| value::is_set(kty))
        .ok_or_else(|| KeyError::MissingKty {
            jwk: value::json(&Value::Object(jwk.clone())),
        })?;
    let crv = member(JwkField::Crv).filter(|crv| value::is_set(crv));
    match kty.as_str() {
        Some("RSA") => {
            let (Some(n), Some(e)) = (field(JwkField::N), field(JwkField::E)) else {
                return Err(malformed("Not a public or private key"));
            };
            Ok((
                rsa_decoding_key_from_components(n, e)?,
                signature_only(Validation::new_for_family(AlgorithmFamily::Rsa)),
            ))
        }
        Some("EC") => {
            let algorithm = match crv.map(Value::as_str) {
                None | Some(Some("P-256")) => Algorithm::ES256,
                Some(Some("P-384")) => Algorithm::ES384,
                Some(Some("P-521")) => return unverifiable("ES512"),
                Some(Some("secp256k1")) => return unverifiable("ES256K"),
                Some(_) => {
                    return Err(KeyError::UnsupportedCrv {
                        crv: crv.map(value::display).unwrap_or_default(),
                    });
                }
            };
            let (Some(x), Some(y)) = (field(JwkField::X), field(JwkField::Y)) else {
                return Err(malformed("Not an Elliptic curve key"));
            };
            verifying(
                DecodingKey::from_ec_components(x, y),
                Validation::new(algorithm),
            )
        }
        Some("OKP") => match crv {
            None => Err(KeyError::MissingCrv {
                jwk: value::json(&Value::Object(jwk.clone())),
            }),
            Some(Value::String(crv)) if crv == "Ed25519" => {
                let x = field(JwkField::X).ok_or_else(|| malformed("Not an Octet Key Pair"))?;
                verifying(
                    DecodingKey::from_ed_components(x),
                    Validation::new(Algorithm::EdDSA),
                )
            }
            Some(crv) => Err(KeyError::UnsupportedCrv {
                crv: value::display(crv),
            }),
        },
        Some("oct") => unverifiable("HS256"),
        _ => Err(KeyError::UnsupportedKty {
            kty: value::display(kty),
        }),
    }
}

/// `PyJWK`'s refusal of a key jsonwebtoken cannot build.
fn malformed_key(error: jsonwebtoken::errors::Error) -> KeyError {
    KeyError::Malformed {
        reason: error.to_string(),
    }
}

/// Installs AWS-LC's FIPS module as the provider jsonwebtoken verifies with for the whole process, since the fips
/// build has two providers and jsonwebtoken picks neither. The host calls it once at startup. Err when a provider was
/// already installed.
#[cfg(feature = "fips")]
pub fn install_crypto_provider() -> Result<(), OtherJwtCryptoProvider> {
    jsonwebtoken::crypto::aws_lc::DEFAULT_PROVIDER
        .install_default()
        .map_err(|_| OtherJwtCryptoProvider)
}

/// Installs nothing: the default build has one provider, which jsonwebtoken picks itself.
#[cfg(not(feature = "fips"))]
pub fn install_crypto_provider() -> Result<(), OtherJwtCryptoProvider> {
    Ok(())
}

/// The RSA key `n` and `e` name.
#[cfg(not(feature = "fips"))]
fn rsa_decoding_key_from_components(n: &str, e: &str) -> Result<DecodingKey, KeyError> {
    DecodingKey::from_rsa_components(n, e).map_err(malformed_key)
}

/// The RSA key `n` and `e` name, as AWS-LC's FIPS module verifies with it: `n` and `e` without leading zero bytes,
/// which it refuses, and `n` of an even number of bits, the modulus length FIPS 186-5 specifies and the module's
/// service indicator approves.
#[cfg(feature = "fips")]
fn rsa_decoding_key_from_components(n: &str, e: &str) -> Result<DecodingKey, KeyError> {
    let key = DecodingKey::from_rsa_components(n, e).map_err(malformed_key)?;
    let jsonwebtoken::DecodingKeyKind::RsaModulusExponent { n, e } = key.kind() else {
        return Ok(key);
    };
    let (n, e) = (without_leading_zeros(n), without_leading_zeros(e));
    let bits = n
        .first()
        .map_or(0, |top| n.len() * 8 - top.leading_zeros() as usize);
    if bits % 2 == 1 {
        return Err(KeyError::OddRsaKeySize { bits });
    }
    Ok(DecodingKey::from_rsa_raw_components(n, e))
}

#[cfg(feature = "fips")]
fn without_leading_zeros(bytes: &[u8]) -> &[u8] {
    &bytes[bytes.iter().take_while(|byte| **byte == 0).count()..]
}

#[cfg(test)]
pub(crate) mod tests {
    use std::{collections::HashMap, sync::Mutex};

    use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
    use jsonwebtoken::{EncodingKey, Header, crypto::rust_crypto, errors::ErrorKind};
    use litellm_config::{JwtAuthSettings, JwtIssuerConfig, OneOrMany};
    use rstest::{fixture, rstest};
    use serde_json::{Value, json};

    use super::*;
    use crate::{
        ErrorType, JwtDenial, PublicDenial,
        testing::{ScriptedHost, jwt_crypto_provider},
    };

    const NOW: f64 = 1_700_000_000.0;
    const AT: Timestamp = Timestamp::constant(1_700_000_000, 0);
    const JWKS: &str = "https://idp.example/jwks";

    async fn verify(
        host: &impl AuthHost,
        token: &str,
        settings: &JwtSettings,
        now: Timestamp,
    ) -> Result<Claims, Error> {
        super::verify(host, &Token::new(token), settings, now).await
    }

    async fn verify_assertion(
        host: &impl AuthHost,
        token: &str,
        expected: &Expected,
        settings: &JwtSettings,
        now: Timestamp,
    ) -> Result<Claims, Error> {
        super::verify_assertion(host, &Token::new(token), expected, settings, now).await
    }

    const OTHER_JWKS: &str = "https://other.example/jwks";
    const DISCOVERY: &str = "https://idp.example/.well-known/openid-configuration";
    const ISSUER: &str = "https://issuer.example/";
    const ISSUER_DISCOVERY: &str = "https://issuer.example/.well-known/openid-configuration";
    const ISSUER_JWKS: &str = "https://issuer.example/keys";
    const UNREACHABLE: &str = "TransportError fetching https://idp.example/jwks after 3 attempts";

    const RSA_A_PEM: &str = "-----BEGIN PRIVATE KEY-----
MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC1F5RKK1x3q7zo
8TBAF+pdG7uCPxyxXrdqAI74SlvxHviSb9D6FBt/SlFQAWNYbPqWEj8lJDMTTdB5
b2YUdnbdD/+ltckqOP7KPuF9GRKQfHBGQ0kXJKf25+qDkAi0KJZxfXD1YctMIxNv
xHhNMheBVYGNIgcDvGeX7uJ9rrrvTcBwaIoLTovnIiSGjWloYYmOx8dCOkxW9Uo8
s7EZ2yKgReyKOcfPxFiNNGZIqn9fs6YdP4uNEzilKzFwPd4r14oA1AfpOYCkargu
fQr148PsbNuNgtUsQWlCBKJJBtDa79Tx9npR7KWqFwTPThgsbzOpg09jidCzA+Xf
+lLkt6fbAgMBAAECggEABNr8KF2aQ0EmYFkwfH9yUrXEJMgGv8C03+biQ8j78cPt
UUEl6WvxmCDze4GAsDsXyunz/yMbKs4qzp63Lh7xApiuYjs0s2jyIpUQsax4QXR8
rtLuBOyq2OVl9coTrv+UQmMPzMcm+W8f/clW77xDQhNQqmqPpUDUxuTqS163Ig8N
Z4lWsMOWsU+2cWZV1MNIQN0d5/53gfrUl0FvOPfRPR+sDGZ+pZGAVlPoArEoc1X3
qXm77z/DG3V+X3J51CSkFd7KEIumcIaYDQ43adeFFfwZLsBD2VjKyrKVOAfPwVmh
4q+VY1BpHC4oprDAxnru7vAYQHIktiClzmdaQrwAGQKBgQD/+0GRwaOzpoRXaLJB
ahB/vFeIiMe3wDD6F4+Mw0nMIVQFqMmpTBiFNcfeXt6kE9Cj6vT+/2eoEZ3VqZMO
BdtKGv0KL9jqanNa1tTb7/2UgthIO0YL7zNephqT+frOSgiUDjKLRIrazhbLgObx
Km0n6YBlKgUMdbXnBTVzWBIzcwKBgQC1Gu9t5HhMBFbWf0gS4OUnOt4tOb7MwoV8
ix6uidgve+w4HbLKFA1BudNi/bT2ca5E+prDk+f5S2vf4EgwoDLZhnrzCkCDW7yq
PpVxYDxxlDEeSDFJTqNs5vApqFNbJU3VNBGftxcvtifHWc4P+rFxoTfk1AmD1Gef
Rmj+CMiv+QKBgAeu0937EN3AfrJc6xS5iTs8POhVKqFiPFYVRPK1nc5pparx0POq
3AWLgq8y673C9n0k/St2IPdTaAhUqZw/IsDLpJKcswb+IO42Cnd7cYH2l2U7mjOb
f1A07hFI7HUqla1T68JwUTaV/usmuEe+vT34bSkcJMCl+8quRldq6kjvAoGBAKo5
EfipeQSCQ5jC89yCtABmjXPWxeaxo0QHgyQsfh1LjiDEkUrtA/TWE8EElDXbbiB5
qEPR3oTsBg3cQh4qRQE+LIwKA88zx6YAwvhYqxdaYbyDwIeVuXffrLaK9yZBbuHJ
WhNTxSBcRxFR8KQGTwhtrxqOzg6x81+6j27OlMsJAoGAfrZt5NWHFr3hyerakbDc
4f0DSfPF+9truEVUSOYBgoZBZYc0IxLdyVM0kRnG8raXjVYKDVQsjLT7F3yPHFWo
0RvZVzesIpAccefMK4Fm2FJwDLwkUujZjQOeQfEf5VNAiS0+Xn2T1yw/PvGsEYos
SDrEV7bM3GyrToGQsCY72+o=
-----END PRIVATE KEY-----
";
    const RSA_A_N: &str = "tReUSitcd6u86PEwQBfqXRu7gj8csV63agCO-Epb8R74km_Q-hQbf0pRUAFjWGz6lhI_JSQzE03QeW9mFHZ23Q__pbXJKjj-yj7hfRkSkHxwRkNJFySn9ufqg5AItCiWcX1w9WHLTCMTb8R4TTIXgVWBjSIHA7xnl-7ifa66703AcGiKC06L5yIkho1paGGJjsfHQjpMVvVKPLOxGdsioEXsijnHz8RYjTRmSKp_X7OmHT-LjRM4pSsxcD3eK9eKANQH6TmApGq4Ln0K9ePD7GzbjYLVLEFpQgSiSQbQ2u_U8fZ6UeylqhcEz04YLG8zqYNPY4nQswPl3_pS5Len2w";

    const RSA_B_PEM: &str = "-----BEGIN PRIVATE KEY-----
MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQCPW9Bb38fcKzlK
x4wmg5v6FYFXdPiwkwCTRpFzlnsmGOV+Sb+gcXgELtiuH2yt1sm73SfFc8twQQpm
FhXmmQliDitqgWeJlKmaUvuPMrDiQsmCatsgvT82IHrGxD8jvpBDpzu8X9J+j+YY
L0FJnEGtbeTqLN+xPHjhncEJTHoSRe38w0f+DmHbvCsi+botgkUMZV3E/MnIXzyJ
jAYvvzf67WcXv/FMbxEkbnRSOTkdA+cEMQpILXYUFOaieVq1QMQOVDSj2X8RduEo
p+nBSIDsrhhmjJMUjfiK/N/hYeyS9G6xo/0Gg8PBErTS5OmgXRx8I3ETrs3HqSiG
NJO32l49AgMBAAECggEAIf+Vyfwn42yy0SvC7q1es/AetRWOFx490C+3thB1k0Lr
RkiKNCxE2MUdaSoVtaKPREj+MiM0l6ItK6nINuCLa6BNppwa6HODx5AvjbXpYjeR
n6bk4f5Pu+/2/iWzjbAXeZvzHEkjXBWXbZvjYWg34UADPpA22ssrJeKqUaC8AJIP
MVdwS6F/UAzKn21e6xOR248oPwfdxBFY+1i4e3B2dXzAUG7pEFRqkrH4USkfayUt
W59fSuU27p1w+znI/K7jTB2zeQSFsa4v57yvCA8iQGT0sSGRcDQL5jodCwok5ifv
vcDNorx3zOG1xA8xokG0UroOCesKj3ykHfUt8Mb4pwKBgQDAap8GQbqOnSGeyuCh
weU4LVQIiRl/V/uEfxlaI5kS+Fhj10RaGzjEEKb5mG2Nfi9xJfZXrjb8plqvvjEL
Ct4zSEND0jEgOu1e+JT3EYlNne60e2IrOC08aGgx6VNupRznSGyO6jZByYgPSDDK
Tt6bi8ZnUT1EhQJvjZzcWovVXwKBgQC+uyssHcog+n6aNYaMKafbN65nPel0Svcy
+hbEUrHvcoPrSrUhyIGqZEWpzDHUi97JpIkzHrXeq5P1genYwQKMYDnpKAgST4KW
3ktQwaXpkQ5qpUROHtjB1FwlkgQRGbcMxfa75vwKq5PLORL70v/ymy+S6eoz7H8d
y+TPcAC14wKBgQCtTls1M3ZohTaG44w3pYBjfNA3b+S7Qe+UgzW+blmtMGnMY1N5
JROX5LfAD3589q6cZujeSFfWb682o0NhAsTnw6pyJ5t/wBOUeqkRb4YPlrQtcwQU
kWCNDCzs547yFV1XI3BDuMhtsKsPuKHZVfhCeT6WSCG62WI8P3yNLDDOWQKBgQCZ
c061rLXtuHtZKE06wVzaIz8+svH7bUDbE5hzlTCxPAnkqPN33bBs3UWq6a0BmxLA
Wo9DwKaEIrjkogP5LrgVJmoRKvLrgGrJZMlljJcmhlz58kM1Mt4je+4zD/oTpAPA
1BjBboJDN22t6Bpc3pKrpq0s3uNdqR1QZLWPK0Z3DwKBgEpnleHPy3hSKJ9/c/5B
hMIP8GHpMD974tkx6/BezFczMKc6MbdM4/N5jZ1F5kEBvvGEdM9a4jmumJtVOXb/
MDx8YuRrVg5GKD34zymqjv+GcGbY3sQe8DFVNjKqMWj6dHTfb4YUHlfGbf1VnF4d
QaFtuUT+1uBjA03vqHEQAf0I
-----END PRIVATE KEY-----
";
    const RSA_B_N: &str = "j1vQW9_H3Cs5SseMJoOb-hWBV3T4sJMAk0aRc5Z7Jhjlfkm_oHF4BC7Yrh9srdbJu90nxXPLcEEKZhYV5pkJYg4raoFniZSpmlL7jzKw4kLJgmrbIL0_NiB6xsQ_I76QQ6c7vF_Sfo_mGC9BSZxBrW3k6izfsTx44Z3BCUx6EkXt_MNH_g5h27wrIvm6LYJFDGVdxPzJyF88iYwGL783-u1nF7_xTG8RJG50Ujk5HQPnBDEKSC12FBTmonlatUDEDlQ0o9l_EXbhKKfpwUiA7K4YZoyTFI34ivzf4WHskvRusaP9BoPDwRK00uTpoF0cfCNxE67Nx6kohjSTt9pePQ";

    const EC_PEM: &str = "-----BEGIN PRIVATE KEY-----
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQg6BLo9PryhP9wlgmd
E6XFeYjf7sopcfkLeWqlbU3HdyWhRANCAAR8yVF7bW8YjX/nL8/Gu3B4sbOpYpLs
qXKGoygdhdAWm7F6OHrZrW/OaoIbxnWhBf7gIdgsTFq++4On5fYvjTx8
-----END PRIVATE KEY-----
";
    const EC_X: &str = "fMlRe21vGI1_5y_PxrtweLGzqWKS7KlyhqMoHYXQFps";
    const EC_Y: &str = "sXo4etmtb85qghvGdaEF_uAh2CxMWr77g6fl9i-NPHw";

    const ED_PEM: &str = "-----BEGIN PRIVATE KEY-----
MC4CAQAwBQYDK2VwBCIEIEjkuYWkj6THWjxVRFL36QT1XS2a1KjdV89JMvLev7r2
-----END PRIVATE KEY-----
";
    const ED_X: &str = "iO5qGwVLMzVNKsLll1PGbMPQzI_aTO9tZuoe8AEWCo4";
    const RSA_1024_PEM: &str = "-----BEGIN PRIVATE KEY-----
MIICdwIBADANBgkqhkiG9w0BAQEFAASCAmEwggJdAgEAAoGBAKUUlgE+jbAD4zf2
yFbrICNI9gigXm0k6pxvka5auiXsrKAidVKtMTFfjxzSl3ZvdqgvVXI+EFz+P9WE
KwWR2aL7u1rLGMwMhKcGG75pAeXqw557Lei7R044OpZ12kqefeJm8Q3PdUwgic1t
e2WpdVsD0h5XpIi2t8N2adYgCFsVAgMBAAECgYEAhZL7sbQQ57ytjWoVPydv0L1H
v0EsRrpZUA2C3oaxGuC/6a8YKbbUGDRPU64fOokEhSAPzqnjiat8sWMJgK88XrUM
564kImd3z0zlfg8j04PgRMAhzfkCC/E5Q3ZOELyBoZOHE8j7FI64kU2Hnphkx67H
uKHyUsNBedN5gOncmT0CQQDOHDMCtju3vuMHJRHJs0+9N34grS/x3IB5ZlZGWotX
xW0FfEz2OpWpdNqrMymLbSIGcJUmK6U5CTK4dYM7c82jAkEAzQnxKeXE4YOIZELQ
iUPT48/9MA+pAGmbUMi/ic9qffrNl/whdkPpVYA05Bl5f+ACP1yptVi25WaNb3T2
KeHP5wJAPr93CCxSoe4LT/GJKM7eR8zNKUWQgyGOO2dcfK60HVSNjE37YDsVtTFO
ITDCRSBEa5F61tQSyPpz5pRgD4mB4QJACw9BOeBR6VQd9EKCWxUUhdI/NutxUztf
DFF3u2g7t0Xi9xK7f1SUbm826yLQoewkUuSdptF9NAx/DocBjCrI+wJBAJwJdgTL
izsIPrdkTtuZGLmvP1RUR8C6erFeVR2cA48t3bikUTrT6/vXgff8XWdmTw8rUBZd
PpJJnVD0Rp6PJwk=
-----END PRIVATE KEY-----
";
    const RSA_1024_N: &str = "pRSWAT6NsAPjN_bIVusgI0j2CKBebSTqnG-Rrlq6JeysoCJ1Uq0xMV-PHNKXdm92qC9Vcj4QXP4_1YQrBZHZovu7WssYzAyEpwYbvmkB5erDnnst6LtHTjg6lnXaSp594mbxDc91TCCJzW17Zal1WwPSHlekiLa3w3Zp1iAIWxU";
    const RSA_2049_PEM: &str = "-----BEGIN PRIVATE KEY-----
MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQFzhqNObs0D94st
a15jbsL+3VMrLBw9GsxhjjkeaR//ItZJgDA09kxkoe+6hW9G/CHpbx1+p/mK4gxQ
EZGGudPUlq0sPaZyd5hAtvGpyPicw3Cr19TBWnTk5iauylWXYzaZxhbm01iZUydJ
qCr3c8dyHB8fTrX+GPNYCpiQP0ILdNFfTn+yHjnj6iGOm3VxfCVzvAI22NRuiSU6
pR2kiqIwZR9Q0NMd5ZKLAEDZ+YtPoC+UY0Z2SOjFHGCOCZFX/eHO2p0QtquZND6m
f8Hdh5iIMKorrrT0df0IEXBpu4jEGMfIPSkDI0eoLEpC1FmZUjCdeJN6i8xMbmWq
FHH59MPdAgMBAAECggEBALqcR+6fbM6vSfL4WSKsgbkuRhYLQ+vVSA9ANqR1vSKT
xvqILq6Lf/eT9yvC1g/bmNT9gN0bVhZSUEjvah83u5SuUjFEjhQ0yf7HZT8YuPdU
m4VVFYJBAzHuAEQPUUqHBOfcPaiXQ4tP3w36MAq21tkUEvXQvUzyD1iLifH6NBw3
zHISqinmuYKsTO4mk8QS8OjR6gs4OSUUzjBCAp5BO6z2A88mmpVXVqFTwfQnUOct
+k12y4vVm1CUgeRz413xWr/PqFg0LvyQvCFUohja//FcVKnl/wIyuHwaGQJijPsl
O/O1HlCKd4KafA9onwjMWqqYKjn6DE7fz/E/2CxBZmkCgYEBSS0//fuZhG3b4ta2
/ltwH0LW6HRavob0jBkjEGRLuLwLZEg/7Cn5pmEZhFWqGEDeqlPKJi9NjPpqtMJP
T2meX9k6Go+zCxYi/vV3jgTXaUPUhh9Pvz2DoR2B2B8oDep+hpPXQQGx3KuP+JcO
u3xUvFxQD+JgCSkCOB+WCpgy5IsCgYEBIO9SfZI9ciYkRbLPZ+6A8zOgQLaThA/h
eIGdB+IBpWO51N/zq71r8jGBDR4Iw8crpetuu+9PyoyG4P92EjKmDedMfKgkt1rM
/kmL8porQXJVt4cV1Zgy7uCx/cKzln3RYmebwNv/vBtoPV/FUZPXZewOlFhCHGD/
xvCbKtSEPjcCgYEAlNbqBWx7OL732rSdX5t2shvl0oux8E5TSvmeui2vc2NLf1eP
17gPEuT6xbR6SacjRz7Fu8hNt34PO5ZUiCLIoqw1ModhPJUQ09mn6kZUJFuwP8ju
pRkqaHJQIKnN0aUC+tTkUpdylcXZPl0HI00Pf2/6H4SLSfkJ8NiPXlD9SgsCgYBk
Qkc4hYdG1c9eVBa+NLeQLIjeC7ySZcRSQX+Q3a6+iiVQpcly/Y64gs8KEzLtZG5T
66cIFZl1al/fMSXyWJrgVjNnSh07domNb03dh/ucgSUXQwuji2WZGGUK7gXNIamH
YPZd7LkHt+bq7RGWJhvnJQtGFH4UROBcUt809HtS7wKBgEPV0dts84NAvojvNUV9
3XYrbpb2HgpKXjcESXRM9qEv1U5wj8QlNLQSj1kteQdxa726s5aIg57VfZyt7Ufw
z3POqharHd7mXhrNdEhmcRexhPXJqAeTnpACXtV2PeBXXVfQqzK+ApDygw81M7yf
8GGik3BWoBe+jxFEryvGXRGI
-----END PRIVATE KEY-----
";
    const RSA_2049_N: &str = "AXOGo05uzQP3iy1rXmNuwv7dUyssHD0azGGOOR5pH_8i1kmAMDT2TGSh77qFb0b8IelvHX6n-YriDFARkYa509SWrSw9pnJ3mEC28anI-JzDcKvX1MFadOTmJq7KVZdjNpnGFubTWJlTJ0moKvdzx3IcHx9Otf4Y81gKmJA_Qgt00V9Of7IeOePqIY6bdXF8JXO8AjbY1G6JJTqlHaSKojBlH1DQ0x3lkosAQNn5i0-gL5RjRnZI6MUcYI4JkVf94c7anRC2q5k0PqZ_wd2HmIgwqiuutPR1_QgRcGm7iMQYx8g9KQMjR6gsSkLUWZlSMJ14k3qLzExuZaoUcfn0w90";

    #[derive(Clone, Copy)]
    enum Signer {
        RsaA,
        RsaB,
        Ec,
        Ed,
        Secret,
        Rsa1024,
        Rsa2049,
    }

    fn b64(value: &Value) -> String {
        URL_SAFE_NO_PAD.encode(serde_json::to_vec(value).unwrap())
    }

    fn signed(algorithm: Algorithm, signer: Signer, header: Value, claims: Value) -> String {
        let key = match signer {
            Signer::RsaA => EncodingKey::from_rsa_pem(RSA_A_PEM.as_bytes()),
            Signer::RsaB => EncodingKey::from_rsa_pem(RSA_B_PEM.as_bytes()),
            Signer::Ec => EncodingKey::from_ec_pem(EC_PEM.as_bytes()),
            Signer::Ed => EncodingKey::from_ed_pem(ED_PEM.as_bytes()),
            Signer::Secret => Ok(EncodingKey::from_secret(b"shared-secret")),
            Signer::Rsa1024 => EncodingKey::from_rsa_pem(RSA_1024_PEM.as_bytes()),
            Signer::Rsa2049 => EncodingKey::from_rsa_pem(RSA_2049_PEM.as_bytes()),
        }
        .unwrap();
        let input = format!("{}.{}", b64(&header), b64(&claims));
        let signature = (rust_crypto::DEFAULT_PROVIDER.signer_factory)(&algorithm, &key)
            .unwrap()
            .try_sign(input.as_bytes())
            .unwrap();
        format!("{input}.{}", URL_SAFE_NO_PAD.encode(signature))
    }

    pub(crate) fn test_rs256_token_and_jwks(kid: &str, claims: Value) -> (String, Value) {
        let jwt = token(Algorithm::RS256, Signer::RsaA, Some(kid), claims);
        let jwks = json!({ "keys": [rsa_jwk(kid, RSA_A_N)] });
        (jwt, jwks)
    }

    fn token(algorithm: Algorithm, signer: Signer, kid: Option<&str>, claims: Value) -> String {
        let header = Header {
            kid: kid.map(str::to_owned),
            ..Header::new(algorithm)
        };
        signed(
            algorithm,
            signer,
            serde_json::to_value(header).unwrap(),
            claims,
        )
    }

    fn rs256(kid: Option<&str>, claims: Value) -> String {
        token(Algorithm::RS256, Signer::RsaA, kid, claims)
    }

    fn rsa_jwk(kid: &str, n: &str) -> Value {
        json!({"kty": "RSA", "kid": kid, "n": n, "e": "AQAB", "alg": "RS256", "use": "sig"})
    }

    fn ec_jwk(kid: &str) -> Value {
        json!({"kty": "EC", "kid": kid, "crv": "P-256", "x": EC_X, "y": EC_Y})
    }

    fn ed_jwk(kid: &str) -> Value {
        json!({"kty": "OKP", "kid": kid, "crv": "Ed25519", "x": ED_X})
    }

    fn jwks(keys: &[Value]) -> Option<Value> {
        Some(json!({"keys": keys}))
    }

    fn host(fetched: &[(&str, Option<Value>)]) -> ScriptedHost {
        ScriptedHost {
            fetched: fetched
                .iter()
                .map(|(url, body)| ((*url).to_owned(), body.clone()))
                .collect(),
            ..ScriptedHost::default()
        }
    }

    fn with_cache(host: ScriptedHost, entries: &[(String, Value)]) -> ScriptedHost {
        ScriptedHost {
            json_cache: Mutex::new(entries.iter().cloned().collect::<HashMap<_, _>>()),
            ..host
        }
    }

    fn object(value: Value) -> Map<String, Value> {
        match value {
            Value::Object(object) => object,
            other => panic!("not an object: {other}"),
        }
    }

    fn fetches(host: &ScriptedHost) -> Vec<String> {
        host.calls()
            .into_iter()
            .filter(|call| call.starts_with("fetch "))
            .collect()
    }

    fn writes(host: &ScriptedHost, key: &str) -> Vec<String> {
        let (set, replace) = (format!("set {key} "), format!("replace {key} "));
        host.calls()
            .into_iter()
            .filter(|call| call.starts_with(&set) || call.starts_with(&replace))
            .collect()
    }

    /// The settings every verifying test starts from, with the JWT crypto provider installed as the bridge installs it
    /// when Python imports it.
    #[fixture]
    fn settings() -> JwtSettings {
        jwt_crypto_provider();
        JwtSettings {
            public_key_urls: vec![JWKS.to_owned()],
            ..JwtSettings::default()
        }
    }

    fn issuer_config() -> JwtIssuerConfig {
        JwtIssuerConfig {
            issuer: ISSUER.to_owned(),
            jwks_url: Some(ISSUER_JWKS.to_owned()),
            audience: Some(OneOrMany::One("proxy".to_owned())),
            user_id_jwt_field: Some("profile.id".into()),
            team_ids_jwt_field: Some("groups".into()),
            org_id_jwt_field: Some("org".into()),
            user_email_jwt_field: Some("absent".into()),
            ..JwtIssuerConfig::default()
        }
    }

    fn with_issuer(settings: JwtSettings, issuer: JwtIssuerConfig) -> JwtSettings {
        JwtSettings {
            config: JwtAuthSettings {
                issuers: Some(vec![issuer].into_boxed_slice()),
                ..settings.config
            },
            ..settings
        }
    }

    #[rstest]
    #[case::rs256(Algorithm::RS256, Signer::RsaA, rsa_jwk("k", RSA_A_N), None)]
    #[case::ps384_on_rsa_key(Algorithm::PS384, Signer::RsaA, rsa_jwk("k", RSA_A_N), None)]
    #[case::es256(Algorithm::ES256, Signer::Ec, ec_jwk("k"), None)]
    #[case::eddsa(Algorithm::EdDSA, Signer::Ed, ed_jwk("k"), None)]
    #[case::signed_by_another_key(
        Algorithm::RS256,
        Signer::RsaB,
        rsa_jwk("k", RSA_A_N),
        Some(TokenError::Jwt(ErrorKind::InvalidSignature.into()))
    )]
    #[case::symmetric_algorithm_refused(
        Algorithm::HS256,
        Signer::Secret,
        rsa_jwk("k", RSA_A_N),
        Some(TokenError::Jwt(ErrorKind::InvalidAlgorithm.into()))
    )]
    #[case::ec_token_on_rsa_key(
        Algorithm::ES256,
        Signer::Ec,
        rsa_jwk("k", RSA_A_N),
        Some(TokenError::Jwt(ErrorKind::InvalidAlgorithm.into()))
    )]
    #[tokio::test]
    async fn signature_is_checked_with_the_selected_jwk(
        settings: JwtSettings,
        #[case] algorithm: Algorithm,
        #[case] signer: Signer,
        #[case] jwk: Value,
        #[case] rejection: Option<TokenError>,
    ) {
        let claims = json!({"sub": "user", "exp": NOW + 60.0});
        let token = token(algorithm, signer, Some("k"), claims.clone());
        let host = host(&[(JWKS, jwks(&[jwk]))]);

        let verified = verify(&host, &token, &settings, AT).await;

        let expected = match rejection {
            None => Ok(Claims(object(claims))),
            Some(error) => Err(VerifyDenial::Invalid(error).into()),
        };
        assert_eq!(verified, expected);
    }

    #[rstest]
    #[case::rsa_1024(
        Signer::Rsa1024,
        RSA_1024_N,
        TokenError::Jwt(ErrorKind::InvalidSignature.into())
    )]
    #[case::rsa_2049(
        Signer::Rsa2049,
        RSA_2049_N,
        KeyError::OddRsaKeySize { bits: 2049 }.into()
    )]
    #[tokio::test]
    async fn the_fips_build_refuses_rsa_keys_under_2048_bits_or_of_odd_size(
        settings: JwtSettings,
        #[case] signer: Signer,
        #[case] n: &str,
        #[case] refusal_in_fips_build: TokenError,
    ) {
        let claims = json!({"sub": "user"});
        let host = host(&[(JWKS, jwks(&[rsa_jwk("k", n)]))]);

        let verified = verify(
            &host,
            &token(Algorithm::RS256, signer, Some("k"), claims.clone()),
            &settings,
            AT,
        )
        .await;

        let expected = if cfg!(feature = "fips") {
            Err(VerifyDenial::Invalid(refusal_in_fips_build).into())
        } else {
            Ok(Claims(object(claims)))
        };
        assert_eq!(verified, expected);
    }

    fn zero_prefixed(component: &str) -> String {
        let bytes = URL_SAFE_NO_PAD.decode(component).unwrap();
        URL_SAFE_NO_PAD.encode(iter::once(0).chain(bytes).collect::<Vec<u8>>())
    }

    /// Set in the child process `only_the_fips_build_refuses_a_provider_installed_before_it` runs itself in.
    const PROVIDER_TEST_CHILD: &str = "LITELLM_JWT_PROVIDER_TEST_CHILD";

    /// The provider is process-wide and the `settings` fixture installs it, so the test reruns itself alone in a child
    /// process that installs RustCrypto's provider first.
    #[rstest]
    fn only_the_fips_build_refuses_a_provider_installed_before_it() {
        if std::env::var_os(PROVIDER_TEST_CHILD).is_some() {
            let _ = rust_crypto::DEFAULT_PROVIDER.install_default();
            let expected = match cfg!(feature = "fips") {
                true => Err(OtherJwtCryptoProvider),
                false => Ok(()),
            };
            assert_eq!(install_crypto_provider(), expected);
            return;
        }
        let (_, module) = module_path!().split_once("::").unwrap();
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!("{module}::only_the_fips_build_refuses_a_provider_installed_before_it"),
            ])
            .env(PROVIDER_TEST_CHILD, "1")
            .output()
            .unwrap();

        let stdout = String::from_utf8_lossy(&child.stdout);
        assert!(stdout.contains("test result: ok. 1 passed"), "{stdout}");
    }

    #[rstest]
    #[case::n(zero_prefixed(RSA_A_N), "AQAB")]
    #[case::e(RSA_A_N.to_owned(), "AAEAAQ")]
    #[case::n_and_e(zero_prefixed(RSA_A_N), "AAEAAQ")]
    #[tokio::test]
    async fn rsa_components_with_leading_zero_bytes_verify(
        settings: JwtSettings,
        #[case] n: String,
        #[case] e: &str,
    ) {
        let claims = json!({"sub": "user"});
        let jwk = json!({"kty": "RSA", "kid": "k", "n": n, "e": e});
        let host = host(&[(JWKS, jwks(&[jwk]))]);

        let verified = verify(&host, &rs256(Some("k"), claims.clone()), &settings, AT).await;

        assert_eq!(verified, Ok(Claims(object(claims))));
    }

    #[rstest]
    #[case::ec_without_crv_is_p256(
        Algorithm::ES256,
        Signer::Ec,
        json!({"kty": "EC", "kid": "k", "x": EC_X, "y": EC_Y}),
        None
    )]
    #[case::p384_key_refuses_es256(
        Algorithm::ES256,
        Signer::Ec,
        json!({"kty": "EC", "kid": "k", "crv": "P-384", "x": EC_X, "y": EC_Y}),
        Some(TokenError::Jwt(ErrorKind::InvalidAlgorithm.into()))
    )]
    #[case::ed_key_refuses_rs256(
        Algorithm::RS256,
        Signer::RsaA,
        ed_jwk("k"),
        Some(TokenError::Jwt(ErrorKind::InvalidAlgorithm.into()))
    )]
    #[case::p521_key(
        Algorithm::ES256,
        Signer::Ec,
        json!({"kty": "EC", "kid": "k", "crv": "P-521", "x": EC_X, "y": EC_Y}),
        Some(KeyError::Unverifiable { algorithm: "ES512" }.into())
    )]
    #[case::secp256k1_key(
        Algorithm::ES256,
        Signer::Ec,
        json!({"kty": "EC", "kid": "k", "crv": "secp256k1", "x": EC_X, "y": EC_Y}),
        Some(KeyError::Unverifiable { algorithm: "ES256K" }.into())
    )]
    #[case::symmetric_key(
        Algorithm::RS256,
        Signer::RsaA,
        json!({"kty": "oct", "kid": "k", "k": "c2VjcmV0"}),
        Some(KeyError::Unverifiable { algorithm: "HS256" }.into())
    )]
    #[case::unknown_curve(
        Algorithm::ES256,
        Signer::Ec,
        json!({"kty": "EC", "kid": "k", "crv": "P-999", "x": EC_X, "y": EC_Y}),
        Some(KeyError::UnsupportedCrv { crv: "P-999".to_owned() }.into())
    )]
    #[case::okp_without_crv(
        Algorithm::EdDSA,
        Signer::Ed,
        json!({"kty": "OKP", "kid": "k", "x": ED_X}),
        Some(KeyError::MissingCrv { jwk: format!(r#"{{"kid":"k","kty":"OKP","x":"{ED_X}"}}"#) }.into())
    )]
    #[case::missing_kty(
        Algorithm::RS256,
        Signer::RsaA,
        json!({"kid": "k", "n": RSA_A_N, "e": "AQAB"}),
        Some(KeyError::MissingKty { jwk: format!(r#"{{"e":"AQAB","kid":"k","n":"{RSA_A_N}"}}"#) }.into())
    )]
    #[case::unknown_kty(
        Algorithm::RS256,
        Signer::RsaA,
        json!({"kty": "AKP", "kid": "k"}),
        Some(KeyError::UnsupportedKty { kty: "AKP".to_owned() }.into())
    )]
    #[case::rsa_without_modulus(
        Algorithm::RS256,
        Signer::RsaA,
        json!({"kty": "RSA", "kid": "k", "e": "AQAB"}),
        Some(KeyError::Malformed { reason: "Not a public or private key".to_owned() }.into())
    )]
    #[tokio::test]
    async fn the_jwk_decides_which_algorithms_verify(
        settings: JwtSettings,
        #[case] algorithm: Algorithm,
        #[case] signer: Signer,
        #[case] jwk: Value,
        #[case] rejection: Option<TokenError>,
    ) {
        let claims = json!({"sub": "user"});
        let host = host(&[(JWKS, jwks(&[jwk]))]);

        let verified = verify(
            &host,
            &token(algorithm, signer, Some("k"), claims.clone()),
            &settings,
            AT,
        )
        .await;

        let expected = match rejection {
            None => Ok(Claims(object(claims))),
            Some(error) => Err(VerifyDenial::Invalid(error).into()),
        };
        assert_eq!(verified, expected);
    }

    #[rstest]
    #[case::expired(json!({"exp": NOW - 1.0}), 0, Err(VerifyDenial::Expired.into()))]
    #[case::expires_this_second(json!({"exp": NOW}), 0, Err(VerifyDenial::Expired.into()))]
    #[case::fraction_truncated_to_now(json!({"exp": NOW + 0.5}), 0, Err(VerifyDenial::Expired.into()))]
    #[case::expired_within_leeway(json!({"exp": NOW - 5.0}), 10, Ok(()))]
    #[case::exp_as_numeric_string(
        json!({"exp": "1700000100"}),
        0,
        Err(VerifyDenial::Invalid(TokenError::ExpNotInteger).into())
    )]
    #[case::exp_as_bool(json!({"exp": true}), 0, Err(VerifyDenial::Invalid(TokenError::ExpNotInteger).into()))]
    #[case::exp_not_integer(json!({"exp": "soon"}), 0, Err(VerifyDenial::Invalid(TokenError::ExpNotInteger).into()))]
    #[case::not_yet_valid(json!({"nbf": NOW + 5.0}), 0, Err(VerifyDenial::Invalid(TokenError::NotYetValid).into()))]
    #[case::not_before_within_leeway(json!({"nbf": NOW + 5.0}), 10, Ok(()))]
    #[case::issued_in_future(json!({"iat": NOW + 5.0}), 0, Err(VerifyDenial::Invalid(TokenError::IssuedInFuture).into()))]
    #[case::iat_not_integer(json!({"iat": [1]}), 0, Err(VerifyDenial::Invalid(TokenError::IatNotInteger).into()))]
    #[tokio::test]
    async fn time_claims_honor_the_leeway(
        settings: JwtSettings,
        #[case] claims: Value,
        #[case] leeway_seconds: u64,
        #[case] expected: Result<(), Error>,
    ) {
        let settings = JwtSettings {
            leeway_seconds,
            ..settings
        };
        let host = host(&[(JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]);

        let verified = verify(&host, &rs256(Some("k"), claims), &settings, AT).await;

        assert_eq!(verified.map(|_| ()), expected);
    }

    #[rstest]
    #[case::unscoped_ignores_aud(None, None, json!({"aud": "anyone"}), Ok(()))]
    #[case::audience_in_list(Some("proxy"), None, json!({"aud": ["other", "proxy"]}), Ok(()))]
    #[case::audience_missing(Some("proxy"), None, json!({"sub": "u"}), Err(TokenError::MissingClaim("aud".to_owned())))]
    #[case::audience_empty(Some("proxy"), None, json!({"aud": ""}), Err(TokenError::MissingClaim("aud".to_owned())))]
    #[case::audience_other(Some("proxy"), None, json!({"aud": "other"}), Err(TokenError::WrongAudience))]
    #[case::audience_not_strings(Some("proxy"), None, json!({"aud": [1]}), Err(TokenError::AudienceNotStrings))]
    #[case::issuer_matches(None, Some(ISSUER), json!({"iss": ISSUER}), Ok(()))]
    #[case::issuer_other(None, Some(ISSUER), json!({"iss": "https://evil.example"}), Err(TokenError::WrongIssuer))]
    #[case::issuer_missing(None, Some(ISSUER), json!({}), Err(TokenError::MissingClaim("iss".to_owned())))]
    #[case::issuer_not_string(None, Some(ISSUER), json!({"iss": 7}), Err(TokenError::IssuerNotString))]
    #[case::subject_not_string(None, None, json!({"sub": 1}), Err(TokenError::SubjectNotString))]
    #[case::jti_not_string(None, None, json!({"jti": 1}), Err(TokenError::JtiNotString))]
    #[tokio::test]
    async fn global_audience_and_issuer_come_from_the_environment(
        settings: JwtSettings,
        #[case] audience: Option<&str>,
        #[case] issuer: Option<&str>,
        #[case] claims: Value,
        #[case] expected: Result<(), TokenError>,
    ) {
        let settings = JwtSettings {
            audience: audience.map(str::to_owned),
            issuer: issuer.map(str::to_owned),
            ..settings
        };
        let host = host(&[(JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]);

        let verified = verify(&host, &rs256(Some("k"), claims), &settings, AT).await;

        assert_eq!(
            verified.map(|_| ()),
            expected.map_err(|error| VerifyDenial::Invalid(error).into())
        );
    }

    #[rstest]
    #[tokio::test]
    async fn global_path_drops_internal_claims(settings: JwtSettings) {
        let host = host(&[(JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]);
        let token = rs256(
            Some("k"),
            json!({"sub": "u", "_litellm_team_id": "forged", "_litellm_jwt_issuer": ISSUER}),
        );

        let verified = verify(&host, &token, &settings, AT).await;

        assert_eq!(verified, Ok(Claims(object(json!({"sub": "u"})))));
    }

    #[rstest]
    #[case::matching_kid_among_many(
        json!({"keys": [rsa_jwk("a", RSA_A_N), rsa_jwk("b", RSA_B_N)]}), Some("b"), Signer::RsaB, Ok(())
    )]
    #[case::bare_key_list(json!([rsa_jwk("a", RSA_A_N), rsa_jwk("b", RSA_B_N)]), Some("a"), Signer::RsaA, Ok(()))]
    #[case::unknown_kid(
        json!({"keys": [rsa_jwk("a", RSA_A_N), rsa_jwk("b", RSA_B_N)]}), Some("c"), Signer::RsaA, Err(Some("c"))
    )]
    #[case::many_keys_no_kid(
        json!({"keys": [rsa_jwk("a", RSA_A_N), rsa_jwk("b", RSA_B_N)]}), None, Signer::RsaA, Err(None)
    )]
    #[case::lone_key_no_kid(json!({"keys": [rsa_jwk("a", RSA_A_N)]}), None, Signer::RsaA, Ok(()))]
    #[case::lone_key_other_kid(json!({"keys": [rsa_jwk("a", RSA_A_N)]}), Some("z"), Signer::RsaA, Err(Some("z")))]
    #[case::single_jwk_object_is_not_a_set(json!(rsa_jwk("a", RSA_A_N)), Some("a"), Signer::RsaA, Err(Some("a")))]
    #[tokio::test]
    async fn the_kid_selects_the_key(
        settings: JwtSettings,
        #[case] body: Value,
        #[case] kid: Option<&str>,
        #[case] signer: Signer,
        #[case] expected: Result<(), Option<&str>>,
    ) {
        let host = host(&[(JWKS, Some(body))]);

        let verified = verify(
            &host,
            &token(Algorithm::RS256, signer, kid, json!({})),
            &settings,
            AT,
        )
        .await;

        let expected = expected.map_err(|kid| {
            VerifyDenial::Key(KeyFailure::NoMatch {
                keys: Searched::Urls(vec![JWKS.to_owned()]),
                kid: kid.map(str::to_owned),
            })
            .into()
        });
        assert_eq!(verified.map(|_| ()), expected);
    }

    #[rstest]
    #[tokio::test]
    async fn later_urls_are_tried_when_earlier_ones_lack_the_kid(settings: JwtSettings) {
        let settings = JwtSettings {
            public_key_urls: vec![format!(" {JWKS}"), String::new(), OTHER_JWKS.to_owned()],
            ..settings
        };
        let host = host(&[
            (JWKS, jwks(&[rsa_jwk("a", RSA_B_N)])),
            (OTHER_JWKS, jwks(&[rsa_jwk("b", RSA_A_N)])),
        ]);

        let verified = verify(&host, &rs256(Some("b"), json!({})), &settings, AT).await;

        assert_eq!(verified.map(|_| ()), Ok(()));
        assert_eq!(
            fetches(&host),
            [format!("fetch {JWKS}"), format!("fetch {OTHER_JWKS}")]
        );
    }

    #[rstest]
    #[tokio::test]
    async fn no_url_holding_the_kid_names_them_all(settings: JwtSettings) {
        let settings = JwtSettings {
            public_key_urls: vec![JWKS.to_owned(), OTHER_JWKS.to_owned()],
            ..settings
        };
        let host = host(&[
            (JWKS, jwks(&[rsa_jwk("a", RSA_A_N)])),
            (OTHER_JWKS, jwks(&[rsa_jwk("b", RSA_A_N)])),
        ]);

        let denial = verify(&host, &rs256(Some("c"), json!({})), &settings, AT)
            .await
            .unwrap_err();

        assert_eq!(
            denial.public(),
            Some(PublicDenial::NoMatchingJwtPublicKey {
                message: format!(
                    "No matching public key found. keys=[\"{JWKS}\",\"{OTHER_JWKS}\"], kid=c"
                )
            })
        );
    }

    #[rstest]
    #[tokio::test]
    async fn no_public_key_url_is_refused(settings: JwtSettings) {
        let settings = JwtSettings {
            public_key_urls: Vec::new(),
            ..settings
        };
        let host = ScriptedHost::default();

        let denial = verify(&host, &rs256(Some("k"), json!({})), &settings, AT)
            .await
            .unwrap_err();

        assert_eq!(denial, VerifyDenial::Key(KeyFailure::MissingUrl).into());
        assert_eq!(
            denial.public(),
            Some(PublicDenial::Plain {
                message: "Missing JWT Public Key URL from environment.".to_owned()
            })
        );
    }

    #[rstest]
    #[tokio::test]
    async fn discovery_resolves_the_jwks_uri_and_caches_both(settings: JwtSettings) {
        let settings = JwtSettings {
            public_key_urls: vec![DISCOVERY.to_owned()],
            ..settings
        };
        let host = host(&[
            (DISCOVERY, Some(json!({"jwks_uri": JWKS}))),
            (JWKS, jwks(&[rsa_jwk("k", RSA_A_N)])),
        ]);

        let verified = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        assert_eq!(verified.map(|_| ()), Ok(()));
        let discovery_key = format!("litellm_oidc_discovery_{DISCOVERY}");
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        assert_eq!(
            host.calls(),
            [
                format!("get {discovery_key}"),
                format!("shared get litellm_jwks_refreshing_{discovery_key}"),
                format!("get litellm_jwks_unreachable_{discovery_key}"),
                format!("set litellm_jwks_refreshing_{discovery_key} 10"),
                format!("fetch {DISCOVERY}"),
                format!("set {discovery_key} 600"),
                format!("set litellm_stale_{discovery_key} 4200"),
                format!("set litellm_stale_written_at_{discovery_key} 4200"),
                format!("set litellm_jwks_refreshing_{discovery_key} 10"),
                format!("get {keys_key}"),
                format!("shared get litellm_jwks_refreshing_{keys_key}"),
                format!("get litellm_jwks_unreachable_{keys_key}"),
                format!("set litellm_jwks_refreshing_{keys_key} 10"),
                format!("fetch {JWKS}"),
                format!("set {keys_key} 600"),
                format!("set litellm_stale_{keys_key} 4200"),
                format!("set litellm_stale_written_at_{keys_key} 4200"),
                format!("set litellm_jwks_refreshing_{keys_key} 10"),
            ]
        );
        let cache = host.json_cache.lock().unwrap();
        assert_eq!(cache.get(&discovery_key), Some(&json!(JWKS)));
        assert_eq!(
            cache.get(&format!("litellm_stale_written_at_{keys_key}")),
            Some(&json!(NOW))
        );
        assert_eq!(cache.get(&keys_key), Some(&json!([rsa_jwk("k", RSA_A_N)])));
    }

    #[rstest]
    #[tokio::test]
    async fn discovery_without_jwks_uri_is_refused(settings: JwtSettings) {
        let settings = JwtSettings {
            public_key_urls: vec![DISCOVERY.to_owned()],
            ..settings
        };
        let host = host(&[(DISCOVERY, Some(json!({"issuer": "x"})))]);

        let denial = verify(&host, &rs256(Some("k"), json!({})), &settings, AT)
            .await
            .unwrap_err();

        assert_eq!(
            denial.public(),
            Some(PublicDenial::Plain {
                message: format!(
                    "JWT Auth: OIDC discovery document at {DISCOVERY} does not contain a 'jwks_uri' field."
                )
            })
        );
    }

    #[rstest]
    #[tokio::test]
    async fn cached_keys_skip_the_fetch(settings: JwtSettings) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let host = with_cache(
            ScriptedHost::default(),
            &[(keys_key.clone(), json!([rsa_jwk("k", RSA_A_N)]))],
        );

        let verified = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        assert_eq!(verified.map(|_| ()), Ok(()));
        assert_eq!(host.calls(), [format!("get {keys_key}")]);
    }

    #[rstest]
    #[case::inside_the_window(3600.0, Some(NOW - 4000.0), true)]
    #[case::at_the_window_edge(3600.0, Some(NOW - 4200.0), true)]
    #[case::past_the_window(3600.0, Some(NOW - 4201.0), false)]
    #[case::write_time_lost(3600.0, None, false)]
    #[case::shortened_window_applies_to_old_copies(100.0, Some(NOW - 1000.0), false)]
    #[tokio::test]
    async fn an_outage_serves_a_stale_copy_only_inside_its_window(
        settings: JwtSettings,
        #[case] stale_ttl: f64,
        #[case] written_at: Option<f64>,
        #[case] served: bool,
    ) {
        let settings = JwtSettings {
            config: JwtAuthSettings {
                public_key_stale_ttl: stale_ttl,
                ..settings.config
            },
            ..settings
        };
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let stale = (
            format!("litellm_stale_{keys_key}"),
            json!([rsa_jwk("k", RSA_A_N)]),
        );
        let written =
            written_at.map(|at| (format!("litellm_stale_written_at_{keys_key}"), json!(at)));
        let host = with_cache(
            host(&[(JWKS, None)]),
            &[Some(stale), written]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>(),
        );

        let verified = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        let expected = if served {
            Ok(())
        } else {
            Err(VerifyDenial::Key(KeyFailure::Unreachable {
                error: UNREACHABLE.to_owned(),
            })
            .into())
        };
        let marker = format!("litellm_jwks_refreshing_{keys_key}");
        let unreachable = format!("litellm_jwks_unreachable_{keys_key}");
        assert_eq!(
            (
                verified.map(|_| ()),
                fetches(&host),
                writes(&host, &marker),
                writes(&host, &unreachable)
            ),
            (
                expected,
                vec![format!("fetch {JWKS}")],
                vec![format!("set {marker} 10"), format!("set {marker} 10")],
                vec![format!("set {unreachable} 30")]
            )
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_running_refresh_serves_the_usable_stale_copy_without_fetching(
        settings: JwtSettings,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let host = with_cache(
            host(&[]),
            &[
                (
                    format!("litellm_stale_{keys_key}"),
                    json!([rsa_jwk("k", RSA_A_N)]),
                ),
                (
                    format!("litellm_stale_written_at_{keys_key}"),
                    json!(NOW - 700.0),
                ),
                (format!("litellm_jwks_refreshing_{keys_key}"), json!(true)),
            ],
        );

        let verified = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        assert_eq!((verified.map(|_| ()), fetches(&host)), (Ok(()), Vec::new()));
    }

    #[rstest]
    #[tokio::test]
    async fn a_refused_refresh_ends_the_grace_so_the_next_request_refetches(settings: JwtSettings) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let host = with_cache(
            host(&[]),
            &[
                (
                    format!("litellm_stale_{keys_key}"),
                    json!([rsa_jwk("k", RSA_A_N)]),
                ),
                (
                    format!("litellm_stale_written_at_{keys_key}"),
                    json!(NOW - 700.0),
                ),
            ],
        );
        let token = rs256(Some("k"), json!({}));

        let refused = verify(&host, &token, &settings, AT).await.map(|_| ());
        let next = verify(&host, &token, &settings, AT).await.map(|_| ());

        assert_eq!(
            (refused, next, fetches(&host)),
            (
                Err(Error::HostFailed),
                Err(Error::HostFailed),
                vec![format!("fetch {JWKS}"), format!("fetch {JWKS}")]
            )
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_refusal_replaces_the_refusal_marker_for_the_whole_stale_window(
        settings: JwtSettings,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let refused_key = format!("litellm_jwks_refused_{keys_key}");
        let host = with_cache(host(&[]), &usable_copy(&keys_key));

        let refused = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        assert_eq!(
            (refused.map(|_| ()), writes(&host, &refused_key)),
            (
                Err(Error::HostFailed),
                vec![format!("replace {refused_key} 4200")]
            )
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_discovery_document_without_jwks_uri_ends_the_grace_so_the_next_request_refetches(
        settings: JwtSettings,
    ) {
        let settings = JwtSettings {
            public_key_urls: vec![DISCOVERY.to_owned()],
            ..settings
        };
        let discovery_key = format!("litellm_oidc_discovery_{DISCOVERY}");
        let host = with_cache(
            host(&[(DISCOVERY, Some(json!({})))]),
            &[
                (format!("litellm_stale_{discovery_key}"), json!(JWKS)),
                (
                    format!("litellm_stale_written_at_{discovery_key}"),
                    json!(NOW - 700.0),
                ),
            ],
        );
        let token = rs256(Some("k"), json!({}));

        let refused = verify(&host, &token, &settings, AT).await.map(|_| ());
        let next = verify(&host, &token, &settings, AT).await.map(|_| ());

        let no_jwks_uri: Result<(), Error> = Err(VerifyDenial::Key(KeyFailure::NoJwksUri {
            url: DISCOVERY.to_owned(),
        })
        .into());
        assert_eq!(
            (refused, next, fetches(&host)),
            (
                no_jwks_uri.clone(),
                no_jwks_uri,
                vec![format!("fetch {DISCOVERY}"), format!("fetch {DISCOVERY}")]
            )
        );
    }

    fn usable_copy(keys_key: &str) -> [(String, Value); 2] {
        [
            (
                format!("litellm_stale_{keys_key}"),
                json!([rsa_jwk("k", RSA_A_N)]),
            ),
            (
                format!("litellm_stale_written_at_{keys_key}"),
                json!(NOW - 700.0),
            ),
        ]
    }

    #[rstest]
    #[tokio::test]
    async fn after_a_refusal_a_running_refresh_no_longer_serves_the_stale_copy(
        settings: JwtSettings,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let host = with_cache(host(&[]), &usable_copy(&keys_key));
        let token = rs256(Some("k"), json!({}));

        let refused = verify(&host, &token, &settings, AT).await.map(|_| ());
        host.json_cache
            .lock()
            .unwrap()
            .insert(format!("litellm_jwks_refreshing_{keys_key}"), json!(true));
        let during_refresh = verify(&host, &token, &settings, AT).await.map(|_| ());

        assert_eq!(
            (refused, during_refresh, fetches(&host)),
            (
                Err(Error::HostFailed),
                Err(Error::HostFailed),
                vec![format!("fetch {JWKS}"), format!("fetch {JWKS}")]
            )
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_refresh_that_starts_as_a_refused_one_ends_serves_no_stale_copy(
        settings: JwtSettings,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let marker = format!("litellm_jwks_refreshing_{keys_key}");
        let host = ScriptedHost {
            hangs_after_write: Some((marker.clone(), json!(false))),
            ..with_cache(host(&[]), &usable_copy(&keys_key))
        };
        let token = rs256(Some("k"), json!({}));

        let mut refused = std::pin::pin!(verify(&host, &token, &settings, AT));
        let ended = refused
            .as_mut()
            .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()));
        host.json_cache.lock().unwrap().insert(marker, json!(true));
        let during_next_refresh = verify(&host, &token, &settings, AT).await.map(|_| ());

        assert!(ended.is_pending());
        assert_eq!(
            (during_next_refresh, fetches(&host)),
            (Err(Error::HostFailed), vec![format!("fetch {JWKS}"); 2])
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_refresh_that_succeeds_after_a_refusal_restores_the_grace(settings: JwtSettings) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let refused = (
            format!("litellm_jwks_refused_{keys_key}"),
            json!(NOW - 100.0),
        );
        let host = with_cache(
            host(&[(JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]),
            &[usable_copy(&keys_key).to_vec(), vec![refused]].concat(),
        );
        let token = rs256(Some("k"), json!({}));

        let refreshed = verify(&host, &token, &settings, AT).await.map(|_| ());
        {
            let mut cache = host.json_cache.lock().unwrap();
            cache.remove(&keys_key);
            cache.insert(format!("litellm_jwks_refreshing_{keys_key}"), json!(true));
        }
        let during_refresh = verify(&host, &token, &settings, AT).await.map(|_| ());

        assert_eq!(
            (refreshed, during_refresh, fetches(&host)),
            (Ok(()), Ok(()), vec![format!("fetch {JWKS}")])
        );
    }

    #[rstest]
    #[tokio::test]
    async fn an_outage_retries_the_idp_as_soon_as_its_backoff_ends(settings: JwtSettings) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let host = with_cache(host(&[(JWKS, None)]), &usable_copy(&keys_key));
        let token = rs256(Some("k"), json!({}));

        let first = verify(&host, &token, &settings, AT).await.map(|_| ());
        host.json_cache
            .lock()
            .unwrap()
            .remove(&format!("litellm_jwks_refreshing_{keys_key}"));
        let inside_backoff = verify(&host, &token, &settings, AT).await.map(|_| ());
        host.json_cache
            .lock()
            .unwrap()
            .remove(&format!("litellm_jwks_unreachable_{keys_key}"));
        let after_backoff = verify(&host, &token, &settings, AT).await.map(|_| ());

        assert_eq!(
            (first, inside_backoff, after_backoff, fetches(&host)),
            (
                Ok(()),
                Ok(()),
                Ok(()),
                vec![format!("fetch {JWKS}"), format!("fetch {JWKS}")]
            )
        );
    }

    #[rstest]
    #[tokio::test]
    async fn during_an_outage_backoff_requests_serve_the_stale_copy_without_marking_a_refresh(
        settings: JwtSettings,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let backoff = (
            format!("litellm_jwks_unreachable_{keys_key}"),
            json!(UNREACHABLE),
        );
        let host = with_cache(
            host(&[(JWKS, None)]),
            &[usable_copy(&keys_key).to_vec(), vec![backoff]].concat(),
        );
        let token = rs256(Some("k"), json!({}));

        let first = verify(&host, &token, &settings, AT).await.map(|_| ());
        let second = verify(&host, &token, &settings, AT).await.map(|_| ());

        assert_eq!(
            (
                first,
                second,
                fetches(&host),
                writes(&host, &format!("litellm_jwks_refreshing_{keys_key}"))
            ),
            (Ok(()), Ok(()), Vec::new(), Vec::new())
        );
    }

    #[rstest]
    #[tokio::test]
    async fn after_an_outage_a_running_refresh_still_serves_the_stale_copy(settings: JwtSettings) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let host = with_cache(host(&[(JWKS, None)]), &usable_copy(&keys_key));
        let token = rs256(Some("k"), json!({}));

        let outage = verify(&host, &token, &settings, AT).await.map(|_| ());
        {
            let mut cache = host.json_cache.lock().unwrap();
            cache.remove(&format!("litellm_jwks_unreachable_{keys_key}"));
            cache.insert(format!("litellm_jwks_refreshing_{keys_key}"), json!(true));
        }
        let during_refresh = verify(&host, &token, &settings, AT).await.map(|_| ());

        assert_eq!(
            (outage, during_refresh, fetches(&host)),
            (Ok(()), Ok(()), vec![format!("fetch {JWKS}")])
        );
    }

    #[rstest]
    #[tokio::test]
    async fn an_outage_after_a_refusal_still_serves_the_stale_copy(settings: JwtSettings) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let refused = (
            format!("litellm_jwks_refused_{keys_key}"),
            json!(NOW - 100.0),
        );
        let host = with_cache(
            host(&[(JWKS, None)]),
            &[usable_copy(&keys_key).to_vec(), vec![refused]].concat(),
        );

        let verified = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        assert_eq!(verified.map(|_| ()), Ok(()));
    }

    #[rstest]
    #[tokio::test]
    async fn a_cold_refresh_that_succeeds_restores_the_grace_after_an_earlier_refusal(
        settings: JwtSettings,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let host = with_cache(
            host(&[(JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]),
            &[(
                format!("litellm_jwks_refused_{keys_key}"),
                json!(NOW - 5000.0),
            )],
        );
        let token = rs256(Some("k"), json!({}));

        let cold = verify(&host, &token, &settings, AT).await.map(|_| ());
        {
            let mut cache = host.json_cache.lock().unwrap();
            cache.remove(&keys_key);
            cache.insert(format!("litellm_jwks_refreshing_{keys_key}"), json!(true));
        }
        let during_refresh = verify(&host, &token, &settings, AT).await.map(|_| ());

        assert_eq!(
            (cold, during_refresh, fetches(&host)),
            (Ok(()), Ok(()), vec![format!("fetch {JWKS}")])
        );
    }

    #[rstest]
    #[case::refused_before_the_copy_was_taken(NOW - 800.0, true)]
    #[case::refused_with_the_copy(NOW - 700.0, false)]
    #[case::refused_after_the_copy_was_taken(NOW - 600.0, false)]
    #[tokio::test]
    async fn a_running_refresh_serves_only_a_stale_copy_taken_after_the_last_refusal(
        settings: JwtSettings,
        #[case] refused_at: f64,
        #[case] served: bool,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let markers = [
            (
                format!("litellm_jwks_refused_{keys_key}"),
                json!(refused_at),
            ),
            (format!("litellm_jwks_refreshing_{keys_key}"), json!(true)),
        ];
        let host = with_cache(host(&[]), &[usable_copy(&keys_key), markers].concat());

        let verified = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        let expected = if served {
            (Ok(()), Vec::new())
        } else {
            (Err(Error::HostFailed), vec![format!("fetch {JWKS}")])
        };
        assert_eq!((verified.map(|_| ()), fetches(&host)), expected);
    }

    const MOVED_JWKS: &str = "https://idp.example/jwks-v2";

    #[rstest]
    #[case::no_old_keys_copy(false, false, vec![format!("fetch {DISCOVERY}"), format!("fetch {MOVED_JWKS}")])]
    #[case::old_keys_copy_needs_a_fetch(true, false, vec![format!("fetch {DISCOVERY}"), format!("fetch {MOVED_JWKS}")])]
    #[case::old_keys_copy_served_during_their_refresh(true, true, Vec::new())]
    #[tokio::test]
    async fn a_stale_discovery_document_is_used_only_while_its_keys_need_no_fetch(
        settings: JwtSettings,
        #[case] old_keys_copy: bool,
        #[case] old_keys_refreshing: bool,
        #[case] fetched: Vec<String>,
    ) {
        let settings = JwtSettings {
            public_key_urls: vec![DISCOVERY.to_owned()],
            ..settings
        };
        let discovery_key = format!("litellm_oidc_discovery_{DISCOVERY}");
        let old_keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let discovery_refresh = [
            (format!("litellm_stale_{discovery_key}"), json!(JWKS)),
            (
                format!("litellm_stale_written_at_{discovery_key}"),
                json!(NOW - 700.0),
            ),
            (
                format!("litellm_jwks_refreshing_{discovery_key}"),
                json!(true),
            ),
        ];
        let old_keys = old_keys_copy
            .then(|| usable_copy(&old_keys_key))
            .into_iter()
            .flatten()
            .chain(old_keys_refreshing.then(|| {
                (
                    format!("litellm_jwks_refreshing_{old_keys_key}"),
                    json!(true),
                )
            }));
        let host = with_cache(
            host(&[
                (DISCOVERY, Some(json!({"jwks_uri": MOVED_JWKS}))),
                (MOVED_JWKS, jwks(&[rsa_jwk("k", RSA_A_N)])),
            ]),
            &discovery_refresh
                .into_iter()
                .chain(old_keys)
                .collect::<Vec<_>>(),
        );

        let verified = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        assert_eq!((verified.map(|_| ()), fetches(&host)), (Ok(()), fetched));
    }

    #[rstest]
    #[tokio::test]
    async fn a_refusal_that_returns_after_a_later_started_refresh_succeeded_still_ends_the_grace(
        settings: JwtSettings,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let marker = format!("litellm_jwks_refreshing_{keys_key}");
        let mut host = with_cache(
            host(&[(JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]),
            &usable_copy(&keys_key),
        );
        let token = rs256(Some("k"), json!({}));

        let refreshed = verify(&host, &token, &settings, AT).await.map(|_| ());
        host.fetched.clear();
        {
            let mut cache = host.json_cache.lock().unwrap();
            cache.remove(&keys_key);
            cache.remove(&marker);
        }
        let started_earlier = AT - SignedDuration::from_secs(5);
        let refused = verify(&host, &token, &settings, started_earlier)
            .await
            .map(|_| ());
        host.json_cache.lock().unwrap().insert(marker, json!(true));
        let during_refresh = verify(&host, &token, &settings, AT).await.map(|_| ());

        assert_eq!(
            (refreshed, refused, during_refresh, fetches(&host)),
            (
                Ok(()),
                Err(Error::HostFailed),
                Err(Error::HostFailed),
                vec![format!("fetch {JWKS}"); 3]
            )
        );
    }

    #[rstest]
    #[case::another_process_refused_since(NOW - 800.0, NOW - 100.0)]
    #[case::the_own_refusal_never_reached_the_shared_cache(NOW - 100.0, NOW - 800.0)]
    #[tokio::test]
    async fn the_newer_of_the_own_and_the_shared_refusal_ends_the_grace(
        settings: JwtSettings,
        #[case] own_refusal: f64,
        #[case] shared_refusal: f64,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let refused_key = format!("litellm_jwks_refused_{keys_key}");
        let host = ScriptedHost {
            shared_cache: HashMap::from([(refused_key.clone(), json!(shared_refusal))]),
            ..with_cache(
                host(&[]),
                &[
                    usable_copy(&keys_key).to_vec(),
                    vec![
                        (refused_key, json!(own_refusal)),
                        (format!("litellm_jwks_refreshing_{keys_key}"), json!(true)),
                    ],
                ]
                .concat(),
            )
        };

        let during_refresh = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        assert_eq!(
            (during_refresh.map(|_| ()), fetches(&host)),
            (Err(Error::HostFailed), vec![format!("fetch {JWKS}")])
        );
    }

    #[rstest]
    #[case::another_process_shared_it_while_the_refusal_ran(NOW - 700.0, NOW + 5.0)]
    #[case::its_shared_write_never_landed(NOW + 5.0, NOW - 700.0)]
    #[tokio::test]
    async fn a_refusal_ends_the_grace_of_the_newest_copy_either_cache_held_when_it_returned(
        settings: JwtSettings,
        #[case] own_written_at: f64,
        #[case] shared_written_at: f64,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let written_at_key = format!("litellm_stale_written_at_{keys_key}");
        let host = ScriptedHost {
            shared_cache: HashMap::from([(written_at_key.clone(), json!(shared_written_at))]),
            ..with_cache(
                host(&[]),
                &[
                    usable_copy(&keys_key).to_vec(),
                    vec![(written_at_key.clone(), json!(own_written_at))],
                ]
                .concat(),
            )
        };
        let token = rs256(Some("k"), json!({}));

        let refused = verify(&host, &token, &settings, AT).await.map(|_| ());
        {
            let mut cache = host.json_cache.lock().unwrap();
            cache.insert(written_at_key, json!(NOW + 5.0));
            cache.insert(format!("litellm_jwks_refreshing_{keys_key}"), json!(true));
        }
        let peer_during_refresh =
            verify(&host, &token, &settings, AT + SignedDuration::from_secs(10))
                .await
                .map(|_| ());

        assert_eq!(
            (refused, peer_during_refresh, fetches(&host)),
            (
                Err(Error::HostFailed),
                Err(Error::HostFailed),
                vec![format!("fetch {JWKS}"); 2]
            )
        );
    }

    #[rstest]
    #[case::an_older_refresh_wrote_the_shared_copy_last(NOW - 100.0, NOW - 300.0)]
    #[case::the_own_copy_predates_the_refusal(NOW - 300.0, NOW - 100.0)]
    #[tokio::test]
    async fn a_refusal_newer_than_either_copy_time_ends_the_grace(
        settings: JwtSettings,
        #[case] own_written_at: f64,
        #[case] shared_written_at: f64,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let stale_key = format!("litellm_stale_{keys_key}");
        let written_at_key = format!("litellm_stale_written_at_{keys_key}");
        let host = ScriptedHost {
            shared_cache: HashMap::from([
                (stale_key.clone(), json!([rsa_jwk("k", RSA_A_N)])),
                (written_at_key.clone(), json!(shared_written_at)),
                (
                    format!("litellm_jwks_refused_{keys_key}"),
                    json!(NOW - 200.0),
                ),
            ]),
            ..with_cache(
                host(&[]),
                &[
                    (stale_key, json!([rsa_jwk("k", RSA_A_N)])),
                    (written_at_key, json!(own_written_at)),
                    (format!("litellm_jwks_refreshing_{keys_key}"), json!(true)),
                ],
            )
        };

        let during_refresh = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        assert_eq!(
            (during_refresh.map(|_| ()), fetches(&host)),
            (Err(Error::HostFailed), vec![format!("fetch {JWKS}")])
        );
    }

    #[rstest]
    #[case::the_shared_copy_is_newer(
        json!([rsa_jwk("k", RSA_A_N)]),
        NOW - 700.0,
        json!([rsa_jwk("k2", RSA_B_N)]),
        NOW - 100.0
    )]
    #[case::the_own_copy_is_newer(
        json!([rsa_jwk("k2", RSA_B_N)]),
        NOW - 100.0,
        json!([rsa_jwk("k", RSA_A_N)]),
        NOW - 700.0
    )]
    #[tokio::test]
    async fn a_running_refresh_serves_the_newer_of_the_own_and_the_shared_copy(
        settings: JwtSettings,
        #[case] own_keys: Value,
        #[case] own_written_at: f64,
        #[case] shared_keys: Value,
        #[case] shared_written_at: f64,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let stale_key = format!("litellm_stale_{keys_key}");
        let written_at_key = format!("litellm_stale_written_at_{keys_key}");
        let host = ScriptedHost {
            shared_cache: HashMap::from([
                (stale_key.clone(), shared_keys),
                (written_at_key.clone(), json!(shared_written_at)),
            ]),
            ..with_cache(
                host(&[]),
                &[
                    (stale_key, own_keys),
                    (written_at_key, json!(own_written_at)),
                    (format!("litellm_jwks_refreshing_{keys_key}"), json!(true)),
                ],
            )
        };

        let replaced = verify(
            &host,
            &token(Algorithm::RS256, Signer::RsaA, Some("k"), json!({})),
            &settings,
            AT,
        )
        .await
        .map(|_| ());
        let newest = verify(
            &host,
            &token(Algorithm::RS256, Signer::RsaB, Some("k2"), json!({})),
            &settings,
            AT,
        )
        .await
        .map(|_| ());

        let no_match: Result<(), Error> = Err(VerifyDenial::Key(KeyFailure::NoMatch {
            keys: Searched::Urls(vec![JWKS.to_owned()]),
            kid: Some("k".to_owned()),
        })
        .into());
        assert_eq!(
            (replaced, newest, fetches(&host)),
            (no_match, Ok(()), Vec::new())
        );
    }

    #[rstest]
    #[case::the_shared_copy_is_newer(
        json!([rsa_jwk("k", RSA_A_N)]),
        NOW - 700.0,
        json!([rsa_jwk("k2", RSA_B_N)]),
        Some(NOW - 100.0)
    )]
    #[case::the_own_copy_is_newer(
        json!([rsa_jwk("k2", RSA_B_N)]),
        NOW - 100.0,
        json!([rsa_jwk("k", RSA_A_N)]),
        Some(NOW - 700.0)
    )]
    #[case::the_shared_copy_borrows_the_own_copy_time(
        json!([rsa_jwk("k2", RSA_B_N)]),
        NOW - 100.0,
        json!([rsa_jwk("k", RSA_A_N)]),
        None
    )]
    #[tokio::test]
    async fn an_outage_serves_the_newer_of_the_own_and_the_shared_copy(
        settings: JwtSettings,
        #[case] own_keys: Value,
        #[case] own_written_at: f64,
        #[case] shared_keys: Value,
        #[case] shared_written_at: Option<f64>,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let stale_key = format!("litellm_stale_{keys_key}");
        let written_at_key = format!("litellm_stale_written_at_{keys_key}");
        let host = ScriptedHost {
            shared_cache: [(stale_key.clone(), shared_keys)]
                .into_iter()
                .chain(shared_written_at.map(|at| (written_at_key.clone(), json!(at))))
                .collect(),
            ..with_cache(
                host(&[]),
                &[
                    (stale_key, own_keys),
                    (written_at_key, json!(own_written_at)),
                    (
                        format!("litellm_jwks_unreachable_{keys_key}"),
                        json!("JWT Auth: JWKS endpoint returned status 503"),
                    ),
                ],
            )
        };

        let replaced = verify(
            &host,
            &token(Algorithm::RS256, Signer::RsaA, Some("k"), json!({})),
            &settings,
            AT,
        )
        .await
        .map(|_| ());
        let newest = verify(
            &host,
            &token(Algorithm::RS256, Signer::RsaB, Some("k2"), json!({})),
            &settings,
            AT,
        )
        .await
        .map(|_| ());

        let no_match: Result<(), Error> = Err(VerifyDenial::Key(KeyFailure::NoMatch {
            keys: Searched::Urls(vec![JWKS.to_owned()]),
            kid: Some("k".to_owned()),
        })
        .into());
        assert_eq!(
            (replaced, newest, fetches(&host)),
            (no_match, Ok(()), Vec::new())
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_refresh_clears_its_marker_when_it_succeeds_and_marks_for_one_fetch_timeout_at_most(
        settings: JwtSettings,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let marker = format!("litellm_jwks_refreshing_{keys_key}");
        let host = with_cache(
            host(&[(JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]),
            &usable_copy(&keys_key),
        );

        let refreshed = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        let left = host.json_cache.lock().unwrap().get(&marker).cloned();
        assert_eq!(
            (refreshed.map(|_| ()), writes(&host, &marker), left),
            (
                Ok(()),
                vec![format!("set {marker} 10"); 2],
                Some(json!(false))
            )
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_running_refresh_serves_the_shared_copy_alone_once_the_own_one_is_past_its_window(
        settings: JwtSettings,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let stale_key = format!("litellm_stale_{keys_key}");
        let written_at_key = format!("litellm_stale_written_at_{keys_key}");
        let host = ScriptedHost {
            shared_cache: HashMap::from([
                (stale_key.clone(), json!([rsa_jwk("k2", RSA_B_N)])),
                (written_at_key.clone(), json!(NOW - 100.0)),
                (
                    format!("litellm_jwks_refused_{keys_key}"),
                    json!(NOW - 1000.0),
                ),
            ]),
            ..with_cache(
                host(&[]),
                &[
                    (stale_key, json!([rsa_jwk("k", RSA_A_N)])),
                    (written_at_key, json!(NOW - 5000.0)),
                    (format!("litellm_jwks_refreshing_{keys_key}"), json!(true)),
                ],
            )
        };

        let during_refresh = verify(
            &host,
            &token(Algorithm::RS256, Signer::RsaB, Some("k2"), json!({})),
            &settings,
            AT,
        )
        .await;

        assert_eq!(
            (during_refresh.map(|_| ()), fetches(&host)),
            (Ok(()), Vec::new())
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_refresh_marker_the_shared_cache_cleared_ends_the_grace_of_a_copy_kept_here(
        settings: JwtSettings,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let marker = format!("litellm_jwks_refreshing_{keys_key}");
        let host = ScriptedHost {
            shared_cache: HashMap::from([(marker.clone(), json!(false))]),
            ..with_cache(
                host(&[]),
                &[usable_copy(&keys_key).to_vec(), vec![(marker, json!(true))]].concat(),
            )
        };

        let after_the_refresh = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        assert_eq!(
            (after_the_refresh.map(|_| ()), fetches(&host)),
            (Err(Error::HostFailed), vec![format!("fetch {JWKS}")])
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_refreshing_request_dropped_mid_fetch_leaves_the_next_request_to_refetch(
        settings: JwtSettings,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let mut host = ScriptedHost {
            fetch_hangs: true,
            ..with_cache(host(&[]), &usable_copy(&keys_key))
        };
        let token = rs256(Some("k"), json!({}));

        {
            let mut dropped = std::pin::pin!(verify(&host, &token, &settings, AT));
            let polled = dropped
                .as_mut()
                .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()));
            assert!(polled.is_pending());
        }
        host.fetch_hangs = false;
        let next = verify(&host, &token, &settings, AT).await.map(|_| ());

        assert_eq!(
            (next, fetches(&host)),
            (Err(Error::HostFailed), vec![format!("fetch {JWKS}"); 2])
        );
    }

    fn stale_copy_expires(cache: &mut HashMap<String, Value>) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        cache.remove(&format!("litellm_stale_{keys_key}"));
        cache.remove(&format!("litellm_stale_written_at_{keys_key}"));
    }

    fn peer_caches_a_stale_copy(cache: &mut HashMap<String, Value>) {
        cache.extend(usable_copy(&format!("litellm_jwt_auth_keys_{JWKS}")));
    }

    #[rstest]
    #[case::copy_expires_during_the_fetch(true, stale_copy_expires, false)]
    #[case::peer_caches_a_copy_during_a_cold_fetch(false, peer_caches_a_stale_copy, true)]
    #[tokio::test]
    async fn an_outage_serves_the_stale_copy_cached_when_the_fetch_failed(
        settings: JwtSettings,
        #[case] cached_before: bool,
        #[case] change: fn(&mut HashMap<String, Value>),
        #[case] served: bool,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let host = ScriptedHost {
            cache_changes_during_fetch: Some(change),
            ..with_cache(
                host(&[(JWKS, None)]),
                &cached_before
                    .then(|| usable_copy(&keys_key))
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>(),
            )
        };

        let verified = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        let expected = if served {
            Ok(())
        } else {
            Err(VerifyDenial::Key(KeyFailure::Unreachable {
                error: UNREACHABLE.to_owned(),
            })
            .into())
        };
        assert_eq!(
            (verified.map(|_| ()), fetches(&host)),
            (expected, vec![format!("fetch {JWKS}")])
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_zero_stale_window_refresh_touches_no_refresh_markers(settings: JwtSettings) {
        let settings = JwtSettings {
            config: JwtAuthSettings {
                public_key_stale_ttl: 0.0,
                ..settings.config
            },
            ..settings
        };
        let host = host(&[(JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]);

        let verified = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        assert_eq!(verified.map(|_| ()), Ok(()));
        assert!(!host.calls().iter().any(|call| {
            call.contains("litellm_jwks_refreshing_") || call.contains("litellm_jwks_refused_")
        }));
    }

    #[rstest]
    #[tokio::test]
    async fn a_refusal_with_no_copy_records_no_refusal_and_clears_its_marker(
        settings: JwtSettings,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let marker = format!("litellm_jwks_refreshing_{keys_key}");
        let host = host(&[]);

        let verified = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        assert_eq!(
            (
                verified.map(|_| ()),
                writes(&host, &format!("litellm_jwks_refused_{keys_key}")),
                writes(&host, &marker),
                host.json_cache.lock().unwrap().get(&marker).cloned()
            ),
            (
                Err(Error::HostFailed),
                Vec::new(),
                vec![format!("set {marker} 10"), format!("set {marker} 10")],
                Some(json!(false))
            )
        );
    }

    #[rstest]
    #[case::usable_copy_marks_the_refresh(600.0, 3600.0, Some(NOW - 700.0), false, Some(10))]
    #[case::marker_capped_at_public_key_ttl(5.0, 3600.0, Some(NOW - 700.0), false, Some(5))]
    #[case::zero_stale_window(600.0, 0.0, Some(NOW - 700.0), true, None)]
    #[case::copy_past_its_window(600.0, 3600.0, Some(NOW - 4201.0), true, None)]
    #[case::cold_start(600.0, 3600.0, None, false, Some(10))]
    #[tokio::test]
    async fn without_a_running_refresh_a_request_refreshes_inline(
        settings: JwtSettings,
        #[case] ttl: f64,
        #[case] stale_ttl: f64,
        #[case] stale_written_at: Option<f64>,
        #[case] marked: bool,
        #[case] marker_lifetime: Option<u64>,
    ) {
        let settings = JwtSettings {
            config: JwtAuthSettings {
                public_key_ttl: ttl,
                public_key_stale_ttl: stale_ttl,
                ..settings.config
            },
            ..settings
        };
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let marker = format!("litellm_jwks_refreshing_{keys_key}");
        let stale = stale_written_at.map(|at| {
            [
                (
                    format!("litellm_stale_{keys_key}"),
                    json!([rsa_jwk("k", RSA_B_N)]),
                ),
                (format!("litellm_stale_written_at_{keys_key}"), json!(at)),
            ]
        });
        let host = with_cache(
            host(&[(JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]),
            &stale
                .into_iter()
                .flatten()
                .chain(marked.then(|| (marker.clone(), json!(true))))
                .collect::<Vec<_>>(),
        );

        let verified = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        assert_eq!(
            (verified.map(|_| ()), fetches(&host), writes(&host, &marker)),
            (
                Ok(()),
                vec![format!("fetch {JWKS}")],
                marker_lifetime
                    .map(|lifetime| vec![format!("set {marker} {lifetime}"); 2])
                    .unwrap_or_default()
            )
        );
    }

    fn unavailable(url: &str, status: u16) -> ScriptedHost {
        ScriptedHost {
            unavailable: HashMap::from([(url.to_owned(), status)]),
            ..ScriptedHost::default()
        }
    }

    #[rstest]
    #[case::server_error(500)]
    #[case::rate_limited(429)]
    #[tokio::test]
    async fn an_unavailable_endpoint_serves_a_stale_copy_inside_its_window(
        settings: JwtSettings,
        #[case] status: u16,
    ) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let host = with_cache(
            unavailable(JWKS, status),
            &[
                (
                    format!("litellm_stale_{keys_key}"),
                    json!([rsa_jwk("k", RSA_A_N)]),
                ),
                (
                    format!("litellm_stale_written_at_{keys_key}"),
                    json!(NOW - 4000.0),
                ),
            ],
        );

        let verified = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        let unreachable = format!("litellm_jwks_unreachable_{keys_key}");
        assert_eq!(
            (
                verified.map(|_| ()),
                fetches(&host),
                writes(&host, &unreachable)
            ),
            (
                Ok(()),
                vec![format!("fetch {JWKS}")],
                vec![format!("set {unreachable} 30")]
            )
        );
    }

    #[rstest]
    #[case::jwks(JWKS, "JWKS endpoint")]
    #[case::discovery(DISCOVERY, "OIDC discovery endpoint")]
    #[tokio::test]
    async fn an_unavailable_endpoint_with_nothing_cached_is_a_503_naming_its_status_for_the_backoff(
        settings: JwtSettings,
        #[case] url: &str,
        #[case] endpoint: &str,
    ) {
        let settings = JwtSettings {
            public_key_urls: vec![url.to_owned()],
            ..settings
        };
        let host = unavailable(url, 503);
        let token = rs256(Some("k"), json!({}));

        let denials = (
            verify(&host, &token, &settings, AT).await.unwrap_err(),
            verify(&host, &token, &settings, AT).await.unwrap_err(),
        );

        let denied = PublicDenial::Proxy {
            status: 503,
            message: format!(
                "Service Unavailable, the identity provider's JWKS endpoint is temporarily unreachable, so the \
                 JWT signature could not be verified. Please retry shortly. Error: JWT Auth: {endpoint} {url} \
                 returned status 503"
            ),
            error_type: ErrorType::AuthProviderUnavailable,
            param: None,
        };
        assert_eq!(
            (denials.0.public(), denials.1.public(), fetches(&host)),
            (
                Some(denied.clone()),
                Some(denied),
                vec![format!("fetch {url}")]
            )
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_zero_stale_window_fails_closed_without_reading_the_copy(settings: JwtSettings) {
        let settings = JwtSettings {
            config: JwtAuthSettings {
                public_key_stale_ttl: 0.0,
                ..settings.config
            },
            ..settings
        };
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let host = with_cache(
            host(&[(JWKS, None)]),
            &[
                (
                    format!("litellm_stale_{keys_key}"),
                    json!([rsa_jwk("k", RSA_A_N)]),
                ),
                (format!("litellm_stale_written_at_{keys_key}"), json!(NOW)),
            ],
        );

        let denial = verify(&host, &rs256(Some("k"), json!({})), &settings, AT)
            .await
            .unwrap_err();

        assert_eq!(
            denial,
            VerifyDenial::Key(KeyFailure::Unreachable {
                error: UNREACHABLE.to_owned()
            })
            .into()
        );
        assert_eq!(host.calls().len(), 4);
    }

    #[rstest]
    #[tokio::test]
    async fn a_recent_outage_skips_the_fetch_and_is_a_503(settings: JwtSettings) {
        let keys_key = format!("litellm_jwt_auth_keys_{JWKS}");
        let host = with_cache(
            host(&[]),
            &[(
                format!("litellm_jwks_unreachable_{keys_key}"),
                json!("idp down"),
            )],
        );

        let denial = verify(&host, &rs256(Some("k"), json!({})), &settings, AT)
            .await
            .unwrap_err();

        assert!(fetches(&host).is_empty());
        assert_eq!(
            denial.public(),
            Some(PublicDenial::Proxy {
                status: 503,
                message: "Service Unavailable, the identity provider's JWKS endpoint is temporarily unreachable, so the \
                          JWT signature could not be verified. Please retry shortly. Error: idp down"
                    .to_owned(),
                error_type: ErrorType::AuthProviderUnavailable,
                param: None,
            })
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_failed_fetch_the_host_raised_for_propagates(settings: JwtSettings) {
        let host = host(&[]);

        let verified = verify(&host, &rs256(Some("k"), json!({})), &settings, AT).await;

        assert_eq!(verified, Err(Error::HostFailed));
        assert!(!host.calls().iter().any(|call| {
            call.starts_with("set ") && !call.contains("litellm_jwks_refreshing_")
        }));
    }

    #[rstest]
    #[tokio::test]
    async fn a_configured_issuer_maps_its_claims(settings: JwtSettings) {
        let settings = with_issuer(
            settings,
            JwtIssuerConfig {
                customer_org_alias_jwt_field: Some("customer.org".into()),
                customer_member_id_jwt_field: Some("customer.member".into()),
                customer_team_id_jwt_field: Some("customer.team".into()),
                ..issuer_config()
            },
        );
        let host = host(&[(ISSUER_JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]);
        let token = rs256(
            Some("k"),
            json!({
                "iss": ISSUER, "aud": "proxy", "profile": {"id": "u1"}, "groups": ["t1"], "org": "",
                "_litellm_team_id": "forged",
                "_litellm_customer_org_alias": "forged-org",
                "_litellm_customer_member_id": "forged-member",
                "_litellm_customer_team_id": "forged-team",
                "customer": {"org": "customer-org", "member": "customer-member", "team": "customer-team"},
            }),
        );

        let verified = verify(&host, &token, &settings, AT).await;

        let expected = json!({
            "iss": ISSUER, "aud": "proxy", "profile": {"id": "u1"}, "groups": ["t1"], "org": "",
            "_litellm_jwt_issuer": ISSUER, "_litellm_user_id": "u1", "_litellm_team_ids": ["t1"],
            "_litellm_customer_org_alias": "customer-org",
            "_litellm_customer_member_id": "customer-member",
            "_litellm_customer_team_id": "customer-team",
            "customer": {"org": "customer-org", "member": "customer-member", "team": "customer-team"},
        });
        assert_eq!(verified, Ok(Claims(object(expected))));
        assert_eq!(fetches(&host), [format!("fetch {ISSUER_JWKS}")]);
    }

    #[rstest]
    #[tokio::test]
    async fn a_configured_issuer_checks_its_own_audience(settings: JwtSettings) {
        let settings = with_issuer(
            JwtSettings {
                audience: Some("global".to_owned()),
                ..settings
            },
            issuer_config(),
        );
        let host = host(&[(ISSUER_JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]);

        let verified = verify(
            &host,
            &rs256(Some("k"), json!({"iss": ISSUER, "aud": "global"})),
            &settings,
            AT,
        )
        .await;

        assert_eq!(
            verified,
            Err(VerifyDenial::Invalid(TokenError::WrongAudience).into())
        );
    }

    #[rstest]
    #[case::audience_required(false, Err(VerifyDenial::Invalid(TokenError::AudienceRequired).into()))]
    #[case::audience_opted_out(true, Ok(()))]
    #[tokio::test]
    async fn an_issuer_without_audience_needs_the_opt_out(
        settings: JwtSettings,
        #[case] disable_audience_validation: bool,
        #[case] expected: Result<(), Error>,
    ) {
        let issuer = JwtIssuerConfig {
            audience: None,
            disable_audience_validation,
            ..issuer_config()
        };
        let settings = with_issuer(settings, issuer);
        let host = host(&[(ISSUER_JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]);

        let verified = verify(
            &host,
            &rs256(Some("k"), json!({"iss": ISSUER, "aud": "anyone"})),
            &settings,
            AT,
        )
        .await;

        assert_eq!(verified.map(|_| ()), expected);
    }

    #[rstest]
    #[tokio::test]
    async fn an_issuer_without_jwks_url_uses_its_discovery_document(settings: JwtSettings) {
        let issuer = JwtIssuerConfig {
            jwks_url: None,
            ..issuer_config()
        };
        let settings = with_issuer(settings, issuer);
        let host = host(&[
            (ISSUER_DISCOVERY, Some(json!({"jwks_uri": ISSUER_JWKS}))),
            (ISSUER_JWKS, jwks(&[rsa_jwk("k", RSA_A_N)])),
        ]);

        let verified = verify(
            &host,
            &rs256(Some("k"), json!({"iss": ISSUER, "aud": "proxy"})),
            &settings,
            AT,
        )
        .await;

        assert_eq!(verified.map(|_| ()), Ok(()));
        assert_eq!(
            fetches(&host),
            [
                format!("fetch {ISSUER_DISCOVERY}"),
                format!("fetch {ISSUER_JWKS}")
            ]
        );
    }

    #[rstest]
    #[tokio::test]
    async fn an_unconfigured_issuer_takes_the_global_path(settings: JwtSettings) {
        let settings = with_issuer(settings, issuer_config());
        let host = host(&[(JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]);

        let verified = verify(
            &host,
            &rs256(Some("k"), json!({"iss": "https://elsewhere.example"})),
            &settings,
            AT,
        )
        .await;

        assert_eq!(verified.map(|_| ()), Ok(()));
        assert_eq!(fetches(&host), [format!("fetch {JWKS}")]);
    }

    fn raw_token(header: &str, payload: &str) -> String {
        format!("{header}.{payload}.AAAA")
    }

    #[rstest]
    #[case::not_base64("a.b.c")]
    #[case::two_segments("e30.e30")]
    #[case::padded_header(&format!("{}=.e30.AAAA", b64(&json!({"alg": "RS256"}))))]
    #[case::header_not_object(&raw_token(&b64(&json!([1])), "e30"))]
    #[case::no_alg(&raw_token(&b64(&json!({"typ": "JWT"})), "e30"))]
    #[case::unknown_alg(&raw_token(&b64(&json!({"alg": "none"})), "e30"))]
    #[case::kid_not_string(&raw_token(&b64(&json!({"alg": "RS256", "kid": 1})), "e30"))]
    #[tokio::test]
    async fn an_unreadable_header_is_refused_before_any_lookup(
        settings: JwtSettings,
        #[case] token: &str,
    ) {
        let host = ScriptedHost::default();

        let verified = verify(&host, token, &settings, AT).await;

        assert!(
            matches!(
                verified,
                Err(Error::Jwt(JwtDenial::Verify(VerifyDenial::Malformed(
                    TokenError::Jwt(_)
                ))))
            ),
            "{verified:?}"
        );
        assert!(host.calls().is_empty());
    }

    #[rstest]
    #[case::unsupported_crit(json!({"alg": "RS256", "crit": ["exp"], "exp": 1}), TokenError::CritUnsupported("exp".to_owned()))]
    #[case::crit_without_its_header(json!({"alg": "RS256", "crit": ["b64"]}), TokenError::CritUnsupported("b64".to_owned()))]
    #[case::empty_crit(json!({"alg": "RS256", "crit": []}), TokenError::CritEmpty)]
    #[case::unencoded_payload(json!({"alg": "RS256", "b64": false, "crit": ["b64"]}), TokenError::UnencodedPayload)]
    #[case::unencoded_payload_not_critical(json!({"alg": "RS256", "b64": false}), TokenError::UnencodedPayload)]
    #[tokio::test]
    async fn an_unprocessed_extension_is_refused_before_any_lookup(
        settings: JwtSettings,
        #[case] header: Value,
        #[case] expected: TokenError,
    ) {
        let host = ScriptedHost::default();

        let verified = verify(&host, &raw_token(&b64(&header), "e30"), &settings, AT).await;

        assert_eq!(verified, Err(VerifyDenial::Malformed(expected).into()));
        assert!(host.calls().is_empty());
    }

    #[rstest]
    #[tokio::test]
    async fn an_encoded_payload_may_list_b64_as_critical(settings: JwtSettings) {
        let claims = json!({"sub": "user"});
        let header = json!({"alg": "RS256", "kid": "k", "b64": true, "crit": ["b64"]});
        let token = signed(Algorithm::RS256, Signer::RsaA, header, claims.clone());
        let host = host(&[(JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]);

        let verified = verify(&host, &token, &settings, AT).await;

        assert_eq!(verified, Ok(Claims(object(claims))));
    }

    #[rstest]
    #[tokio::test]
    async fn an_id_jag_is_refused_before_any_lookup(settings: JwtSettings) {
        let host = ScriptedHost::default();
        let token = raw_token(
            &b64(&json!({"alg": "RS256", "typ": "oauth-id-jag+jwt"})),
            "e30",
        );

        let verified = verify(&host, &token, &settings, AT).await;

        assert_eq!(verified, Err(VerifyDenial::IdJagNotBearer.into()));
        assert!(host.calls().is_empty());
    }

    #[rstest]
    #[case::signed(&rs256(None, json!({"iss": ISSUER})), Some(json!({"iss": ISSUER})))]
    #[case::bad_signature_still_read(&raw_token(&b64(&json!({"alg": "RS256"})), &b64(&json!({"a": 1}))), Some(json!({"a": 1})))]
    #[case::two_segments("e30.e30", None)]
    #[case::payload_not_object(&raw_token(&b64(&json!({"alg": "RS256"})), &b64(&json!([1]))), None)]
    #[case::detached_payload(&raw_token(&b64(&json!({"alg": "RS256", "b64": false, "crit": ["b64"]})), ""), None)]
    fn unverified_claims_read_the_payload(#[case] token: &str, #[case] expected: Option<Value>) {
        assert_eq!(
            unverified_claims(token),
            expected.map(|claims| Claims(object(claims)))
        );
    }

    #[rstest]
    #[case::same_claims(json!({"sub": "u", "n": 1}), json!({"sub": "u", "n": 1}), true)]
    #[case::internal_claims_ignored(
        json!({"sub": "u"}),
        json!({"sub": "u", "_litellm_jwt_issuer": ISSUER, "_litellm_user_id": "u", "_litellm_end_user_id": "e"}),
        true
    )]
    #[case::extra_presented_claim(json!({"sub": "u", "extra": 1}), json!({"sub": "u"}), true)]
    #[case::different_value(json!({"sub": "other"}), json!({"sub": "u"}), false)]
    #[case::missing_claim(json!({}), json!({"sub": "u"}), false)]
    #[case::forged_internal_claim_not_enough(json!({"_litellm_user_id": "u"}), json!({"sub": "u"}), false)]
    #[case::null_matches_missing(json!({}), json!({"sub": null}), true)]
    #[case::userinfo_claims_ignored(
        json!({"sub": "u"}),
        json!({"sub": "u", "groups": ["t1"], "_litellm_userinfo_claims": ["groups"]}),
        true
    )]
    #[case::claim_not_named_as_userinfo_still_needed(
        json!({"sub": "u"}),
        json!({"sub": "u", "groups": ["t1"], "email": "u@x", "_litellm_userinfo_claims": ["groups"]}),
        false
    )]
    fn presented_token_carries_the_verified_claims(
        #[case] presented: Value,
        #[case] verified: Value,
        #[case] expected: bool,
    ) {
        let token = raw_token(&b64(&json!({"alg": "RS256"})), &b64(&presented));
        assert_eq!(presents_claims(&token, &Claims(object(verified))), expected);
    }

    #[rstest]
    fn a_value_that_is_not_a_jwt_presents_no_claims() {
        assert!(!presents_claims("sk-not-a-jwt", &Claims(Map::new())));
    }

    #[rstest]
    #[case::issuer_with_audience(json!(ISSUER), Some(OneOrMany::One("proxy".to_owned())), false, true)]
    #[case::issuer_with_empty_audience(json!(ISSUER), Some(OneOrMany::Many(Box::new([]))), false, false)]
    #[case::issuer_audience_opted_out(json!(ISSUER), None, true, false)]
    #[case::env_issuer_with_env_audience(json!("https://env.example"), None, true, true)]
    #[case::unknown_issuer(json!("https://evil.example"), None, true, false)]
    #[case::issuer_not_string(json!(1), None, true, false)]
    fn managed_issuers_need_an_audience(
        settings: JwtSettings,
        #[case] issuer: Value,
        #[case] audience: Option<OneOrMany>,
        #[case] disable_audience_validation: bool,
        #[case] trusted: bool,
    ) {
        let config = JwtIssuerConfig {
            audience,
            disable_audience_validation,
            ..issuer_config()
        };
        let settings = with_issuer(
            JwtSettings {
                issuer: Some("https://env.example".to_owned()),
                audience: Some("proxy".to_owned()),
                ..settings
            },
            config,
        );

        assert_eq!(managed_issuer_is_trusted(&issuer, &settings), trusted);
    }

    fn assertion_settings(settings: JwtSettings) -> JwtSettings {
        JwtSettings {
            issuer: Some(ISSUER.to_owned()),
            ..settings
        }
    }

    fn expected_assertion() -> Expected {
        Expected {
            audience: vec![
                "https://gw.example/mcp".to_owned(),
                "https://gw.example".to_owned(),
            ],
            required_claims: vec!["jti".to_owned(), "exp".to_owned()],
            issuers: None,
        }
    }

    fn expected_from(issuer: &str, jwks_url: Option<&str>) -> Expected {
        Expected {
            issuers: Some(vec![AcceptedIssuer {
                issuer: issuer.to_owned(),
                jwks_url: jwks_url.map(str::to_owned),
            }]),
            ..expected_assertion()
        }
    }

    #[rstest]
    #[case::its_own_keys(Some(ISSUER_JWKS), json!({}), Ok(()))]
    #[case::not_listed(Some(ISSUER_JWKS), json!({"iss": "https://evil.example"}), Err(AssertionRejection::UntrustedIssuer))]
    #[case::no_issuer(Some(ISSUER_JWKS), json!({"iss": null}), Err(AssertionRejection::UntrustedIssuer))]
    #[case::not_a_string(Some(ISSUER_JWKS), json!({"iss": 7}), Err(AssertionRejection::UntrustedIssuer))]
    #[tokio::test]
    async fn an_assertion_is_checked_against_the_callers_issuers(
        settings: JwtSettings,
        #[case] jwks_url: Option<&str>,
        #[case] claims: Value,
        #[case] expected: Result<(), AssertionRejection>,
    ) {
        let host = host(&[(ISSUER_JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]);

        let verified = verify_assertion(
            &host,
            &assertion(claims),
            &expected_from(ISSUER, jwks_url),
            &settings,
            AT,
        )
        .await;

        assert_eq!(
            verified.map(|_| ()),
            expected.map_err(|rejection| VerifyDenial::Assertion(rejection).into())
        );
    }

    #[rstest]
    #[tokio::test]
    async fn the_callers_issuers_replace_the_gateways_global_issuer(settings: JwtSettings) {
        let host = host(&[(JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]);

        let verified = verify_assertion(
            &host,
            &assertion(json!({})),
            &expected_from("https://other.example", None),
            &assertion_settings(settings),
            AT,
        )
        .await;

        assert_eq!(
            verified,
            Err(VerifyDenial::Assertion(AssertionRejection::UntrustedIssuer).into())
        );
        assert_eq!(fetches(&host), Vec::<String>::new());
    }

    #[rstest]
    #[case::the_gateway_entry_supplies_the_keys(Some(issuer_config()), &[format!("fetch {ISSUER_JWKS}")])]
    #[case::discovery(None, &[format!("fetch {ISSUER_DISCOVERY}"), format!("fetch {ISSUER_JWKS}")])]
    #[tokio::test]
    async fn a_callers_issuer_without_jwks_url_finds_its_keys(
        settings: JwtSettings,
        #[case] configured: Option<JwtIssuerConfig>,
        #[case] fetched: &[String],
    ) {
        let settings = match configured {
            Some(issuer) => with_issuer(settings, issuer),
            None => settings,
        };
        let host = host(&[
            (ISSUER_DISCOVERY, Some(json!({"jwks_uri": ISSUER_JWKS}))),
            (ISSUER_JWKS, jwks(&[rsa_jwk("k", RSA_A_N)])),
        ]);

        let verified = verify_assertion(
            &host,
            &assertion(json!({})),
            &expected_from(ISSUER, None),
            &settings,
            AT,
        )
        .await;

        assert_eq!(verified.map(|_| ()), Ok(()));
        assert_eq!(fetches(&host), fetched);
    }

    #[rstest]
    #[tokio::test]
    async fn a_callers_issuer_without_a_jwks_uri_is_an_outage(settings: JwtSettings) {
        let host = host(&[(ISSUER_DISCOVERY, Some(json!({})))]);

        let verified = verify_assertion(
            &host,
            &assertion(json!({})),
            &expected_from(ISSUER, None),
            &settings,
            AT,
        )
        .await;

        assert_eq!(
            verified,
            Err(VerifyDenial::Key(KeyFailure::NoJwksUri {
                url: ISSUER_DISCOVERY.to_owned()
            })
            .into())
        );
    }

    #[rstest]
    #[case::in_the_trust_domain(WORKLOAD, Ok(()))]
    #[case::outside_it(
        "spiffe://partner.example/agents/research-bot",
        Err(AssertionRejection::Invalid(TokenError::ForeignTrustDomain))
    )]
    #[tokio::test]
    async fn a_callers_spiffe_issuer_keeps_the_gateways_trust_domain(
        settings: JwtSettings,
        #[case] subject: &str,
        #[case] expected: Result<(), AssertionRejection>,
    ) {
        let settings = with_issuer(settings, spiffe_issuer());
        let host = host(&[(JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]);

        let verified = verify_assertion(
            &host,
            &assertion(json!({"sub": subject})),
            &expected_from(ISSUER, Some(JWKS)),
            &settings,
            AT,
        )
        .await;

        assert_eq!(
            verified.map(|_| ()),
            expected.map_err(|rejection| VerifyDenial::Assertion(rejection).into())
        );
    }

    fn assertion(claims: Value) -> String {
        let base =
            json!({"iss": ISSUER, "aud": "https://gw.example", "jti": "j1", "exp": NOW + 60.0});
        let merged: Map<String, Value> = object(base).into_iter().chain(object(claims)).collect();
        rs256(Some("k"), Value::Object(merged))
    }

    #[rstest]
    #[case::accepted(json!({"_litellm_user_id": "forged"}), Ok(()))]
    #[case::missing_required_claim(
        json!({"jti": null}),
        Err(AssertionRejection::Invalid(TokenError::MissingClaim("jti".to_owned())))
    )]
    #[case::other_audience(json!({"aud": "https://api.example"}), Err(AssertionRejection::Invalid(TokenError::WrongAudience)))]
    #[case::expired_is_a_rejection(json!({"exp": NOW - 1.0}), Err(AssertionRejection::Invalid(TokenError::Expired)))]
    #[case::untrusted_issuer(json!({"iss": "https://evil.example"}), Err(AssertionRejection::UntrustedIssuer))]
    #[tokio::test]
    async fn assertions_are_checked_against_the_callers_audience(
        settings: JwtSettings,
        #[case] claims: Value,
        #[case] expected: Result<(), AssertionRejection>,
    ) {
        let host = host(&[(JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]);

        let verified = verify_assertion(
            &host,
            &assertion(claims),
            &expected_assertion(),
            &assertion_settings(settings),
            AT,
        )
        .await;

        assert_eq!(
            verified.map(|claims| claims.0.contains_key("_litellm_user_id")),
            expected
                .map(|()| false)
                .map_err(|rejection| VerifyDenial::Assertion(rejection).into())
        );
    }

    #[rstest]
    #[tokio::test]
    async fn an_assertion_without_a_signing_key_is_rejected(settings: JwtSettings) {
        let host = host(&[(
            JWKS,
            jwks(&[rsa_jwk("other", RSA_A_N), rsa_jwk("more", RSA_A_N)]),
        )]);

        let verified = verify_assertion(
            &host,
            &assertion(json!({})),
            &expected_assertion(),
            &assertion_settings(settings),
            AT,
        )
        .await;

        assert_eq!(
            verified,
            Err(
                VerifyDenial::Assertion(AssertionRejection::NoSigningKey(KeyFailure::NoMatch {
                    keys: Searched::Urls(vec![JWKS.to_owned()]),
                    kid: Some("k".to_owned()),
                }))
                .into()
            )
        );
    }

    #[rstest]
    #[tokio::test]
    async fn an_assertion_during_an_outage_is_the_503(settings: JwtSettings) {
        let host = host(&[(JWKS, None)]);

        let verified = verify_assertion(
            &host,
            &assertion(json!({})),
            &expected_assertion(),
            &assertion_settings(settings),
            AT,
        )
        .await;

        assert_eq!(
            verified,
            Err(VerifyDenial::Key(KeyFailure::Unreachable {
                error: UNREACHABLE.to_owned()
            })
            .into())
        );
    }

    #[rstest]
    #[case::not_configured(None, false, Ok(()), false)]
    #[case::passes(Some("hooks.validate"), true, Ok(()), true)]
    #[case::fails(
        Some("hooks.validate"),
        false,
        Err(AssertionRejection::CustomValidate),
        true
    )]
    #[tokio::test]
    async fn custom_validate_runs_on_verified_assertions_when_configured(
        settings: JwtSettings,
        #[case] custom_validate: Option<&str>,
        #[case] passes: bool,
        #[case] expected: Result<(), AssertionRejection>,
        #[case] called: bool,
    ) {
        let settings = JwtSettings {
            config: JwtAuthSettings {
                custom_validate: custom_validate.map(str::to_owned),
                ..settings.config.clone()
            },
            ..assertion_settings(settings)
        };
        let host = ScriptedHost {
            custom_validate_passes: passes,
            ..host(&[(JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))])
        };

        let verified = verify_assertion(
            &host,
            &assertion(json!({})),
            &expected_assertion(),
            &settings,
            AT,
        )
        .await;

        assert_eq!(
            verified.map(|_| ()),
            expected.map_err(|rejection| VerifyDenial::Assertion(rejection).into())
        );
        assert_eq!(host.calls().contains(&"custom_validate".to_owned()), called);
    }

    #[rstest]
    #[case::override_matches_server_aud(
        Some(vec!["api://att-billing-mcp".to_owned()]),
        "api://att-billing-mcp",
        Ok(())
    )]
    #[case::override_rejects_global_aud(
        Some(vec!["api://att-billing-mcp".to_owned()]),
        "global-llm",
        Err(VerifyDenial::Invalid(TokenError::WrongAudience))
    )]
    #[case::empty_override_fails_closed(
        Some(vec![]),
        "api://att-billing-mcp",
        Err(VerifyDenial::Invalid(TokenError::WrongAudience))
    )]
    #[case::none_preserves_global_aud(None, "global-llm", Ok(()))]
    #[case::none_rejects_server_aud(
        None,
        "api://att-billing-mcp",
        Err(VerifyDenial::Invalid(TokenError::WrongAudience))
    )]
    #[tokio::test]
    async fn verify_with_audience_overrides_global_audience(
        settings: JwtSettings,
        #[case] audience_override: Option<Vec<String>>,
        #[case] token_aud: &str,
        #[case] expected: Result<(), VerifyDenial>,
    ) {
        let settings = JwtSettings {
            public_key_urls: vec![JWKS.to_owned()],
            audience: Some("global-llm".to_owned()),
            ..settings
        };
        let host = host(&[(JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]);
        let token = Token::new(rs256(Some("k"), json!({"sub": "u1", "aud": token_aud})));

        let verified =
            verify_with_audience(&host, &token, &settings, AT, audience_override.as_deref()).await;

        assert_eq!(verified.map(|_| ()), expected.map_err(Error::from));
    }

    #[rstest]
    #[case::matches("api://att-billing-mcp", Ok(()))]
    #[case::rejects_even_when_issuer_disables_audience_validation(
        "other-aud",
        Err(VerifyDenial::Invalid(TokenError::WrongAudience))
    )]
    #[tokio::test]
    async fn verify_with_audience_overrides_configured_issuer_audience(
        settings: JwtSettings,
        #[case] token_aud: &str,
        #[case] expected: Result<(), VerifyDenial>,
    ) {
        let issuer = JwtIssuerConfig {
            issuer: ISSUER.to_owned(),
            jwks_url: Some(JWKS.to_owned()),
            disable_audience_validation: true,
            ..issuer_config()
        };
        let settings = with_issuer(settings, issuer);
        let host = host(&[(JWKS, jwks(&[rsa_jwk("k", RSA_A_N)]))]);
        let token = Token::new(rs256(
            Some("k"),
            json!({"sub": "u1", "iss": ISSUER, "aud": token_aud}),
        ));
        let override_aud = vec!["api://att-billing-mcp".to_owned()];

        let verified =
            verify_with_audience(&host, &token, &settings, AT, Some(&override_aud)).await;

        assert_eq!(verified.map(|_| ()), expected.map_err(Error::from));
    }

    const WORKLOAD: &str = "spiffe://poc.example/agents/research-bot";

    fn spiffe_issuer() -> JwtIssuerConfig {
        JwtIssuerConfig {
            spiffe_trust_domain: Some(TrustDomain::new("poc.example").unwrap()),
            ..issuer_config()
        }
    }

    fn svid(signer: (Algorithm, Signer), kid: &str, claims: Value) -> String {
        let base = json!({"iss": ISSUER, "sub": WORKLOAD, "aud": "proxy", "exp": NOW + 60.0});
        let merged: Map<String, Value> = object(base).into_iter().chain(object(claims)).collect();
        let without_nulls = merged
            .into_iter()
            .filter(|(_, value)| !value.is_null())
            .collect();
        token(signer.0, signer.1, Some(kid), Value::Object(without_nulls))
    }

    async fn verify_svid(issuer: JwtIssuerConfig, jwk: Value, token: &str) -> Result<(), Error> {
        let settings = with_issuer(settings(), issuer);
        let host = host(&[(ISSUER_JWKS, jwks(&[jwk]))]);
        verify(&host, token, &settings, AT).await.map(|_| ())
    }

    fn invalid(error: TokenError) -> Result<(), Error> {
        Err(VerifyDenial::Invalid(error).into())
    }

    #[rstest]
    #[case::workload_in_the_trust_domain(json!({}), Ok(()))]
    #[case::uppercase_trust_domain(
        json!({"sub": "spiffe://POC.example/agents/research-bot"}),
        invalid(TokenError::SubjectNotSpiffeId)
    )]
    #[case::uppercase_scheme(
        json!({"sub": "SPIFFE://poc.example/agents/research-bot"}),
        invalid(TokenError::SubjectNotSpiffeId)
    )]
    #[case::other_trust_domain(
        json!({"sub": "spiffe://partner.example/agents/research-bot"}),
        invalid(TokenError::ForeignTrustDomain)
    )]
    #[case::trust_domain_with_our_name_as_prefix(
        json!({"sub": "spiffe://poc.example.evil/agents/research-bot"}),
        invalid(TokenError::ForeignTrustDomain)
    )]
    #[case::subdomain_of_our_trust_domain(
        json!({"sub": "spiffe://evil.poc.example/agents/research-bot"}),
        invalid(TokenError::ForeignTrustDomain)
    )]
    #[case::not_a_uri(json!({"sub": "research-bot"}), invalid(TokenError::SubjectNotSpiffeId))]
    #[case::other_scheme(json!({"sub": "https://poc.example/agents/research-bot"}), invalid(TokenError::SubjectNotSpiffeId))]
    #[case::userinfo(json!({"sub": "spiffe://bot@poc.example/agents"}), invalid(TokenError::SubjectNotSpiffeId))]
    #[case::port(json!({"sub": "spiffe://poc.example:443/agents"}), invalid(TokenError::SubjectNotSpiffeId))]
    #[case::query(json!({"sub": "spiffe://poc.example/agents?bot"}), invalid(TokenError::SubjectNotSpiffeId))]
    #[case::fragment(json!({"sub": "spiffe://poc.example/agents#bot"}), invalid(TokenError::SubjectNotSpiffeId))]
    #[case::dot_dot_segment(json!({"sub": "spiffe://poc.example/../partner"}), invalid(TokenError::SubjectNotSpiffeId))]
    #[case::empty_segment(json!({"sub": "spiffe://poc.example//agents"}), invalid(TokenError::SubjectNotSpiffeId))]
    #[case::trailing_slash(json!({"sub": "spiffe://poc.example/agents/"}), invalid(TokenError::SubjectNotSpiffeId))]
    #[case::percent_encoded(json!({"sub": "spiffe://poc.example/agents%2Fbot"}), invalid(TokenError::SubjectNotSpiffeId))]
    #[case::no_sub(json!({"sub": null}), invalid(TokenError::MissingClaim("sub".to_owned())))]
    #[case::empty_sub(json!({"sub": ""}), invalid(TokenError::MissingClaim("sub".to_owned())))]
    #[case::no_exp(json!({"exp": null}), invalid(TokenError::MissingClaim("exp".to_owned())))]
    #[tokio::test]
    async fn a_spiffe_issuer_accepts_only_jwt_svids_for_workloads_in_its_trust_domain(
        #[case] claims: Value,
        #[case] expected: Result<(), Error>,
    ) {
        let token = svid((Algorithm::ES256, Signer::Ec), "k", claims);

        let verified = verify_svid(spiffe_issuer(), ec_jwk("k"), &token).await;

        assert_eq!(verified, expected);
    }

    #[rstest]
    #[case::other_trust_domain(json!({"sub": "spiffe://partner.example/agents/research-bot"}))]
    #[case::not_a_spiffe_id(json!({"sub": "research-bot"}))]
    #[case::no_exp(json!({"exp": null}))]
    #[tokio::test]
    async fn an_issuer_without_a_trust_domain_keeps_accepting_tokens_that_are_not_jwt_svids(
        #[case] claims: Value,
    ) {
        let token = svid((Algorithm::ES256, Signer::Ec), "k", claims);

        let verified = verify_svid(issuer_config(), ec_jwk("k"), &token).await;

        assert_eq!(verified, Ok(()));
    }

    #[rstest]
    #[case::token_for_another_service(json!("another-service"))]
    #[case::token_with_no_audience(json!(null))]
    #[tokio::test]
    async fn a_spiffe_issuer_needs_a_configured_audience_even_when_audience_validation_is_off(
        #[case] token_aud: Value,
    ) {
        let issuer = JwtIssuerConfig {
            audience: None,
            disable_audience_validation: true,
            ..spiffe_issuer()
        };
        let token = svid(
            (Algorithm::ES256, Signer::Ec),
            "k",
            json!({"aud": token_aud}),
        );

        let verified = verify_svid(issuer, ec_jwk("k"), &token).await;

        assert_eq!(verified, invalid(TokenError::SvidAudienceRequired));
    }

    #[rstest]
    #[case::es256((Algorithm::ES256, Signer::Ec), ec_jwk("k"), None)]
    #[case::rs256((Algorithm::RS256, Signer::RsaA), rsa_jwk("k", RSA_A_N), None)]
    #[case::ps256((Algorithm::PS256, Signer::RsaA), rsa_jwk("k", RSA_A_N), None)]
    #[case::eddsa_is_not_a_jwt_svid_algorithm(
        (Algorithm::EdDSA, Signer::Ed),
        ed_jwk("k"),
        Some(TokenError::Jwt(ErrorKind::InvalidAlgorithm.into()))
    )]
    #[tokio::test]
    async fn a_spiffe_issuer_verifies_only_jwt_svid_algorithms(
        #[case] signer: (Algorithm, Signer),
        #[case] jwk: Value,
        #[case] rejection: Option<TokenError>,
    ) {
        let token = svid(signer, "k", json!({}));

        let as_svid = verify_svid(spiffe_issuer(), jwk.clone(), &token).await;
        let as_plain_jwt = verify_svid(issuer_config(), jwk, &token).await;

        assert_eq!(as_svid, rejection.map_or(Ok(()), invalid));
        assert_eq!(as_plain_jwt, Ok(()));
    }

    #[rstest]
    #[case::jwt(json!({"typ": "JWT"}), None)]
    #[case::jose(json!({"typ": "JOSE"}), None)]
    #[case::unset(json!({}), None)]
    #[case::access_token(json!({"typ": "at+jwt"}), Some("at+jwt"))]
    #[case::logout_token(json!({"typ": "logout+jwt"}), Some("logout+jwt"))]
    #[tokio::test]
    async fn a_spiffe_issuer_refuses_a_token_typed_as_something_other_than_a_jwt_svid(
        #[case] typ: Value,
        #[case] refused: Option<&str>,
    ) {
        let header = object(json!({"alg": "ES256", "kid": "k"}))
            .into_iter()
            .chain(object(typ))
            .collect();
        let claims = json!({"iss": ISSUER, "sub": WORKLOAD, "aud": "proxy", "exp": NOW + 60.0});
        let token = signed(Algorithm::ES256, Signer::Ec, Value::Object(header), claims);

        let as_svid = verify_svid(spiffe_issuer(), ec_jwk("k"), &token).await;
        let as_plain_jwt = verify_svid(issuer_config(), ec_jwk("k"), &token).await;

        assert_eq!(
            as_svid,
            refused.map_or(Ok(()), |typ| invalid(TokenError::NotAnSvidType(
                typ.to_owned()
            )))
        );
        assert_eq!(as_plain_jwt, Ok(()));
    }

    fn ec_jwk_for(key_use: Value) -> Value {
        let key: Map<String, Value> = object(ec_jwk("k"))
            .into_iter()
            .chain([("use".to_owned(), key_use)])
            .collect();
        Value::Object(key)
    }

    #[rstest]
    #[case::jwt_svid_bundle_entry(json!("jwt-svid"), true)]
    #[case::oidc_signing_key(json!("sig"), true)]
    #[case::x509_svid_bundle_entry(json!("x509-svid"), false)]
    #[case::encryption_key(json!("enc"), false)]
    #[case::use_with_other_case(json!("JWT-SVID"), false)]
    #[case::use_not_a_string(json!(["jwt-svid"]), false)]
    #[tokio::test]
    async fn a_spiffe_issuer_verifies_only_with_keys_meant_for_jwt_svids(
        #[case] key_use: Value,
        #[case] usable: bool,
    ) {
        let token = svid((Algorithm::ES256, Signer::Ec), "k", json!({}));

        let as_svid = verify_svid(spiffe_issuer(), ec_jwk_for(key_use.clone()), &token).await;
        let as_plain_jwt = verify_svid(issuer_config(), ec_jwk_for(key_use), &token).await;

        let no_usable_key = Err(VerifyDenial::Key(KeyFailure::NoMatch {
            keys: Searched::Url(ISSUER_JWKS.to_owned()),
            kid: Some("k".to_owned()),
        })
        .into());
        assert_eq!(as_svid, if usable { Ok(()) } else { no_usable_key });
        assert_eq!(as_plain_jwt, Ok(()));
    }

    #[rstest]
    #[tokio::test]
    async fn a_spiffe_issuer_verifies_with_oidc_keys_that_name_no_use() {
        let token = svid((Algorithm::ES256, Signer::Ec), "k", json!({}));

        let verified = verify_svid(spiffe_issuer(), ec_jwk("k"), &token).await;

        assert_eq!(verified, Ok(()));
    }

    #[rstest]
    #[tokio::test]
    async fn a_spiffe_issuer_skips_an_x509_authority_that_shares_the_tokens_kid(
        settings: JwtSettings,
    ) {
        let settings = with_issuer(settings, spiffe_issuer());
        let x509_authority = Value::Object(
            object(rsa_jwk("k", RSA_A_N))
                .into_iter()
                .chain([("use".to_owned(), json!("x509-svid"))])
                .collect(),
        );
        let host = host(&[(
            ISSUER_JWKS,
            jwks(&[ec_jwk_for(json!("jwt-svid")), x509_authority]),
        )]);
        let token = svid((Algorithm::ES256, Signer::Ec), "k", json!({}));

        let verified = verify(&host, &token, &settings, AT).await;

        assert_eq!(verified.map(|_| ()), Ok(()));
    }

    #[rstest]
    #[case::workload_in_the_trust_domain(WORKLOAD, Ok(()))]
    #[case::other_trust_domain(
        "spiffe://partner.example/agents/research-bot",
        Err(AssertionRejection::Invalid(TokenError::ForeignTrustDomain))
    )]
    #[tokio::test]
    async fn an_assertion_from_a_spiffe_issuer_must_be_a_jwt_svid_for_its_trust_domain(
        settings: JwtSettings,
        #[case] subject: &str,
        #[case] expected: Result<(), AssertionRejection>,
    ) {
        let issuer = JwtIssuerConfig {
            audience: Some(OneOrMany::One("https://gw.example".to_owned())),
            ..spiffe_issuer()
        };
        let settings = with_issuer(settings, issuer);
        let host = host(&[(ISSUER_JWKS, jwks(&[ec_jwk("k")]))]);
        let token = svid(
            (Algorithm::ES256, Signer::Ec),
            "k",
            json!({"sub": subject, "aud": "https://gw.example", "jti": "j1"}),
        );

        let verified = verify_assertion(&host, &token, &expected_assertion(), &settings, AT).await;

        assert_eq!(
            verified.map(|_| ()),
            expected.map_err(|rejection| VerifyDenial::Assertion(rejection).into())
        );
    }

    fn trusting_the_same_keys_globally(issuer: JwtIssuerConfig) -> JwtSettings {
        JwtSettings {
            issuer: Some(GLOBAL_ISSUER.to_owned()),
            audience: None,
            ..with_issuer(settings(), issuer)
        }
    }

    const GLOBAL_ISSUER: &str = "https://global.example";

    #[rstest]
    #[case::no_iss(json!({"iss": null}))]
    #[case::iss_with_another_trailing_slash(json!({"iss": ISSUER.trim_end_matches('/')}))]
    #[case::global_issuer(json!({"iss": GLOBAL_ISSUER}))]
    #[case::uppercase_scheme(json!({"iss": null, "sub": "SPIFFE://poc.example/agents/research-bot"}))]
    #[case::other_trust_domain(json!({"iss": null, "sub": "spiffe://partner.example/agents/research-bot"}))]
    #[tokio::test]
    async fn a_spiffe_id_whose_iss_matches_no_spiffe_issuer_is_refused_by_the_global_keys(
        #[case] claims: Value,
    ) {
        let settings = JwtSettings {
            issuer: None,
            ..trusting_the_same_keys_globally(spiffe_issuer())
        };
        let host = host(&[(JWKS, jwks(&[ec_jwk("k")]))]);
        let token = svid((Algorithm::ES256, Signer::Ec), "k", claims);

        let verified = verify(&host, &token, &settings, AT).await;

        assert_eq!(
            verified.map(|_| ()),
            invalid(TokenError::SpiffeIssuerNotMatched)
        );
    }

    #[rstest]
    #[case::ordinary_subject(spiffe_issuer(), "research-bot")]
    #[case::url_subject(spiffe_issuer(), "https://poc.example/agents/research-bot")]
    #[case::no_spiffe_issuer_configured(issuer_config(), WORKLOAD)]
    #[tokio::test]
    async fn the_global_keys_keep_accepting_tokens_that_no_spiffe_issuer_governs(
        #[case] issuer: JwtIssuerConfig,
        #[case] subject: &str,
    ) {
        let settings = trusting_the_same_keys_globally(issuer);
        let host = host(&[(JWKS, jwks(&[ec_jwk("k")]))]);
        let token = svid(
            (Algorithm::ES256, Signer::Ec),
            "k",
            json!({"iss": GLOBAL_ISSUER, "sub": subject}),
        );

        let verified = verify(&host, &token, &settings, AT).await;

        assert_eq!(verified.map(|_| ()), Ok(()));
    }

    #[rstest]
    #[case::spiffe_id(
        WORKLOAD,
        Err(AssertionRejection::Invalid(TokenError::SpiffeIssuerNotMatched))
    )]
    #[case::ordinary_subject("research-bot", Ok(()))]
    #[tokio::test]
    async fn an_assertion_from_the_global_issuer_cannot_name_a_spiffe_id_once_a_spiffe_issuer_is_set(
        #[case] subject: &str,
        #[case] expected: Result<(), AssertionRejection>,
    ) {
        let settings = trusting_the_same_keys_globally(spiffe_issuer());
        let host = host(&[(JWKS, jwks(&[ec_jwk("k")]))]);
        let token = svid(
            (Algorithm::ES256, Signer::Ec),
            "k",
            json!({"iss": GLOBAL_ISSUER, "sub": subject, "aud": "https://gw.example", "jti": "j1"}),
        );

        let verified = verify_assertion(&host, &token, &expected_assertion(), &settings, AT).await;

        assert_eq!(
            verified.map(|_| ()),
            expected.map_err(|rejection| VerifyDenial::Assertion(rejection).into())
        );
    }
}
