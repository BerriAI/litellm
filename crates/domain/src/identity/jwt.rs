//! API JWT header and time rules (§8.21.8, D16); signature verification lives in infra.

/// Asymmetric algorithms only: `none` and HS* never pass, which rules out key-type confusion.
pub const ALLOWED_ALGS: &[&str] = &[
    "RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "EdDSA",
];

pub const CLOCK_SKEW_S: u32 = 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum JwtRejection {
    #[error("token is not a well-formed compact JWS")]
    Malformed,
    #[error("token algorithm is not allowed")]
    AlgNotAllowed,
    #[error("token header has no kid")]
    MissingKid,
    #[error("token lacks a required iat or exp claim")]
    MissingClaim,
    #[error("token is expired")]
    Expired,
    #[error("token is not valid yet")]
    NotYetValid,
    #[error("token lifetime exceeds the provider maximum")]
    LifetimeTooLong,
    #[error("token expires at or before it was issued")]
    NonPositiveLifetime,
    #[error("token issuer does not match")]
    IssuerMismatch,
    #[error("token audience does not match")]
    AudienceMismatch,
    #[error("token tenant does not match")]
    TenantMismatch,
    #[error("token kid is unknown")]
    UnknownKid,
    #[error("token signature is invalid")]
    BadSignature,
    #[error("token keys are unavailable")]
    JwksUnavailable,
}

/// Checked on the unverified header, before any key is chosen.
pub fn header_acceptable(alg: &str, kid: Option<&str>) -> Result<(), JwtRejection> {
    if !ALLOWED_ALGS.contains(&alg) {
        return Err(JwtRejection::AlgNotAllowed);
    }
    if kid.is_none_or(str::is_empty) {
        return Err(JwtRejection::MissingKid);
    }
    Ok(())
}

/// NumericDate claims in Unix seconds, each allowed `skew_s` of clock difference: `iat` and `exp`
/// are required; valid while `now < exp + skew`, from `max(nbf, iat) - skew` on, and only if
/// `0 < exp - iat ≤ max_lifetime_s`.
pub fn claims_acceptable(
    iat: Option<i64>,
    exp: Option<i64>,
    nbf: Option<i64>,
    now: i64,
    max_lifetime_s: u32,
    skew_s: u32,
) -> Result<(), JwtRejection> {
    let (Some(iat), Some(exp)) = (iat, exp) else {
        return Err(JwtRejection::MissingClaim);
    };
    let (iat, exp, now) = (i128::from(iat), i128::from(exp), i128::from(now));
    let skew = i128::from(skew_s);
    if now >= exp + skew {
        return Err(JwtRejection::Expired);
    }
    let latest_start = nbf.map_or(iat, |nbf| iat.max(i128::from(nbf)));
    if latest_start > now + skew {
        return Err(JwtRejection::NotYetValid);
    }
    let lifetime = exp - iat;
    if lifetime <= 0 {
        return Err(JwtRejection::NonPositiveLifetime);
    }
    if lifetime > i128::from(max_lifetime_s) {
        return Err(JwtRejection::LifetimeTooLong);
    }
    Ok(())
}
