//! What the Google drivers share: the two credentials an instance may carry (a ready access
//! token, or the JSON key of a service account the gateway mints tokens from) and the ids that
//! become path segments. The instance's own secrets are the only credentials ever used, never
//! application default credentials or the metadata server.

use std::num::NonZeroU64;

use http::header::{AUTHORIZATION, HeaderName, HeaderValue};
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::usage::GuardrailUnitName;
use litellm_infra_cloud_auth::CloudIdentities;
use litellm_infra_guardrails_core::config::invalid;
use litellm_ports::guardrail::{Metering, ResolvedGuardrail, UnitBasis, UnitRule};
use litellm_ports::integration::ConfigError;

use litellm_infra_guardrails_core::native::{bearer_header, exactly_one, secret};

const BEARER_TOKEN: &str = "bearer_token";
const SERVICE_ACCOUNT_JSON: &str = "service_account_json";
/// Both APIs list this scope next to a narrower one in their references.
const SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";
const CATALOG_PROVIDER: &str = "google";

/// The metering of a Google API billed per `unit` of at most `per_unit` characters (ruling 120),
/// priced by the catalog entry `google`/`model` or the instance's `price_override`.
pub(crate) fn chars_metering(model: &str, unit: &str, per_unit: u64) -> Metering {
    Metering {
        provider: CATALOG_PROVIDER.to_owned(),
        model: model.to_owned(),
        units: vec![UnitRule {
            unit: GuardrailUnitName::new(unit),
            basis: UnitBasis::Chars {
                per_unit: NonZeroU64::new(per_unit).unwrap_or(NonZeroU64::MIN),
            },
        }],
        in_spend: true,
        free_on_failure: false,
        unit_prices: Default::default(),
    }
}

/// The units of `per_unit` characters a call of `chars` characters is billed, at least one.
pub(crate) fn units_of(chars: usize, per_unit: u64) -> u64 {
    u64::try_from(chars)
        .unwrap_or(u64::MAX)
        .div_ceil(per_unit.max(1))
        .max(1)
}

/// Exactly one of `bearer_token` and `service_account_json` must be set.
pub(crate) fn check_credential(cfg: &ResolvedGuardrail) -> Result<(), ConfigError> {
    exactly_one(cfg, BEARER_TOKEN, SERVICE_ACCOUNT_JSON)
}

/// Refuses a service account key the token chain cannot be built from, so a broken key is
/// found when the instance is saved and not on the first request.
pub(crate) fn check_account(
    cfg: &ResolvedGuardrail,
    identities: &CloudIdentities,
) -> Result<(), ConfigError> {
    match secret(cfg, SERVICE_ACCOUNT_JSON) {
        Some(json) => identities
            .gcp_service_account(json, &[SCOPE])
            .map(|_| ())
            .map_err(|_| invalid(&format!("secrets.{SERVICE_ACCOUNT_JSON}"))),
        None => Ok(()),
    }
}

pub(crate) async fn authorization(
    cfg: &ResolvedGuardrail,
    identities: &CloudIdentities,
) -> Result<(HeaderName, HeaderValue), DriverFailure> {
    if let Some(token) = secret(cfg, BEARER_TOKEN) {
        return Ok((AUTHORIZATION, bearer_header(token)?));
    }
    let json = secret(cfg, SERVICE_ACCOUNT_JSON).ok_or(DriverFailure::Error)?;
    let token = identities
        .gcp_service_account(json, &[SCOPE])
        .map_err(|_| DriverFailure::Error)?
        .token()
        .await
        .map_err(|_| DriverFailure::Error)?;
    Ok((AUTHORIZATION, bearer_header(&token)?))
}

/// A project, location or template id as a single path segment: only the characters the
/// vendor's ids are made of, so an id can never add a segment or a query to the path. The
/// exact character sets and length limits are unverified, this is the gateway's own bound.
pub(crate) fn segment(name: &str, value: &str, upper: bool, max: usize) -> Result<(), ConfigError> {
    let ok = !value.is_empty()
        && value.len() <= max
        && value.bytes().all(|b| {
            b.is_ascii_lowercase()
                || b.is_ascii_digit()
                || b == b'-'
                || (upper && (b.is_ascii_uppercase() || b == b'_'))
        });
    if ok { Ok(()) } else { Err(invalid(name)) }
}
