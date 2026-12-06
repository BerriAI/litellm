//! What the Azure AI Content Safety text operations share: the endpoint of the instance's own
//! resource, the `api-version` the driver declares and the two documented ways to authenticate
//! (the `Ocp-Apim-Subscription-Key` header or an OAuth2 bearer token). The instance's own
//! secrets are the only credentials ever used.

use std::collections::BTreeMap;
use std::num::NonZeroU64;

use http::header::{HeaderName, HeaderValue};
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::money::UnitPrice;
use litellm_domain::usage::GuardrailUnitName;
use litellm_infra_guardrails_core::vendor_http::{endpoint, secret_header_value};
use litellm_ports::egress::Egress;
use litellm_ports::guardrail::{Metering, ResolvedGuardrail, UnitBasis, UnitRule};
use litellm_ports::integration::ConfigError;
use serde_json::Value;
use url::Url;

use litellm_infra_guardrails_core::native::{
    bearer_header, exactly_one, json_answer, secret, send_json,
};

pub const API_VERSION: &str = "2024-09-01";
/// Characters sent in one call when the reference states no limit. This is the gateway's own
/// bound, unverified as a vendor fact.
pub(crate) const DEFAULT_CHUNK_CHARS: usize = 10_000;
const KEY_HEADER: &str = "ocp-apim-subscription-key";
const API_KEY: &str = "api_key";
const BEARER_TOKEN: &str = "bearer_token";

/// Characters in one text record, the unit both text operations are billed in (unverified as a
/// vendor fact, design §8.20.10).
pub(crate) const CHARS_PER_TEXT_RECORD: u64 = 1000;
pub(crate) const TEXT_RECORD_UNIT: &str = "text_records";
pub(crate) const CATALOG_PROVIDER: &str = "azure";

/// The text records one call of `chars` characters is billed, at least one.
pub(crate) fn text_records(chars: usize) -> u64 {
    u64::try_from(chars)
        .unwrap_or(u64::MAX)
        .div_ceil(CHARS_PER_TEXT_RECORD)
        .max(1)
}

/// The metering of a text operation: text records of [`CHARS_PER_TEXT_RECORD`] characters,
/// priced by the catalog entry `azure`/`model` and the given unit prices over it.
pub(crate) fn text_record_metering(
    model: &str,
    in_spend: bool,
    unit_prices: BTreeMap<GuardrailUnitName, UnitPrice>,
) -> Metering {
    Metering {
        provider: CATALOG_PROVIDER.to_owned(),
        model: model.to_owned(),
        units: vec![UnitRule {
            unit: GuardrailUnitName::new(TEXT_RECORD_UNIT),
            basis: UnitBasis::Chars {
                per_unit: NonZeroU64::new(CHARS_PER_TEXT_RECORD).unwrap_or(NonZeroU64::MIN),
            },
        }],
        in_spend,
        free_on_failure: false,
        unit_prices,
    }
}

/// Exactly one of `api_key` and `bearer_token` must be set, so which credential goes out is
/// never a guess.
pub(crate) fn check_credential(cfg: &ResolvedGuardrail) -> Result<(), ConfigError> {
    exactly_one(cfg, API_KEY, BEARER_TOKEN)
}

fn credential_header(cfg: &ResolvedGuardrail) -> Result<(HeaderName, HeaderValue), DriverFailure> {
    if let Some(key) = secret(cfg, API_KEY) {
        return Ok((
            HeaderName::from_static(KEY_HEADER),
            secret_header_value(key)?,
        ));
    }
    let token = secret(cfg, BEARER_TOKEN).ok_or(DriverFailure::Error)?;
    Ok((http::header::AUTHORIZATION, bearer_header(token)?))
}

/// POSTs `body` to `{base}/contentsafety/{operation}?api-version=...` and returns the JSON
/// answer. A non-2xx status, an oversized body and a body that is not JSON are failures.
pub(crate) async fn post(
    cfg: &ResolvedGuardrail,
    egress: &dyn Egress,
    base: &Url,
    operation: &str,
    body: &Value,
) -> Result<Value, DriverFailure> {
    let mut url = endpoint(base, &format!("/contentsafety/{operation}"))?;
    url.query_pairs_mut()
        .append_pair("api-version", API_VERSION);
    let response = send_json(egress, &url, vec![credential_header(cfg)?], body).await?;
    json_answer(&response)
}
