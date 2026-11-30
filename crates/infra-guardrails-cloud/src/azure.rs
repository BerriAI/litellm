//! What the Azure AI Content Safety text operations share: the endpoint of the instance's own
//! resource, the `api-version` the driver declares and the two documented ways to authenticate
//! (the `Ocp-Apim-Subscription-Key` header or an OAuth2 bearer token). The instance's own
//! secrets are the only credentials ever used.

use http::header::{HeaderName, HeaderValue};
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_infra_guardrails_core::vendor_http::{endpoint, secret_header_value};
use litellm_ports::egress::Egress;
use litellm_ports::guardrail::ResolvedGuardrail;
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
