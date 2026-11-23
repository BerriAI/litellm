//! What the Azure AI Content Safety text operations share: the endpoint of the instance's own
//! resource, the `api-version` the driver declares and the two documented ways to authenticate
//! (the `Ocp-Apim-Subscription-Key` header or an OAuth2 bearer token). The instance's own
//! secrets are the only credentials ever used.

use bytes::Bytes;
use http::Method;
use http::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_infra_guardrails_core::config::invalid;
use litellm_infra_guardrails_core::vendor_http::{
    MAX_RESPONSE_BYTES, classify_status, endpoint, secret_header_value,
};
use litellm_ports::egress::{Egress, EgressError};
use litellm_ports::guardrail::ResolvedGuardrail;
use litellm_ports::integration::ConfigError;
use litellm_util::secret::SecretValue;
use serde_json::Value;
use url::Url;

pub const API_VERSION: &str = "2024-09-01";
/// Characters sent in one call when the reference states no limit. This is the gateway's own
/// bound, unverified as a vendor fact.
pub(crate) const DEFAULT_CHUNK_CHARS: usize = 10_000;
const KEY_HEADER: &str = "ocp-apim-subscription-key";
const API_KEY: &str = "api_key";
const BEARER_TOKEN: &str = "bearer_token";

pub(crate) fn base_url(raw: &str) -> Result<Url, ConfigError> {
    let base = Url::parse(raw).map_err(|_| invalid("api_base"))?;
    if !matches!(base.scheme(), "http" | "https") || base.host_str().is_none() {
        return Err(invalid("api_base"));
    }
    Ok(base)
}

fn secret<'a>(cfg: &'a ResolvedGuardrail, name: &str) -> Option<&'a SecretValue> {
    cfg.secrets.get(name).filter(|s| !s.expose().is_empty())
}

/// Exactly one of `api_key` and `bearer_token` must be set, so which credential goes out is
/// never a guess.
pub(crate) fn check_credential(cfg: &ResolvedGuardrail) -> Result<(), ConfigError> {
    match (secret(cfg, API_KEY), secret(cfg, BEARER_TOKEN)) {
        (Some(_), None) | (None, Some(_)) => Ok(()),
        (None, None) => Err(invalid("secrets.api_key")),
        (Some(_), Some(_)) => Err(invalid("secrets.bearer_token")),
    }
}

fn credential_header(cfg: &ResolvedGuardrail) -> Result<(HeaderName, HeaderValue), DriverFailure> {
    if let Some(key) = secret(cfg, API_KEY) {
        return Ok((
            HeaderName::from_static(KEY_HEADER),
            secret_header_value(key)?,
        ));
    }
    let token = secret(cfg, BEARER_TOKEN).ok_or(DriverFailure::Error)?;
    let mut value = HeaderValue::from_str(&format!("Bearer {}", token.expose()))
        .map_err(|_| DriverFailure::Error)?;
    value.set_sensitive(true);
    Ok((AUTHORIZATION, value))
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
    let payload = serde_json::to_vec(body).map_err(|_| DriverFailure::Error)?;
    let mut request = http::Request::builder()
        .method(Method::POST)
        .uri(url.as_str())
        .header(CONTENT_TYPE, "application/json")
        .body(Bytes::from(payload))
        .map_err(|_| DriverFailure::Error)?;
    let (name, value) = credential_header(cfg)?;
    let headers: &mut HeaderMap = request.headers_mut();
    headers.insert(name, value);
    let response = egress
        .send(request)
        .await
        .map_err(EgressError::driver_failure)?;
    if let Some(failure) = classify_status(response.status) {
        return Err(failure);
    }
    if response.body.len() > MAX_RESPONSE_BYTES {
        return Err(DriverFailure::Error);
    }
    serde_json::from_slice(&response.body).map_err(|_| DriverFailure::Error)
}
