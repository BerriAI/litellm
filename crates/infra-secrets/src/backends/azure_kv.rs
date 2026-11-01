//! Azure Key Vault `Get Secret` over REST with a bearer token.

use std::collections::BTreeMap;

use bytes::Bytes;
use http::StatusCode;
use litellm_ports::secrets::SecretError;
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use url::Url;

use super::{Transport, bearer, check_status, malformed, url_with_segments};

pub const BACKEND: &str = "azure-kv";
const API_VERSION: &str = "7.4";

fn is_name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '-'
}

/// `https://<vault>.vault.azure.net/`; a vault name is 3-24 letters, digits and hyphens, so
/// nothing else can reach the host name.
pub fn vault_endpoint(vault: &str) -> Result<Url, SecretError> {
    if !(3..=24).contains(&vault.len()) || !vault.chars().all(is_name_char) {
        return Err(malformed(BACKEND, "invalid vault name"));
    }
    Url::parse(&format!("https://{vault}.vault.azure.net/"))
        .map_err(|_| malformed(BACKEND, "invalid vault name"))
}

/// Base URL of `vault`: its entry in `overrides`, else the default host. An override never
/// applies to another vault.
pub fn base_url(overrides: &BTreeMap<String, Url>, vault: &str) -> Result<Url, SecretError> {
    match overrides.get(vault) {
        Some(url) => Ok(url.clone()),
        None => vault_endpoint(vault),
    }
}

/// `GET {base}secrets/{name}[/{version}]?api-version=7.4`. Secret names and versions are
/// letters, digits and hyphens.
pub fn request(
    base: &Url,
    name: &str,
    version: Option<&str>,
    token: &SecretValue,
) -> Result<http::Request<Bytes>, SecretError> {
    let segments: Vec<&str> = ["secrets", name].into_iter().chain(version).collect();
    for segment in segments.iter().skip(1) {
        if segment.is_empty() || !segment.chars().all(is_name_char) {
            return Err(malformed(BACKEND, "invalid secret name or version"));
        }
    }
    let mut url = url_with_segments(BACKEND, base, segments)?;
    url.query_pairs_mut()
        .append_pair("api-version", API_VERSION);
    http::Request::get(url.as_str())
        .header(http::header::AUTHORIZATION, bearer(BACKEND, token)?)
        .body(Bytes::new())
        .map_err(|_| malformed(BACKEND, "request"))
}

#[derive(Deserialize)]
struct Response {
    value: Option<String>,
}

pub fn decode_response(status: StatusCode, body: &[u8]) -> Result<SecretValue, SecretError> {
    check_status(BACKEND, status)?;
    let response: Response =
        serde_json::from_slice(body).map_err(|_| malformed(BACKEND, "response is not json"))?;
    response
        .value
        .map(SecretValue::new)
        .ok_or_else(|| malformed(BACKEND, "response has no value"))
}

pub async fn read(
    t: &Transport,
    base: &Url,
    token: &SecretValue,
    name: &str,
    version: Option<&str>,
) -> Result<SecretValue, SecretError> {
    let req = request(base, name, version, token)?;
    let (status, body) = t.send(BACKEND, req).await?;
    decode_response(status, &body)
}
