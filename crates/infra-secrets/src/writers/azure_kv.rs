//! Azure Key Vault `Set Secret` over REST with a bearer token.

use bytes::Bytes;
use litellm_ports::secrets::SecretWriteError;
use litellm_util::secret::SecretValue;
use url::Url;

use super::{transport_failure, write_status};
use crate::backends::azure_kv::BACKEND;
use crate::backends::{Transport, bearer, malformed, url_with_segments};

const API_VERSION: &str = "7.4";

/// `PUT {base}secrets/{name}?api-version=7.4`: a new version of the secret `name`. Names are
/// letters, digits and hyphens.
pub async fn write(
    t: &Transport,
    base: &Url,
    token: &SecretValue,
    name: &str,
    value: &SecretValue,
) -> Result<(), SecretWriteError> {
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
        return Err(SecretWriteError::InvalidTarget);
    }
    let mut url = url_with_segments(BACKEND, base, ["secrets", name]).map_err(transport_failure)?;
    url.query_pairs_mut()
        .append_pair("api-version", API_VERSION);
    let body = serde_json::to_vec(&serde_json::json!({ "value": value.expose() }))
        .map_err(|_| SecretWriteError::InvalidTarget)?;
    let req = http::Request::put(url.as_str())
        .header(
            http::header::AUTHORIZATION,
            bearer(BACKEND, token).map_err(transport_failure)?,
        )
        .header("content-type", "application/json")
        .body(Bytes::from(body))
        .map_err(|_| transport_failure(malformed(BACKEND, "request")))?;
    let (status, _) = t.send(BACKEND, req).await.map_err(transport_failure)?;
    write_status(status)
}
