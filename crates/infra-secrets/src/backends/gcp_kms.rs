//! GCP KMS `decrypt` over REST with a bearer token.

use bytes::Bytes;
use http::StatusCode;
use litellm_ports::secrets::SecretError;
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use url::Url;

use super::{
    Transport, bearer, check_segment, check_status, decode_base64, malformed, normalize_ciphertext,
    url_with_segments, utf8_secret, verify_crc32c,
};

pub const BACKEND: &str = "gcp-kms";
const DEFAULT_ENDPOINT: &str = "https://cloudkms.googleapis.com/";

pub fn default_endpoint() -> Result<Url, SecretError> {
    Url::parse(DEFAULT_ENDPOINT).map_err(|_| malformed(BACKEND, "default endpoint"))
}

/// `POST {endpoint}v1/{key_name}:decrypt` with `{"ciphertext": <base64>}`.
pub fn request(
    endpoint: &Url,
    key_name: &str,
    ciphertext_b64: &str,
    token: &SecretValue,
) -> Result<http::Request<Bytes>, SecretError> {
    let mut parts: Vec<&str> = key_name.split('/').collect();
    for segment in &parts {
        check_segment(BACKEND, segment)?;
    }
    let last = parts.pop().map(|name| format!("{name}:decrypt"));
    let last = last.ok_or_else(|| malformed(BACKEND, "empty key name"))?;
    parts.insert(0, "v1");
    parts.push(last.as_str());
    let url = url_with_segments(BACKEND, endpoint, parts)?;
    let body = serde_json::to_vec(&serde_json::json!({
        "ciphertext": normalize_ciphertext(BACKEND, ciphertext_b64)?,
    }))
    .map_err(|_| malformed(BACKEND, "request body"))?;
    http::Request::post(url.as_str())
        .header(http::header::AUTHORIZATION, bearer(BACKEND, token)?)
        .header(http::header::CONTENT_TYPE, "application/json")
        .body(Bytes::from(body))
        .map_err(|_| malformed(BACKEND, "request"))
}

#[derive(Deserialize)]
struct Response {
    plaintext: Option<SecretValue>,
    #[serde(rename = "plaintextCrc32c")]
    plaintext_crc32c: Option<serde_json::Value>,
}

/// `plaintext` base64-decoded; a `plaintextCrc32c` in the response must match.
pub fn decode_response(status: StatusCode, body: &[u8]) -> Result<SecretValue, SecretError> {
    check_status(BACKEND, status)?;
    let response: Response =
        serde_json::from_slice(body).map_err(|_| malformed(BACKEND, "response is not json"))?;
    let plaintext = response
        .plaintext
        .ok_or_else(|| malformed(BACKEND, "response has no plaintext"))?;
    let bytes = decode_base64(BACKEND, "plaintext is not valid base64", plaintext.expose())?;
    if let Some(claimed) = &response.plaintext_crc32c {
        verify_crc32c(BACKEND, &bytes, claimed)?;
    }
    utf8_secret(BACKEND, &bytes)
}

pub async fn read(
    t: &Transport,
    endpoint: &Url,
    token: &SecretValue,
    key_name: &str,
    ciphertext_b64: &str,
) -> Result<SecretValue, SecretError> {
    let req = request(endpoint, key_name, ciphertext_b64, token)?;
    let (status, body) = t.send(BACKEND, req).await?;
    decode_response(status, &body)
}
