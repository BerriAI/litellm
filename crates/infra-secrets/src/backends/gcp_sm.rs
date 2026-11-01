//! GCP Secret Manager `versions.access` over REST with a bearer token.

use bytes::Bytes;
use http::StatusCode;
use litellm_ports::secrets::SecretError;
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use url::Url;

use super::{
    Transport, bearer, check_segment, check_status, decode_base64, malformed, url_with_segments,
    utf8_secret, verify_crc32c,
};

pub const BACKEND: &str = "gcp-sm";
const DEFAULT_ENDPOINT: &str = "https://secretmanager.googleapis.com/";
/// A reference without a version reads the latest one.
const LATEST: &str = "latest";

pub fn default_endpoint() -> Result<Url, SecretError> {
    Url::parse(DEFAULT_ENDPOINT).map_err(|_| malformed(BACKEND, "default endpoint"))
}

pub fn request(
    endpoint: &Url,
    project: &str,
    secret: &str,
    version: Option<&str>,
    token: &SecretValue,
) -> Result<http::Request<Bytes>, SecretError> {
    let version = version.unwrap_or(LATEST);
    for segment in [project, secret, version] {
        check_segment(BACKEND, segment)?;
    }
    let last = format!("{version}:access");
    let url = url_with_segments(
        BACKEND,
        endpoint,
        [
            "v1",
            "projects",
            project,
            "secrets",
            secret,
            "versions",
            last.as_str(),
        ],
    )?;
    http::Request::get(url.as_str())
        .header(http::header::AUTHORIZATION, bearer(BACKEND, token)?)
        .body(Bytes::new())
        .map_err(|_| malformed(BACKEND, "request"))
}

#[derive(Deserialize)]
struct Response {
    payload: Option<Payload>,
}

#[derive(Deserialize)]
struct Payload {
    data: Option<SecretValue>,
    #[serde(rename = "dataCrc32c")]
    data_crc32c: Option<serde_json::Value>,
}

/// `payload.data` base64-decoded; when `payload.dataCrc32c` is present it must match.
pub fn decode_access_response(body: &[u8]) -> Result<SecretValue, SecretError> {
    let response: Response =
        serde_json::from_slice(body).map_err(|_| malformed(BACKEND, "response is not json"))?;
    let payload = response
        .payload
        .ok_or_else(|| malformed(BACKEND, "response has no payload"))?;
    let data = payload
        .data
        .ok_or_else(|| malformed(BACKEND, "payload has no data"))?;
    let bytes = decode_base64(BACKEND, "payload data is not valid base64", data.expose())?;
    if let Some(claimed) = &payload.data_crc32c {
        verify_crc32c(BACKEND, &bytes, claimed)?;
    }
    utf8_secret(BACKEND, &bytes)
}

pub fn decode_response(status: StatusCode, body: &[u8]) -> Result<SecretValue, SecretError> {
    check_status(BACKEND, status)?;
    decode_access_response(body)
}

pub async fn read(
    t: &Transport,
    endpoint: &Url,
    token: &SecretValue,
    project: &str,
    secret: &str,
    version: Option<&str>,
) -> Result<SecretValue, SecretError> {
    let req = request(endpoint, project, secret, version, token)?;
    let (status, body) = t.send(BACKEND, req).await?;
    decode_response(status, &body)
}
