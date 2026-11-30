//! GCP Secret Manager `secrets.create` and `secrets.addVersion` over REST with a bearer token.

use base64::Engine;
use bytes::Bytes;
use http::StatusCode;
use litellm_ports::secrets::SecretWriteError;
use litellm_util::secret::SecretValue;
use url::Url;

use super::{transport_failure, write_status};
use crate::backends::gcp_sm::BACKEND;
use crate::backends::{Transport, bearer, check_segment, malformed, url_with_segments};

/// Creates the secret `secret` when it does not exist, then adds `value` as a version of it. The
/// version carries its CRC-32C so the service checks what it stored.
pub async fn write(
    t: &Transport,
    endpoint: &Url,
    token: &SecretValue,
    project: &str,
    secret: &str,
    value: &SecretValue,
) -> Result<(), SecretWriteError> {
    for segment in [project, secret] {
        check_segment(BACKEND, segment).map_err(transport_failure)?;
    }
    let mut create = url_with_segments(BACKEND, endpoint, ["v1", "projects", project, "secrets"])
        .map_err(transport_failure)?;
    create.query_pairs_mut().append_pair("secretId", secret);
    let create_body = serde_json::json!({ "replication": { "automatic": {} } });
    let status = post(t, &create, token, &create_body).await?;
    if status != StatusCode::CONFLICT {
        write_status(status)?;
    }
    let add_version = format!("{secret}:addVersion");
    let url = url_with_segments(
        BACKEND,
        endpoint,
        ["v1", "projects", project, "secrets", add_version.as_str()],
    )
    .map_err(transport_failure)?;
    let data = value.expose().as_bytes();
    let body = serde_json::json!({
        "payload": {
            "data": base64::engine::general_purpose::STANDARD.encode(data),
            "dataCrc32c": crc32c::crc32c(data).to_string(),
        }
    });
    write_status(post(t, &url, token, &body).await?)
}

async fn post(
    t: &Transport,
    url: &Url,
    token: &SecretValue,
    body: &serde_json::Value,
) -> Result<StatusCode, SecretWriteError> {
    let body = serde_json::to_vec(body).map_err(|_| SecretWriteError::InvalidTarget)?;
    let req = http::Request::post(url.as_str())
        .header(
            http::header::AUTHORIZATION,
            bearer(BACKEND, token).map_err(transport_failure)?,
        )
        .header("content-type", "application/json")
        .body(Bytes::from(body))
        .map_err(|_| transport_failure(malformed(BACKEND, "request")))?;
    let (status, _) = t.send(BACKEND, req).await.map_err(transport_failure)?;
    Ok(status)
}
