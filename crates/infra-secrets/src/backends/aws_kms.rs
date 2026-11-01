//! AWS KMS `Decrypt` over REST (SigV4, `awsJson1.1`).

use std::time::SystemTime;

use http::StatusCode;
use litellm_infra_cloud_auth::aws::AwsAuth;
use litellm_ports::secrets::SecretError;
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use url::Url;

use super::{
    AwsOp, Transport, aws_endpoint, aws_error_kind, aws_failure, aws_json_request, decode_base64,
    malformed, normalize_ciphertext, utf8_secret,
};

pub const BACKEND: &str = "aws-kms";
const OP: AwsOp = AwsOp {
    backend: BACKEND,
    service: "kms",
    target: "TrentService.Decrypt",
};

pub fn default_endpoint(region: &str) -> Result<Url, SecretError> {
    aws_endpoint(BACKEND, OP.service, region)
}

#[derive(Deserialize)]
struct Response {
    #[serde(rename = "Plaintext")]
    plaintext: Option<SecretValue>,
}

pub fn decode_response(status: StatusCode, body: &[u8]) -> Result<SecretValue, SecretError> {
    if !status.is_success() {
        return Err(match aws_error_kind(body).as_deref() {
            Some("NotFoundException") => SecretError::NotFound,
            Some("InvalidCiphertextException" | "IncorrectKeyException") => {
                malformed(BACKEND, "ciphertext was rejected")
            }
            _ => aws_failure(BACKEND, status, body),
        });
    }
    let response: Response =
        serde_json::from_slice(body).map_err(|_| malformed(BACKEND, "response is not json"))?;
    let plaintext = response
        .plaintext
        .ok_or_else(|| malformed(BACKEND, "response has no plaintext"))?;
    let bytes = decode_base64(BACKEND, "Plaintext is not valid base64", plaintext.expose())?;
    utf8_secret(BACKEND, &bytes)
}

pub async fn read(
    t: &Transport,
    auth: &AwsAuth,
    endpoint: &Url,
    region: &str,
    ciphertext_b64: &str,
) -> Result<SecretValue, SecretError> {
    let blob = normalize_ciphertext(BACKEND, ciphertext_b64)?;
    let req = aws_json_request(
        &OP,
        auth,
        endpoint,
        region,
        &serde_json::json!({ "CiphertextBlob": blob }),
        SystemTime::now(),
    )
    .await?;
    let (status, body) = t.send(BACKEND, req).await?;
    decode_response(status, &body)
}
