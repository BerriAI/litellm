//! AWS Secrets Manager `GetSecretValue` over REST (SigV4, `awsJson1.1`).

use std::time::SystemTime;

use bytes::Bytes;
use http::StatusCode;
use litellm_infra_cloud_auth::aws::AwsAuth;
use litellm_ports::secrets::SecretError;
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use url::Url;

use super::{
    AwsOp, Transport, aws_endpoint, aws_error_kind, aws_failure, aws_json_request, decode_base64,
    malformed, utf8_secret,
};

pub const BACKEND: &str = "aws-sm";
const OP: AwsOp = AwsOp {
    backend: BACKEND,
    service: "secretsmanager",
    target: "secretsmanager.GetSecretValue",
};

pub fn default_endpoint(region: &str) -> Result<Url, SecretError> {
    aws_endpoint(BACKEND, OP.service, region)
}

pub async fn build_request(
    auth: &AwsAuth,
    endpoint: &Url,
    region: &str,
    secret_id: &str,
    version_stage: Option<&str>,
    at: SystemTime,
) -> Result<http::Request<Bytes>, SecretError> {
    let mut body = serde_json::Map::new();
    body.insert("SecretId".to_owned(), secret_id.into());
    if let Some(stage) = version_stage {
        body.insert("VersionStage".to_owned(), stage.into());
    }
    aws_json_request(
        &OP,
        auth,
        endpoint,
        region,
        &serde_json::Value::Object(body),
        at,
    )
    .await
}

#[derive(Deserialize)]
struct Response {
    #[serde(rename = "SecretString")]
    secret_string: Option<SecretValue>,
    #[serde(rename = "SecretBinary")]
    secret_binary: Option<SecretValue>,
}

/// `SecretString` is the value, or the named member of the JSON object it holds; a
/// `SecretBinary` is decoded to UTF-8 first. A non-string member is `Malformed`, an absent
/// member is `NotFound`.
pub fn decode_response(
    status: StatusCode,
    body: &[u8],
    json_key: Option<&str>,
) -> Result<SecretValue, SecretError> {
    if !status.is_success() {
        return Err(match aws_error_kind(body).as_deref() {
            Some("ResourceNotFoundException") => SecretError::NotFound,
            _ => aws_failure(BACKEND, status, body),
        });
    }
    let response: Response =
        serde_json::from_slice(body).map_err(|_| malformed(BACKEND, "response is not json"))?;
    let secret = match (response.secret_string, response.secret_binary) {
        (Some(text), _) => text,
        (None, Some(binary)) => {
            let bytes =
                decode_base64(BACKEND, "SecretBinary is not valid base64", binary.expose())?;
            utf8_secret(BACKEND, &bytes)?
        }
        (None, None) => return Err(malformed(BACKEND, "response has no secret value")),
    };
    match json_key {
        None => Ok(secret),
        Some(key) => json_member(secret.expose(), key),
    }
}

fn json_member(text: &str, key: &str) -> Result<SecretValue, SecretError> {
    let parsed: serde_json::Value = serde_json::from_str(text)
        .map_err(|_| malformed(BACKEND, "secret is not a json object"))?;
    let serde_json::Value::Object(mut object) = parsed else {
        return Err(malformed(BACKEND, "secret is not a json object"));
    };
    match object.remove(key) {
        None => Err(SecretError::NotFound),
        Some(serde_json::Value::String(value)) => Ok(SecretValue::new(value)),
        Some(_) => Err(malformed(BACKEND, "json member is not a string")),
    }
}

pub async fn read(
    t: &Transport,
    auth: &AwsAuth,
    endpoint: &Url,
    region: &str,
    secret_id: &str,
    json_key: Option<&str>,
    version_stage: Option<&str>,
) -> Result<SecretValue, SecretError> {
    let req = build_request(
        auth,
        endpoint,
        region,
        secret_id,
        version_stage,
        SystemTime::now(),
    )
    .await?;
    let (status, body) = t.send(BACKEND, req).await?;
    decode_response(status, &body, json_key)
}
