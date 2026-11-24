//! AWS Secrets Manager `CreateSecret` and `PutSecretValue` over REST (SigV4, `awsJson1.1`).

use std::time::SystemTime;

use http::StatusCode;
use litellm_infra_cloud_auth::aws::AwsAuth;
use litellm_ports::secrets::SecretWriteError;
use litellm_util::secret::SecretValue;
use url::Url;

use super::{transport_failure, write_status};
use crate::backends::aws_sm::BACKEND;
use crate::backends::{AwsOp, Transport, aws_common_error, aws_error_kind, aws_json_request};

const CREATE: AwsOp = AwsOp {
    backend: BACKEND,
    service: "secretsmanager",
    target: "secretsmanager.CreateSecret",
};
const PUT: AwsOp = AwsOp {
    backend: BACKEND,
    service: "secretsmanager",
    target: "secretsmanager.PutSecretValue",
};

enum Outcome {
    Done,
    Exists,
}

/// Creates the secret `name` holding `value`, or adds `value` as its new version when it exists.
pub async fn write(
    t: &Transport,
    auth: &AwsAuth,
    endpoint: &Url,
    region: &str,
    name: &str,
    value: &SecretValue,
) -> Result<(), SecretWriteError> {
    let create = serde_json::json!({ "Name": name, "SecretString": value.expose() });
    match send(t, &CREATE, auth, endpoint, region, &create).await? {
        Outcome::Done => Ok(()),
        Outcome::Exists => {
            let put = serde_json::json!({ "SecretId": name, "SecretString": value.expose() });
            match send(t, &PUT, auth, endpoint, region, &put).await? {
                Outcome::Done => Ok(()),
                Outcome::Exists => Err(SecretWriteError::Rejected),
            }
        }
    }
}

async fn send(
    t: &Transport,
    op: &AwsOp,
    auth: &AwsAuth,
    endpoint: &Url,
    region: &str,
    body: &serde_json::Value,
) -> Result<Outcome, SecretWriteError> {
    let req = aws_json_request(op, auth, endpoint, region, body, SystemTime::now())
        .await
        .map_err(transport_failure)?;
    let (status, response) = t.send(BACKEND, req).await.map_err(transport_failure)?;
    if status.is_success() {
        return Ok(Outcome::Done);
    }
    classify(status, &response)
}

fn classify(status: StatusCode, body: &[u8]) -> Result<Outcome, SecretWriteError> {
    let kind = aws_error_kind(body);
    if kind.as_deref().and_then(aws_common_error).is_some() {
        return Err(SecretWriteError::Denied);
    }
    match kind.as_deref() {
        Some("ResourceExistsException") => Ok(Outcome::Exists),
        Some(
            "InvalidRequestException"
            | "InvalidParameterException"
            | "LimitExceededException"
            | "MalformedPolicyDocumentException"
            | "ResourceNotFoundException"
            | "EncryptionFailure",
        ) => Err(SecretWriteError::Rejected),
        _ => Err(write_status(status)
            .err()
            .unwrap_or(SecretWriteError::Unavailable)),
    }
}
