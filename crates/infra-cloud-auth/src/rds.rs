//! RDS IAM database authentication tokens.

use std::fmt::Write;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use litellm_util::secret::SecretValue;

use crate::CloudAuthError;
use crate::aws::{AwsAuth, is_valid_region};

const TOKEN_VALIDITY: Duration = Duration::from_secs(900);
const SERVICE: &str = "rds-db";

/// Percent-encodes everything but RFC 3986 unreserved characters.
fn percent_encode(value: &str) -> Result<String, CloudAuthError> {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(byte));
        } else {
            write!(out, "%{byte:02X}")
                .map_err(|_| CloudAuthError::Sign("user could not be encoded".to_owned()))?;
        }
    }
    Ok(out)
}

/// A SigV4 presigned `rds-db` connect URL without the scheme, valid for 900 seconds; it is
/// used as the database password.
pub async fn generate_auth_token(
    auth: &AwsAuth,
    host: &str,
    port: u16,
    user: &str,
    region: &str,
    at: SystemTime,
) -> Result<SecretValue, CloudAuthError> {
    let valid_host = !host.is_empty()
        && host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.'));
    if !valid_host || user.is_empty() {
        return Err(CloudAuthError::Sign(
            "rds host or user is empty or malformed".to_owned(),
        ));
    }
    let uri = format!(
        "https://{host}:{port}/?Action=connect&DBUser={}",
        percent_encode(user)?
    );
    let mut req = http::Request::get(uri)
        .body(bytes::Bytes::new())
        .map_err(|_| CloudAuthError::Sign("rds url is malformed".to_owned()))?;
    auth.sign_with(&mut req, SERVICE, region, at, Some(TOKEN_VALIDITY))
        .await?;
    let signed = req.uri().to_string();
    let token = signed
        .strip_prefix("https://")
        .ok_or_else(|| CloudAuthError::Sign("signed rds url lost its scheme".to_owned()))?;
    Ok(SecretValue::new(token))
}

/// The RDS IAM tokens of one AWS identity in one region (design §8.13,
/// [用户裁定 2026-12-06：ruling 92]): the pools' password for an endpoint, with the instant it stops
/// opening connections.
pub struct RdsTokenIssuer {
    auth: Arc<AwsAuth>,
    region: String,
}

impl RdsTokenIssuer {
    /// `region` must be a valid AWS region name; no credential is fetched until the first token.
    pub fn new(auth: Arc<AwsAuth>, region: &str) -> Result<RdsTokenIssuer, CloudAuthError> {
        if !is_valid_region(region) {
            return Err(CloudAuthError::Credentials(
                "rds region must match ^[a-z0-9-]{1,32}$".to_owned(),
            ));
        }
        Ok(RdsTokenIssuer {
            auth,
            region: region.to_owned(),
        })
    }

    /// A token for `user` at `host:port`, signed now and valid for 900 seconds.
    pub async fn issue(
        &self,
        host: &str,
        port: u16,
        user: &str,
    ) -> Result<(SecretValue, SystemTime), CloudAuthError> {
        let at = SystemTime::now();
        let token = generate_auth_token(&self.auth, host, port, user, &self.region, at).await?;
        let expires_at = at
            .checked_add(TOKEN_VALIDITY)
            .ok_or_else(|| CloudAuthError::Sign("token expiry is out of range".to_owned()))?;
        Ok((token, expires_at))
    }
}
