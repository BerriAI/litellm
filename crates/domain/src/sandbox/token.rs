//! Claims of the short-lived request token the gateway signs for every runner call, and the
//! digest that names an instance key inside it (design §8.10.13).

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::spec::InstanceKey;
use crate::ids::{McpServerId, OrgId};

pub const AUDIENCE: &str = "sandbox-runner";
pub const MAX_LIFETIME_SECS: i64 = 60;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestClaims {
    pub org: OrgId,
    pub server_id: McpServerId,
    pub spec_version: u32,
    pub instance_key: String,
    pub purpose: String,
    pub jti: String,
    pub issued_at: i64,
    pub expires_at: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("request token claims are invalid: {0}")]
pub struct ClaimsInvalid(pub &'static str);

/// Hex SHA-256 over the whole instance key, length prefixed, so a claim pins one exact key.
pub fn instance_key_digest(key: &InstanceKey) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"litellm-sandbox-instance-key-v1|");
    hasher.update(key.server.to_string().as_bytes());
    hasher.update(key.spec_version.to_be_bytes());
    hasher.update((key.isolation_key.len() as u64).to_be_bytes());
    hasher.update(key.isolation_key.as_bytes());
    hasher.update(key.env_fingerprint);
    hex::encode(hasher.finalize())
}

impl RequestClaims {
    pub fn to_map(&self) -> Map<String, Value> {
        let mut map = Map::new();
        map.insert("aud".into(), AUDIENCE.into());
        map.insert("org".into(), self.org.to_string().into());
        map.insert("server_id".into(), self.server_id.to_string().into());
        map.insert("spec_version".into(), self.spec_version.into());
        map.insert("instance_key".into(), self.instance_key.clone().into());
        map.insert("purpose".into(), self.purpose.clone().into());
        map.insert("jti".into(), self.jti.clone().into());
        map.insert("iat".into(), self.issued_at.into());
        map.insert("exp".into(), self.expires_at.into());
        map
    }

    pub fn from_map(map: &Map<String, Value>) -> Result<RequestClaims, ClaimsInvalid> {
        let text = |name: &'static str| {
            map.get(name)
                .and_then(Value::as_str)
                .ok_or(ClaimsInvalid(name))
        };
        let number = |name: &'static str| {
            map.get(name)
                .and_then(Value::as_i64)
                .ok_or(ClaimsInvalid(name))
        };
        if text("aud")? != AUDIENCE {
            return Err(ClaimsInvalid("aud"));
        }
        let jti = text("jti")?;
        if jti.is_empty() || jti.len() > 128 {
            return Err(ClaimsInvalid("jti"));
        }
        Ok(RequestClaims {
            org: text("org")?.parse().map_err(|_| ClaimsInvalid("org"))?,
            server_id: text("server_id")?
                .parse()
                .map_err(|_| ClaimsInvalid("server_id"))?,
            spec_version: u32::try_from(number("spec_version")?)
                .map_err(|_| ClaimsInvalid("spec_version"))?,
            instance_key: text("instance_key")?.to_owned(),
            purpose: text("purpose")?.to_owned(),
            jti: jti.to_owned(),
            issued_at: number("iat")?,
            expires_at: number("exp")?,
        })
    }
}
