//! Instance identity: the key under which the runner ensures one process.

use hmac::{Hmac, Mac};
use litellm_util::secret::SecretValue;
use sha2::Sha256;

use crate::ids::{McpServerId, UserId};
use crate::mcp::stdio::Isolation;

const FINGERPRINT_CONTEXT: &[u8] = b"litellm-sandbox-env-v1|";

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InstanceKey {
    pub server: McpServerId,
    pub spec_version: u32,
    pub isolation_key: String,
    pub env_fingerprint: [u8; 32],
}

/// HMAC over the resolved environment (sorted by name, length-prefixed), never the plaintext. Any
/// changed name or value yields a different fingerprint, so changed secrets start a new instance.
pub fn env_fingerprint(resolved_env: &[(String, SecretValue)], key: &[u8; 32]) -> [u8; 32] {
    let mut block = [0u8; 64];
    for (dst, src) in block.iter_mut().zip(key) {
        *dst = *src;
    }
    let mut mac = <Hmac<Sha256> as Mac>::new(&block.into());
    mac.update(FINGERPRINT_CONTEXT);
    let mut sorted: Vec<&(String, SecretValue)> = resolved_env.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    mac.update(&(sorted.len() as u64).to_be_bytes());
    for (name, value) in sorted {
        mac.update(&(name.len() as u64).to_be_bytes());
        mac.update(name.as_bytes());
        mac.update(&(value.expose().len() as u64).to_be_bytes());
        mac.update(value.expose().as_bytes());
    }
    mac.finalize().into_bytes().into()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum IsolationError {
    #[error("per_user isolation needs a user")]
    MissingUser,
    #[error("per_session isolation needs a valid session id")]
    MissingSession,
}

pub fn isolation_key(
    isolation: Isolation,
    user: Option<UserId>,
    session: Option<&str>,
) -> Result<String, IsolationError> {
    match isolation {
        Isolation::Shared => Ok("shared".to_owned()),
        Isolation::PerUser => user
            .map(|u| format!("user:{u}"))
            .ok_or(IsolationError::MissingUser),
        Isolation::PerSession => session
            .and_then(crate::mcp::session::SessionId::new)
            .map(|s| format!("session:{}", s.as_str()))
            .ok_or(IsolationError::MissingSession),
    }
}
