//! Sealed continuation state for 2026-07-28 stateless interactions (design §8.10.5).

use std::time::Duration;

use jiff::{SignedDuration, Timestamp};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const MAX_STATE_TOKEN: usize = 64 * 1024;
pub const CONTINUATION_TTL: Duration = Duration::from_secs(600);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputResponse {
    pub key: String,
    pub response: Value,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinuationState {
    pub principal: String,
    pub op_digest: [u8; 32],
    pub target_digest: [u8; 32],
    pub upstream_request_state: Option<String>,
    pub collected: Vec<InputResponse>,
    pub expires_at: Timestamp,
    pub nonce: [u8; 16],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Expect<'a> {
    pub principal: &'a str,
    pub op_digest: [u8; 32],
    pub target_digest: [u8; 32],
}

/// Every variant is reported to the client as JSON-RPC `-32602`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ContinuationInvalid {
    #[error("the continuation belongs to another principal")]
    Principal,
    #[error("the continuation belongs to another operation")]
    Operation,
    #[error("the continuation belongs to another target or configuration")]
    Target,
    #[error("the continuation has expired")]
    Expired,
}

impl ContinuationInvalid {
    pub const JSON_RPC_CODE: i32 = -32602;
}

impl ContinuationState {
    /// First issue: the 10 minute lifetime starts here.
    pub fn first_issue(
        principal: String,
        op_digest: [u8; 32],
        target_digest: [u8; 32],
        upstream_request_state: Option<String>,
        nonce: [u8; 16],
        now: Timestamp,
    ) -> Option<ContinuationState> {
        let ttl = SignedDuration::try_from(CONTINUATION_TTL).ok()?;
        Some(ContinuationState {
            principal,
            op_digest,
            target_digest,
            upstream_request_state,
            collected: Vec::new(),
            expires_at: now.checked_add(ttl).ok()?,
            nonce,
        })
    }

    /// A resume keeps `expires_at`: collecting more answers never extends the lifetime.
    pub fn resumed(
        &self,
        upstream_request_state: Option<String>,
        collected: Vec<InputResponse>,
        nonce: [u8; 16],
    ) -> ContinuationState {
        ContinuationState {
            upstream_request_state,
            collected,
            nonce,
            ..self.clone()
        }
    }
}

pub fn open_check(
    state: &ContinuationState,
    expected: &Expect<'_>,
    now: Timestamp,
) -> Result<(), ContinuationInvalid> {
    if state.principal != expected.principal {
        return Err(ContinuationInvalid::Principal);
    }
    if state.op_digest != expected.op_digest {
        return Err(ContinuationInvalid::Operation);
    }
    if state.target_digest != expected.target_digest {
        return Err(ContinuationInvalid::Target);
    }
    if now >= state.expires_at {
        return Err(ContinuationInvalid::Expired);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("state token exceeds {MAX_STATE_TOKEN} bytes")]
pub struct StateTokenTooLarge;

pub fn check_token_len(len: usize) -> Result<(), StateTokenTooLarge> {
    if len > MAX_STATE_TOKEN {
        return Err(StateTokenTooLarge);
    }
    Ok(())
}
