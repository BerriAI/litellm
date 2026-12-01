//! The sealed continuation of a 2026-07-28 stateless interaction (design §8.10.5): when an
//! upstream asks for input, the gateway hands the downstream client an opaque token instead of
//! the upstream's own `requestState`, and takes it back when the client answers. Any instance
//! holding the key ring can open it; the token binds the caller, the operation and the target.

use aes_gcm::aead::rand_core::RngCore;
use aes_gcm::aead::{Aead, KeyInit, OsRng, Payload};
use aes_gcm::{Aes256Gcm, Key, Nonce};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use jiff::Timestamp;
use litellm_domain::mcp::continuation::{
    ContinuationInvalid, ContinuationState, Expect, check_token_len, open_check,
};
use litellm_domain::mcp::session::RouteScope;
use litellm_ports::secrets::{SubkeyPurpose, SubkeySource};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::McpPrincipal;
use super::call::ToolCallRequest;

const AAD: &[u8] = b"litellm-mcp-continuation-v1";
const NONCE_LEN: usize = 12;

/// Every variant but `KeyUnavailable` is a client error, reported as JSON-RPC `-32602`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ContinuationError {
    #[error("the state token is too large")]
    TooLarge,
    #[error("the state token is not valid")]
    Invalid,
    #[error(transparent)]
    Mismatch(#[from] ContinuationInvalid),
    #[error("the continuation key is unavailable")]
    KeyUnavailable,
}

/// What a token is bound to besides its owner: the operation (method and parameters without the
/// resume fields) and the target (route scope and the client visible tool name).
pub fn op_digest(method: &str, params: &Value) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"litellm-mcp-op-v1");
    hasher.update((method.len() as u64).to_be_bytes());
    hasher.update(method.as_bytes());
    // serde_json maps are ordered, so equal parameters give equal bytes.
    hasher.update(params.to_string().as_bytes());
    hasher.finalize().into()
}

pub fn target_digest(scope: &RouteScope, tool: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"litellm-mcp-target-v1");
    hasher.update((scope.tag().len() as u64).to_be_bytes());
    hasher.update(scope.tag().as_bytes());
    hasher.update(tool.as_bytes());
    hasher.finalize().into()
}

/// The principal a token is issued to: the digest of the identity ids, hex.
pub fn principal_ref(principal: &McpPrincipal) -> String {
    hex::encode(principal.digest())
}

pub struct ContinuationSealer<K> {
    keys: K,
}

impl<K: SubkeySource> ContinuationSealer<K> {
    pub fn new(keys: K) -> ContinuationSealer<K> {
        ContinuationSealer { keys }
    }

    fn ring(&self) -> Result<Vec<zeroize::Zeroizing<[u8; 32]>>, ContinuationError> {
        self.keys
            .subkeys(SubkeyPurpose::McpContinuation)
            .map_err(|_| ContinuationError::KeyUnavailable)
    }

    /// The token for `state`, sealed under the active key.
    pub fn seal(&self, state: &ContinuationState) -> Result<String, ContinuationError> {
        let plaintext = serde_json::to_vec(state).map_err(|_| ContinuationError::Invalid)?;
        let keys = self.ring()?;
        let active = keys.first().ok_or(ContinuationError::KeyUnavailable)?;
        let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(active.as_slice()));
        let mut nonce = [0_u8; NONCE_LEN];
        OsRng.fill_bytes(&mut nonce);
        let sealed = cipher
            .encrypt(
                Nonce::from_slice(&nonce),
                Payload {
                    msg: &plaintext,
                    aad: AAD,
                },
            )
            .map_err(|_| ContinuationError::KeyUnavailable)?;
        let token = URL_SAFE_NO_PAD.encode([nonce.as_slice(), &sealed].concat());
        check_token_len(token.len()).map_err(|_| ContinuationError::TooLarge)?;
        Ok(token)
    }

    /// Opens `token` with any key of the ring (an older key still opens what it sealed) and checks
    /// it against what the resuming request is.
    pub fn open(
        &self,
        token: &str,
        expect: &Expect<'_>,
        now: Timestamp,
    ) -> Result<ContinuationState, ContinuationError> {
        check_token_len(token.len()).map_err(|_| ContinuationError::TooLarge)?;
        let bytes = URL_SAFE_NO_PAD
            .decode(token)
            .map_err(|_| ContinuationError::Invalid)?;
        let (nonce, body) = bytes
            .split_at_checked(NONCE_LEN)
            .ok_or(ContinuationError::Invalid)?;
        let opened = self
            .ring()?
            .iter()
            .find_map(|key| {
                Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key.as_slice()))
                    .decrypt(
                        Nonce::from_slice(nonce),
                        Payload {
                            msg: body,
                            aad: AAD,
                        },
                    )
                    .ok()
            })
            .ok_or(ContinuationError::Invalid)?;
        let state: ContinuationState =
            serde_json::from_slice(&opened).map_err(|_| ContinuationError::Invalid)?;
        open_check(&state, expect, now)?;
        Ok(state)
    }
}

/// A fresh nonce for a token.
pub fn fresh_nonce() -> [u8; 16] {
    let mut nonce = [0_u8; 16];
    OsRng.fill_bytes(&mut nonce);
    nonce
}

/// Why a resuming call is refused before it reaches the upstream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResumeRefusal {
    /// The token is not one this gateway sealed for this caller, call and route, has expired, or
    /// answers are sent without one. JSON-RPC `-32602`.
    Invalid,
    KeyUnavailable,
}

/// What a continuation issued for one call is bound to.
pub struct CallBinding {
    principal: String,
    op: [u8; 32],
    target: [u8; 32],
}

fn call_digest(request: &ToolCallRequest) -> [u8; 32] {
    op_digest(
        "tools/call",
        &json!({ "name": request.name, "arguments": request.arguments }),
    )
}

impl CallBinding {
    pub fn of(principal: &McpPrincipal, scope: &RouteScope, request: &ToolCallRequest) -> Self {
        CallBinding {
            principal: principal_ref(principal),
            op: call_digest(request),
            target: target_digest(scope, &request.name),
        }
    }
}

impl<K: SubkeySource> ContinuationSealer<K> {
    /// Opens the sealed token of a resuming call and swaps it in the request for the upstream's own
    /// state. A call that answers inputs without a token, or whose token does not open for this
    /// caller, call and route, is refused and never reaches the upstream.
    pub fn open_resume(
        &self,
        binding: &CallBinding,
        request: &mut ToolCallRequest,
        now: Timestamp,
    ) -> Result<Option<ContinuationState>, ResumeRefusal> {
        let Some(resume) = request.resume.as_mut() else {
            return Ok(None);
        };
        let Some(token) = resume.request_state.take() else {
            return Err(ResumeRefusal::Invalid);
        };
        let expect = Expect {
            principal: &binding.principal,
            op_digest: binding.op,
            target_digest: binding.target,
        };
        let opened = self
            .open(&token, &expect, now)
            .map_err(|error| match error {
                ContinuationError::KeyUnavailable => ResumeRefusal::KeyUnavailable,
                _ => ResumeRefusal::Invalid,
            })?;
        resume
            .request_state
            .clone_from(&opened.upstream_request_state);
        Ok(Some(opened))
    }

    /// An upstream that asks for input gets its `requestState` replaced by a sealed continuation, so
    /// the upstream's own state never reaches the client. A further round of a resumed call keeps
    /// the lifetime of the first issue. A state that cannot be sealed is an error rather than a
    /// leak.
    pub fn guard_input_required(
        &self,
        value: Value,
        binding: &CallBinding,
        resumed: Option<&ContinuationState>,
        now: Timestamp,
    ) -> Result<Value, ContinuationError> {
        if value.get("resultType").and_then(Value::as_str) != Some("input_required") {
            return Ok(value);
        }
        let upstream = value
            .get("requestState")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let nonce = fresh_nonce();
        let state = match resumed {
            Some(previous) => previous.resumed(upstream, previous.collected.clone(), nonce),
            None => ContinuationState::first_issue(
                binding.principal.clone(),
                binding.op,
                binding.target,
                upstream,
                nonce,
                now,
            )
            .ok_or(ContinuationError::Invalid)?,
        };
        let token = self.seal(&state)?;
        let Value::Object(mut map) = value else {
            return Err(ContinuationError::Invalid);
        };
        map.insert("requestState".to_owned(), Value::String(token));
        Ok(Value::Object(map))
    }
}
