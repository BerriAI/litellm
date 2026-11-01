//! Secret resolution contract and sealed credential records / KEK rotation state (design §8.13).

use std::{fmt, future::Future};

use litellm_domain::secret_ref::SecretRef;
use litellm_util::secret::SecretValue;

/// Identifier of a key-encryption key.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KekId(pub String);

/// A credential payload as stored: ciphertext under a data key, itself wrapped by a KEK.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedRecord {
    pub kek_id: KekId,
    pub wrapped_dek: Vec<u8>,
    pub ciphertext: Vec<u8>,
}

/// Where a KEK rotation stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RewrapPhase {
    Idle,
    WaitingForInstances,
    Rewrapping,
}

/// The persisted KEK rotation state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KekState {
    pub active: KekId,
    pub target: Option<KekId>,
    pub phase: RewrapPhase,
}

/// Why a `secret://` reference could not be resolved.
///
/// Neither `Display` nor `Debug` shows the payload of `Malformed`, `Integrity` or `Transport`:
/// those strings may be derived from backend responses, so they are kept out of every
/// rendering and only the failure class is observable.
#[derive(Clone, PartialEq, Eq, thiserror::Error)]
pub enum SecretError {
    #[error("secret not found")]
    NotFound,
    #[error("access to the secret was denied")]
    Denied,
    #[error("secret backend `{0}` is not configured")]
    BackendNotConfigured(&'static str),
    #[error("secret value is malformed")]
    Malformed(String),
    #[error("secret integrity check failed")]
    Integrity(String),
    #[error("secret backend transport failure")]
    Transport(String),
}

impl fmt::Debug for SecretError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound => f.write_str("NotFound"),
            Self::Denied => f.write_str("Denied"),
            Self::BackendNotConfigured(backend) => f
                .debug_tuple("BackendNotConfigured")
                .field(backend)
                .finish(),
            Self::Malformed(_) => f.write_str("Malformed(<redacted>)"),
            Self::Integrity(_) => f.write_str("Integrity(<redacted>)"),
            Self::Transport(_) => f.write_str("Transport(<redacted>)"),
        }
    }
}

/// Resolves a parsed `secret://` reference to its plaintext.
pub trait SecretResolver: Send + Sync {
    fn resolve(
        &self,
        r: &SecretRef,
    ) -> impl Future<Output = Result<SecretValue, SecretError>> + Send;
}
