//! Secret resolution contract (design §8.13).

use std::{fmt, future::Future};

use litellm_domain::secret_ref::SecretRef;
use litellm_util::secret::SecretValue;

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
