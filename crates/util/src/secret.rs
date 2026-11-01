use std::hash::{Hash, Hasher};

use serde::Deserialize;
use veil::Redact;
use zeroize::{Zeroize, ZeroizeOnDrop};

/// A credential string whose plaintext never reaches `Debug` output.
///
/// It deliberately does not implement `Serialize`: serializing a placeholder would make
/// persisting a credential silently store `[REDACTED]` and lose the secret, while serializing
/// the plaintext would leak it into logs and responses. Code that must store a credential
/// calls `expose()` at the one place that writes it, so persisting a secret by accident is a
/// compile error.
///
/// The plaintext is zeroized when the value is dropped.
#[derive(Redact, Clone, Deserialize)]
#[serde(transparent)]
pub struct SecretValue(#[redact(with = "[REDACTED]")] String);

impl SecretValue {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl Drop for SecretValue {
    fn drop(&mut self) {
        self.0.zeroize();
    }
}

impl ZeroizeOnDrop for SecretValue {}

impl PartialEq for SecretValue {
    fn eq(&self, other: &Self) -> bool {
        subtle::ConstantTimeEq::ct_eq(self.0.as_bytes(), other.0.as_bytes()).into()
    }
}

impl Eq for SecretValue {}

impl Hash for SecretValue {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}
