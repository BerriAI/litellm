//! Credential secrets at the application layer (§8.13).

pub mod credentials;
mod plaintext_cache;

pub use credentials::{CredentialService, CredentialServiceError};
pub use plaintext_cache::PlaintextCache;
