//! Sealing of provenance plaintext into tamper-proof bytes (§8.15, ADR-024).

use litellm_domain::ids::TeamId;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SealError {
    #[error("kek `{0}` is not loaded")]
    UnknownKek(String),
    #[error("kek id is too long to encode")]
    KekIdTooLong,
    #[error("sealed value is malformed or failed authentication")]
    Invalid,
}

/// Authenticated encryption bound to a team: a value sealed for one team never opens for
/// another, and any modification fails to open.
pub trait ProvenanceSealer: Send + Sync {
    fn seal(&self, team: TeamId, plain: &[u8]) -> Result<Vec<u8>, SealError>;

    fn open(&self, team: TeamId, sealed: &[u8]) -> Result<Vec<u8>, SealError>;
}
