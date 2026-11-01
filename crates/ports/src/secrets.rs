//! Sealed credential records and the key-encryption-key state (design §8.13).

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
