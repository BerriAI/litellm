//! Secret resolution contract and sealed credential records / KEK rotation state (design §8.13).

use std::collections::BTreeSet;
use std::str::FromStr;
use std::time::Duration;
use std::{fmt, future::Future};

use litellm_domain::UnknownVariant;
use litellm_domain::ids::{CredentialId, TeamId};
use litellm_domain::secret_ref::SecretRef;
use litellm_util::secret::SecretValue;

use crate::jobs::{JobError, LeaderLease};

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

impl RewrapPhase {
    /// The `kek_state.phase` column value.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::WaitingForInstances => "waiting_for_instances",
            Self::Rewrapping => "rewrapping",
        }
    }
}

impl FromStr for RewrapPhase {
    type Err = UnknownVariant;

    fn from_str(s: &str) -> Result<RewrapPhase, UnknownVariant> {
        [Self::Idle, Self::WaitingForInstances, Self::Rewrapping]
            .into_iter()
            .find(|phase| phase.name() == s)
            .ok_or_else(|| UnknownVariant(s.to_owned()))
    }
}

/// The persisted KEK rotation state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KekState {
    pub active: KekId,
    pub target: Option<KekId>,
    pub phase: RewrapPhase,
}

/// Whether an instance holding `loaded` may serve: it must hold the `active` KEK and every KEK
/// that still wraps a stored data key (`in_use`). Instance registration enforces it (D16).
pub fn check_loaded(
    active: &KekId,
    loaded: &BTreeSet<KekId>,
    in_use: &BTreeSet<KekId>,
) -> Result<(), KekReadinessError> {
    if !loaded.contains(active) {
        return Err(KekReadinessError::ActiveNotLoaded(active.clone()));
    }
    let missing: BTreeSet<KekId> = in_use.difference(loaded).cloned().collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(KekReadinessError::InUseNotLoaded(missing))
    }
}

/// Why an instance must not serve with its loaded KEKs.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KekReadinessError {
    #[error("active kek `{}` is not loaded", .0.0)]
    ActiveNotLoaded(KekId),
    #[error("keks in use are not loaded: {}", kek_list(.0))]
    InUseNotLoaded(BTreeSet<KekId>),
}

fn kek_list(ids: &BTreeSet<KekId>) -> String {
    ids.iter()
        .map(|id| id.0.as_str())
        .collect::<Vec<_>>()
        .join(", ")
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

/// Why an envelope operation failed. No variant carries key material or plaintext.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EnvelopeError {
    #[error("kek `{}` is not loaded", .0.0)]
    KekMissing(KekId),
    #[error("kek material must be 32 bytes")]
    KekLength,
    #[error("kek `{}` is configured more than once", .0.0)]
    DuplicateKek(KekId),
    /// Authentication of a wrapped data key or a ciphertext failed (wrong key, wrong
    /// associated data, tampered or truncated input). Seal and key derivation report it only
    /// for inputs beyond the primitive's limits.
    #[error("envelope cryptographic operation failed")]
    Decrypt,
    #[error("kek could not be resolved: {0}")]
    Resolve(SecretError),
}

/// Envelope encryption: each record is sealed under its own random data key (DEK), which is
/// wrapped by a key-encryption key (KEK).
pub trait Envelope: Send + Sync {
    /// Seals `plaintext` under a fresh DEK bound to `aad`, the DEK wrapped by `kek`.
    fn seal(
        &self,
        kek: &KekId,
        aad: &[u8],
        plaintext: &[u8],
    ) -> Result<SealedRecord, EnvelopeError>;
    /// Opens `rec`, which must have been sealed with the same `aad`.
    fn open(
        &self,
        rec: &SealedRecord,
        aad: &[u8],
    ) -> Result<zeroize::Zeroizing<Vec<u8>>, EnvelopeError>;
    /// Re-wraps a DEK wrapped by `from` under `to`; the record ciphertext is untouched.
    fn rewrap(
        &self,
        from: &KekId,
        wrapped_dek: &[u8],
        to: &KekId,
    ) -> Result<Vec<u8>, EnvelopeError>;
}

/// A borrowed envelope is an envelope, so one key ring can serve several users.
impl<T: Envelope + ?Sized> Envelope for &T {
    fn seal(
        &self,
        kek: &KekId,
        aad: &[u8],
        plaintext: &[u8],
    ) -> Result<SealedRecord, EnvelopeError> {
        (**self).seal(kek, aad, plaintext)
    }

    fn open(
        &self,
        rec: &SealedRecord,
        aad: &[u8],
    ) -> Result<zeroize::Zeroizing<Vec<u8>>, EnvelopeError> {
        (**self).open(rec, aad)
    }

    fn rewrap(
        &self,
        from: &KekId,
        wrapped_dek: &[u8],
        to: &KekId,
    ) -> Result<Vec<u8>, EnvelopeError> {
        (**self).rewrap(from, wrapped_dek, to)
    }
}

/// Why a KEK state operation failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KekStoreError {
    /// The current state does not allow the requested transition; nothing was written.
    #[error("invalid kek state transition: {0}")]
    InvalidTransition(String),
    /// `kek_state` has no row yet (`initialize` never ran).
    #[error("kek state is not initialized")]
    NotInitialized,
    /// The lease is no longer the job's current epoch (or could not be checked); nothing was
    /// written.
    #[error("kek state write fenced: {0}")]
    Fenced(JobError),
    #[error("database error: {0}")]
    Db(String),
}

/// What [`KekStore::activate`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActivateOutcome {
    /// The target is active and the phase is `rewrapping`.
    Activated(KekState),
    /// A live instance (heartbeat within the TTL, ready or not) does not hold the target;
    /// nothing was written and the phase is still `waiting_for_instances`.
    InstancesMissing,
}

/// What [`KekStore::finish`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishOutcome {
    /// The phase is `idle`; every data key is wrapped by the active KEK.
    Completed,
    /// A data key is still wrapped by another KEK; nothing was written, the phase stays
    /// `rewrapping` and a later rewrap run picks the row up.
    DeksRemaining,
}

/// The single `kek_state` row and its rotation state machine (design §8.13, D16, D42):
/// `idle → waiting_for_instances → rewrapping → idle`. Every transition locks the row
/// (`FOR UPDATE`) and then checks its precondition, so concurrent callers cannot both make it.
///
/// Credential writers hold the row `FOR SHARE` while they check that their record is sealed
/// under the active KEK and write it (D42). A transition therefore waits for in-flight writers,
/// and a writer that starts after a transition sees the new active KEK.
pub trait KekStore: Send + Sync {
    /// Creates the row with `first` active when there is none; otherwise leaves it unchanged.
    /// Returns the stored state.
    fn initialize(
        &self,
        first: &KekId,
    ) -> impl Future<Output = Result<KekState, KekStoreError>> + Send;

    fn state(&self) -> impl Future<Output = Result<KekState, KekStoreError>> + Send;

    /// `idle → waiting_for_instances` with `target`, which must differ from the active KEK.
    fn request_rotation(
        &self,
        target: &KekId,
    ) -> impl Future<Output = Result<KekState, KekStoreError>> + Send;

    /// `waiting_for_instances` (with this `target`) `→ rewrapping`: `target` becomes active,
    /// provided every heartbeat seen within `ttl` (database clock, ready or not) lists `target`;
    /// otherwise [`ActivateOutcome::InstancesMissing`]. Fenced; bumps the global configuration
    /// revision in the same transaction.
    fn activate(
        &self,
        lease: &LeaderLease,
        target: &KekId,
        ttl: Duration,
    ) -> impl Future<Output = Result<ActivateOutcome, KekStoreError>> + Send;

    /// `rewrapping → idle` when no data key is wrapped by a KEK other than the active one,
    /// checked after the row lock is held, so it sees every credential write that committed
    /// before it (later writers must seal under the active KEK, D42). Otherwise
    /// [`FinishOutcome::DeksRemaining`]. Fenced; bumps the global configuration revision in the
    /// same transaction when it completes.
    fn finish(
        &self,
        lease: &LeaderLease,
    ) -> impl Future<Output = Result<FinishOutcome, KekStoreError>> + Send;
}

/// A row holding a KEK-wrapped data key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DekRowId {
    Credential(CredentialId),
    TeamDek(TeamId),
}

/// The wrapped data key of one row, as read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrappedDekRow {
    pub id: DekRowId,
    pub kek_id: KekId,
    pub wrapped_dek: Vec<u8>,
}

/// Why a wrapped data key read or write failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DekRepoError {
    /// The lease is no longer the job's current epoch (or could not be checked); nothing was
    /// read or written.
    #[error("data key access fenced: {0}")]
    Fenced(JobError),
    #[error("database error: {0}")]
    Db(String),
}

/// Every KEK-wrapped data key (`credentials`, `team_deks`), for rewrapping.
pub trait WrappedDekRepo: Send + Sync {
    /// Up to `limit` rows wrapped by a KEK other than `not_kek`. Fenced.
    fn next_batch(
        &self,
        lease: &LeaderLease,
        not_kek: &KekId,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<WrappedDekRow>, DekRepoError>> + Send;

    /// Stores `new_wrapped` under `new_kek` if the row still has exactly `row.kek_id` and
    /// `row.wrapped_dek`; `false` when it changed meanwhile. Touches neither the ciphertext nor
    /// the version, and bumps no revision. Fenced.
    fn replace(
        &self,
        lease: &LeaderLease,
        row: &WrappedDekRow,
        new_kek: &KekId,
        new_wrapped: &[u8],
    ) -> impl Future<Output = Result<bool, DekRepoError>> + Send;
}
