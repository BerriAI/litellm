//! Secret resolution contract and sealed credential records / KEK rotation state (design §8.13).

use std::collections::BTreeSet;
use std::str::FromStr;
use std::time::Duration;
use std::{fmt, future::Future};

use litellm_domain::UnknownVariant;
use litellm_domain::ids::{CredentialId, OrgId, TeamId};
use litellm_domain::key_storage::BackendSettings;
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

impl<T: SecretResolver> SecretResolver for std::sync::Arc<T> {
    fn resolve(
        &self,
        r: &SecretRef,
    ) -> impl Future<Output = Result<SecretValue, SecretError>> + Send {
        (**self).resolve(r)
    }
}

/// Asks a backend, now and never from a cache, whether it can serve a reference, and discards
/// what it served: the value is not part of the answer, only whether the read succeeded.
pub trait SecretProbe: Send + Sync {
    fn probe(&self, r: &SecretRef) -> impl Future<Output = Result<(), SecretError>> + Send;
}

impl<T: SecretProbe> SecretProbe for std::sync::Arc<T> {
    fn probe(&self, r: &SecretRef) -> impl Future<Output = Result<(), SecretError>> + Send {
        (**self).probe(r)
    }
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

/// What a subkey derived from a KEK is used for; each purpose yields an independent key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SubkeyPurpose {
    SourceEncoding,
    McpCursor,
    BridgeEnvelope,
    UiPluginToken,
    Onboarding,
    McpContinuation,
    McpProxyToolId,
    McpEventTag,
    McpDraft,
    OAuthFlow,
    StdioFingerprint,
    PromptCacheFingerprint,
}

impl SubkeyPurpose {
    pub fn name(&self) -> &'static str {
        match self {
            Self::SourceEncoding => "source_encoding",
            Self::McpCursor => "mcp_cursor",
            Self::BridgeEnvelope => "bridge_envelope",
            Self::UiPluginToken => "ui_plugin_token",
            Self::Onboarding => "onboarding",
            Self::McpContinuation => "mcp_continuation",
            Self::McpProxyToolId => "mcp_proxy_tool_id",
            Self::McpDraft => "mcp_draft",
            Self::McpEventTag => "mcp_event_tag",
            Self::OAuthFlow => "oauth_flow",
            Self::StdioFingerprint => "stdio_env_fingerprint",
            Self::PromptCacheFingerprint => "prompt_cache_fingerprint",
        }
    }
}

/// The subkeys of the KEKs a short-lived token may be sealed or opened with: the first entry
/// belongs to the active KEK (tokens are sealed with it), the next to the rotation target when
/// there is one (tokens sealed under either open).
pub trait SubkeySource: Send + Sync {
    fn subkeys(
        &self,
        purpose: SubkeyPurpose,
    ) -> Result<Vec<zeroize::Zeroizing<[u8; 32]>>, EnvelopeError>;
}

impl<T: SubkeySource> SubkeySource for std::sync::Arc<T> {
    fn subkeys(
        &self,
        purpose: SubkeyPurpose,
    ) -> Result<Vec<zeroize::Zeroizing<[u8; 32]>>, EnvelopeError> {
        (**self).subkeys(purpose)
    }
}

/// Envelope encryption: each record is sealed under its own random data key (DEK), which is
/// wrapped by a key-encryption key (KEK).
pub trait Envelope: Send + Sync {
    /// A plaintext data key of this envelope; the implementation keeps the key material to
    /// itself (zeroized on drop, never rendered).
    type DataKey: Send + Sync + 'static;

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
    /// A fresh random data key wrapped by `kek`; the plaintext key is not returned.
    fn new_wrapped_data_key(&self, kek: &KekId) -> Result<SealedDek, EnvelopeError>;
    /// The data key wrapped by `kek` in `wrapped_dek`.
    fn unwrap_data_key(
        &self,
        kek: &KekId,
        wrapped_dek: &[u8],
    ) -> Result<Self::DataKey, EnvelopeError>;
    /// Seals `plaintext` under `dek`, bound to `aad`, with a fresh random nonce.
    fn seal_with_data_key(
        &self,
        dek: &Self::DataKey,
        aad: &[u8],
        plaintext: &[u8],
    ) -> Result<Vec<u8>, EnvelopeError>;
    /// Opens the output of [`Envelope::seal_with_data_key`]; any authentication failure is
    /// `Decrypt`.
    fn open_with_data_key(
        &self,
        dek: &Self::DataKey,
        aad: &[u8],
        sealed: &[u8],
    ) -> Result<zeroize::Zeroizing<Vec<u8>>, EnvelopeError>;
    /// A fresh random row key and its wrapping under the data key `parent`, bound to `aad`, so a
    /// row key is only recoverable through the key that wraps it.
    fn new_row_key(
        &self,
        parent: &Self::DataKey,
        aad: &[u8],
    ) -> Result<(Self::DataKey, Vec<u8>), EnvelopeError>;
    /// The row key wrapped by [`Envelope::new_row_key`] under `parent` with the same `aad`.
    fn unwrap_row_key(
        &self,
        parent: &Self::DataKey,
        aad: &[u8],
        wrapped: &[u8],
    ) -> Result<Self::DataKey, EnvelopeError>;
}

/// A data key as stored: wrapped by the KEK `kek_id`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedDek {
    pub kek_id: KekId,
    pub wrapped_dek: Vec<u8>,
}

/// A team's stored data key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredTeamDek {
    pub kek_id: KekId,
    pub wrapped_dek: Vec<u8>,
    pub version: u64,
}

/// Why a team data key could not be read or created.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TeamDekError {
    /// The key to create is not wrapped by the active KEK of `kek_state` (or `kek_state` is not
    /// initialized); nothing was written (D42). The caller retries after its snapshot reloads.
    #[error("team data key is not wrapped by the active kek")]
    StaleKek,
    /// The team is deleted (or its key was shredded): a deleted team gets no new data key.
    #[error("team is deleted, no data key is created for it")]
    TeamDeleted,
    #[error("team data key could not be created: {0}")]
    Envelope(#[from] EnvelopeError),
    #[error("database error: {0}")]
    Db(String),
}

/// The `team_deks` rows (design §5.3, §8.13): one data key per team, wrapped by a KEK.
pub trait TeamDekRepo: Send + Sync {
    /// The stored data key of `team`, `None` when it has none.
    fn get(
        &self,
        team: TeamId,
    ) -> impl Future<Output = Result<Option<StoredTeamDek>, TeamDekError>> + Send;

    /// The data key of `team`. When the team has none, `wrap` creates one wrapped by `kek`,
    /// which must be the active KEK (checked under the `FOR SHARE` lock on `kek_state`, D42);
    /// a key a concurrent caller stored first wins and is the one returned.
    fn get_or_create<W>(
        &self,
        team: TeamId,
        kek: &KekId,
        wrap: W,
    ) -> impl Future<Output = Result<StoredTeamDek, TeamDekError>> + Send
    where
        W: FnOnce() -> Result<SealedDek, EnvelopeError> + Send;
}

/// An organization's stored data key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredOrgDek {
    pub kek_id: KekId,
    pub wrapped_dek: Vec<u8>,
    pub version: u64,
}

/// Why an organization data key could not be read or created.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OrgDekError {
    /// The key to create is not wrapped by the active KEK of `kek_state`; nothing was written.
    #[error("org data key is not wrapped by the active kek")]
    StaleKek,
    /// The organization is deleted (or its key was shredded): it gets no new data key.
    #[error("organization is deleted, no data key is created for it")]
    OrgDeleted,
    #[error("org data key could not be created: {0}")]
    Envelope(#[from] EnvelopeError),
    #[error("database error: {0}")]
    Db(String),
}

/// The `org_deks` rows: one data key per organization, wrapped by a KEK. It wraps the per-row keys of
/// per-user MCP credentials; deleting the organization deletes the row (crypto-shred).
pub trait OrgDekRepo: Send + Sync {
    fn get(
        &self,
        org: OrgId,
    ) -> impl Future<Output = Result<Option<StoredOrgDek>, OrgDekError>> + Send;

    /// The data key of `org`. When the organization has none, `wrap` creates one wrapped by `kek`,
    /// which must be the active KEK (checked under the `FOR SHARE` lock on `kek_state`); a key a
    /// concurrent caller stored first wins and is the one returned.
    fn get_or_create<W>(
        &self,
        org: OrgId,
        kek: &KekId,
        wrap: W,
    ) -> impl Future<Output = Result<StoredOrgDek, OrgDekError>> + Send
    where
        W: FnOnce() -> Result<SealedDek, EnvelopeError> + Send;
}

/// A row sealed under its own key, which an organization data key wraps. Rotating the KEK
/// rewraps only the organization key, so these bytes never change.
#[derive(Clone, PartialEq, Eq)]
pub struct UserSealed {
    pub ciphertext: Vec<u8>,
    pub dek_wrapped: Vec<u8>,
}

impl std::fmt::Debug for UserSealed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UserSealed(..)")
    }
}

/// Why a row could not be sealed or opened under an organization key. No variant carries key
/// material or plaintext.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OrgSealError {
    /// The configuration snapshot knows no active KEK, so an organization key cannot be created.
    #[error("no active kek is known")]
    NoActiveKek,
    #[error("organization data key unavailable: {0}")]
    Dek(#[from] OrgDekError),
    #[error("organization data key cannot be used: {0}")]
    Envelope(#[from] EnvelopeError),
}

/// Seals rows under the data key of their organization; an organization's rows are only ever
/// sealed and opened with that organization's key.
pub trait OrgRowSealer: Send + Sync {
    fn seal(
        &self,
        org: OrgId,
        aad: &[u8],
        plain: &[u8],
    ) -> impl Future<Output = Result<UserSealed, OrgSealError>> + Send;

    fn open(
        &self,
        org: OrgId,
        aad: &[u8],
        sealed: &UserSealed,
    ) -> impl Future<Output = Result<zeroize::Zeroizing<Vec<u8>>, OrgSealError>> + Send;
}

/// A borrowed or shared envelope is an envelope, so one key ring can serve several users.
macro_rules! envelope_through_pointer {
    ($pointer:ty) => {
        impl<T: Envelope + ?Sized> Envelope for $pointer {
            type DataKey = T::DataKey;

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

            fn new_wrapped_data_key(&self, kek: &KekId) -> Result<SealedDek, EnvelopeError> {
                (**self).new_wrapped_data_key(kek)
            }

            fn unwrap_data_key(
                &self,
                kek: &KekId,
                wrapped_dek: &[u8],
            ) -> Result<Self::DataKey, EnvelopeError> {
                (**self).unwrap_data_key(kek, wrapped_dek)
            }

            fn seal_with_data_key(
                &self,
                dek: &Self::DataKey,
                aad: &[u8],
                plaintext: &[u8],
            ) -> Result<Vec<u8>, EnvelopeError> {
                (**self).seal_with_data_key(dek, aad, plaintext)
            }

            fn open_with_data_key(
                &self,
                dek: &Self::DataKey,
                aad: &[u8],
                sealed: &[u8],
            ) -> Result<zeroize::Zeroizing<Vec<u8>>, EnvelopeError> {
                (**self).open_with_data_key(dek, aad, sealed)
            }

            fn new_row_key(
                &self,
                parent: &Self::DataKey,
                aad: &[u8],
            ) -> Result<(Self::DataKey, Vec<u8>), EnvelopeError> {
                (**self).new_row_key(parent, aad)
            }

            fn unwrap_row_key(
                &self,
                parent: &Self::DataKey,
                aad: &[u8],
                wrapped: &[u8],
            ) -> Result<Self::DataKey, EnvelopeError> {
                (**self).unwrap_row_key(parent, aad, wrapped)
            }
        }
    };
}

envelope_through_pointer!(&T);
envelope_through_pointer!(std::sync::Arc<T>);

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
    OrgDek(OrgId),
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

/// Why a team's data key, or an organization's private credentials, were not destroyed in one
/// pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShredBlock {
    /// The team (or organization) row is locked by a concurrent writer (a cascade, an admission,
    /// a resource write); the next pass retries.
    Busy,
    /// The team is not deleted, so its data key is still in use.
    TeamLive,
    /// The organization is not deleted, so its credentials are still in use.
    OrgLive,
    /// Teams of the organization whose own data key shred is still pending: their open billing
    /// operations or managed resources may still need the credentials.
    TeamShredsPending(u64),
    /// `pending` lost provider copies (user ruling 80) whose provider id is sealed under the
    /// team's data key, or that are reached with the organization's credentials: their retry
    /// still needs both.
    LostCopiesPending(u64),
    /// `reserved`, `dispatched`, `async_pending` or `uncertain` billing operations of the team.
    OpenOperations(u64),
    /// Managed resources of the team that are neither `deleted` nor `orphaned`.
    ResourcesRemain(u64),
}

/// What one shred attempt did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShredOutcome {
    /// The data key is destroyed and the effect completed, in one transaction.
    Shredded,
    /// The effect was completed by an earlier pass; nothing changed.
    AlreadyDone,
    Blocked(ShredBlock),
}

/// The deferred crypto-shred of the data keys of deleted teams and of the private credentials of
/// deleted organizations (design §6.1, §8.16).
pub trait DekShredRepo: Send + Sync {
    /// Up to `limit` teams with a pending shred effect whose id is above `after`, in id order.
    /// Fenced.
    fn pending(
        &self,
        lease: &LeaderLease,
        after: Option<TeamId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<TeamId>, DekRepoError>> + Send;

    /// Destroys the data key of `team` and completes its effect in one transaction, when the
    /// team is deleted, has no open billing operation, every managed resource of it is
    /// `deleted` or `orphaned` and no lost provider copy of it is `pending`. All of it is checked
    /// under the team row's `FOR UPDATE` lock, so
    /// a concurrent writer of the team either committed before the check (and blocks the shred)
    /// or waits for the shred and finds the team deleted. Irreversible. Fenced.
    fn shred(
        &self,
        lease: &LeaderLease,
        team: TeamId,
    ) -> impl Future<Output = Result<ShredOutcome, DekRepoError>> + Send;

    /// Up to `limit` organizations with a pending credential shred effect whose id is above
    /// `after`, in id order. Fenced.
    fn pending_orgs(
        &self,
        lease: &LeaderLease,
        after: Option<OrgId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<OrgId>, DekRepoError>> + Send;

    /// Crypto-shreds every credential the organization owns (ciphertext and wrapped data key
    /// erased, `shredded_at` set, version bumped) and completes its effect in one transaction,
    /// with an audit row and the organization's configuration revision bumped, when the
    /// organization is deleted and the data key shred of every team of it has completed. The
    /// latter proves those teams hold no open billing operation and no managed resource that a
    /// recovery or a compensation could still need the credentials for, and when no lost provider
    /// copy of the organization is `pending`. Checked under the organization row's `FOR UPDATE`
    /// lock. Irreversible. Fenced.
    fn shred_org_credentials(
        &self,
        lease: &LeaderLease,
        org: OrgId,
    ) -> impl Future<Output = Result<ShredOutcome, DekRepoError>> + Send;
}

/// A resolved destination of issued keys: its non-secret settings, the origin it is reached at
/// and its own credentials, by name. Nothing here comes from the gateway host's identity.
#[derive(Debug, Clone)]
pub struct StorageTarget {
    pub settings: BackendSettings,
    pub endpoint: url::Url,
    pub credentials: std::collections::BTreeMap<String, SecretValue>,
}

/// Why a write to a storage target failed; only the class is ever recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SecretWriteError {
    #[error("the target refused the credentials")]
    Denied,
    #[error("the target configuration or credentials are not usable")]
    InvalidTarget,
    #[error("the target could not be reached")]
    Unavailable,
    #[error("the target did not accept the write")]
    Rejected,
}

impl SecretWriteError {
    pub fn class(&self) -> &'static str {
        match self {
            Self::Denied => "denied",
            Self::InvalidTarget => "invalid_target",
            Self::Unavailable => "unavailable",
            Self::Rejected => "rejected",
        }
    }
}

/// Writes one value to an external secret manager. Only the four backends of
/// [`BackendSettings`] have an implementation, and the gateway never reads a stored value back.
pub trait SecretWriter: Send + Sync {
    fn write<'a>(
        &'a self,
        target: &'a StorageTarget,
        path: &'a str,
        value: &'a SecretValue,
    ) -> futures_util::future::BoxFuture<'a, Result<(), SecretWriteError>>;
}
