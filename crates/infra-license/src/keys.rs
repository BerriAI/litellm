use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use ed25519_dalek::VerifyingKey;
use jiff::Timestamp;
use litellm_domain::license::document::KeyPurpose;
use litellm_ports::license::LicenseRejection;
use sha2::{Digest, Sha256};

/// Production verification keys (plan D8). Empty until the production key list is provided,
/// so no license verifies and every deployment runs as community.
const EMBEDDED: &[TrustedKey] = &[];
/// Leaked keys: listing a key here is the only way to distrust it (§8.17.11).
const REVOKED_KEY_IDS: &[&str] = &[];

/// One trusted public key. `issued_at` of a document it signs must lie in
/// `[window_from, window_until)`; `window_until = None` leaves the window open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustedKey {
    pub key_id: Cow<'static, str>,
    pub purpose: KeyPurpose,
    pub public_key: [u8; 32],
    pub window_from: Timestamp,
    pub window_until: Option<Timestamp>,
}

impl TrustedKey {
    pub(crate) fn window_contains(&self, issued_at: Timestamp) -> bool {
        issued_at >= self.window_from && self.window_until.is_none_or(|until| issued_at < until)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KeySetError {
    #[error("duplicate key id `{0}`")]
    DuplicateKeyId(String),
    #[error("key `{0}` reuses the public key of another trusted key")]
    DuplicatePublicKey(String),
    #[error("key `{0}` is not a valid prime-order Ed25519 public key")]
    InvalidPublicKey(String),
    #[error("key `{0}` has an empty signing window")]
    EmptyWindow(String),
}

/// A trusted key whose public key decoded to a prime-order point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ValidKey {
    pub(crate) key: TrustedKey,
    pub(crate) verifying_key: VerifyingKey,
}

impl ValidKey {
    fn validate(key: TrustedKey) -> Result<ValidKey, KeySetError> {
        let id = || key.key_id.clone().into_owned();
        if key
            .window_until
            .is_some_and(|until| until <= key.window_from)
        {
            return Err(KeySetError::EmptyWindow(id()));
        }
        let verifying_key = VerifyingKey::from_bytes(&key.public_key)
            .ok()
            .filter(|k| !k.is_weak())
            .ok_or_else(|| KeySetError::InvalidPublicKey(id()))?;
        Ok(ValidKey { key, verifying_key })
    }
}

/// The set of keys a verifier trusts, plus the ids of revoked keys. Key ids and public keys
/// are unique across the set, so a license key can never also act as an SRL key (§8.17.11).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustedKeys {
    keys: BTreeMap<String, ValidKey>,
    revoked: BTreeSet<String>,
}

impl TrustedKeys {
    /// The key set compiled into the binary.
    pub fn embedded() -> TrustedKeys {
        Self::from_table(EMBEDDED, REVOKED_KEY_IDS)
    }

    /// The key set compiled into the binary, or why its table is invalid (the CI key gate).
    pub fn try_embedded() -> Result<TrustedKeys, KeySetError> {
        Self::try_from_table(EMBEDDED, REVOKED_KEY_IDS)
    }

    pub fn try_from_table(
        keys: &[TrustedKey],
        revoked: &[&str],
    ) -> Result<TrustedKeys, KeySetError> {
        let revoked = revoked.iter().map(|id| (*id).to_owned()).collect();
        Self::new(keys.to_vec(), revoked)
    }

    /// Builds a set from a static table, failing closed to the empty set (and logging ERROR)
    /// when the table is invalid: no trusted key means no license verifies (L-1).
    pub fn from_table(keys: &[TrustedKey], revoked: &[&str]) -> TrustedKeys {
        Self::try_from_table(keys, revoked).unwrap_or_else(|e| {
            tracing::error!(error = %e, "license key table is invalid; trusting no keys");
            TrustedKeys {
                keys: BTreeMap::new(),
                revoked: BTreeSet::new(),
            }
        })
    }

    pub fn new(keys: Vec<TrustedKey>, revoked: Vec<String>) -> Result<TrustedKeys, KeySetError> {
        let (by_id, _) = keys.into_iter().try_fold(
            (BTreeMap::new(), BTreeSet::new()),
            |(mut by_id, mut public_keys), key| {
                let valid = ValidKey::validate(key)?;
                let id = valid.key.key_id.clone().into_owned();
                if !public_keys.insert(valid.key.public_key) {
                    return Err(KeySetError::DuplicatePublicKey(id));
                }
                match by_id.insert(id.clone(), valid) {
                    Some(_) => Err(KeySetError::DuplicateKeyId(id)),
                    None => Ok((by_id, public_keys)),
                }
            },
        )?;
        Ok(TrustedKeys {
            keys: by_id,
            revoked: revoked.into_iter().collect(),
        })
    }

    /// The validated keys, ordered by key id.
    pub fn entries(&self) -> impl Iterator<Item = &TrustedKey> {
        self.keys.values().map(|valid| &valid.key)
    }

    /// `hex(sha256(public_key))` of every key in the set.
    pub fn fingerprints(&self) -> BTreeSet<String> {
        self.keys
            .values()
            .map(|valid| hex::encode(Sha256::digest(valid.key.public_key)))
            .collect()
    }

    pub(crate) fn lookup(&self, key_id: &str) -> Result<&ValidKey, LicenseRejection> {
        if self.revoked.contains(key_id) {
            return Err(LicenseRejection::RevokedKey);
        }
        self.keys.get(key_id).ok_or(LicenseRejection::UnknownKey)
    }
}
