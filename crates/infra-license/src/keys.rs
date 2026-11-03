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

    /// The decoded key, or `None` for an encoding that is not a point or is of small order.
    pub(crate) fn verifying_key(&self) -> Option<VerifyingKey> {
        VerifyingKey::from_bytes(&self.public_key)
            .ok()
            .filter(|key| !key.is_weak())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KeySetError {
    #[error("duplicate key id `{0}`")]
    DuplicateKeyId(String),
    #[error("key `{0}` has an empty signing window")]
    EmptyWindow(String),
}

/// The set of keys a verifier trusts, plus the ids of revoked keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustedKeys {
    keys: BTreeMap<String, TrustedKey>,
    revoked: BTreeSet<String>,
}

impl TrustedKeys {
    /// The key set compiled into the binary. A malformed table fails closed to the empty set.
    pub fn embedded() -> TrustedKeys {
        let revoked = REVOKED_KEY_IDS.iter().map(|id| (*id).to_owned()).collect();
        Self::new(EMBEDDED.to_vec(), revoked).unwrap_or_else(|e| {
            tracing::error!(error = %e, "embedded license key table is invalid; trusting no keys");
            TrustedKeys {
                keys: BTreeMap::new(),
                revoked: BTreeSet::new(),
            }
        })
    }

    pub fn new(keys: Vec<TrustedKey>, revoked: Vec<String>) -> Result<TrustedKeys, KeySetError> {
        let by_id = keys.into_iter().try_fold(BTreeMap::new(), |mut acc, key| {
            let id = key.key_id.clone().into_owned();
            if key
                .window_until
                .is_some_and(|until| until <= key.window_from)
            {
                return Err(KeySetError::EmptyWindow(id));
            }
            match acc.insert(id.clone(), key) {
                Some(_) => Err(KeySetError::DuplicateKeyId(id)),
                None => Ok(acc),
            }
        })?;
        Ok(TrustedKeys {
            keys: by_id,
            revoked: revoked.into_iter().collect(),
        })
    }

    /// `hex(sha256(public_key))` of every key in the set.
    pub fn fingerprints(&self) -> BTreeSet<String> {
        self.keys
            .values()
            .map(|key| hex::encode(Sha256::digest(key.public_key)))
            .collect()
    }

    pub(crate) fn lookup(&self, key_id: &str) -> Result<&TrustedKey, LicenseRejection> {
        if self.revoked.contains(key_id) {
            return Err(LicenseRejection::RevokedKey);
        }
        self.keys.get(key_id).ok_or(LicenseRejection::UnknownKey)
    }
}
