//! Stored Responses rules (design §8.15): item hashes, viewer access and the team store policy.

pub mod background;
mod store_policy;
mod visibility;

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};

pub use store_policy::{StoreMode, StorePolicy, StorePolicyError, effective_store, retention};
pub use visibility::{Access, Owner, Viewer, can_access, effective_state, owns_or_administers};

/// Which protocol created a stored resource (`responses.protocol`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseProtocol {
    Responses,
    Interactions,
}

persisted_names!(ResponseProtocol, name, {
    Responses => "responses",
    Interactions => "interactions",
});

/// The sha256 of one canonical item body: the dedup key of `response_items` within a team and
/// the element of `input_snapshot` and `output_items` (both persist it as lowercase hex).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ItemHash([u8; 32]);

impl ItemHash {
    pub fn of(content: &[u8]) -> ItemHash {
        ItemHash(Sha256::digest(content).into())
    }

    pub fn from_bytes(bytes: [u8; 32]) -> ItemHash {
        ItemHash(bytes)
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Display for ItemHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&hex::encode(self.0))
    }
}

impl fmt::Debug for ItemHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ItemHash({self})")
    }
}

/// A string that is not 64 hex characters.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("item hash must be 64 hex characters")]
pub struct ItemHashError;

impl FromStr for ItemHash {
    type Err = ItemHashError;

    fn from_str(s: &str) -> Result<ItemHash, ItemHashError> {
        let bytes = hex::decode(s).map_err(|_| ItemHashError)?;
        <[u8; 32]>::try_from(bytes)
            .map(ItemHash)
            .map_err(|_| ItemHashError)
    }
}

impl Serialize for ItemHash {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for ItemHash {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<ItemHash, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}
