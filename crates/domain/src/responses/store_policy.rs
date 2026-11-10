//! Team data-retention control for stored Responses (design §8.15; plan OD-4): persisted as
//! `teams.store_policy` jsonb `{"mode":"honor"|"force_false","max_retention_days":N}`, NULL meaning
//! `honor` with the default retention.

use jiff::SignedDuration;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoreMode {
    Honor,
    ForceFalse,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StorePolicyError {
    #[error("max_retention_days must be at least 1")]
    ZeroRetentionCap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawStorePolicy")]
pub struct StorePolicy {
    mode: StoreMode,
    max_retention_days: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawStorePolicy {
    mode: StoreMode,
    #[serde(default)]
    max_retention_days: Option<u32>,
}

impl TryFrom<RawStorePolicy> for StorePolicy {
    type Error = StorePolicyError;

    fn try_from(raw: RawStorePolicy) -> Result<StorePolicy, StorePolicyError> {
        StorePolicy::new(raw.mode, raw.max_retention_days)
    }
}

impl StorePolicy {
    pub fn new(
        mode: StoreMode,
        max_retention_days: Option<u32>,
    ) -> Result<StorePolicy, StorePolicyError> {
        if max_retention_days == Some(0) {
            return Err(StorePolicyError::ZeroRetentionCap);
        }
        Ok(StorePolicy {
            mode,
            max_retention_days,
        })
    }

    pub fn mode(&self) -> StoreMode {
        self.mode
    }

    pub fn max_retention_days(&self) -> Option<u32> {
        self.max_retention_days
    }
}

impl Default for StorePolicy {
    fn default() -> StorePolicy {
        StorePolicy {
            mode: StoreMode::Honor,
            max_retention_days: None,
        }
    }
}

/// Whether the gateway keeps the body. `force_false` wins over a client `store=true`; a client that
/// says nothing gets the OpenAI default (`true`).
pub fn effective_store(requested: Option<bool>, policy: &StorePolicy) -> bool {
    match policy.mode {
        StoreMode::ForceFalse => false,
        StoreMode::Honor => requested.unwrap_or(true),
    }
}

/// How long a stored resource lives: the default, shortened to the team cap when that is lower.
pub fn retention(policy: &StorePolicy, default: SignedDuration) -> SignedDuration {
    match policy.max_retention_days {
        Some(days) => default.min(SignedDuration::from_hours(24 * i64::from(days))),
        None => default,
    }
}
