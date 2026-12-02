//! Reads of the smart router's session rollups (design §8.24.7). The rollup rows are written
//! asynchronously from the `usage` events; a read sees what was flushed.

use std::future::Future;

use litellm_domain::ids::{ApiKeyId, UserId};
use rust_decimal::Decimal;
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum InsightStoreError {
    #[error("smart router rollup storage failed: {0}")]
    Db(String),
    #[error("stored smart router rollup data is unreadable: {0}")]
    Corrupt(String),
}

/// Whose turns a rollup row holds: the key that ran them or the user.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RollupPrincipal {
    Key(ApiKeyId),
    User(UserId),
}

/// One session as the rollup holds it.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionRollup {
    pub router: String,
    pub router_type: String,
    pub turns: u64,
    pub last_model: String,
    pub cost: Decimal,
    pub saved_cost: Decimal,
    pub estimated_turns: u64,
    pub estimated_actual_cost: Decimal,
    pub estimated_saved_cost: Decimal,
    pub baseline_models: Value,
}

pub trait SmartInsightRepo: Send + Sync {
    /// The most recently active rollup of `session_hash` under `principal`; `None` when no turn
    /// of it was flushed yet. Rows of other principals are out of reach.
    fn session(
        &self,
        principal: RollupPrincipal,
        session_hash: &str,
    ) -> impl Future<Output = Result<Option<SessionRollup>, InsightStoreError>> + Send;
}
