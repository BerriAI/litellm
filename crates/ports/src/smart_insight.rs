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

/// Which turns a benchmark counts: the days (UTC, both inclusive) and optionally one key or one
/// user.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BenchmarkWindow {
    pub start: jiff::civil::Date,
    pub end: jiff::civil::Date,
    pub key: Option<ApiKeyId>,
    pub user: Option<UserId>,
}

/// What the rollups hold for one router group over a window: money and turns from the days of the
/// window, session shape and caching from every session that overlaps it, whole.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupBenchmark {
    pub router: String,
    pub router_type: String,
    pub turns: u64,
    pub total_tokens: u64,
    pub token_recorded_turns: u64,
    pub cost: Decimal,
    pub saved_cost: Decimal,
    pub estimated_turns: u64,
    pub estimated_actual_cost: Decimal,
    pub estimated_saved_cost: Decimal,
    pub classifier_cost: Decimal,
    pub classifier_cost_recorded_turns: u64,
    pub sessions: u64,
    pub session_turns: u64,
    pub session_seconds: f64,
    pub session_tokens: u64,
    pub unordered_turns: u64,
    pub covered_turns: u64,
    pub cache_hits: u64,
    pub same_turns: u64,
    pub same_hits: u64,
    pub first_visit_turns: u64,
    pub first_visit_hits: u64,
    pub return_turns: u64,
    pub return_hits: u64,
    pub return_expired_misses: u64,
    pub return_within_ttl_misses: u64,
    pub ttl_5m_turns: u64,
    pub ttl_1h_turns: u64,
    pub tier_turns: Value,
}

pub trait SmartBenchmarkRepo: Send + Sync {
    /// The router groups that use `profile`, each with its figures for the window (zero for a
    /// group with no traffic).
    fn benchmarks(
        &self,
        profile: litellm_domain::ids::RouterProfileId,
        window: &BenchmarkWindow,
    ) -> impl Future<Output = Result<Vec<GroupBenchmark>, InsightStoreError>> + Send;
}
