//! The writer side of the smart router rollups (design §8.24.7): one settled user turn of a
//! routed request is folded into the session rollup of its key and of its user and into the
//! daily rollup of its key, in one transaction, once.

use std::future::Future;

use crate::jobs::{LeaderEpoch, LeaderLease};
use jiff::Timestamp;
use litellm_domain::ids::{ApiKeyId, EventId, ModelGroupId, OrgId, UserId};
use litellm_domain::smart_routing::rollup::CacheFacts;
use rust_decimal::Decimal;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RollupStoreError {
    /// A newer leader was elected; nothing was removed.
    #[error("leader epoch {mine} is stale, the current epoch is {current}")]
    Fenced {
        mine: LeaderEpoch,
        current: LeaderEpoch,
    },
    #[error("smart router rollup storage failed: {0}")]
    Db(String),
    #[error("stored smart router rollup data is unreadable: {0}")]
    Corrupt(String),
}

/// What the `usage` event of a turn says. The routing decision, the baseline cost and the saving
/// are read from the settled `spend_events` row of the same event by the store.
#[derive(Debug, Clone, PartialEq)]
pub struct RollupTurn {
    pub event_id: EventId,
    pub event_at: Timestamp,
    pub org: OrgId,
    pub key: Option<ApiKeyId>,
    pub user: Option<UserId>,
    /// The session id as stored (bounded); `None` writes the daily rollup only.
    pub session: Option<String>,
    pub served_group: ModelGroupId,
    pub cache: CacheFacts,
    pub total_tokens: u64,
    pub cost: Decimal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnOutcome {
    Applied,
    /// The request carries no routing decision of a router that is rolled up.
    NotRouted,
    /// The event was folded before.
    Duplicate,
}

pub trait SmartRollupStore: Send + Sync {
    fn apply_turn(
        &self,
        turn: &RollupTurn,
    ) -> impl Future<Output = Result<TurnOutcome, RollupStoreError>> + Send;

    /// Forgets the folded-event markers older than `cutoff`, as the leader holding `lease`.
    fn purge_applied_before(
        &self,
        lease: &LeaderLease,
        cutoff: Timestamp,
    ) -> impl Future<Output = Result<u64, RollupStoreError>> + Send;
}
