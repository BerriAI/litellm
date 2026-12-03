//! Contracts of the adaptive router's persisted state (design §8.24.4): the posterior deltas of
//! the bandit cells and the counters of the session snapshots. Only deltas are stored; the prior
//! is computed again on load.

use std::future::Future;

use litellm_domain::ids::{OrgId, RouterProfileId};
use litellm_domain::smart_routing::adaptive::request_type::RequestType;
use litellm_domain::smart_routing::adaptive::signals::Signals;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AdaptiveStoreError {
    #[error("adaptive router storage failed: {0}")]
    Db(String),
    #[error("stored adaptive router data is unreadable: {0}")]
    Corrupt(String),
}

/// One accepted update of one cell: the model is named by its group name, which the store
/// resolves in the owner scope of the profile.
#[derive(Debug, Clone, PartialEq)]
pub struct CellDelta {
    pub profile: RouterProfileId,
    pub request_type: RequestType,
    pub model: String,
    pub alpha: f64,
    pub beta: f64,
}

/// What a flush did with its updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FlushReport {
    pub applied: u64,
    /// Updates that would have taken a cell past the sample cap.
    pub dropped_over_cap: u64,
    /// Updates whose model group no longer exists for the profile.
    pub unknown_model: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StoredCell {
    pub request_type: RequestType,
    pub model: String,
    pub alpha_delta: f64,
    pub beta_delta: f64,
    pub total_samples: u64,
}

/// Counters of the session snapshots of one model, summed; no content is stored.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SessionTotals {
    pub model: String,
    pub sessions: u64,
    pub misalignment: u64,
    pub stagnation: u64,
    pub disengagement: u64,
    pub satisfaction: u64,
    pub failure: u64,
    pub loops: u64,
    pub exhaustion: u64,
}

/// What one turn adds to the counter snapshot of one model in one session. The snapshot never
/// holds content. `turn` is the index of the turn in the session; the row keeps the highest.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionWrite {
    pub profile: RouterProfileId,
    pub org: OrgId,
    pub session_hash: String,
    /// The model group name, resolved in the owner scope of the profile.
    pub model: String,
    pub request_type: RequestType,
    pub signals: Signals,
    /// 1 when this model produced the reply of the turn, 0 when the write is only feedback on an
    /// earlier reply.
    pub turns: u32,
    pub turn: u32,
    pub clean_credit_awarded: bool,
    /// The status of a call that failed, kept as the last one the session ended with.
    pub terminal_status: Option<u16>,
}

pub trait AdaptiveStore: Send + Sync {
    /// Adds the updates, in order, to the cells in one transaction: an add is commutative, so
    /// instances never conflict, and an update past the sample cap is dropped.
    fn flush_cells(
        &self,
        deltas: &[CellDelta],
    ) -> impl Future<Output = Result<FlushReport, AdaptiveStoreError>> + Send;

    fn cells(
        &self,
        profile: RouterProfileId,
    ) -> impl Future<Output = Result<Vec<StoredCell>, AdaptiveStoreError>> + Send;

    fn session_totals(
        &self,
        profile: RouterProfileId,
    ) -> impl Future<Output = Result<Vec<SessionTotals>, AdaptiveStoreError>> + Send;

    /// Adds a turn to the session snapshot; `true` when a row was written.
    fn record_session(
        &self,
        write: &SessionWrite,
    ) -> impl Future<Output = Result<bool, AdaptiveStoreError>> + Send;
}
