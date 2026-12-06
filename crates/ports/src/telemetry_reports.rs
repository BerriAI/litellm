//! Storage of the product telemetry reports (design §8.23.12, ruling 130): the table
//! `telemetry_reports` is cleaned by its retention in the daily platform retention job (§8.16).

use std::future::Future;

use crate::jobs::{LeaderEpoch, LeaderLease};
use jiff::Timestamp;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TelemetryReportStoreError {
    /// A newer leader was elected; nothing was removed.
    #[error("leader epoch {mine} is stale, the current epoch is {current}")]
    Fenced {
        mine: LeaderEpoch,
        current: LeaderEpoch,
    },
    #[error("telemetry report storage failed: {0}")]
    Db(String),
}

pub trait TelemetryReportStore: Send + Sync {
    /// Removes the reports created before `cutoff` as the leader holding `lease`, and returns
    /// how many were removed.
    fn purge_before(
        &self,
        lease: &LeaderLease,
        cutoff: Timestamp,
    ) -> impl Future<Output = Result<u64, TelemetryReportStoreError>> + Send;
}
