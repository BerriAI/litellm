//! Range-partition maintenance of the ledger tables (design §8.16, §8.7.1; plan D23, R3).
//!
//! Every write is one transaction of the implementation that starts with the lease's fence, so a
//! deposed leader can neither create, drop nor alert once a newer leader was elected. Ranges are
//! UTC months; each table also has a DEFAULT partition that should stay empty.

use std::future::Future;

use jiff::Timestamp;

use crate::jobs::{JobError, LeaderLease};

/// A table partitioned by UTC month, with a DEFAULT partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PartitionedTable {
    /// `spend_events`, partitioned on `event_at` (`timestamptz`).
    SpendEvents,
    /// `billing_operations_archive`, partitioned on `request_month` (`date`).
    BillingArchive,
}

impl PartitionedTable {
    /// Every partitioned ledger table; partitions of each are created ahead (only
    /// `spend_events` is ever dropped: the archive carries the tombstone fence, §8.7.1).
    pub const ALL: [PartitionedTable; 2] = [
        PartitionedTable::SpendEvents,
        PartitionedTable::BillingArchive,
    ];

    /// The parent table name; partitions are named `<name>_pYYYYMM`.
    pub fn name(&self) -> &'static str {
        match self {
            PartitionedTable::SpendEvents => "spend_events",
            PartitionedTable::BillingArchive => "billing_operations_archive",
        }
    }
}

/// One monthly partition: its range `[from, to)` and its size on disk (indexes included).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartitionSize {
    pub from: Timestamp,
    pub to: Timestamp,
    pub bytes: u64,
}

pub trait PartitionMaintenanceRepo: Send + Sync {
    /// Creates the partitions of the current UTC month and the `ahead_months` months after it
    /// that do not exist yet, returning how many were created. Fails as a whole when a month's
    /// rows already sit in the DEFAULT partition.
    fn ensure(
        &self,
        lease: &LeaderLease,
        t: PartitionedTable,
        ahead_months: i32,
    ) -> impl Future<Output = Result<i32, JobError>> + Send;

    /// Detaches and drops every monthly partition whose upper bound is at or before `cutoff`,
    /// returning how many were dropped; the DEFAULT partition is never touched.
    fn drop_before(
        &self,
        lease: &LeaderLease,
        t: PartitionedTable,
        cutoff: Timestamp,
    ) -> impl Future<Output = Result<i32, JobError>> + Send;

    /// Rows in the DEFAULT partition of `t` (any row there is an alert, D23).
    fn default_rows(
        &self,
        t: PartitionedTable,
    ) -> impl Future<Output = Result<i64, JobError>> + Send;

    /// Writes the `ops` outbox alert for `rows` rows in the DEFAULT partition of `t`, at most
    /// one per table and UTC day.
    fn report_default_rows(
        &self,
        lease: &LeaderLease,
        t: PartitionedTable,
        rows: i64,
    ) -> impl Future<Output = Result<(), JobError>> + Send;

    /// The monthly partitions of `t`, oldest first.
    fn sizes(
        &self,
        t: PartitionedTable,
    ) -> impl Future<Output = Result<Vec<PartitionSize>, JobError>> + Send;

    /// The `event_at` of the earliest operation that is not final (reserved, dispatched,
    /// async_pending or uncertain); `None` when every operation is final.
    fn open_operation_floor(
        &self,
    ) -> impl Future<Output = Result<Option<Timestamp>, JobError>> + Send;
}
