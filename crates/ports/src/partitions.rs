//! Range-partition maintenance of the ledger tables (design §8.16, §8.7.1; plan D23, R3).
//!
//! Every write is one transaction of the implementation that starts with the lease's fence, so a
//! deposed leader can neither create, drop nor alert once a newer leader was elected. Ranges are
//! UTC months or UTC days (per table); each table also has a DEFAULT partition that should stay empty.

use std::future::Future;

use jiff::Timestamp;

use crate::jobs::{JobError, LeaderLease};

/// The width of one partition of a [`PartitionedTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Granularity {
    Month,
    Day,
}

impl Granularity {
    /// The argument `litellm_ensure_partitions` takes.
    pub fn as_str(&self) -> &'static str {
        match self {
            Granularity::Month => "month",
            Granularity::Day => "day",
        }
    }

    /// Digits of the date suffix of a partition name: `YYYYMM` or `YYYYMMDD`.
    pub fn suffix_digits(&self) -> u8 {
        match self {
            Granularity::Month => 6,
            Granularity::Day => 8,
        }
    }
}

/// A range-partitioned table with a DEFAULT partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PartitionedTable {
    /// `spend_events`, partitioned on `event_at` (`timestamptz`).
    SpendEvents,
    /// `billing_operations_archive`, partitioned on `request_month` (`date`).
    BillingArchive,
    /// `event_log`, partitioned on `event_day` (`date`).
    EventLog,
    /// `event_payloads`, partitioned on `event_day` (`date`).
    EventPayloads,
    /// `guardrail_results`, partitioned on `created_at` (`timestamptz`); dropped by retention days.
    GuardrailResults,
    /// `request_logs`, partitioned by day on `started_at` (`timestamptz`); dropped by retention days.
    RequestLogs,
    /// `request_log_bodies`, partitioned by day on `started_at` (`timestamptz`).
    RequestLogBodies,
    /// `request_rollups`, partitioned by month on `day` (`date`).
    RequestRollups,
    /// `tool_call_rollups`, partitioned by month on `day` (`date`).
    ToolCallRollups,
    /// `deployment_health_checks`, partitioned by month on `checked_at` (`timestamptz`).
    DeploymentHealthChecks,
}

impl PartitionedTable {
    /// Every partitioned table; partitions of each are created ahead (`spend_events` is dropped
    /// by retention months, the archive carries the tombstone fence, §8.7.1, and the event log
    /// tables are dropped only once every destination cursor passed them, §8.19.3).
    pub const ALL: [PartitionedTable; 5] = [
        PartitionedTable::SpendEvents,
        PartitionedTable::BillingArchive,
        PartitionedTable::EventLog,
        PartitionedTable::EventPayloads,
        PartitionedTable::GuardrailResults,
    ];

    /// The tables of the request log (design §8.26): pre-created and dropped by their own jobs,
    /// not by the ledger maintenance that walks `ALL`.
    pub const REQUEST_LOG: [PartitionedTable; 5] = [
        PartitionedTable::RequestLogs,
        PartitionedTable::RequestLogBodies,
        PartitionedTable::RequestRollups,
        PartitionedTable::ToolCallRollups,
        PartitionedTable::DeploymentHealthChecks,
    ];

    /// The parent table name; partitions are named `<name>_pYYYYMM` or `<name>_pYYYYMMDD`.
    pub fn name(&self) -> &'static str {
        match self {
            PartitionedTable::SpendEvents => "spend_events",
            PartitionedTable::BillingArchive => "billing_operations_archive",
            PartitionedTable::EventLog => "event_log",
            PartitionedTable::EventPayloads => "event_payloads",
            PartitionedTable::GuardrailResults => "guardrail_results",
            PartitionedTable::RequestLogs => "request_logs",
            PartitionedTable::RequestLogBodies => "request_log_bodies",
            PartitionedTable::RequestRollups => "request_rollups",
            PartitionedTable::ToolCallRollups => "tool_call_rollups",
            PartitionedTable::DeploymentHealthChecks => "deployment_health_checks",
        }
    }

    pub fn granularity(&self) -> Granularity {
        match self {
            PartitionedTable::SpendEvents
            | PartitionedTable::BillingArchive
            | PartitionedTable::GuardrailResults
            | PartitionedTable::RequestRollups
            | PartitionedTable::ToolCallRollups
            | PartitionedTable::DeploymentHealthChecks => Granularity::Month,
            PartitionedTable::EventLog
            | PartitionedTable::EventPayloads
            | PartitionedTable::RequestLogs
            | PartitionedTable::RequestLogBodies => Granularity::Day,
        }
    }

    /// The only partition names a drop may act on: `<name>_p` and the granularity's date suffix,
    /// as an anchored regular expression. Everything else is left alone or refused.
    pub fn partition_name_pattern(&self) -> String {
        format!(
            "^{}_p[0-9]{{{}}}$",
            self.name(),
            self.granularity().suffix_digits()
        )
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
    /// Creates the partitions of the current UTC month (day for day-partitioned tables) and the
    /// `ahead` months (days) after it that do not exist yet, returning how many were created.
    /// Fails as a whole when a period's rows already sit in the DEFAULT partition.
    fn ensure(
        &self,
        lease: &LeaderLease,
        t: PartitionedTable,
        ahead: i32,
    ) -> impl Future<Output = Result<i32, JobError>> + Send;

    /// Detaches and drops every partition whose upper bound is at or before `cutoff`,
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
