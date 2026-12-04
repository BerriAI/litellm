//! What the system administration resources read and write (design §8.11.8, §8.26.6; plan P10
//! Task 22): job runs, the warning acknowledgements, rows in the DEFAULT partitions, and the
//! in-process facts the warnings and dependency views are made of.

use std::future::Future;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::ids::InstanceId;

use crate::secrets::KekId;
use crate::tenancy::AuditEntry;

/// One row of `job_runs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobRunRow {
    pub job_name: String,
    pub leader_epoch: i64,
    pub leader_instance: Option<InstanceId>,
    pub elected_at: Option<Timestamp>,
    pub last_started_at: Option<Timestamp>,
    pub last_success_at: Option<Timestamp>,
    pub last_error: Option<String>,
    pub consecutive_failures: i32,
    pub total_failures: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AckKind {
    Ignore,
    Snooze,
}

impl AckKind {
    pub fn name(self) -> &'static str {
        match self {
            AckKind::Ignore => "ignore",
            AckKind::Snooze => "snooze",
        }
    }
}

/// An acknowledgement of one warning; it silences the warning until `until`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarningAck {
    pub warning_id: String,
    pub scope: String,
    pub kind: AckKind,
    pub until: Timestamp,
    pub acked_by: String,
}

/// The number of rows a DEFAULT partition holds; it should hold none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefaultPartitionRows {
    pub table: &'static str,
    pub rows: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SystemRepoError {
    /// The 30-day cap on an acknowledgement was exceeded.
    #[error("the acknowledgement lasts longer than allowed")]
    AckTooLong,
    #[error("database error: {0}")]
    Db(String),
}

pub trait SystemRepo: Send + Sync {
    fn job_runs(&self) -> impl Future<Output = Result<Vec<JobRunRow>, SystemRepoError>> + Send;

    fn default_partition_rows(
        &self,
    ) -> impl Future<Output = Result<Vec<DefaultPartitionRows>, SystemRepoError>> + Send;

    /// The acknowledgements still in force at `now`.
    fn active_acks(
        &self,
        now: Timestamp,
    ) -> impl Future<Output = Result<Vec<WarningAck>, SystemRepoError>> + Send;

    /// Stores the acknowledgement (replacing an earlier one of the same warning and scope) and
    /// audits it in the same transaction.
    fn put_ack(
        &self,
        audit: &AuditEntry,
        ack: &WarningAck,
    ) -> impl Future<Output = Result<(), SystemRepoError>> + Send;
}

/// Whether one dependency answered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DependencyStatus {
    pub name: &'static str,
    pub configured: bool,
    /// `None`: not tested by this call.
    pub reachable: Option<bool>,
    pub latency_ms: Option<u64>,
    /// The failure class of a probe that failed (never a message of the backend); `None` when it
    /// succeeded or was not run.
    pub error_class: Option<&'static str>,
    /// What the answer rests on: `live` (the dependency itself answered), `canary` (a configured
    /// reference was resolved through the backend) or `configuration_only` (nothing was asked of
    /// the dependency, so `reachable` is never set).
    pub basis: &'static str,
}

/// The in-process facts of this instance. Backends are reached only at the addresses of the
/// bootstrap configuration; nothing here takes a target from a request.
pub trait SystemProbe: Send + Sync {
    fn license_expires_at(&self) -> Option<Timestamp>;

    /// Redis is not reachable and the instance serves degraded.
    fn redis_degraded(&self) -> bool;

    fn break_glass_enabled(&self) -> bool;

    /// Request log rows dropped since start; `None` while the request log pipeline is absent.
    fn dropped_request_logs(&self) -> Option<u64>;

    /// The KEKs of the bootstrap configuration this instance holds.
    fn loaded_keks(&self) -> Vec<KekId>;

    fn egress_ips(&self) -> Vec<String>;

    /// PostgreSQL, Redis and OpenTelemetry; with `test`, each is probed now.
    fn dependencies(&self, test: bool) -> BoxFuture<'_, Vec<DependencyStatus>>;

    /// The secret backends of the bootstrap configuration; with `test`, each is probed now.
    fn secret_backends(&self, test: bool) -> BoxFuture<'_, Vec<DependencyStatus>>;

    /// How long a heartbeat counts as live.
    fn heartbeat_ttl(&self) -> std::time::Duration;
}
