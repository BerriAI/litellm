//! Asynchronous spend exports (design §8.11 exports, §8.16; plan P10 Task 25, OD-6, OD-7): the
//! job rows, the chunks of their artifacts and the encoders that make the chunks.
//!
//! An artifact is one gzip stream (several members, one per chunk) of a CSV or parquet file; a
//! chunk is at most 8 MiB. Any instance streams an artifact by reading its chunks in `seq` order.

use std::future::Future;

use litellm_domain::ids::OrgId;
use litellm_domain::money::Money;
use ulid::Ulid;

use crate::idempotency::IdempotencyKey;
use crate::jobs::{JobError, LeaderLease};
use crate::tenancy::AuditEntry;

/// The largest stored chunk (the DDL check).
pub const MAX_CHUNK_BYTES: usize = 8 * 1024 * 1024;
/// How long an artifact is kept after the request.
pub const ARTIFACT_RETENTION_DAYS: i64 = 7;
/// The most exports of one organization that are queued or running at once (OD-6).
pub const MAX_ACTIVE_PER_ORG: i64 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Csv,
    Parquet,
}

impl ExportFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            ExportFormat::Csv => "csv",
            ExportFormat::Parquet => "parquet",
        }
    }

    pub fn parse(text: &str) -> Option<ExportFormat> {
        match text {
            "csv" => Some(ExportFormat::Csv),
            "parquet" => Some(ExportFormat::Parquet),
            _ => None,
        }
    }
}

/// A request to export one organization's rollup rows of the UTC days `[from, to)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewExport {
    pub id: Ulid,
    pub org: OrgId,
    /// `user:<ulid>`, `key:<ulid>`, ... as `idempotency_keys.principal_id`.
    pub requested_by: String,
    pub format: ExportFormat,
    /// `YYYY-MM-DD`.
    pub from: String,
    /// `YYYY-MM-DD`, exclusive.
    pub to: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportView {
    pub id: Ulid,
    pub org: Option<OrgId>,
    pub requested_by: String,
    pub format: String,
    pub from: String,
    pub to: String,
    pub state: String,
    pub row_count: i64,
    pub byte_count: i64,
    pub error_code: Option<String>,
    pub created_at: String,
    pub finished_at: Option<String>,
    pub expires_at: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CreateOutcome {
    Created(ExportView),
    /// The same request already created this export.
    Replayed(ExportView),
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ExportError {
    #[error("the organization already has the most exports it may run at once")]
    TooManyActive,
    #[error("the idempotency key was used with a different request")]
    IdempotencyMismatch,
    /// A request with this key has not finished.
    #[error("a request with this idempotency key is still running")]
    InProgress,
    #[error("a deposed leader may not write")]
    Fenced(JobError),
    #[error("export persistence failed: {0}")]
    Persistence(String),
}

/// What the HTTP side needs: create, read and stream.
pub trait SpendExportRepo: Send + Sync {
    /// Creates a queued export and takes the idempotency slot of `idem` in the same transaction,
    /// after checking the organization's active exports under a per-organization lock; writes the
    /// audit row `spend_export.create`.
    fn create(
        &self,
        new: &NewExport,
        idem: &IdempotencyKey,
        audit: &AuditEntry,
    ) -> impl Future<Output = Result<CreateOutcome, ExportError>> + Send;

    fn get(&self, id: Ulid)
    -> impl Future<Output = Result<Option<ExportView>, ExportError>> + Send;

    /// The chunk `seq` of a succeeded, unexpired export; `None` past the last chunk.
    fn chunk(
        &self,
        id: Ulid,
        seq: i32,
    ) -> impl Future<Output = Result<Option<Vec<u8>>, ExportError>> + Send;
}

/// One export row: an organization-team rollup of one day, resource and provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportRow {
    pub org_id: String,
    pub team_id: String,
    pub day: String,
    pub resource_kind: String,
    pub resource_id: String,
    pub provider: String,
    pub cost: Money,
    pub metered_only_cost: Money,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub requests: i64,
}

impl ExportRow {
    /// The primary-key position of the row in the rollup table.
    pub fn position(&self) -> ExportPosition {
        ExportPosition {
            scope_id: format!("{}:{}", self.org_id, self.team_id),
            day: self.day.clone(),
            resource_kind: self.resource_kind.clone(),
            resource_id: self.resource_id.clone(),
            provider: self.provider.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportPosition {
    pub scope_id: String,
    pub day: String,
    pub resource_kind: String,
    pub resource_id: String,
    pub provider: String,
}

/// A queued export a run took.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClaimedExport {
    pub id: Ulid,
    pub org: OrgId,
    pub format: ExportFormat,
    pub from: String,
    pub to: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExportEnd {
    Succeeded { rows: i64, bytes: i64 },
    Failed { code: &'static str },
}

/// The leader-side store of the export jobs; every write starts with the lease's fence.
pub trait SpendExportJobRepo: Send + Sync {
    /// Puts the exports a deposed leader left `running` back to `queued` and drops their partial
    /// chunks; returns how many.
    fn requeue_running(
        &self,
        lease: &LeaderLease,
    ) -> impl Future<Output = Result<u64, ExportError>> + Send;

    fn claim_next(
        &self,
        lease: &LeaderLease,
    ) -> impl Future<Output = Result<Option<ClaimedExport>, ExportError>> + Send;

    /// Up to `limit` rows after `after`, read from the replica when one is configured.
    fn read_rows(
        &self,
        export: &ClaimedExport,
        after: Option<&ExportPosition>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<ExportRow>, ExportError>> + Send;

    /// Stores one chunk of a `running` export.
    fn append_chunk(
        &self,
        lease: &LeaderLease,
        id: Ulid,
        seq: i32,
        content: &[u8],
    ) -> impl Future<Output = Result<(), ExportError>> + Send;

    /// Ends a `running` export; a failure also drops its chunks.
    fn finish(
        &self,
        lease: &LeaderLease,
        id: Ulid,
        end: &ExportEnd,
    ) -> impl Future<Output = Result<(), ExportError>> + Send;

    /// Drops the chunks of finished exports whose `expires_at` has passed and marks them
    /// `expired`; returns how many exports.
    fn expire(&self, lease: &LeaderLease) -> impl Future<Output = Result<u64, ExportError>> + Send;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("export encoding failed: {0}")]
pub struct ExportEncodeError(pub String);

/// Turns rows into gzip chunks of at most [`MAX_CHUNK_BYTES`].
pub trait ExportEncoder: Send {
    /// The chunks completed by these rows.
    fn push(&mut self, rows: &[ExportRow]) -> Result<Vec<Vec<u8>>, ExportEncodeError>;

    /// The last chunks: whatever the file still needs (the trailer of a parquet file, the header
    /// of a CSV with no rows).
    fn finish(self: Box<Self>) -> Result<Vec<Vec<u8>>, ExportEncodeError>;
}

pub trait ExportEncoders: Send + Sync {
    fn encoder(&self, format: ExportFormat) -> Result<Box<dyn ExportEncoder>, ExportEncodeError>;
}
