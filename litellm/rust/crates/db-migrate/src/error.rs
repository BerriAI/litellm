use std::{io, path::PathBuf, time::Duration};

use crate::DbError;

/// Separates retryable connection failures, states an operator must resolve, and failures of one migration.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("the migration connection cannot enforce {setting}, remove it to migrate")]
    Unenforceable { setting: &'static str },
    #[error("could not reach the migration database")]
    Connection(#[source] DbError),
    #[error("the migration database does not exist")]
    MissingDatabase(#[source] DbError),
    #[error("migration deploy timed out")]
    Timeout,
    #[error("timed out after {waited:?} waiting for another migration to release the lock")]
    LockTimeout { waited: Duration },
    #[error("the migration writer reached a different PostgreSQL server than the coordinator")]
    TargetMismatch,
    #[error("the migration writer does not keep schema {schema} on its search path")]
    UnpinnedSchema { schema: String },
    #[error("database schema {schema} has tables but no migration history")]
    ExistingSchema { schema: String },
    #[error(
        "migration {name} is recorded with checksum {recorded} but its file has checksum {actual}"
    )]
    UnrecognizedChecksum {
        name: String,
        recorded: String,
        actual: String,
    },
    #[error("migration {name} started at {started_at} has no completion record: {logs}")]
    Unfinished {
        name: String,
        started_at: String,
        logs: String,
    },
    #[error("migration {name} failed")]
    MigrationFailed { name: String, source: DbError },
    #[error("migration did not create index {schema}.{index} on {table}")]
    MissingIndex {
        schema: String,
        index: &'static str,
        table: &'static str,
    },
    #[error("migration history {0}")]
    Ledger(LedgerFault),
    #[error("migration bookkeeping statement failed")]
    Query(#[source] DbError),
    #[error("could not read {}", path.display())]
    Read { path: PathBuf, source: io::Error },
    #[error("{} has no migration.sql", directory.display())]
    MissingScript { directory: PathBuf },
    #[error("invalid migration name {name:?}")]
    InvalidName { name: String },
    #[error("this build ships no migration {name}")]
    UnknownMigration { name: String },
    #[error("migration {name} is not UTF-8")]
    NotUtf8 { name: String },
}

/// Why the history table did not take a write the engine expected it to take.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LedgerFault {
    #[error("did not record the start of the attempt")]
    StartNotRecorded,
    #[error("changed before the migration SQL could run")]
    ClaimLost,
    #[error("did not record the completed SQL step")]
    CheckpointLost,
    #[error("did not mark the migration finished")]
    FinishLost,
    #[error("did not record the resolution")]
    ResolutionNotRecorded,
    #[error("has no unfinished attempt to roll back")]
    NothingToRollBack,
    #[error("returned a row the engine cannot read")]
    MalformedRow,
}

impl From<LedgerFault> for Error {
    fn from(fault: LedgerFault) -> Self {
        Self::Ledger(fault)
    }
}
