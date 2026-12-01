use std::{io, path::PathBuf, time::Duration};

use crate::{
    BASELINE_REQUIRED, DbError, SqlState,
    timeouts::{DEPLOY_TIMEOUT_VARIABLE, LOCK_TIMEOUT_VARIABLE},
};

fn code(sqlstate: &Option<SqlState>) -> String {
    sqlstate
        .as_ref()
        .map_or_else(|| "no SQLSTATE".to_owned(), ToString::to_string)
}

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
    #[error(
        "timed out after {waited:?} waiting for another migration to release the lock. Check the running \
         migration or raise {LOCK_TIMEOUT_VARIABLE}"
    )]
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
    #[error("database schema {schema} has tables but no migration history. {BASELINE_REQUIRED}")]
    BaselineRequired { schema: String },
    #[error(
        "Migration completion could not be verified. LiteLLM startup has stopped.\n\nThe `{name}` migration started \
         at {started_at} failed. {logs}\n\nA migration has a start record but no successful completion record. \
         LiteLLM cannot determine whether its SQL committed from this record alone. Startup stopped to avoid \
         repeating or skipping database changes.\n\nBefore resolving, stop other migration runners and inspect \
         _prisma_migrations, the named migration.sql from this build, database logs, and the actual database objects \
         and data. Use the same database and this build's schema and migration files for recovery:\n- Only after \
         verifying every migration change is present, run prisma migrate resolve --applied <migration_name>, then \
         retry startup.\n- Only after verifying no migration changes remain (or fully undoing partial changes), run \
         prisma migrate resolve --rolled-back <migration_name>, then retry startup. This command updates history; it \
         does not undo SQL.\nIf the outcome remains uncertain, leave migration history unchanged and contact your \
         database administrator. Repeated restarts alone will not resolve this state."
    )]
    UnverifiedCompletion {
        name: String,
        started_at: String,
        logs: String,
    },
    #[error(
        "Database migration failed due to insufficient permissions. Migration {name} failed (42501)"
    )]
    PermissionDenied { name: String, source: DbError },
    #[error("Database migration failed and cannot be auto-recovered. Migration {name} failed ({})", code(&source.sqlstate))]
    Unrecoverable { name: String, source: DbError },
    #[error(
        "Database migration failed after {attempts} attempts that made no progress. Check database connectivity, load \
         and _prisma_migrations ledger state. If a migration hit SET LOCAL lock_timeout, check for long-running \
         transactions on the migrated tables. Raise {DEPLOY_TIMEOUT_VARIABLE} if the attempts timed out."
    )]
    NoProgress { attempts: u32 },
    #[error("could not create the missing database {database}")]
    CreateDatabase { database: String, source: DbError },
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
