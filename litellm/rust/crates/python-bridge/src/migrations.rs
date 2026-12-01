//! Runs the PostgreSQL migration engine for the proxy and its migration job. Rust resolves the URLs, reads the
//! timeouts from the environment and connects with SQLx itself, so Python passes settings, never a connection. The engine runs on a runtime that lives only
//! for the call, so the proxy can still fork its workers after migrating at startup.

use std::{future::Future, path::PathBuf, time::Duration};

use litellm_db::ClientIdentity;
use litellm_db_migrate::{
    BuildSettings, Error, PrismaFolder, REQUEST_LOG_INDEXES, SqlxConnector, Startup, Target,
    Timeouts,
};
use litellm_db_resolve::{Limits, Overlay, Rule, WRITER_URL};
use litellm_env::ProcessEnvironment;
use litellm_error::Report;
use litellm_host_python::{release_gil, run_isolated};
use pyo3::{
    create_exception,
    exceptions::{PyOSError, PyRuntimeError, PyValueError},
    prelude::*,
};

create_exception!(
    _native,
    RustMigrationError,
    PyRuntimeError,
    "A migration did not complete. Args are (kind, message, migration, sqlstate, started_at, logs, database), the middle four None \
     unless the kind carries them, then the database. logs is the server's message for a failed migration."
);

/// The failure classes Python handles differently.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
enum Kind {
    #[strum(serialize = "connection")]
    Connection,
    #[strum(serialize = "missing_database")]
    MissingDatabase,
    #[strum(serialize = "timeout")]
    Timeout,
    #[strum(serialize = "lock_timeout")]
    LockTimeout,
    #[strum(serialize = "writer_route")]
    WriterRoute,
    #[strum(serialize = "existing_schema")]
    ExistingSchema,
    #[strum(serialize = "unrecognized_checksum")]
    UnrecognizedChecksum,
    #[strum(serialize = "unfinished")]
    Unfinished,
    #[strum(serialize = "migration_failed")]
    MigrationFailed,
    #[strum(serialize = "history")]
    History,
    #[strum(serialize = "startup")]
    Startup,
}

/// Facts Python reads from a failure: the migration, its SQLSTATE, and the start time and logs of an unfinished attempt.
type Facts = (
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
);

/// The one mapping of an engine failure to the exception Python sees.
fn migration_failure(error: Error, database: Option<String>) -> PyErr {
    let message = Report::new(&error).to_string();
    let none = || (None, None, None, None);
    let (kind, facts): (Kind, Facts) = match error {
        Error::InvalidName { .. }
        | Error::UnknownMigration { .. }
        | Error::Unenforceable { .. } => {
            return PyValueError::new_err(message);
        }
        Error::Read { .. } | Error::MissingScript { .. } | Error::NotUtf8 { .. } => {
            return PyOSError::new_err(message);
        }
        Error::Connection(_) => (Kind::Connection, none()),
        Error::MissingDatabase(_) => (Kind::MissingDatabase, none()),
        Error::Timeout => (Kind::Timeout, none()),
        Error::LockTimeout { .. } => (Kind::LockTimeout, none()),
        Error::TargetMismatch | Error::UnpinnedSchema { .. } => (Kind::WriterRoute, none()),
        Error::ExistingSchema { .. } => (Kind::ExistingSchema, none()),
        Error::UnrecognizedChecksum { name, .. } => {
            (Kind::UnrecognizedChecksum, (Some(name), None, None, None))
        }
        Error::Unfinished {
            name,
            started_at,
            logs,
        } => (
            Kind::Unfinished,
            (Some(name), None, Some(started_at), Some(logs)),
        ),
        Error::MigrationFailed { name, source } => (
            Kind::MigrationFailed,
            (
                Some(name),
                source.sqlstate.map(|state| state.to_string()),
                None,
                Some(source.message),
            ),
        ),
        Error::MissingIndex { .. } | Error::Ledger(_) | Error::Query(_) => (Kind::History, none()),
        Error::BaselineRequired { .. }
        | Error::UnverifiedCompletion { .. }
        | Error::PermissionDenied { .. }
        | Error::Unrecoverable { .. }
        | Error::NoProgress { .. }
        | Error::CreateDatabase { .. } => (Kind::Startup, none()),
    };
    let kind: &'static str = kind.into();
    let (migration, sqlstate, started_at, logs) = facts;
    RustMigrationError::new_err((
        kind, message, migration, sqlstate, started_at, logs, database,
    ))
}

/// Why a migration call was refused before it started.
#[derive(Debug, thiserror::Error)]
enum Refused {
    #[error("migration timeouts must be finite and not negative")]
    Duration(#[source] std::time::TryFromFloatSecsError),
    #[error("migrations cannot run from inside a Tokio runtime")]
    InsideTokio,
    #[error("could not start the migration runtime")]
    Runtime(#[source] std::io::Error),
    #[error("invalid migration database settings")]
    Settings(#[source] litellm_db_resolve::Error),
}

impl From<Refused> for PyErr {
    fn from(refused: Refused) -> Self {
        let message = Report::new(&refused).to_string();
        match refused {
            Refused::Duration(_) | Refused::Settings(_) => PyValueError::new_err(message),
            Refused::InsideTokio | Refused::Runtime(_) => PyRuntimeError::new_err(message),
        }
    }
}

fn seconds(value: f64) -> Result<Duration, Refused> {
    Duration::try_from_secs_f64(value).map_err(Refused::Duration)
}

/// The URL the engine writes through and the schema it migrates. `DIRECT_URL` reaches the writer when a pooler sits
/// in front of `DATABASE_URL`, and the schema is always the one `DATABASE_URL` names, as with Prisma.
struct Database {
    url: String,
    direct_url: Option<String>,
    client_identity: Option<ClientIdentity>,
}

/// Why a call failed: before the engine ran, or inside it.
enum Failure {
    Refused(Refused),
    Engine(Error, Option<String>),
}

impl From<Failure> for PyErr {
    fn from(failure: Failure) -> Self {
        match failure {
            Failure::Refused(refused) => refused.into(),
            Failure::Engine(error, database) => migration_failure(error, database),
        }
    }
}

impl Database {
    async fn connect(self) -> Result<(SqlxConnector, String, String), Failure> {
        let writer = self.direct_url.as_deref().unwrap_or(&self.url);
        litellm_db_migrate::refuse_unenforceable(writer, &ProcessEnvironment)
            .map_err(|error| Failure::Engine(error, None))?;
        let schema = litellm_db_resolve::schema(WRITER_URL, &self.url)
            .map_err(|error| Failure::Refused(Refused::Settings(error)))?;
        let overlay = Overlay {
            limits: Limits {
                max_connections: Rule::OverUrl(2),
                acquire_timeout: Rule::UnderUrl(None),
                idle_timeout: Rule::UnderUrl(None),
                socket_timeout: Rule::UnderUrl(None),
            },
            unnamed_statements: false,
            session_timeouts: Vec::new(),
            client_identity: self.client_identity,
        };
        let (endpoint, ignored) = litellm_db_resolve::interpret(WRITER_URL, writer, &overlay)
            .await
            .map_err(|error| Failure::Refused(Refused::Settings(error)))?;
        for ignored in &ignored {
            tracing::warn!(
                setting = ignored.setting,
                consequence = ignored.consequence,
                "migration database setting ignored"
            );
        }
        Ok((
            SqlxConnector::new(endpoint.connect_options()),
            schema,
            endpoint.database,
        ))
    }
}

fn run<T, F>(py: Python<'_>, operation: F) -> PyResult<T>
where
    T: Send,
    F: Future<Output = Result<T, Failure>> + Send,
{
    if tokio::runtime::Handle::try_current().is_ok() {
        return Err(Refused::InsideTokio.into());
    }
    let logger = crate::logger::capture(py);
    Ok(
        release_gil(py, move || run_isolated(logger.instrument(operation)))
            .map_err(Refused::Runtime)??,
    )
}

/// Applies the migrations in `migrations_dir` that history does not record as finished, returning how many ran.
#[pyfunction]
#[pyo3(signature = (database_url, direct_url, migrations_dir, client_identity=None))]
pub(crate) fn migration_deploy(
    py: Python<'_>,
    database_url: String,
    direct_url: Option<String>,
    migrations_dir: PathBuf,
    #[pyo3(from_py_with = litellm_host_python::from_py_argument)] client_identity: Option<
        ClientIdentity,
    >,
) -> PyResult<usize> {
    let timeouts = Timeouts::from_env(&ProcessEnvironment);
    let database = Database {
        url: database_url,
        direct_url,
        client_identity,
    };
    run(py, async move {
        let (connector, schema, database_name) = database.connect().await?;
        let target = Target {
            schema: &schema,
            lock_timeout: timeouts.lock,
        };
        litellm_db_migrate::deploy(
            &connector,
            &PrismaFolder(&migrations_dir),
            &target,
            timeouts.deploy,
        )
        .await
        .map_err(|error| Failure::Engine(error, Some(database_name)))
    })
}

/// The whole startup migration: warns about a newer build, creates a missing database, deploys with retries and
/// recovery, repairs invalid indexes, then sets REPLICA IDENTITY FULL when `replica_identity` is set and builds the
/// request-log indexes when `build_indexes` is set. Whether the post-deploy steps all succeeded.
#[pyfunction]
#[pyo3(signature = (
    database_url, direct_url, migrations_dir, replica_identity, build_indexes, client_identity=None,
))]
pub(crate) fn migration_setup(
    py: Python<'_>,
    database_url: String,
    direct_url: Option<String>,
    migrations_dir: PathBuf,
    replica_identity: bool,
    build_indexes: bool,
    #[pyo3(from_py_with = litellm_host_python::from_py_argument)] client_identity: Option<
        ClientIdentity,
    >,
) -> PyResult<bool> {
    let timeouts = Timeouts::from_env(&ProcessEnvironment);
    let database = Database {
        url: database_url,
        direct_url,
        client_identity,
    };
    run(py, async move {
        let (connector, schema, database_name) = database.connect().await?;
        let startup = Startup {
            replica_identity_timeout: replica_identity.then_some(timeouts.replica_identity),
            index_build: build_indexes.then(|| BuildSettings::new(timeouts.data_check)),
            ..Startup::new(
                Target {
                    schema: &schema,
                    lock_timeout: timeouts.lock,
                },
                timeouts.deploy,
            )
        };
        litellm_db_migrate::run_startup(&connector, &PrismaFolder(&migrations_dir), &startup)
            .await
            .map_err(|error| Failure::Engine(error, Some(database_name)))
    })
}

/// Runs each pending migration in a transaction that always rolls back: whether every one applied, and the report.
#[pyfunction]
#[pyo3(signature = (database_url, direct_url, migrations_dir, client_identity=None))]
pub(crate) fn migration_dry_run(
    py: Python<'_>,
    database_url: String,
    direct_url: Option<String>,
    migrations_dir: PathBuf,
    #[pyo3(from_py_with = litellm_host_python::from_py_argument)] client_identity: Option<
        ClientIdentity,
    >,
) -> PyResult<(bool, String)> {
    let timeout = Timeouts::from_env(&ProcessEnvironment).deploy;
    let database = Database {
        url: database_url,
        direct_url,
        client_identity,
    };
    run(py, async move {
        let (connector, schema, database_name) = database.connect().await?;
        litellm_db_migrate::dry_run(&connector, &PrismaFolder(&migrations_dir), &schema, timeout)
            .await
            .map(|run| (run.ok(), run.report()))
            .map_err(|error| Failure::Engine(error, Some(database_name)))
    })
}

/// The indexes the migration job builds after the migrations: `(table, name, definition, partial)` each, where the
/// definition is what follows `ON <table>`.
#[pyfunction]
pub(crate) fn migration_request_log_indexes() -> Vec<(&'static str, &'static str, String, bool)> {
    REQUEST_LOG_INDEXES
        .iter()
        .map(|index| {
            (
                index.table,
                index.name,
                index.definition(),
                index.predicate().is_some(),
            )
        })
        .collect()
}

/// Builds the request-log indexes that are missing or invalid. Logs each failure instead of raising: whether every
/// index is in place.
#[pyfunction]
#[pyo3(signature = (database_url, direct_url, client_identity=None))]
pub(crate) fn migration_build_request_log_indexes(
    py: Python<'_>,
    database_url: String,
    direct_url: Option<String>,
    #[pyo3(from_py_with = litellm_host_python::from_py_argument)] client_identity: Option<
        ClientIdentity,
    >,
) -> PyResult<bool> {
    let settings = BuildSettings::new(Timeouts::from_env(&ProcessEnvironment).data_check);
    let database = Database {
        url: database_url,
        direct_url,
        client_identity,
    };
    run(py, async move {
        let (connector, schema, _) = database.connect().await?;
        Ok(litellm_db_migrate::build_all_request_log_indexes(&connector, &schema, settings).await)
    })
}

/// Rebuilds the LiteLLM indexes an interrupted concurrent build left invalid. Logs each failure instead of raising:
/// whether no invalid index remains.
#[pyfunction]
#[pyo3(signature = (database_url, direct_url, lock_timeout, client_identity=None))]
pub(crate) fn migration_repair_invalid_indexes(
    py: Python<'_>,
    database_url: String,
    direct_url: Option<String>,
    lock_timeout: f64,
    #[pyo3(from_py_with = litellm_host_python::from_py_argument)] client_identity: Option<
        ClientIdentity,
    >,
) -> PyResult<bool> {
    let lock_timeout = seconds(lock_timeout)?;
    let database = Database {
        url: database_url,
        direct_url,
        client_identity,
    };
    run(py, async move {
        let (connector, schema, _) = database.connect().await?;
        Ok(litellm_db_migrate::repair_invalid_indexes(&connector, &schema, lock_timeout).await)
    })
}

/// Sets REPLICA IDENTITY FULL on the LiteLLM tables. Logs a failure instead of raising: whether it applied.
#[pyfunction]
#[pyo3(signature = (database_url, direct_url, client_identity=None))]
pub(crate) fn migration_apply_replica_identity_full(
    py: Python<'_>,
    database_url: String,
    direct_url: Option<String>,
    #[pyo3(from_py_with = litellm_host_python::from_py_argument)] client_identity: Option<
        ClientIdentity,
    >,
) -> PyResult<bool> {
    let timeout = Timeouts::from_env(&ProcessEnvironment).replica_identity;
    let database = Database {
        url: database_url,
        direct_url,
        client_identity,
    };
    run(py, async move {
        let (connector, schema, _) = database.connect().await?;
        Ok(litellm_db_migrate::apply_replica_identity_full(&connector, &schema, timeout).await)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use litellm_db_migrate::{DbError, SqlState};
    use rstest::rstest;

    type Args = (
        String,
        String,
        Option<String>,
        Option<String>,
        Option<String>,
        Option<String>,
        Option<String>,
    );

    fn args(error: Error) -> Args {
        Python::initialize();
        Python::attach(|py| {
            let failure = migration_failure(error, Some("litellm".into()));
            assert!(failure.is_instance_of::<RustMigrationError>(py));
            failure
                .value(py)
                .getattr("args")
                .unwrap()
                .extract()
                .unwrap()
        })
    }

    #[rstest]
    fn a_failed_migration_carries_its_name_and_sqlstate() {
        let error = Error::MigrationFailed {
            name: "020_bad".into(),
            source: DbError {
                sqlstate: Some(SqlState::Other("42P01".into())),
                message: "relation \"missing\" does not exist".into(),
            },
        };
        let (kind, message, migration, sqlstate, started_at, logs, _) = args(error);
        assert_eq!(
            (kind.as_str(), migration, sqlstate, started_at, logs),
            (
                "migration_failed",
                Some("020_bad".into()),
                Some("42P01".into()),
                None,
                Some("relation \"missing\" does not exist".into())
            )
        );
        assert_eq!(
            message,
            "migration 020_bad failed: relation \"missing\" does not exist"
        );
    }

    #[rstest]
    fn an_unfinished_attempt_carries_its_start_and_logs() {
        let error = Error::Unfinished {
            name: "020_b".into(),
            started_at: "2026-01-01 00:00:00.000000+00:00".into(),
            logs: "PostgreSQL rolled back the migration transaction.".into(),
        };
        let (kind, _, migration, sqlstate, started_at, logs, _) = args(error);
        assert_eq!(
            (kind.as_str(), migration, sqlstate, started_at, logs),
            (
                "unfinished",
                Some("020_b".into()),
                None,
                Some("2026-01-01 00:00:00.000000+00:00".into()),
                Some("PostgreSQL rolled back the migration transaction.".into())
            )
        );
    }

    #[rstest]
    fn a_missing_database_names_the_database_to_create() {
        let error = Error::MissingDatabase(DbError {
            sqlstate: Some(SqlState::InvalidCatalogName),
            message: "database \"litellm\" does not exist".into(),
        });
        let (kind, _, _, _, _, _, database) = args(error);
        assert_eq!(
            (kind.as_str(), database.as_deref()),
            ("missing_database", Some("litellm"))
        );
    }

    #[rstest]
    #[case::connection(Error::Connection(DbError { sqlstate: None, message: "refused".into() }), "connection")]
    #[case::missing_database(Error::MissingDatabase(DbError { sqlstate: Some(SqlState::InvalidCatalogName), message: "no".into() }), "missing_database")]
    #[case::deadline(Error::Timeout, "timeout")]
    #[case::lock(Error::LockTimeout { waited: Duration::from_secs(1) }, "lock_timeout")]
    #[case::unpinned(Error::UnpinnedSchema { schema: "tenant".into() }, "writer_route")]
    #[case::existing(Error::ExistingSchema { schema: "public".into() }, "existing_schema")]
    #[case::checksum(Error::UnrecognizedChecksum { name: "010_a".into(), recorded: "a".into(), actual: "b".into() }, "unrecognized_checksum")]
    #[case::no_progress(Error::NoProgress { attempts: 4 }, "startup")]
    fn classifies_each_failure_python_handles(#[case] error: Error, #[case] kind: &str) {
        assert_eq!(args(error).0, kind);
    }

    #[rstest]
    #[case::unknown_migration(Error::UnknownMigration { name: "030_absent".into() })]
    #[case::unenforceable(Error::Unenforceable { setting: "channel_binding" })]
    fn a_setting_or_name_the_caller_gave_is_a_value_error(#[case] error: Error) {
        Python::initialize();
        Python::attach(|py| {
            assert!(migration_failure(error, None).is_instance_of::<PyValueError>(py));
        });
    }
}
