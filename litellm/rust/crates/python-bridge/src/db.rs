use std::{
    sync::Arc,
    time::{Duration, UNIX_EPOCH},
};

use litellm_db::{Call, ClientIdentity, ConnectOptions, Observer, Outcome, Pools, QueryEvent};
use litellm_db_resolve::{
    Limits, Overlay, PRISMA_CONNECT_TIMEOUT_SECONDS, REPLICA_URL, Rule, WRITER_URL,
};
use litellm_host_python::PythonContext;
use litellm_secret_value::SecretValue;
use pyo3::{exceptions::PyValueError, prelude::*};

/// Prisma's own default, which the pool takes when the url pins no `pool_timeout`.
const PRISMA_POOL_TIMEOUT_SECONDS: f64 = 10.0;

const HEALTH_CHECK: Call = Call {
    call_type: "health_check",
    table: None,
    operation: None,
};

tokio::task_local! {
    static CALLER: PythonContext;
}

/// Runs `operation` as the Python caller's database work: each query it reports is recorded inside the caller's
/// `contextvars` context, so service logging parents the event under the caller's request span.
pub(crate) fn for_caller<F: Future>(
    py: Python<'_>,
    operation: F,
) -> PyResult<impl Future<Output = F::Output> + use<F>> {
    Ok(CALLER.scope(PythonContext::capture(py)?, operation))
}

struct PythonEvents(Arc<Py<PyAny>>);

impl Observer for PythonEvents {
    fn record(&self, event: QueryEvent) {
        let started_at = event
            .started_at
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        let failure = match event.outcome {
            Outcome::Succeeded => None,
            Outcome::Failed(message) => Some(message),
        };
        let args = (
            event.call.call_type,
            event.call.table,
            event.call.operation,
            started_at,
            event.duration.as_secs_f64(),
            failure,
        );
        let events = Arc::clone(&self.0);
        let caller = CALLER.try_with(PythonContext::clone).ok();
        Python::attach(|py| {
            let recorded = match caller {
                Some(context) => {
                    let events = Arc::clone(&events);
                    context
                        .enter(py, move |py| {
                            events.bind(py).call_method1("record", args).map(|_| ())
                        })
                        .and_then(|recorded| recorded)
                }
                None => events.bind(py).call_method1("record", args).map(|_| ()),
            };
            if let Err(error) = recorded {
                error.write_unraisable(py, Some(events.bind(py)));
            }
        });
    }
}

/// The Rust pool's endpoint for the url Prisma connects with.
#[pyclass(frozen, name = "DatabaseEndpoint")]
pub(crate) struct DatabaseEndpoint(ConnectOptions);

#[pymethods]
impl DatabaseEndpoint {
    /// `max_connections` is the Rust share of the connection budget, whatever the url's `connection_limit`.
    #[staticmethod]
    #[pyo3(signature = (url, max_connections, *, replica=false, client_identity=None))]
    fn resolve(
        py: Python<'_>,
        url: String,
        max_connections: u32,
        replica: bool,
        #[pyo3(from_py_with = litellm_host_python::from_py_argument)] client_identity: Option<
            ClientIdentity,
        >,
    ) -> PyResult<Bound<'_, PyAny>> {
        let source = if replica { REPLICA_URL } else { WRITER_URL };
        let overlay = Overlay {
            limits: Limits {
                max_connections: Rule::OverUrl(max_connections),
                acquire_timeout: Rule::UnderUrl(Some(PRISMA_POOL_TIMEOUT_SECONDS)),
                connect_timeout: Rule::UnderUrl(Some(PRISMA_CONNECT_TIMEOUT_SECONDS)),
                idle_timeout: Rule::UnderUrl(None),
                socket_timeout: Rule::UnderUrl(None),
            },
            unnamed_statements: false,
            session_timeouts: Vec::new(),
            client_identity,
        };
        crate::execution::run_async_value(py, async move {
            let (endpoint, ignored) = litellm_db_resolve::interpret(source, &url, &overlay)
                .await
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
            for ignored in &ignored {
                tracing::warn!(
                    "Database setting {} is ignored by the native pool: {}",
                    ignored.setting,
                    ignored.consequence
                );
            }
            Ok(DatabaseEndpoint(endpoint))
        })
    }
}

#[pyclass(frozen)]
pub(crate) struct RustDatabase(Handle);

enum Handle {
    Worker(Box<Worker>),
    Transaction(litellm_repositories::Database),
}

struct Worker {
    writer_endpoint: ConnectOptions,
    reader_endpoint: Option<ConnectOptions>,
    pools: Pools,
    events: Arc<dyn Observer>,
}

pyo3::create_exception!(
    _rust,
    RustDatabaseFailure,
    pyo3::exceptions::PyException,
    "A native database operation failed. The kind attribute is litellm-db's ErrorKind, and unavailable, requeue_safe and tls_rejected are the error's is_unavailable, is_requeue_safe and is_tls_rejection."
);

pyo3::create_exception!(
    _rust,
    RustUniqueViolation,
    RustDatabaseFailure,
    "A unique constraint rejected a write."
);
pyo3::create_exception!(
    _rust,
    RustForeignKeyViolation,
    RustDatabaseFailure,
    "A foreign key rejected a write."
);
pyo3::create_exception!(
    _rust,
    RustWriteConflict,
    RustDatabaseFailure,
    "A deadlock or serialization failure aborted the transaction."
);
pyo3::create_exception!(
    _rust,
    RustRecordNotFound,
    RustDatabaseFailure,
    "A required query returned no row."
);

const TRAILING_DOT_GUIDANCE: &str = "The server certificate names the host with a trailing dot, which hostname verification never matches. Reissue it with the host name the database URL dials, without the trailing dot";

fn failure_message(error: &litellm_db::Error) -> String {
    let report = litellm_error::Report::new(error);
    if error.certificate_names_host_with_trailing_dot() {
        format!("{report}. {TRAILING_DOT_GUIDANCE}")
    } else {
        report.to_string()
    }
}

pub(crate) fn map_error(error: litellm_db::Error) -> PyErr {
    use litellm_db::DbFailure;

    let kind: &'static str = error.kind().into();
    let message = failure_message(&error);
    let failure = match error.failure() {
        Some(DbFailure::UniqueViolation) => RustUniqueViolation::new_err(message),
        Some(DbFailure::ForeignKeyViolation) => RustForeignKeyViolation::new_err(message),
        Some(DbFailure::WriteConflict) => RustWriteConflict::new_err(message),
        Some(DbFailure::NotFound) => RustRecordNotFound::new_err(message),
        None => RustDatabaseFailure::new_err(message),
    };
    let decided = Python::attach(|py| {
        let value = failure.value(py);
        value.setattr("kind", kind)?;
        value.setattr("sqlstate", error.sqlstate().as_deref())?;
        value.setattr("constraint", error.constraint())?;
        value.setattr(
            "transaction_expired",
            matches!(
                error,
                litellm_db::Error::TransactionTimedOut
                    | litellm_db::Error::TransactionStatementTimedOut
            ),
        )?;
        value.setattr(
            "statement_timed_out",
            matches!(error, litellm_db::Error::TransactionStatementTimedOut),
        )?;
        value.setattr("unavailable", error.is_unavailable())?;
        value.setattr("requeue_safe", error.is_requeue_safe())?;
        value.setattr("tls_rejected", error.is_tls_rejection())
    });
    match decided {
        Ok(()) => failure,
        Err(error) => error,
    }
}

impl Worker {
    /// What a Rust repository needs to run its queries on these pools. Statements are named only when both
    /// sides name them, since a read can land on either.
    pub(crate) fn repository_database(&self) -> PyResult<litellm_repositories::Database> {
        let names_statements = self.writer_endpoint.names_statements()
            && self
                .reader_endpoint
                .as_ref()
                .is_none_or(ConnectOptions::names_statements);
        Ok(litellm_repositories::Database::new(
            self.pools.clone(),
            Arc::clone(&self.events),
            self.writer_endpoint.socket_timeout().map_err(map_error)?,
            names_statements,
        ))
    }
}

impl RustDatabase {
    fn worker(&self) -> PyResult<&Worker> {
        match &self.0 {
            Handle::Worker(worker) => Ok(worker),
            Handle::Transaction(_) => {
                Err(PyValueError::new_err("operation needs the owning database"))
            }
        }
    }

    pub(crate) fn repository_database(&self) -> PyResult<litellm_repositories::Database> {
        match &self.0 {
            Handle::Worker(worker) => worker.repository_database(),
            Handle::Transaction(database) => Ok(database.clone()),
        }
    }
}

#[pymethods]
impl RustDatabase {
    #[staticmethod]
    #[pyo3(signature = (events, writer, reader=None))]
    fn connect<'py>(
        py: Python<'py>,
        events: Py<PyAny>,
        writer: PyRef<'_, DatabaseEndpoint>,
        reader: Option<PyRef<'_, DatabaseEndpoint>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let writer = writer.0.clone();
        let reader = reader.map(|reader| reader.0.clone());
        crate::execution::run_async_value(py, async move {
            let pools = Pools::new(&writer, reader.as_ref()).map_err(map_error)?;
            Ok(RustDatabase(Handle::Worker(Box::new(Worker {
                writer_endpoint: writer,
                reader_endpoint: reader,
                pools,
                events: Arc::new(PythonEvents(Arc::new(events))),
            }))))
        })
    }

    #[pyo3(signature = (mode, max_wait_ms, timeout_ms, *, statement_timeout_ms=None, lock_timeout_ms=None))]
    fn begin_transaction<'py>(
        &self,
        py: Python<'py>,
        mode: &str,
        max_wait_ms: u32,
        timeout_ms: u32,
        statement_timeout_ms: Option<u32>,
        lock_timeout_ms: Option<u32>,
    ) -> PyResult<Bound<'py, PyAny>> {
        use litellm_repositories::TransactionMode;
        let mode = match mode {
            "write" => TransactionMode::Write,
            "read_committed" => TransactionMode::ReadCommitted,
            "read" => TransactionMode::Read,
            "snapshot" => TransactionMode::Snapshot,
            "discovery_snapshot" => TransactionMode::Discovery { read: true },
            "discovery_write" => TransactionMode::Discovery { read: false },
            _ => return Err(PyValueError::new_err("unknown database transaction mode")),
        };
        let database = self.worker()?.repository_database()?;
        crate::execution::run_async_value(
            py,
            Box::pin(async move {
                let transaction = database
                    .begin_interactive(
                        mode,
                        Duration::from_millis(max_wait_ms.into()),
                        Duration::from_millis(timeout_ms.into()),
                        statement_timeout_ms,
                        lock_timeout_ms,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(RustDatabase(Handle::Transaction(transaction)))
            }),
        )
    }

    fn finish_transaction<'py>(
        &self,
        py: Python<'py>,
        commit: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let Handle::Transaction(transaction) = &self.0 else {
            return Err(PyValueError::new_err("no active transaction"));
        };
        let transaction = transaction.clone();
        crate::execution::run_async(
            py,
            async move { transaction.finish_interactive(commit).await },
            map_error,
        )
    }

    fn set_writer_password(&self, password: String) -> PyResult<()> {
        let endpoint = self
            .worker()?
            .writer_endpoint
            .with_password(SecretValue::new(password));
        self.worker()?
            .pools
            .writer()
            .set_connect_options((&endpoint).into());
        Ok(())
    }

    fn set_reader_password(&self, password: String) -> PyResult<()> {
        let (Some(endpoint), Some(pool)) = (
            &self.worker()?.reader_endpoint,
            self.worker()?.pools.reader_pool(),
        ) else {
            return Err(PyValueError::new_err("no read replica is configured"));
        };
        let endpoint = endpoint.with_password(SecretValue::new(password));
        pool.set_connect_options((&endpoint).into());
        Ok(())
    }

    fn health_check<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let pools = self.worker()?.pools.clone();
        let events = Arc::clone(&self.worker()?.events);
        let socket_timeout = self
            .worker()?
            .writer_endpoint
            .socket_timeout()
            .map_err(map_error)?;
        // Boxed so each future wrapper between here and the tokio worker holds a pointer instead of a copy of
        // the SQLx connect state, which overflowed the worker's 2 MiB stack in unoptimized builds
        crate::execution::run_async(
            py,
            Box::pin(async move {
                litellm_db::observe(
                    events.as_ref(),
                    HEALTH_CHECK,
                    litellm_db::within(socket_timeout, litellm_db::health_check(&pools)),
                )
                .await
                .map(drop)
            }),
            map_error,
        )
    }

    fn close<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let pools = self.worker()?.pools.clone();
        crate::execution::run_async(
            py,
            async move {
                pools.close().await;
                Ok(())
            },
            |error: PyErr| error,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use rstest::rstest;
    use rustls::{CertificateError, pki_types::ServerName};

    use super::{TRAILING_DOT_GUIDANCE, failure_message};

    fn name_mismatch(dialed: &str, presented: &str) -> litellm_db::Error {
        let expected = ServerName::try_from(dialed).expect("a DNS name").to_owned();
        litellm_db::Error::from(sqlx::Error::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            rustls::Error::InvalidCertificate(CertificateError::NotValidForNameContext {
                expected,
                presented: vec![format!("DnsName({presented:?})")],
            }),
        )))
    }

    #[rstest]
    #[case::trailing_dot(name_mismatch("db.example.com.", "db.example.com."), true)]
    #[case::another_host(name_mismatch("db.example.com", "other.example.com"), false)]
    #[case::pool_timeout(litellm_db::Error::from(sqlx::Error::PoolTimedOut), false)]
    fn suggests_reissuing_only_a_trailing_dot_certificate(
        #[case] error: litellm_db::Error,
        #[case] suggests_reissue: bool,
    ) {
        let message = failure_message(&error);

        assert!(message.starts_with("database query failed"), "{message}");
        assert_eq!(
            message.ends_with(TRAILING_DOT_GUIDANCE),
            suggests_reissue,
            "{message}"
        );
    }
}
