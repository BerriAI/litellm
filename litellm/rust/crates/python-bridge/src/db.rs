use std::{sync::Arc, time::UNIX_EPOCH};

use litellm_db::{Call, ClientIdentity, ConnectOptions, Observer, Outcome, Pools, QueryEvent};
use litellm_db_resolve::{Limits, Overlay, PRISMA_CONNECT_TIMEOUT_SECONDS, Rule, Setting, quaint};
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

/// The url quaint, and so Prisma, connects with for `url`, read from the variable `setting` names: libpq's TLS
/// settings written again in the keys quaint reads, with the CA it verifies against handed to
/// `resolve_root_cert(path, host, port)` first. Text the pool cannot read is returned as written, so the
/// client that reads it reports what is wrong. A libpq client certificate raises `ValueError`, since quaint
/// would load its `sslcert` as a CA.
#[pyfunction]
pub(crate) fn quaint_url(
    url: &str,
    setting: &str,
    resolve_root_cert: &Bound<'_, PyAny>,
) -> PyResult<String> {
    let Ok(parsed) = litellm_db_resolve::DatabaseUrl::parse(setting_named(setting)?, url) else {
        return Ok(url.to_owned());
    };
    let unpinned = quaint::connect_options(&parsed)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let sslcert = unpinned
        .root_cert
        .as_ref()
        .map(|root| {
            resolve_root_cert
                .call1((&root.path, &root.host, root.port))?
                .extract::<String>()
        })
        .transpose()?;
    Ok(unpinned.pin(sslcert).to_string())
}

/// `url` with Prisma's pool settings on it, in the spelling the operator wrote it: `over` replaces what the url
/// pins and `under` only fills what it leaves out, and each timeout, in seconds, reaches the server through
/// `options` unless the url sets it. Text the pool cannot read is returned as written.
#[pyfunction]
#[pyo3(signature = (
    url,
    setting,
    *,
    over = Vec::new(),
    under = Vec::new(),
    statement_timeout = None,
    lock_timeout = None,
    idle_in_transaction_session_timeout = None,
))]
pub(crate) fn with_pool_settings(
    url: &str,
    setting: &str,
    over: Vec<(String, String)>,
    under: Vec<(String, String)>,
    statement_timeout: Option<f64>,
    lock_timeout: Option<f64>,
    idle_in_transaction_session_timeout: Option<f64>,
) -> PyResult<String> {
    let Ok(parsed) = litellm_db_resolve::DatabaseUrl::parse(setting_named(setting)?, url) else {
        return Ok(url.to_owned());
    };
    let overlay = quaint::Overlay {
        pairs: over
            .into_iter()
            .map(|(name, value)| (name, Rule::OverUrl(value)))
            .chain(
                under
                    .into_iter()
                    .map(|(name, value)| (name, Rule::UnderUrl(value))),
            )
            .collect(),
        session_timeouts: [
            ("statement_timeout", statement_timeout),
            ("lock_timeout", lock_timeout),
            (
                "idle_in_transaction_session_timeout",
                idle_in_transaction_session_timeout,
            ),
        ]
        .into_iter()
        .filter_map(|(name, seconds)| seconds.map(|seconds| (name, (seconds * 1000.0) as i64)))
        .collect(),
    };
    Ok(overlay.apply(&parsed).as_written().to_string())
}

fn setting_named(setting: &str) -> PyResult<Setting> {
    setting
        .parse::<Setting>()
        .map_err(|_| PyValueError::new_err(format!("{setting} is not a database url setting")))
}

/// The url libpq, and so psycopg, connects with, verifying what quaint and the Rust pool verify. A url that
/// verifies only if the server offers TLS asks the server first, as the pool does. A keyword connection string
/// and a url the pool refuses by name are returned as written, so psycopg reports what is wrong. Other text
/// raises with a message that carries none of it, since libpq echoes a url it cannot parse, password included.
#[pyfunction]
pub(crate) fn libpq_url(py: Python<'_>, url: &str) -> PyResult<String> {
    let parsed = match litellm_db_resolve::DatabaseUrl::parse(Setting::DatabaseUrl, url) {
        Ok(parsed) => parsed,
        Err(error @ litellm_db_resolve::Error::Url { .. })
            if litellm_db_resolve::libpq::is_url(url) =>
        {
            return Err(PyValueError::new_err(error.to_string()));
        }
        Err(_) => return Ok(url.to_owned()),
    };
    let runtime = litellm_host_python::runtime_handle()?;
    let settled = py.detach(|| runtime.block_on(litellm_db_resolve::settle(&parsed)));
    Ok(litellm_db_resolve::libpq::connect_options(&parsed, settled).to_string())
}

/// The in-container PgBouncer's ini, and the loopback URLs the proxy connects to it with.
#[pyclass(frozen, get_all)]
pub(crate) struct PgBouncerConfig {
    ini: String,
    pooled_url: String,
    upstream_pooled_url: String,
    upstream_user: String,
    upstream_password: Option<String>,
    ca_source: Option<String>,
}

/// `pooled_url` logs in as the pool user with `pool_password`, and `upstream_pooled_url` as the database user.
/// PgBouncer checks the server the way the pool does, through the same probe. Text the pool cannot read is
/// refused.
#[pyfunction]
#[pyo3(signature = (url, *, port, max_db_connections, max_client_conn, runtime_dir, run_as_user, pool_password))]
#[expect(clippy::too_many_arguments)]
pub(crate) fn pgbouncer_config(
    py: Python<'_>,
    url: &str,
    port: u16,
    max_db_connections: u64,
    max_client_conn: u64,
    runtime_dir: &str,
    run_as_user: Option<&str>,
    pool_password: &str,
) -> PyResult<PgBouncerConfig> {
    use litellm_db_resolve::pgbouncer::{Login, Plan, Settings};

    let refused = |error: &dyn std::fmt::Display| PyValueError::new_err(error.to_string());
    let parsed = litellm_db_resolve::DatabaseUrl::parse(Setting::DatabaseUrl, url)
        .map_err(|error| refused(&error))?;
    let settings = Settings {
        port,
        max_db_connections,
        max_client_conn,
        runtime_dir: std::path::Path::new(runtime_dir),
        run_as_user,
    };
    let runtime = litellm_host_python::runtime_handle()?;
    let settled = py.detach(|| runtime.block_on(litellm_db_resolve::settle(&parsed)));
    let plan = Plan::new(&parsed, settled, &settings).map_err(|error| refused(&error))?;
    Ok(PgBouncerConfig {
        ini: plan.ini().to_owned(),
        pooled_url: plan.pooled_url(&Login::Pool {
            password: pool_password,
        }),
        upstream_pooled_url: plan.pooled_url(&Login::Upstream),
        upstream_user: plan.upstream_user().to_owned(),
        upstream_password: plan.upstream_password().map(str::to_owned),
        ca_source: plan
            .ca_source()
            .map(|path| path.to_string_lossy().into_owned()),
    })
}

/// PgBouncer's auth file for the database user and the pool user.
#[pyfunction]
pub(crate) fn pgbouncer_userlist(
    upstream_user: &str,
    upstream_password: &str,
    pool_password: &str,
) -> String {
    litellm_db_resolve::pgbouncer::Userlist {
        upstream_user,
        upstream_password,
        pool_password,
    }
    .to_string()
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
        let source = if replica {
            Setting::DatabaseUrlReadReplica
        } else {
            Setting::DatabaseUrl
        };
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
pub(crate) struct RustDatabase {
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
    let kind: &'static str = error.kind().into();
    let failure = RustDatabaseFailure::new_err(failure_message(&error));
    let decided = Python::attach(|py| {
        let value = failure.value(py);
        value.setattr("kind", kind)?;
        value.setattr("unavailable", error.is_unavailable())?;
        value.setattr("requeue_safe", error.is_requeue_safe())?;
        value.setattr("tls_rejected", error.is_tls_rejection())
    });
    match decided {
        Ok(()) => failure,
        Err(error) => error,
    }
}

impl RustDatabase {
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
            Ok(RustDatabase {
                writer_endpoint: writer,
                reader_endpoint: reader,
                pools,
                events: Arc::new(PythonEvents(Arc::new(events))),
            })
        })
    }

    fn set_writer_password(&self, password: String) {
        let endpoint = self
            .writer_endpoint
            .with_password(SecretValue::new(password));
        self.pools.writer().set_connect_options((&endpoint).into());
    }

    fn set_reader_password(&self, password: String) -> PyResult<()> {
        let (Some(endpoint), Some(pool)) = (&self.reader_endpoint, self.pools.reader_pool()) else {
            return Err(PyValueError::new_err("no read replica is configured"));
        };
        let endpoint = endpoint.with_password(SecretValue::new(password));
        pool.set_connect_options((&endpoint).into());
        Ok(())
    }

    fn health_check<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let pools = self.pools.clone();
        let events = Arc::clone(&self.events);
        let socket_timeout = self.writer_endpoint.socket_timeout().map_err(map_error)?;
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
        let pools = self.pools.clone();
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
