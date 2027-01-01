use std::collections::BTreeMap;

use litellm_http::ClientVariant;
use litellm_spend_clickhouse::{
    Config, Error, SpendLogCount, SpendLogLookup, SpendLogPage, SpendLogPayload,
    SpendLogPickedSessions, SpendLogSessionCount, SpendLogSessionPage, SpendLogSessionRequestCount,
    SpendLogSessionRequests, SpendLogSessionsCount, SpendLogSessionsNewestFirst,
    SpendLogSessionsOldestFirst, SpendLogSessionsPicked, SpendLogsCount, SpendLogsNewestFirst,
    SpendLogsOfSession, SpendLogsOfSessionCount, SpendLogsOldestFirst, read,
};
use litellm_storage_clickhouse::Query;
use pyo3::{
    exceptions::{PyOverflowError, PyRuntimeError, PyValueError},
    prelude::*,
};

fn map_error(error: Error) -> PyErr {
    let message = litellm_error::Report::new(&error).to_string();
    if error.is_insert_too_large() {
        PyOverflowError::new_err(message)
    } else if error.is_request() {
        PyValueError::new_err(message)
    } else {
        PyRuntimeError::new_err(message)
    }
}

#[pyclass(frozen)]
pub struct ClickHouseSpendConfig {
    inner: Config,
}

#[pymethods]
impl ClickHouseSpendConfig {
    #[new]
    fn new(database: String, url: &str, retention_days: u32) -> PyResult<Self> {
        Ok(Self {
            inner: Config::new(database, url, retention_days).map_err(map_error)?,
        })
    }
}

#[pyclass]
pub struct RustClickHouseSpendStorage {
    config: Config,
}

#[pymethods]
impl RustClickHouseSpendStorage {
    #[new]
    fn new(config: PyRef<'_, ClickHouseSpendConfig>) -> Self {
        Self {
            config: config.inner.clone(),
        }
    }

    fn ensure_schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let client = crate::http::host_client(py, ClientVariant::NoRedirect)?;
        let config = self.config.clone();
        crate::execution::run_async(
            py,
            async move { litellm_spend_clickhouse::ensure_schema(&client, &config).await },
            map_error,
        )
    }

    fn insert_rows<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = litellm_host_python::from_py_argument)] rows: Vec<
            BTreeMap<String, serde_json::Value>,
        >,
    ) -> PyResult<Bound<'py, PyAny>> {
        let client = crate::http::host_client(py, ClientVariant::NoRedirect)?;
        let config = self.config.clone();
        crate::execution::run_async(
            py,
            async move {
                let storage = config.storage();
                litellm_spend_clickhouse::insert_rows(
                    &client,
                    storage.writer(),
                    storage.database(),
                    rows,
                )
                .await
            },
            map_error,
        )
    }

    fn list_spend_logs<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = litellm_host_python::from_py_argument)] params: SpendLogPage,
        descending: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        if descending {
            self.read::<SpendLogsNewestFirst>(py, params)
        } else {
            self.read::<SpendLogsOldestFirst>(py, params)
        }
    }

    fn count_spend_logs<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = litellm_host_python::from_py_argument)] params: SpendLogCount,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.read::<SpendLogsCount>(py, params)
    }

    fn list_spend_log_sessions<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = litellm_host_python::from_py_argument)] params: SpendLogSessionPage,
        descending: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        if descending {
            self.read::<SpendLogSessionsNewestFirst>(py, params)
        } else {
            self.read::<SpendLogSessionsOldestFirst>(py, params)
        }
    }

    fn list_picked_spend_log_sessions<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = litellm_host_python::from_py_argument)]
        params: SpendLogPickedSessions,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.read::<SpendLogSessionsPicked>(py, params)
    }

    fn count_spend_log_sessions<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = litellm_host_python::from_py_argument)] params: SpendLogSessionCount,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.read::<SpendLogSessionsCount>(py, params)
    }

    fn list_session_spend_logs<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = litellm_host_python::from_py_argument)]
        params: SpendLogSessionRequests,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.read::<SpendLogsOfSession>(py, params)
    }

    fn count_session_spend_logs<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = litellm_host_python::from_py_argument)]
        params: SpendLogSessionRequestCount,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.read::<SpendLogsOfSessionCount>(py, params)
    }

    fn spend_log_payload<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = litellm_host_python::from_py_argument)] params: SpendLogLookup,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.read::<SpendLogPayload>(py, params)
    }
}

impl RustClickHouseSpendStorage {
    fn read<'py, Q>(&self, py: Python<'py>, params: Q::Params) -> PyResult<Bound<'py, PyAny>>
    where
        Q: Query,
        Q::Params: Send + Sync + 'static,
    {
        let client = crate::http::host_client(py, ClientVariant::NoRedirect)?;
        let config = self.config.clone();
        crate::execution::run_async(
            py,
            async move { read::<Q>(&client, &config, &params).await },
            map_error,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    use litellm_storage_clickhouse::Error as StorageError;

    #[rstest]
    #[case::timestamp(Error::NonIntegerTimestamp { field: "start_time" }, "ValueError")]
    #[case::insert_limit(
        StorageError::InvalidLimit("CLICKHOUSE_TRACE_MAX_INSERT_BYTES").into(),
        "ValueError"
    )]
    #[case::insert_budget(StorageError::InsertTooLarge.into(), "OverflowError")]
    #[case::schema(StorageError::SchemaFailed(503).into(), "RuntimeError")]
    #[case::migration(
        Error::Migration(sqlx::migrate::MigrateError::VersionMismatch(6)),
        "RuntimeError"
    )]
    #[case::storage(
        Config::new("spend".into(), "ftp://localhost", 1).err().unwrap(),
        "RuntimeError"
    )]
    fn spend_failures_preserve_public_exception_types(
        #[case] error: Error,
        #[case] exception_name: &str,
    ) {
        Python::initialize();
        Python::attach(|py| {
            let message = litellm_error::Report::new(&error).to_string();
            let exception = map_error(error);
            assert_eq!(exception.get_type(py).name().unwrap(), exception_name);
            assert_eq!(
                exception.value(py).str().unwrap().to_str().unwrap(),
                message
            );
        });
    }

    #[test]
    fn spend_failures_render_their_cause() {
        let error = Config::new("spend".into(), "not a url", 1).err().unwrap();
        let cause = std::error::Error::source(&error).unwrap().to_string();
        Python::initialize();
        Python::attach(|py| {
            let message = map_error(error).value(py).str().unwrap().to_string();
            assert!(message.ends_with(&cause), "{message}");
        });
    }
}
