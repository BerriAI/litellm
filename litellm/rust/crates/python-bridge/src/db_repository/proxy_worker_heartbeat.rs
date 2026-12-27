use std::sync::Arc;

use litellm_repositories::ProxyWorkerHeartbeatRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustProxyWorkerHeartbeatRepository(Arc<ProxyWorkerHeartbeatRepository>);

#[pymethods]
impl RustProxyWorkerHeartbeatRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ProxyWorkerHeartbeatRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (worker_id, hostname, newest_migration, liveness_seconds))]
    fn beat<'py>(
        &self,
        py: Python<'py>,
        worker_id: String,
        hostname: String,
        newest_migration: Option<String>,
        liveness_seconds: i32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .beat(
                        &worker_id,
                        &hostname,
                        newest_migration.as_deref(),
                        liveness_seconds,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn prune_heartbeats<'py>(
        &self,
        py: Python<'py>,
        retention_seconds: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .prune_heartbeats(retention_seconds)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn deregister_worker<'py>(
        &self,
        py: Python<'py>,
        worker_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .deregister_worker(&worker_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn live_worker_count<'py>(
        &self,
        py: Python<'py>,
        liveness_seconds: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .live_worker_count(liveness_seconds)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
