use std::sync::Arc;

use litellm_repositories::GatewayRequestRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustGatewayRequestRepository(Arc<GatewayRequestRepository>);

#[pymethods]
impl RustGatewayRequestRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(GatewayRequestRepository::new(
            database.repository_database()?,
        ))))
    }

    fn record_counts<'py>(&self, py: Python<'py>, rows: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows: Vec<litellm_repositories::GatewayRequestCount> = serde_json::from_str(&rows)
            .map_err(|_| {
                pyo3::exceptions::PyValueError::new_err("invalid gateway request counts")
            })?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.increment(&rows).await.map_err(map_error)
            })?,
        )
    }
}
