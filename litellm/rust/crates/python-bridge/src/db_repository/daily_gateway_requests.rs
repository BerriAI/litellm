use std::sync::Arc;

use litellm_repositories::DailyGatewayRequestsRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustDailyGatewayRequestsRepository(Arc<DailyGatewayRequestsRepository>);

#[pymethods]
impl RustDailyGatewayRequestsRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(DailyGatewayRequestsRepository::new(
            database.repository_database()?,
        ))))
    }

    fn add_route_counts<'py>(&self, py: Python<'py>, rows: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows = super::json_document("rows", rows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .add_route_counts(&rows)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
