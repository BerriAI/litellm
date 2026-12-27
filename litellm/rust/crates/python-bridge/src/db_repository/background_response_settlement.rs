use std::sync::Arc;

use litellm_repositories::BackgroundResponseSettlementRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustBackgroundResponseSettlementRepository(
    Arc<BackgroundResponseSettlementRepository>,
);

#[pymethods]
impl RustBackgroundResponseSettlementRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(BackgroundResponseSettlementRepository::new(
            database.repository_database()?,
        ))))
    }

    fn claim_response<'py>(
        &self,
        py: Python<'py>,
        response_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .claim_response(&response_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn release_response<'py>(
        &self,
        py: Python<'py>,
        response_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .release_response(&response_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
