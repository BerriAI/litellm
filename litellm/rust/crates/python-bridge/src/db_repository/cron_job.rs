use std::sync::Arc;

use litellm_repositories::CronJobRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustCronJobRepository(Arc<CronJobRepository>);

#[pymethods]
impl RustCronJobRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(CronJobRepository::new(
            database.repository_database()?,
        ))))
    }

    fn acquire_drain_lock<'py>(
        &self,
        py: Python<'py>,
        holder: String,
        expiry: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .acquire_drain_lock(&holder, expiry)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn release_drain_lock<'py>(
        &self,
        py: Python<'py>,
        holder: String,
        taken_at: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .release_drain_lock(&holder, &taken_at)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
