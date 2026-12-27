use std::sync::Arc;

use litellm_repositories::DailyRequestErrorsRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustDailyRequestErrorsRepository(Arc<DailyRequestErrorsRepository>);

#[pymethods]
impl RustDailyRequestErrorsRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(DailyRequestErrorsRepository::new(
            database.repository_database()?,
        ))))
    }
    #[pyo3(signature = (start_date, end_date, *, use_writer=false))]
    fn request_errors_by_date<'py>(
        &self,
        py: Python<'py>,
        start_date: String,
        end_date: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .request_errors_by_date(&start_date, &end_date, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start_date, end_date, entity_limit, *, use_writer=false))]
    fn request_errors_by_entity<'py>(
        &self,
        py: Python<'py>,
        start_date: String,
        end_date: String,
        entity_limit: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .request_errors_by_entity(
                        &start_date,
                        &end_date,
                        entity_limit,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start_date, end_date, entity_limit, *, use_writer=false))]
    fn request_errors_by_status<'py>(
        &self,
        py: Python<'py>,
        start_date: String,
        end_date: String,
        entity_limit: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .request_errors_by_status(
                        &start_date,
                        &end_date,
                        entity_limit,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn add_request_errors<'py>(
        &self,
        py: Python<'py>,
        rows: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows = super::json_document("rows", rows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .add_request_errors(&rows)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
