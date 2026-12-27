use std::sync::Arc;

use litellm_repositories::TelemetryReportRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustTelemetryReportRepository(Arc<TelemetryReportRepository>);

#[pymethods]
impl RustTelemetryReportRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(TelemetryReportRepository::new(
            database.repository_database()?,
        ))))
    }

    fn prune_reports<'py>(
        &self,
        py: Python<'py>,
        retention_days: i32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .prune_reports(retention_days)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn reports_after<'py>(
        &self,
        py: Python<'py>,
        window_end: f64,
        report_id: String,
        page_size: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .reports_after(window_end, &report_id, page_size)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn save_report<'py>(
        &self,
        py: Python<'py>,
        report_id: String,
        window_start: f64,
        window_end: f64,
        payload: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let payload = super::json_document("payload", payload)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .save_report(&report_id, window_start, window_end, &payload)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
