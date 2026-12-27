use std::sync::Arc;

use litellm_repositories::ClaudeCodePluginRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustClaudeCodePluginRepository(Arc<ClaudeCodePluginRepository>);

#[pymethods]
impl RustClaudeCodePluginRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ClaudeCodePluginRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (name, *, use_writer=false))]
    fn record_by_name<'py>(
        &self,
        py: Python<'py>,
        name: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_name(&name, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (enabled, *, use_writer=false))]
    fn records_by_enabled<'py>(
        &self,
        py: Python<'py>,
        enabled: bool,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_enabled(enabled, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
