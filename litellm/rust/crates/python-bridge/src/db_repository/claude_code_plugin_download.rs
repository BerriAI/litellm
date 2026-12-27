use std::sync::Arc;

use litellm_repositories::ClaudeCodePluginDownloadRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustClaudeCodePluginDownloadRepository(Arc<ClaudeCodePluginDownloadRepository>);

#[pymethods]
impl RustClaudeCodePluginDownloadRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ClaudeCodePluginDownloadRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (plugin_id, *, use_writer=false))]
    fn count_records_by_plugin_id<'py>(
        &self,
        py: Python<'py>,
        plugin_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_records_by_plugin_id(&plugin_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (plugin_id, before, take, *, use_writer=false))]
    fn download_history<'py>(
        &self,
        py: Python<'py>,
        plugin_id: String,
        before: Option<i64>,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .download_history(&plugin_id, before, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn record_download<'py>(&self, py: Python<'py>, values: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.record_download(&values).await.map_err(map_error)
            })?,
        )
    }
}
