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
}
