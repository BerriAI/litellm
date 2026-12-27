use std::sync::Arc;

use litellm_repositories::ClaudeCodePluginVersionRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustClaudeCodePluginVersionRepository(Arc<ClaudeCodePluginVersionRepository>);

#[pymethods]
impl RustClaudeCodePluginVersionRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ClaudeCodePluginVersionRepository::new(
            database.repository_database()?,
        ))))
    }
    #[pyo3(signature = (values, content))]
    fn snapshot_plugin<'py>(
        &self,
        py: Python<'py>,
        values: String,
        content: Option<Vec<u8>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .snapshot_plugin(&values, content.as_deref())
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    #[pyo3(signature = (plugin_id, *, use_writer=false))]
    fn published_snapshot_count<'py>(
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
                    .published_snapshot_count(&plugin_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn published_version<'py>(
        &self,
        py: Python<'py>,
        plugin_id: String,
        enabled: bool,
        version_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .published_version(&plugin_id, enabled, &version_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn published_versions<'py>(
        &self,
        py: Python<'py>,
        plugin_id: String,
        enabled: bool,
        page_size: i64,
        page_offset: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .published_versions(&plugin_id, enabled, page_size, page_offset)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (version_id, plugin_id, enabled, *, use_writer=false))]
    fn archive_version<'py>(
        &self,
        py: Python<'py>,
        version_id: String,
        plugin_id: String,
        enabled: bool,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .archive_version(&version_id, &plugin_id, enabled, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
}
