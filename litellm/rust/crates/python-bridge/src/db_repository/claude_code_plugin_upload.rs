use std::sync::Arc;

use litellm_repositories::ClaudeCodePluginUploadRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustClaudeCodePluginUploadRepository(Arc<ClaudeCodePluginUploadRepository>);

#[pymethods]
impl RustClaudeCodePluginUploadRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ClaudeCodePluginUploadRepository::new(
            database.repository_database()?,
        ))))
    }

    fn upload_archive<'py>(
        &self,
        py: Python<'py>,
        plugin_name: String,
        content: Vec<u8>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .upload_archive(&plugin_name, &content)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn replace_archive<'py>(
        &self,
        py: Python<'py>,
        plugin_name: String,
        content: Vec<u8>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .replace_archive(&plugin_name, &content)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    #[pyo3(signature = (plugin_name, *, use_writer=false))]
    fn record_by_plugin_name<'py>(
        &self,
        py: Python<'py>,
        plugin_name: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_plugin_name(&plugin_name, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn remove_archive<'py>(
        &self,
        py: Python<'py>,
        plugin_name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .remove_archive(&plugin_name)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (name, plugin_id, manifest, enabled, *, use_writer=false))]
    fn active_archive<'py>(
        &self,
        py: Python<'py>,
        name: String,
        plugin_id: String,
        manifest: Option<String>,
        enabled: bool,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .active_archive(
                        &name,
                        &plugin_id,
                        manifest.as_deref(),
                        enabled,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
}
