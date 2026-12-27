use std::sync::Arc;

use litellm_repositories::McpToolsetRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustMcpToolsetRepository(Arc<McpToolsetRepository>);

#[pymethods]
impl RustMcpToolsetRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(McpToolsetRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (toolset_id, *, use_writer=false))]
    fn record_by_toolset_id<'py>(
        &self,
        py: Python<'py>,
        toolset_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_toolset_id(&toolset_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (toolset_name, *, use_writer=false))]
    fn first_record_by_toolset_name<'py>(
        &self,
        py: Python<'py>,
        toolset_name: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_toolset_name(&toolset_name, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn delete_by_toolset_id<'py>(
        &self,
        py: Python<'py>,
        toolset_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_toolset_id(&toolset_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn lock_toolset<'py>(
        &self,
        py: Python<'py>,
        toolset_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .lock_toolset(&toolset_id)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn change_toolset<'py>(
        &self,
        py: Python<'py>,
        toolset_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .change_toolset(&toolset_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn create_toolset<'py>(&self, py: Python<'py>, values: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .create_toolset(&values)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    #[pyo3(signature = (ids, *, use_writer=false))]
    fn toolsets_by_id<'py>(
        &self,
        py: Python<'py>,
        ids: Option<Vec<String>>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .toolsets_by_id(ids.as_deref(), super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
