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
}
