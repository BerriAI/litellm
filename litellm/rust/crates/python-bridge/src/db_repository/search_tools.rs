use std::sync::Arc;

use litellm_repositories::SearchToolsRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustSearchToolsRepository(Arc<SearchToolsRepository>);

#[pymethods]
impl RustSearchToolsRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(SearchToolsRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (search_tool_id, *, use_writer=false))]
    fn record_by_search_tool_id<'py>(
        &self,
        py: Python<'py>,
        search_tool_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_search_tool_id(&search_tool_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn records_by_created_at_desc<'py>(
        &self,
        py: Python<'py>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_created_at_desc(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn records<'py>(&self, py: Python<'py>, use_writer: bool) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (search_tool_name, litellm_params, search_tool_info, created_at, updated_at))]
    fn insert_record<'py>(
        &self,
        py: Python<'py>,
        search_tool_name: String,
        litellm_params: String,
        search_tool_info: Option<String>,
        created_at: chrono::DateTime<chrono::Utc>,
        updated_at: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let litellm_params = super::json_document("litellm_params", litellm_params)?;
        let search_tool_info = search_tool_info
            .map(|s| super::json_document("search_tool_info", s))
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .insert_record(
                        &search_tool_name,
                        &litellm_params,
                        search_tool_info.as_deref(),
                        created_at,
                        updated_at,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn delete_by_search_tool_id<'py>(
        &self,
        py: Python<'py>,
        search_tool_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_search_tool_id(&search_tool_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (search_tool_id, search_tool_name, litellm_params, search_tool_info, updated_at))]
    fn update_search_tool<'py>(
        &self,
        py: Python<'py>,
        search_tool_id: String,
        search_tool_name: String,
        litellm_params: String,
        search_tool_info: Option<String>,
        updated_at: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let litellm_params = super::json_document("litellm_params", litellm_params)?;
        let search_tool_info = search_tool_info
            .map(|s| super::json_document("search_tool_info", s))
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_search_tool(
                        &search_tool_id,
                        &search_tool_name,
                        &litellm_params,
                        search_tool_info.as_deref(),
                        updated_at,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn replace_stored_params<'py>(
        &self,
        py: Python<'py>,
        search_tool_id: String,
        expected: String,
        replacement: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .replace_stored_params(&search_tool_id, &expected, &replacement)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
