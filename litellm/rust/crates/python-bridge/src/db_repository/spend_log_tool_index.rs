use std::sync::Arc;

use litellm_repositories::SpendLogToolIndexRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustSpendLogToolIndexRepository(Arc<SpendLogToolIndexRepository>);

#[pymethods]
impl RustSpendLogToolIndexRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(SpendLogToolIndexRepository::new(
            database.repository_database()?,
        ))))
    }
    #[pyo3(signature = (tool_name, start, end, *, use_writer=false))]
    fn count_tool_usage<'py>(
        &self,
        py: Python<'py>,
        tool_name: String,
        start: Option<chrono::DateTime<chrono::Utc>>,
        end: Option<chrono::DateTime<chrono::Utc>>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_tool_usage(&tool_name, start, end, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (tool_name, start, end, page, *, use_writer=false))]
    fn tool_usage<'py>(
        &self,
        py: Python<'py>,
        tool_name: String,
        start: Option<chrono::DateTime<chrono::Utc>>,
        end: Option<chrono::DateTime<chrono::Utc>>,
        page: (i64, i64),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (take, skip) = page;
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .tool_usage(&tool_name, start, end, take, skip, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn index_tools<'py>(&self, py: Python<'py>, rows: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows = super::json_document("rows", rows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.index_tools(&rows).await.map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
