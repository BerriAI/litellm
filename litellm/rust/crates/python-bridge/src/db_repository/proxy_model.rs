use std::sync::Arc;

use litellm_repositories::{NewProxyModel, ProxyModelRepository};
use pyo3::prelude::*;

use super::json_document;
use crate::db::{RustDatabase, map_error};

/// The proxy model repository. Each deployment is answered as JSON text, its parameters still encrypted.
#[pyclass(frozen)]
pub(crate) struct RustProxyModelRepository(Arc<ProxyModelRepository>);

#[pymethods]
impl RustProxyModelRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ProxyModelRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (*, prefer_writer=false))]
    fn find_all<'py>(&self, py: Python<'py>, prefer_writer: bool) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                super::json_list(
                    &repository
                        .find_all(prefer_writer)
                        .await
                        .map_err(map_error)?,
                )
            })?,
        )
    }

    /// The stored row, or `None` when `model_id` is taken.
    #[pyo3(signature = (*, model_id, model_name, litellm_params, model_info, blocked, written_by))]
    #[expect(
        clippy::too_many_arguments,
        reason = "keyword-only columns of the row being stored"
    )]
    fn insert<'py>(
        &self,
        py: Python<'py>,
        model_id: String,
        model_name: String,
        litellm_params: String,
        model_info: String,
        blocked: bool,
        written_by: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let model = NewProxyModel {
            model_id,
            model_name,
            litellm_params: json_document("litellm_params", litellm_params)?,
            model_info: json_document("model_info", model_info)?,
            blocked,
            written_by,
        };
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                super::json(repository.insert(&model).await.map_err(map_error)?.as_ref())
            })?,
        )
    }

    /// The row after the write, or `None` when no row has that id.
    #[pyo3(signature = (model_id, *, blocked, written_by))]
    fn set_blocked<'py>(
        &self,
        py: Python<'py>,
        model_id: String,
        blocked: bool,
        written_by: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let model = repository
                    .set_blocked(&model_id, blocked, &written_by)
                    .await
                    .map_err(map_error)?;
                super::json(model.as_ref())
            })?,
        )
    }

    /// Whether a row had that id.
    fn set_model_info<'py>(
        &self,
        py: Python<'py>,
        model_id: String,
        model_info: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let model_info = json_document("model_info", model_info)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .set_model_info(&model_id, &model_info)
                    .await
                    .map_err(map_error)
            })?,
        )
    }
}
