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

    #[pyo3(signature = (model_id, *, prefer_writer=false, use_writer=false))]
    fn record_by_model_id<'py>(
        &self,
        py: Python<'py>,
        model_id: String,
        prefer_writer: bool,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_model_id(&model_id, super::read_side(use_writer, prefer_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (model_name_in, *, use_writer=false))]
    fn records_by_model_name_in<'py>(
        &self,
        py: Python<'py>,
        model_name_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_model_name_in(&model_name_in, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (model_id_in, *, prefer_writer=false, use_writer=false))]
    fn records_by_model_id_in<'py>(
        &self,
        py: Python<'py>,
        model_id_in: Vec<String>,
        prefer_writer: bool,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_model_id_in(
                        &model_id_in,
                        super::read_side(use_writer, prefer_writer),
                    )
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

    #[pyo3(signature = (model_id_not, *, use_writer=false))]
    fn records_by_model_id_not<'py>(
        &self,
        py: Python<'py>,
        model_id_not: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_model_id_not(&model_id_not, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (model_name, *, use_writer=false))]
    fn records_by_model_name<'py>(
        &self,
        py: Python<'py>,
        model_name: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_model_name(&model_name, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn delete_by_model_id<'py>(
        &self,
        py: Python<'py>,
        model_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_model_id(&model_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn backing_deployments<'py>(
        &self,
        py: Python<'py>,
        model_name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .backing_deployments(&model_name)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn extend_model_allowlists<'py>(
        &self,
        py: Python<'py>,
        previous: String,
        replacement: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .extend_model_allowlists(&previous, &replacement)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn replace_model_allowlists<'py>(
        &self,
        py: Python<'py>,
        previous: String,
        replacement: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .replace_model_allowlists(&previous, &replacement)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn change_parameters<'py>(
        &self,
        py: Python<'py>,
        model_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .change_parameters(&model_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn lock_tag_models<'py>(
        &self,
        py: Python<'py>,
        model_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_tag_models(&model_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn try_lock_access_group<'py>(
        &self,
        py: Python<'py>,
        access_group: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .try_lock_access_group(&access_group)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn try_lock_access_group_models<'py>(
        &self,
        py: Python<'py>,
        model_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .try_lock_access_group_models(&model_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn apply_access_group_changes<'py>(
        &self,
        py: Python<'py>,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .apply_access_group_changes(&changes)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn insert_deployment<'py>(
        &self,
        py: Python<'py>,
        values: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .insert_deployment(&values)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn change_deployment<'py>(
        &self,
        py: Python<'py>,
        model_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .change_deployment(&model_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
}
