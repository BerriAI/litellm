use std::sync::Arc;

use litellm_repositories::ManagedObjectRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustManagedObjectRepository(Arc<ManagedObjectRepository>);

#[pymethods]
impl RustManagedObjectRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ManagedObjectRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (file_purpose, batch_processed, *, use_writer=false))]
    fn first_record_by_file_purpose_and_batch_processed<'py>(
        &self,
        py: Python<'py>,
        file_purpose: String,
        batch_processed: bool,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_file_purpose_and_batch_processed(
                        &file_purpose,
                        batch_processed,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (model_object_id, file_purpose, *, use_writer=false))]
    fn first_record_by_model_object_id_and_file_purpose<'py>(
        &self,
        py: Python<'py>,
        model_object_id: String,
        file_purpose: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_model_object_id_and_file_purpose(
                        &model_object_id,
                        &file_purpose,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (unified_object_id, file_purpose, *, use_writer=false))]
    fn first_record_by_unified_object_id_and_file_purpose<'py>(
        &self,
        py: Python<'py>,
        unified_object_id: String,
        file_purpose: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_unified_object_id_and_file_purpose(
                        &unified_object_id,
                        &file_purpose,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (status_in, file_purpose, take, *, use_writer=false))]
    fn records_by_status_in_and_file_purpose_by_created_at_asc_take<'py>(
        &self,
        py: Python<'py>,
        status_in: Vec<String>,
        file_purpose: String,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_status_in_and_file_purpose_by_created_at_asc_take(
                        &status_in,
                        &file_purpose,
                        take,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (file_purpose, batch_processed, status_not_in, take, *, use_writer=false))]
    fn records_by_file_purpose_and_batch_processed_and_status_not_in_by_created_at_desc_take<
        'py,
    >(
        &self,
        py: Python<'py>,
        file_purpose: String,
        batch_processed: bool,
        status_not_in: Vec<String>,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.records_by_file_purpose_and_batch_processed_and_status_not_in_by_created_at_desc_take(&file_purpose, batch_processed, &status_not_in, take, super::side(use_writer)).await.map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (unified_object_id, *, use_writer=false))]
    fn first_record_by_unified_object_id<'py>(
        &self,
        py: Python<'py>,
        unified_object_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_unified_object_id(&unified_object_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (file_purpose, created_by_in, *, use_writer=false))]
    fn records_by_file_purpose_and_created_by_in<'py>(
        &self,
        py: Python<'py>,
        file_purpose: String,
        created_by_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_file_purpose_and_created_by_in(
                        &file_purpose,
                        &created_by_in,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (model_object_id, *, use_writer=false))]
    fn record_by_model_object_id<'py>(
        &self,
        py: Python<'py>,
        model_object_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_model_object_id(&model_object_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (model_object_id, *, use_writer=false))]
    fn first_record_by_model_object_id<'py>(
        &self,
        py: Python<'py>,
        model_object_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_model_object_id(&model_object_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (id_value, batch_processed, new_batch_processed, status, file_object))]
    fn set_batch_status_if_unprocessed<'py>(
        &self,
        py: Python<'py>,
        id_value: String,
        batch_processed: bool,
        new_batch_processed: bool,
        status: Option<String>,
        file_object: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let file_object = super::json_document("file_object", file_object)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .set_batch_status_if_unprocessed(
                        &id_value,
                        batch_processed,
                        new_batch_processed,
                        status.as_deref(),
                        &file_object,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (id_value, status, file_object))]
    fn update_status_and_file_object_by_id<'py>(
        &self,
        py: Python<'py>,
        id_value: String,
        status: Option<String>,
        file_object: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let file_object = super::json_document("file_object", file_object)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_status_and_file_object_by_id(&id_value, status.as_deref(), &file_object)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (id_value, status_in, status))]
    fn update_rows_status_by_id_and_status_in<'py>(
        &self,
        py: Python<'py>,
        id_value: String,
        status_in: Vec<String>,
        status: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_rows_status_by_id_and_status_in(
                        &id_value,
                        &status_in,
                        status.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn update_rows_model_object_id_by_id<'py>(
        &self,
        py: Python<'py>,
        id_value: String,
        model_object_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_rows_model_object_id_by_id(&id_value, &model_object_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (id_value, status, new_status))]
    fn update_rows_status_by_id_and_status<'py>(
        &self,
        py: Python<'py>,
        id_value: String,
        status: Option<String>,
        new_status: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_rows_status_by_id_and_status(
                        &id_value,
                        status.as_deref(),
                        new_status.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (id_in, status))]
    fn update_rows_status_by_id_in<'py>(
        &self,
        py: Python<'py>,
        id_in: Vec<String>,
        status: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_rows_status_by_id_in(&id_in, status.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (model_object_id, unified_object_id, file_object, updated_by))]
    fn update_container_owner<'py>(
        &self,
        py: Python<'py>,
        model_object_id: String,
        unified_object_id: String,
        file_object: String,
        updated_by: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let file_object = super::json_document("file_object", file_object)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_container_owner(
                        &model_object_id,
                        &unified_object_id,
                        &file_object,
                        updated_by.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (unified_object_id, file_object, updated_by))]
    fn update_file_object<'py>(
        &self,
        py: Python<'py>,
        unified_object_id: String,
        file_object: String,
        updated_by: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let file_object = super::json_document("file_object", file_object)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_file_object(&unified_object_id, &file_object, updated_by.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (unified_object_id, updated_by))]
    fn touch_object<'py>(
        &self,
        py: Python<'py>,
        unified_object_id: String,
        updated_by: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .touch_object(&unified_object_id, updated_by.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn expire_stale_responses<'py>(
        &self,
        py: Python<'py>,
        cutoff: chrono::DateTime<chrono::Utc>,
        batch_size: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .expire_stale_responses(cutoff, batch_size)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
