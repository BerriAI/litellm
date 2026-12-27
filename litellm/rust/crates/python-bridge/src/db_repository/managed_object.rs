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
}
