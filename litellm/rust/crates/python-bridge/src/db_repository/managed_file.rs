use std::sync::Arc;

use litellm_repositories::ManagedFileRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustManagedFileRepository(Arc<ManagedFileRepository>);

#[pymethods]
impl RustManagedFileRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ManagedFileRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (unified_file_id, *, use_writer=false))]
    fn first_record_by_unified_file_id<'py>(
        &self,
        py: Python<'py>,
        unified_file_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_unified_file_id(&unified_file_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (flat_model_file_ids_has, *, use_writer=false))]
    fn first_record_by_flat_model_file_ids_has<'py>(
        &self,
        py: Python<'py>,
        flat_model_file_ids_has: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_flat_model_file_ids_has(
                        &flat_model_file_ids_has,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (flat_model_file_ids_has, *, use_writer=false))]
    fn records_by_flat_model_file_ids_has<'py>(
        &self,
        py: Python<'py>,
        flat_model_file_ids_has: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_flat_model_file_ids_has(
                        &flat_model_file_ids_has,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (flat_model_file_ids_has, *, use_writer=false))]
    fn records_by_flat_model_file_ids_has_by_created_at_asc<'py>(
        &self,
        py: Python<'py>,
        flat_model_file_ids_has: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_flat_model_file_ids_has_by_created_at_asc(
                        &flat_model_file_ids_has,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (unified_file_id_in, *, use_writer=false))]
    fn records_by_unified_file_id_in<'py>(
        &self,
        py: Python<'py>,
        unified_file_id_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_unified_file_id_in(&unified_file_id_in, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn delete_by_unified_file_id<'py>(
        &self,
        py: Python<'py>,
        unified_file_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_unified_file_id(&unified_file_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn delete_rows_by_unified_file_id_in<'py>(
        &self,
        py: Python<'py>,
        unified_file_id_in: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_rows_by_unified_file_id_in(&unified_file_id_in)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
