use std::sync::Arc;

use litellm_repositories::DeletedVerificationTokenRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustDeletedVerificationTokenRepository(Arc<DeletedVerificationTokenRepository>);

#[pymethods]
impl RustDeletedVerificationTokenRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(DeletedVerificationTokenRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (token, *, use_writer=false))]
    fn first_record_by_token_by_deleted_at_desc<'py>(
        &self,
        py: Python<'py>,
        token: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_token_by_deleted_at_desc(&token, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (key_id, *, use_writer=false))]
    fn first_record_by_key_id_by_deleted_at_asc<'py>(
        &self,
        py: Python<'py>,
        key_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_key_id_by_deleted_at_asc(&key_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (token_in, *, use_writer=false))]
    fn records_by_token_in<'py>(
        &self,
        py: Python<'py>,
        token_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_token_in(&token_in, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (digests, *, use_writer=false))]
    fn deleted_digest_details<'py>(
        &self,
        py: Python<'py>,
        digests: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .deleted_digest_details(&digests, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn archive_keys<'py>(&self, py: Python<'py>, rows: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows = super::json_document("rows", rows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.archive_keys(&rows).await.map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (filters, ordering, take, skip, *, use_writer=false))]
    fn listed_deleted_keys<'py>(
        &self,
        py: Python<'py>,
        filters: String,
        ordering: String,
        take: i64,
        skip: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filters = super::json_document("filters", filters)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .listed_deleted_keys(&filters, &ordering, take, skip, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (filters, *, use_writer=false))]
    fn count_listed_deleted_keys<'py>(
        &self,
        py: Python<'py>,
        filters: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filters = super::json_document("filters", filters)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_listed_deleted_keys(&filters, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
