use std::sync::Arc;

use litellm_repositories::BackgroundResponseCreatorRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustBackgroundResponseCreatorRepository(Arc<BackgroundResponseCreatorRepository>);

#[pymethods]
impl RustBackgroundResponseCreatorRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(BackgroundResponseCreatorRepository::new(
            database.repository_database()?,
        ))))
    }
    #[pyo3(signature = (response_id, *, use_writer=false))]
    fn response_creator<'py>(
        &self,
        py: Python<'py>,
        response_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .response_creator(&response_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn forget_creator<'py>(
        &self,
        py: Python<'py>,
        response_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .forget_creator(&response_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn prune_creators<'py>(
        &self,
        py: Python<'py>,
        created_before: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .prune_creators(created_before)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn register_creator<'py>(
        &self,
        py: Python<'py>,
        response_id: String,
        upstream_url: String,
        create_context: String,
        poll_lease_expires_at: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let create_context = super::json_document("create_context", create_context)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .register_creator(
                        &response_id,
                        &upstream_url,
                        &create_context,
                        poll_lease_expires_at,
                    )
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn renew_lease<'py>(
        &self,
        py: Python<'py>,
        response_id: String,
        until: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .renew_lease(&response_id, until)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn take_lease<'py>(
        &self,
        py: Python<'py>,
        response_id: String,
        now: chrono::DateTime<chrono::Utc>,
        until: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .take_lease(&response_id, now, until)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (created_after, now, *, use_writer=false))]
    fn unleased_creators<'py>(
        &self,
        py: Python<'py>,
        created_after: chrono::DateTime<chrono::Utc>,
        now: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .unleased_creators(created_after, now, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
