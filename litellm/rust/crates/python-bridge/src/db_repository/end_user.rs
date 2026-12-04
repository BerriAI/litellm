use std::sync::Arc;

use litellm_repositories::EndUserRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

/// The end user repository. `find_with_budget_and_object_permission` answers the row with its budget and object permission as JSON text.
#[pyclass(frozen)]
pub(crate) struct RustEndUserRepository(Arc<EndUserRepository>);

#[pymethods]
impl RustEndUserRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(EndUserRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (end_user_id, *, use_writer=false))]
    fn find_with_budget_and_object_permission<'py>(
        &self,
        py: Python<'py>,
        end_user_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let side = if use_writer {
            litellm_repositories::Side::Writer
        } else {
            litellm_repositories::Side::Read
        };
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                super::json(
                    repository
                        .find_with_budget_and_object_permission_on_side(&end_user_id, side)
                        .await
                        .map_err(map_error)?
                        .as_ref(),
                )
            })?,
        )
    }

    /// Up to `limit` ids of end users whose row restricts something.
    fn find_restricted_ids<'py>(&self, py: Python<'py>, limit: i64) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .find_restricted_ids(limit)
                    .await
                    .map_err(map_error)
            })?,
        )
    }
}
