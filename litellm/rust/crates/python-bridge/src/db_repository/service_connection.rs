use std::sync::Arc;

use litellm_repositories::ServiceConnectionRepository;
use pyo3::prelude::*;

use super::json_list;
use crate::db::{RustDatabase, map_error};

/// The service connection repository. Keys arrive encrypted, and connections come back as JSON text.
#[pyclass(frozen)]
pub(crate) struct RustServiceConnectionRepository(Arc<ServiceConnectionRepository>);

#[pymethods]
impl RustServiceConnectionRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ServiceConnectionRepository::new(
            database.repository_database()?,
        ))))
    }

    fn upsert<'py>(
        &self,
        py: Python<'py>,
        id: String,
        user_id: String,
        credential_name: String,
        credential_b64: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .upsert(&id, &user_id, &credential_name, &credential_b64)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    /// Everyone's connection when `user_id` is `None`.
    fn delete<'py>(
        &self,
        py: Python<'py>,
        credential_name: String,
        user_id: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .delete(&credential_name, user_id.as_deref())
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn find<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        credential_names: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                json_list(
                    &repository
                        .find(&user_id, &credential_names)
                        .await
                        .map_err(map_error)?,
                )
            })?,
        )
    }
}
