use std::sync::Arc;

use litellm_repositories::CredentialRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

/// The credential repository. Each credential is answered as JSON text, its values still encrypted.
#[pyclass(frozen)]
pub(crate) struct RustCredentialRepository(Arc<CredentialRepository>);

#[pymethods]
impl RustCredentialRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(CredentialRepository::new(
            database.repository_database()?,
        ))))
    }

    fn find_all<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                super::json_list(&repository.find_all().await.map_err(map_error)?)
            })?,
        )
    }

    #[pyo3(signature = (credential_name, *, prefer_writer=false))]
    fn find_by_name<'py>(
        &self,
        py: Python<'py>,
        credential_name: String,
        prefer_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let credential = repository
                    .find_by_name(&credential_name, prefer_writer)
                    .await
                    .map_err(map_error)?;
                super::json(credential.as_ref())
            })?,
        )
    }
}
