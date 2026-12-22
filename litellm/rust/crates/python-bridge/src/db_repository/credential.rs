use std::sync::Arc;

use litellm_repositories::{CredentialRepository, StoredCredential};
use pyo3::{exceptions::PyValueError, prelude::*};
use serde_json::value::RawValue;

use crate::db::{RustDatabase, map_error};

fn json_document(column: &str, text: String) -> PyResult<Box<RawValue>> {
    RawValue::from_string(text)
        .map_err(|error| PyValueError::new_err(format!("{column} is not JSON: {error}")))
}

fn stored_credential(
    credential_name: String,
    display_name: Option<String>,
    credential_values: String,
    credential_info: String,
    written_by: String,
) -> PyResult<StoredCredential> {
    Ok(StoredCredential {
        credential_name,
        display_name,
        credential_values: json_document("credential_values", credential_values)?,
        credential_info: json_document("credential_info", credential_info)?,
        written_by,
    })
}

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

    #[pyo3(signature = (credential_name, *, prefer_writer=false, use_writer=false))]
    fn find_by_name<'py>(
        &self,
        py: Python<'py>,
        credential_name: String,
        prefer_writer: bool,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let side = if prefer_writer && !use_writer {
                    litellm_repositories::Side::PreferWriter
                } else {
                    super::side(use_writer)
                };
                let credential = repository
                    .find_by_name(&credential_name, side)
                    .await
                    .map_err(map_error)?;
                super::json(credential.as_ref())
            })?,
        )
    }

    /// Whether the credential was stored, which it is not when its name is taken.
    #[pyo3(signature = (*, credential_name, display_name, credential_values, credential_info, written_by))]
    fn insert<'py>(
        &self,
        py: Python<'py>,
        credential_name: String,
        display_name: Option<String>,
        credential_values: String,
        credential_info: String,
        written_by: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let credential = stored_credential(
            credential_name,
            display_name,
            credential_values,
            credential_info,
            written_by,
        )?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.insert(&credential).await.map_err(map_error)
            })?,
        )
    }

    /// Whether there was a credential of that name to replace.
    #[pyo3(signature = (*, credential_name, display_name, credential_values, credential_info, written_by))]
    fn update<'py>(
        &self,
        py: Python<'py>,
        credential_name: String,
        display_name: Option<String>,
        credential_values: String,
        credential_info: String,
        written_by: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let credential = stored_credential(
            credential_name,
            display_name,
            credential_values,
            credential_info,
            written_by,
        )?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.update(&credential).await.map_err(map_error)
            })?,
        )
    }

    /// Whether there was a credential of that name to delete.
    fn delete<'py>(&self, py: Python<'py>, credential_name: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.delete(&credential_name).await.map_err(map_error)
            })?,
        )
    }
}
