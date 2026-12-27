use std::sync::Arc;

use litellm_repositories::UserProviderCredentialsRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustUserProviderCredentialsRepository(Arc<UserProviderCredentialsRepository>);

#[pymethods]
impl RustUserProviderCredentialsRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(UserProviderCredentialsRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (credential_name, *, use_writer=false))]
    fn records_by_credential_name<'py>(
        &self,
        py: Python<'py>,
        credential_name: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_credential_name(&credential_name, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (user_id, *, use_writer=false))]
    fn records_by_user_id<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_user_id(&user_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (credential_name_in, user_id, *, use_writer=false))]
    fn records_by_credential_name_in_and_user_id<'py>(
        &self,
        py: Python<'py>,
        credential_name_in: Vec<String>,
        user_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_credential_name_in_and_user_id(
                        &credential_name_in,
                        &user_id,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn delete_rows_by_user_id_and_credential_name_and_provider<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        credential_name: String,
        provider: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_rows_by_user_id_and_credential_name_and_provider(
                        &user_id,
                        &credential_name,
                        &provider,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn delete_rows_by_user_id_and_credential_name<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        credential_name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_rows_by_user_id_and_credential_name(&user_id, &credential_name)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn delete_rows_by_credential_name<'py>(
        &self,
        py: Python<'py>,
        credential_name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_rows_by_credential_name(&credential_name)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn upsert_user_credential<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        credential_name: String,
        provider: String,
        credential_b64: String,
        new_credential_b64: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_user_credential(
                        &user_id,
                        &credential_name,
                        &provider,
                        &credential_b64,
                        &new_credential_b64,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }
    #[pyo3(signature = (user_id, credential_name, *, use_writer=false))]
    fn record_by_user_id_and_credential_name<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        credential_name: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_user_id_and_credential_name(
                        &user_id,
                        &credential_name,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
}
