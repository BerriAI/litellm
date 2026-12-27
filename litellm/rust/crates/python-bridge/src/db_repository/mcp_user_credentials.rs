use std::sync::Arc;

use litellm_repositories::McpUserCredentialsRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustMcpUserCredentialsRepository(Arc<McpUserCredentialsRepository>);

#[pymethods]
impl RustMcpUserCredentialsRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(McpUserCredentialsRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (user_id, server_id_in, *, use_writer=false))]
    fn records_by_user_id_and_server_id_in<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        server_id_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_user_id_and_server_id_in(
                        &user_id,
                        &server_id_in,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (server_id, *, use_writer=false))]
    fn records_by_server_id<'py>(
        &self,
        py: Python<'py>,
        server_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_server_id(&server_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (server_id_in, *, use_writer=false))]
    fn records_by_server_id_in<'py>(
        &self,
        py: Python<'py>,
        server_id_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_server_id_in(&server_id_in, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn delete_rows_by_user_id_and_server_id_and_credential_b64<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        server_id: String,
        credential_b64: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_rows_by_user_id_and_server_id_and_credential_b64(
                        &user_id,
                        &server_id,
                        &credential_b64,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn replace_credential_if_unchanged<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        server_id: String,
        credential_b64: String,
        new_credential_b64: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .replace_credential_if_unchanged(
                        &user_id,
                        &server_id,
                        &credential_b64,
                        &new_credential_b64,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn upsert_user_id_and_server_id_and_credential_b64<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        server_id: String,
        credential_b64: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_user_id_and_server_id_and_credential_b64(
                        &user_id,
                        &server_id,
                        &credential_b64,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn rotate_credential_if_unchanged<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        server_id: String,
        credential_b64: String,
        new_credential_b64: String,
        updated_at: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .rotate_credential_if_unchanged(
                        &user_id,
                        &server_id,
                        &credential_b64,
                        &new_credential_b64,
                        updated_at,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn delete_by_user_id_and_server_id<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        server_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_user_id_and_server_id(&user_id, &server_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn delete_rows_by_server_id_and_user_id_in<'py>(
        &self,
        py: Python<'py>,
        server_id: String,
        user_id_in: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_rows_by_server_id_and_user_id_in(&server_id, &user_id_in)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn update_credential_b64_by_user_id_and_server_id<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        server_id: String,
        credential_b64: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_credential_b64_by_user_id_and_server_id(
                        &user_id,
                        &server_id,
                        &credential_b64,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
    #[pyo3(signature = (user_id, server_id, *, use_writer=false))]
    fn record_by_user_id_and_server_id<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        server_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_user_id_and_server_id(&user_id, &server_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
    #[pyo3(signature = (*, use_writer=false))]
    fn records<'py>(&self, py: Python<'py>, use_writer: bool) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records(super::side(use_writer))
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

    fn remove_server_rows<'py>(
        &self,
        py: Python<'py>,
        server_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .remove_server_rows(&server_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
