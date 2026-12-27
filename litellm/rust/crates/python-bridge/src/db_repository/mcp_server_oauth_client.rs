use std::sync::Arc;

use litellm_repositories::McpServerOauthClientRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustMcpServerOauthClientRepository(Arc<McpServerOauthClientRepository>);

#[pymethods]
impl RustMcpServerOauthClientRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(McpServerOauthClientRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (server_id, *, use_writer=false))]
    fn record_by_server_id<'py>(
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
                    .record_by_server_id(&server_id, super::side(use_writer))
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

    #[pyo3(signature = (server_id, credentials))]
    fn insert_if_absent<'py>(
        &self,
        py: Python<'py>,
        server_id: String,
        credentials: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let credentials = credentials
            .map(|s| super::json_document("credentials", s))
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .insert_if_absent(&server_id, credentials.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (server_id, credentials))]
    fn update_credentials_by_server_id<'py>(
        &self,
        py: Python<'py>,
        server_id: String,
        credentials: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let credentials = credentials
            .map(|s| super::json_document("credentials", s))
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_credentials_by_server_id(&server_id, credentials.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (server_id, credentials))]
    fn upsert_server_id_and_credentials<'py>(
        &self,
        py: Python<'py>,
        server_id: String,
        credentials: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let credentials = credentials
            .map(|s| super::json_document("credentials", s))
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_server_id_and_credentials(&server_id, credentials.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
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
