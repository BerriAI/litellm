use std::sync::Arc;

use litellm_repositories::McpUserEnvVarsRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustMcpUserEnvVarsRepository(Arc<McpUserEnvVarsRepository>);

#[pymethods]
impl RustMcpUserEnvVarsRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(McpUserEnvVarsRepository::new(
            database.repository_database()?,
        ))))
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

    fn remove_env_vars<'py>(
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
                    .remove_env_vars(&user_id, &server_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn merge_env_vars<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        server_id: String,
        contents: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .merge_env_vars(&user_id, &server_id, &contents)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn rotate_env_vars<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        server_id: String,
        contents: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .rotate_env_vars(&user_id, &server_id, &contents)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
