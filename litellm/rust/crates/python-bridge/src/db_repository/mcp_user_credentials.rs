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
}
