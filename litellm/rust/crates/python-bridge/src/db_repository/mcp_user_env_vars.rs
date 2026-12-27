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
}
