use std::sync::Arc;

use litellm_repositories::RetiredAgentRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustRetiredAgentRepository(Arc<RetiredAgentRepository>);

#[pymethods]
impl RustRetiredAgentRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(RetiredAgentRepository::new(
            database.repository_database()?,
        ))))
    }
    #[pyo3(signature = (original_agent_id, *, use_writer=false))]
    fn record_by_original_agent_id<'py>(
        &self,
        py: Python<'py>,
        original_agent_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_original_agent_id(&original_agent_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn retire_agent<'py>(&self, py: Python<'py>, agent_id: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .retire_agent(&agent_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
