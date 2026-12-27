use std::sync::Arc;

use litellm_repositories::RetiredAgentIdentityRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustRetiredAgentIdentityRepository(Arc<RetiredAgentIdentityRepository>);

#[pymethods]
impl RustRetiredAgentIdentityRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(RetiredAgentIdentityRepository::new(
            database.repository_database()?,
        ))))
    }
    #[pyo3(signature = (provider, tenant_id, client_id, *, use_writer=false))]
    fn record_by_provider_and_tenant_id_and_client_id<'py>(
        &self,
        py: Python<'py>,
        provider: String,
        tenant_id: String,
        client_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_provider_and_tenant_id_and_client_id(
                        &provider,
                        &tenant_id,
                        &client_id,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn remember_agent_identity<'py>(
        &self,
        py: Python<'py>,
        values: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .remember_agent_identity(&values)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
