use std::sync::Arc;

use litellm_repositories::AgentIdentityRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

/// The agent identity repository.
#[pyclass(frozen)]
pub(crate) struct RustAgentIdentityRepository(Arc<AgentIdentityRepository>);

#[pymethods]
impl RustAgentIdentityRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(AgentIdentityRepository::new(
            database.repository_database()?,
        ))))
    }

    /// Whether the identity of `agent_id` was stamped as authenticated now. False when it is no longer the
    /// active one at `revision`, or its agent is disabled or no longer identity managed.
    fn record_authentication<'py>(
        &self,
        py: Python<'py>,
        agent_id: String,
        revision: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .record_authentication(&agent_id, &revision)
                    .await
                    .map_err(map_error)
            })?,
        )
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

    #[pyo3(signature = (provider, tenant_id, workload_principal_id, *, use_writer=false))]
    fn record_by_provider_and_tenant_id_and_workload_principal_id<'py>(
        &self,
        py: Python<'py>,
        provider: String,
        tenant_id: String,
        workload_principal_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_provider_and_tenant_id_and_workload_principal_id(
                        &provider,
                        &tenant_id,
                        &workload_principal_id,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn bind_agent_identity<'py>(
        &self,
        py: Python<'py>,
        insert_values: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let insert_values = super::json_document("insert_values", insert_values)?;
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .bind_agent_identity(&insert_values, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn deactivate_binding<'py>(
        &self,
        py: Python<'py>,
        agent_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .deactivate_binding(&agent_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
