use std::{sync::Arc, time::Duration};

use litellm_repositories::{AgentApprovalRepository, ApprovalDecision, ApprovalRequest};
use pyo3::prelude::*;

use super::json;
use crate::db::{RustDatabase, map_error};

/// The agent approval repository. Rows come back as JSON text.
#[pyclass(frozen)]
pub(crate) struct RustAgentApprovalRepository(Arc<AgentApprovalRepository>);

#[pymethods]
impl RustAgentApprovalRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(AgentApprovalRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (new_id, *, agent_id, team_id, user_id, service_id, request_hash, waits))]
    #[expect(clippy::too_many_arguments, reason = "one row, by keyword from Python")]
    fn claim<'py>(
        &self,
        py: Python<'py>,
        new_id: String,
        agent_id: String,
        team_id: String,
        user_id: String,
        service_id: String,
        request_hash: String,
        waits: Duration,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let request = ApprovalRequest {
                    agent_id: &agent_id,
                    team_id: &team_id,
                    user_id: &user_id,
                    service_id: &service_id,
                    request_hash: &request_hash,
                };
                let claim = repository
                    .claim(request, &new_id, waits)
                    .await
                    .map_err(map_error)?;
                litellm_host_python::json_dumps(&claim)
            })?,
        )
    }

    fn find<'py>(
        &self,
        py: Python<'py>,
        approval_id: String,
        agent_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                json(
                    repository
                        .find(&approval_id, &agent_id)
                        .await
                        .map_err(map_error)?
                        .as_ref(),
                )
            })?,
        )
    }

    /// The decided approval, or `None` when it can't be decided any more.
    fn decide<'py>(
        &self,
        py: Python<'py>,
        approval_id: String,
        agent_id: String,
        status: String,
        decided_by: String,
        lasts: Duration,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let decision = ApprovalDecision {
                    status: &status,
                    decided_by: &decided_by,
                    lasts,
                };
                json(
                    repository
                        .decide(&approval_id, &agent_id, decision)
                        .await
                        .map_err(map_error)?
                        .as_ref(),
                )
            })?,
        )
    }
}
