use std::sync::Arc;

use litellm_repositories::AgentRevisionRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustAgentRevisionRepository(Arc<AgentRevisionRepository>);

#[pymethods]
impl RustAgentRevisionRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(AgentRevisionRepository::new(
            database.repository_database()?,
        ))))
    }
    #[pyo3(signature = (agent_ids, team_ids, user_id))]
    fn open_team_agent_ids<'py>(
        &self,
        py: Python<'py>,
        agent_ids: Vec<String>,
        team_ids: Vec<String>,
        user_id: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .open_team_agent_ids(&agent_ids, &team_ids, user_id.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
