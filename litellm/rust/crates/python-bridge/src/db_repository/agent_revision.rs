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
    #[pyo3(signature = (identity, version_info, authorship, content))]
    fn append_agent_version<'py>(
        &self,
        py: Python<'py>,
        identity: (String, String, String),
        version_info: (Option<i32>, i32),
        authorship: (String, Option<String>, String),
        content: (Option<String>, Option<i32>),
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (revision_id, agent_id, kind) = identity;
        let (made_from, version) = version_info;
        let (actor, saved_at, decision_by) = authorship;
        let (config, restored_from) = content;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .append_agent_version(litellm_repositories::AppendAgentVersionParams {
                        revision_id: &revision_id,
                        agent_id: &agent_id,
                        kind: &kind,
                        made_from,
                        version,
                        actor: &actor,
                        saved_at: saved_at.as_deref(),
                        decision_by: &decision_by,
                        config: config.as_deref(),
                        restored_from,
                    })
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn version_config<'py>(
        &self,
        py: Python<'py>,
        agent_id: String,
        version: i32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .version_config(&agent_id, version)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (proposal_id, version, actor, note))]
    fn deploy_proposal<'py>(
        &self,
        py: Python<'py>,
        proposal_id: String,
        version: i32,
        actor: String,
        note: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .deploy_proposal(&proposal_id, version, &actor, note.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (proposal_id, actor, status, note))]
    fn close_proposal<'py>(
        &self,
        py: Python<'py>,
        proposal_id: String,
        actor: String,
        status: String,
        note: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .close_proposal(&proposal_id, &actor, &status, note.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn get_own_change<'py>(
        &self,
        py: Python<'py>,
        change_id: String,
        actor: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .get_own_change(&change_id, &actor)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn get_admin_change<'py>(
        &self,
        py: Python<'py>,
        change_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .get_admin_change(&change_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_own_change<'py>(
        &self,
        py: Python<'py>,
        change_id: String,
        actor: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_own_change(&change_id, &actor)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_admin_change<'py>(
        &self,
        py: Python<'py>,
        change_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_admin_change(&change_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn change_at_version<'py>(
        &self,
        py: Python<'py>,
        agent_id: String,
        version: i32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .change_at_version(&agent_id, version)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (identity, revision, team, actor, config))]
    fn propose_change<'py>(
        &self,
        py: Python<'py>,
        identity: (String, String),
        revision: (String, Option<i32>),
        team: (String, String),
        actor: String,
        config: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (change_id, agent_id) = identity;
        let (kind, made_from) = revision;
        let (team_id, team_created_at) = team;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .propose_change(litellm_repositories::ProposeChangeParams {
                        change_id: &change_id,
                        agent_id: &agent_id,
                        kind: &kind,
                        made_from,
                        team_id: &team_id,
                        team_created_at: &team_created_at,
                        actor: &actor,
                        config: &config,
                    })
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (agent_id, before))]
    fn change_versions<'py>(
        &self,
        py: Python<'py>,
        agent_id: String,
        before: Option<i32>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .change_versions(&agent_id, before)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (kinds, status, agent_id, before, change_id))]
    fn recent_changes<'py>(
        &self,
        py: Python<'py>,
        kinds: Vec<String>,
        status: Option<String>,
        agent_id: Option<String>,
        before: Option<chrono::DateTime<chrono::Utc>>,
        change_id: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .recent_changes(
                        &kinds,
                        status.as_deref(),
                        agent_id.as_deref(),
                        before,
                        change_id.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (agent_id, actor, before))]
    fn own_change_versions<'py>(
        &self,
        py: Python<'py>,
        agent_id: String,
        actor: String,
        before: Option<i32>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .own_change_versions(&agent_id, &actor, before)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (kinds, actor, filters, cursor))]
    fn own_recent_changes<'py>(
        &self,
        py: Python<'py>,
        kinds: Vec<String>,
        actor: String,
        filters: (Option<String>, Option<String>),
        cursor: (Option<chrono::DateTime<chrono::Utc>>, Option<String>),
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (status, agent_id) = filters;
        let (before, change_id) = cursor;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .own_recent_changes(litellm_repositories::OwnRecentChangesParams {
                        kinds: &kinds,
                        actor: &actor,
                        status: status.as_deref(),
                        agent_id: agent_id.as_deref(),
                        before,
                        change_id: change_id.as_deref(),
                    })
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn readable_history_fields<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .readable_history_fields()
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn history_page<'py>(&self, py: Python<'py>, after: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.history_page(&after).await.map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn replace_history_config<'py>(
        &self,
        py: Python<'py>,
        replacement: String,
        record_id: String,
        original: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .replace_history_config(&replacement, &record_id, &original)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
