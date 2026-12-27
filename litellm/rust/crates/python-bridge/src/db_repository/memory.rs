use std::sync::Arc;

use litellm_repositories::MemoryRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustMemoryRepository(Arc<MemoryRepository>);

#[pymethods]
impl RustMemoryRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(MemoryRepository::new(
            database.repository_database()?,
        ))))
    }

    fn agent_key<'py>(&self, py: Python<'py>, key: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.agent_key(&key).await.map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (caller, key))]
    fn remove_fact<'py>(
        &self,
        py: Python<'py>,
        caller: (Option<String>, Option<String>, Option<String>, String, bool),
        key: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (viewer, agent, team, grants, configured) = caller;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .remove_fact(litellm_repositories::RemoveFactParams {
                        viewer: viewer.as_deref(),
                        agent: agent.as_deref(),
                        team: team.as_deref(),
                        grants: &grants,
                        configured,
                        key: &key,
                    })
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (caller, key))]
    fn visible_fact<'py>(
        &self,
        py: Python<'py>,
        caller: (Option<String>, Option<String>, Option<String>, String, bool),
        key: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (viewer, agent, team, grants, configured) = caller;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .visible_fact(litellm_repositories::VisibleFactParams {
                        viewer: viewer.as_deref(),
                        agent: agent.as_deref(),
                        team: team.as_deref(),
                        grants: &grants,
                        configured,
                        key: &key,
                    })
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (caller, fact, vector))]
    fn insert_fact<'py>(
        &self,
        py: Python<'py>,
        caller: (Option<String>, Option<String>, Option<String>, String, bool),
        fact: (String, String, String, String),
        vector: (Option<String>, String, Option<String>),
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (viewer, agent, team, grants, configured) = caller;
        let (memory_id, content, scope, scope_id) = fact;
        let (model, embedding, vector_key) = vector;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .insert_fact(litellm_repositories::InsertFactParams {
                        viewer: viewer.as_deref(),
                        agent: agent.as_deref(),
                        team: team.as_deref(),
                        grants: &grants,
                        configured,
                        memory_id: &memory_id,
                        content: &content,
                        scope: &scope,
                        scope_id: &scope_id,
                        model: model.as_deref(),
                        embedding: &embedding,
                        vector_key: vector_key.as_deref(),
                    })
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (caller, fact, vector))]
    fn update_fact<'py>(
        &self,
        py: Python<'py>,
        caller: (Option<String>, Option<String>, Option<String>, String, bool),
        fact: (String, String, String, String),
        vector: (Option<String>, String, Option<String>),
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (viewer, agent, team, grants, configured) = caller;
        let (memory_id, content, scope, scope_id) = fact;
        let (model, embedding, vector_key) = vector;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_fact(litellm_repositories::UpdateFactParams {
                        viewer: viewer.as_deref(),
                        agent: agent.as_deref(),
                        team: team.as_deref(),
                        grants: &grants,
                        configured,
                        memory_id: &memory_id,
                        content: &content,
                        scope: &scope,
                        scope_id: &scope_id,
                        model: model.as_deref(),
                        embedding: &embedding,
                        vector_key: vector_key.as_deref(),
                    })
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (caller, filters, vector, page))]
    fn search_facts<'py>(
        &self,
        py: Python<'py>,
        caller: (Option<String>, Option<String>, Option<String>, String, bool),
        filters: (Option<String>, Option<String>, String),
        vector: (String, Option<String>, String),
        page: (i64, i64),
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (viewer, agent, team, grants, configured) = caller;
        let (scope, scope_id, query) = filters;
        let (embedding, model, distances) = vector;
        let (limit, offset) = page;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .search_facts(litellm_repositories::SearchFactsParams {
                        viewer: viewer.as_deref(),
                        agent: agent.as_deref(),
                        team: team.as_deref(),
                        grants: &grants,
                        configured,
                        scope: scope.as_deref(),
                        scope_id: scope_id.as_deref(),
                        query: &query,
                        embedding: &embedding,
                        model: model.as_deref(),
                        distances: &distances,
                        limit,
                        offset,
                    })
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (viewer, agent, team, grants, configured))]
    fn list_spaces<'py>(
        &self,
        py: Python<'py>,
        viewer: Option<String>,
        agent: Option<String>,
        team: Option<String>,
        grants: String,
        configured: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .list_spaces(
                        viewer.as_deref(),
                        agent.as_deref(),
                        team.as_deref(),
                        &grants,
                        configured,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (admin, user_id, team_id, key, *, use_writer=false))]
    fn legacy_by_key<'py>(
        &self,
        py: Python<'py>,
        admin: bool,
        user_id: Option<String>,
        team_id: Option<String>,
        key: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .legacy_by_key(
                        admin,
                        user_id.as_deref(),
                        team_id.as_deref(),
                        &key,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (caller, filters, *, use_writer=false))]
    fn count_legacy<'py>(
        &self,
        py: Python<'py>,
        caller: (bool, Option<String>, Option<String>),
        filters: (Option<String>, Option<String>, Option<String>),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (admin, user_id, team_id) = caller;
        let (search, prefix, key) = filters;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_legacy(
                        litellm_repositories::CountLegacyParams {
                            admin,
                            user_id: user_id.as_deref(),
                            team_id: team_id.as_deref(),
                            search: search.as_deref(),
                            prefix: prefix.as_deref(),
                            key: key.as_deref(),
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (caller, filters, pagination, *, use_writer=false))]
    fn legacy_page<'py>(
        &self,
        py: Python<'py>,
        caller: (bool, Option<String>, Option<String>),
        filters: (Option<String>, Option<String>, Option<String>),
        pagination: (i64, i64),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (admin, user_id, team_id) = caller;
        let (search, prefix, key) = filters;
        let (take, skip) = pagination;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .legacy_page(
                        litellm_repositories::LegacyPageParams {
                            admin,
                            user_id: user_id.as_deref(),
                            team_id: team_id.as_deref(),
                            search: search.as_deref(),
                            prefix: prefix.as_deref(),
                            key: key.as_deref(),
                            take,
                            skip,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn create_memory<'py>(&self, py: Python<'py>, values: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.create_memory(&values).await.map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn edit_memory<'py>(
        &self,
        py: Python<'py>,
        memory_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .edit_memory(&memory_id, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn delete_memory<'py>(
        &self,
        py: Python<'py>,
        memory_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_memory(&memory_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
}
