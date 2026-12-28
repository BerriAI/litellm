use std::{sync::Arc, time::Duration};

use litellm_repositories::{AgentSessionRepository, NewAgentSession, PersonRef, SessionParties};
use pyo3::{exceptions::PyValueError, prelude::*};
use serde_json::value::RawValue;

use super::{json, json_list};
use crate::db::{RustDatabase, map_error};

/// The agent session repository. Sessions, their periods and their logs come back as JSON text.
#[pyclass(frozen)]
pub(crate) struct RustAgentSessionRepository(Arc<AgentSessionRepository>);

#[pymethods]
impl RustAgentSessionRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(AgentSessionRepository::new(
            database.repository_database()?,
        ))))
    }

    /// Stores the session and returns its first period.
    #[expect(
        clippy::too_many_arguments,
        reason = "each is a keyword argument in Python"
    )]
    #[pyo3(signature = (
        session_id, key_hash, *, agent_id, team_id, user_id, models, mcp_servers, services, metadata, lifetime,
        max_lifetime
    ))]
    fn insert<'py>(
        &self,
        py: Python<'py>,
        session_id: String,
        key_hash: String,
        agent_id: String,
        team_id: String,
        user_id: Option<String>,
        models: Vec<String>,
        mcp_servers: Vec<String>,
        services: Vec<String>,
        metadata: String,
        lifetime: Duration,
        max_lifetime: Duration,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let metadata = RawValue::from_string(metadata)
            .map_err(|error| PyValueError::new_err(format!("metadata is not JSON: {error}")))?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let period = repository
                    .insert(&NewAgentSession {
                        id: &session_id,
                        key_hash: &key_hash,
                        agent_id: &agent_id,
                        team_id: &team_id,
                        user_id: user_id.as_deref(),
                        models: &models,
                        mcp_servers: &mcp_servers,
                        services: &services,
                        metadata: &metadata,
                        lifetime,
                        max_lifetime,
                    })
                    .await
                    .map_err(map_error)?;
                litellm_host_python::json_dumps(&period)
            })?,
        )
    }

    fn find<'py>(&self, py: Python<'py>, session_id: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                json(
                    repository
                        .find(&session_id)
                        .await
                        .map_err(map_error)?
                        .as_ref(),
                )
            })?,
        )
    }

    /// The renewed period, or `None` when the session is over.
    fn renew<'py>(
        &self,
        py: Python<'py>,
        session_id: String,
        lifetime: Duration,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                json(
                    repository
                        .renew(&session_id, lifetime)
                        .await
                        .map_err(map_error)?
                        .as_ref(),
                )
            })?,
        )
    }

    fn end<'py>(
        &self,
        py: Python<'py>,
        session_id: String,
        reason: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .end(&session_id, &reason)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn end_expired<'py>(
        &self,
        py: Python<'py>,
        agent_id: String,
        limit: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .end_expired(&agent_id, limit)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn find_standing<'py>(
        &self,
        py: Python<'py>,
        agent_id: String,
        team_id: String,
        user_id: Option<String>,
        session_id: Option<String>,
        services: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let parties = SessionParties {
                    agent_id: &agent_id,
                    team_id: &team_id,
                    user_id: user_id.as_deref(),
                };
                let standing = repository
                    .find_standing(parties, session_id.as_deref(), services.as_deref())
                    .await
                    .map_err(map_error)?;
                litellm_host_python::json_dumps(&standing)
            })?,
        )
    }

    /// Up to two user ids matching `value`, read as a `user_id`, `sso_user_id` or `email`.
    fn find_up_to_two_people<'py>(
        &self,
        py: Python<'py>,
        kind: &str,
        value: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let person = match kind {
            "user_id" => PersonRef::UserId(value),
            "sso_user_id" => PersonRef::SsoUserId(value),
            "email" => PersonRef::Email(value),
            _ => return Err(PyValueError::new_err("unknown kind of person reference")),
        };
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .find_up_to_two_people(&person)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn find_logs<'py>(
        &self,
        py: Python<'py>,
        key_hash: String,
        limit: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                json_list(
                    &repository
                        .find_logs(&key_hash, limit)
                        .await
                        .map_err(map_error)?,
                )
            })?,
        )
    }
}
