use std::sync::Arc;

use litellm_repositories::KeyLookupRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

/// The key lookup repository. Keys are answered as their hashes, and a team's key limits as JSON text.
#[pyclass(frozen)]
pub(crate) struct RustKeyLookupRepository(Arc<KeyLookupRepository>);

#[pymethods]
impl RustKeyLookupRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(KeyLookupRepository::new(
            database.repository_database()?,
        ))))
    }

    /// Whether a key other than `except_token` has the alias.
    #[pyo3(signature = (key_alias, *, except_token=None))]
    fn alias_in_use<'py>(
        &self,
        py: Python<'py>,
        key_alias: String,
        except_token: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .alias_in_use(&key_alias, except_token.as_deref())
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    /// The hash of every key the user owns.
    fn tokens_of_user<'py>(&self, py: Python<'py>, user_id: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.tokens_of_user(&user_id).await.map_err(map_error)
            })?,
        )
    }

    /// How many keys belong to the project.
    fn count_of_project<'py>(
        &self,
        py: Python<'py>,
        project_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .count_of_project(&project_id)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    /// The limits of every key of the team.
    fn limits_of_team<'py>(&self, py: Python<'py>, team_id: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                super::json_list(
                    &repository
                        .limits_of_team(&team_id)
                        .await
                        .map_err(map_error)?,
                )
            })?,
        )
    }

    /// The hash of the newest key of the user in the team that JWT auth may reuse, or `None`.
    #[pyo3(signature = (user_id, team_id, *, ui_session_team_id))]
    fn newest_reusable_token<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        team_id: Option<String>,
        ui_session_team_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .newest_reusable_token(&user_id, team_id.as_deref(), &ui_session_team_id)
                    .await
                    .map_err(map_error)
            })?,
        )
    }
}
