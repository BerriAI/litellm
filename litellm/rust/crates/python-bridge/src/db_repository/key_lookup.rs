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

    #[pyo3(signature = (token, *, use_writer=false))]
    fn record_by_token<'py>(
        &self,
        py: Python<'py>,
        token: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_token(&token, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (agent_id_in, *, use_writer=false))]
    fn records_by_agent_id_in<'py>(
        &self,
        py: Python<'py>,
        agent_id_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_agent_id_in(&agent_id_in, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (team_id, expires_lt, take, *, use_writer=false))]
    fn records_by_team_id_and_expires_lt_take<'py>(
        &self,
        py: Python<'py>,
        team_id: String,
        expires_lt: chrono::DateTime<chrono::Utc>,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_team_id_and_expires_lt_take(
                        &team_id,
                        expires_lt,
                        take,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (token_in, *, use_writer=false))]
    fn records_by_token_in<'py>(
        &self,
        py: Python<'py>,
        token_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_token_in(&token_in, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (organization_id, *, use_writer=false))]
    fn records_by_organization_id<'py>(
        &self,
        py: Python<'py>,
        organization_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_organization_id(&organization_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (token, *, use_writer=false))]
    fn record_by_token_with_object_permission<'py>(
        &self,
        py: Python<'py>,
        token: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_token_with_object_permission(&token, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (key_alias, take, *, use_writer=false))]
    fn records_by_key_alias_take<'py>(
        &self,
        py: Python<'py>,
        key_alias: String,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_key_alias_take(&key_alias, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (key_id, *, use_writer=false))]
    fn record_by_key_id_with_object_permission<'py>(
        &self,
        py: Python<'py>,
        key_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_key_id_with_object_permission(&key_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (team_id, token_in, *, use_writer=false))]
    fn records_by_team_id_and_token_in<'py>(
        &self,
        py: Python<'py>,
        team_id: String,
        token_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_team_id_and_token_in(&team_id, &token_in, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (key_alias_in, *, use_writer=false))]
    fn records_by_key_alias_in<'py>(
        &self,
        py: Python<'py>,
        key_alias_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_key_alias_in(&key_alias_in, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (key_id, *, use_writer=false))]
    fn record_by_key_id<'py>(
        &self,
        py: Python<'py>,
        key_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_key_id(&key_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (token, *, use_writer=false))]
    fn record_by_token_with_budget<'py>(
        &self,
        py: Python<'py>,
        token: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_token_with_budget(&token, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (key_alias_in, *, use_writer=false))]
    fn records_by_key_alias_in_with_budget<'py>(
        &self,
        py: Python<'py>,
        key_alias_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_key_alias_in_with_budget(&key_alias_in, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (team_id_in, *, use_writer=false))]
    fn records_by_team_id_in<'py>(
        &self,
        py: Python<'py>,
        team_id_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_team_id_in(&team_id_in, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (team_id, *, use_writer=false))]
    fn records_by_team_id<'py>(
        &self,
        py: Python<'py>,
        team_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_team_id(&team_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (user_id, *, use_writer=false))]
    fn records_by_user_id<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_user_id(&user_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (team_id_in, take, *, use_writer=false))]
    fn records_by_team_id_in_by_created_at_desc_take<'py>(
        &self,
        py: Python<'py>,
        team_id_in: Vec<String>,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_team_id_in_by_created_at_desc_take(
                        &team_id_in,
                        take,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (take, *, use_writer=false))]
    fn records_by_created_at_desc_take<'py>(
        &self,
        py: Python<'py>,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_created_at_desc_take(take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (user_id, *, use_writer=false))]
    fn records_by_user_id_with_budget<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_user_id_with_budget(&user_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (team_id, take, *, use_writer=false))]
    fn records_by_team_id_with_budget_take<'py>(
        &self,
        py: Python<'py>,
        team_id: String,
        take: Option<i64>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_team_id_with_budget_take(&team_id, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (key_alias, *, use_writer=false))]
    fn records_by_key_alias<'py>(
        &self,
        py: Python<'py>,
        key_alias: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_key_alias(&key_alias, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn delete_by_token<'py>(&self, py: Python<'py>, token: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_token(&token)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (token, rotation_count, last_rotation_at, key_rotation_at))]
    fn record_rotation<'py>(
        &self,
        py: Python<'py>,
        token: String,
        rotation_count: Option<i32>,
        last_rotation_at: Option<chrono::DateTime<chrono::Utc>>,
        key_rotation_at: Option<chrono::DateTime<chrono::Utc>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_rotation(&token, rotation_count, last_rotation_at, key_rotation_at)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn update_spend_by_token<'py>(
        &self,
        py: Python<'py>,
        token: String,
        spend: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_spend_by_token(&token, spend)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (token, blocked, metadata))]
    fn update_blocked_and_metadata_by_token<'py>(
        &self,
        py: Python<'py>,
        token: String,
        blocked: Option<bool>,
        metadata: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let metadata = super::json_document("metadata", metadata)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_blocked_and_metadata_by_token(&token, blocked, &metadata)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (token, object_permission_id))]
    fn update_rows_object_permission_id_by_token<'py>(
        &self,
        py: Python<'py>,
        token: String,
        object_permission_id: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_rows_object_permission_id_by_token(
                        &token,
                        object_permission_id.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (skip, take, *, use_writer=false))]
    fn app_resource_page<'py>(
        &self,
        py: Python<'py>,
        skip: i64,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .app_resource_page(skip, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn assign_missing_key_id<'py>(
        &self,
        py: Python<'py>,
        token: String,
        key_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .assign_missing_key_id(&token, &key_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn key_default_tiers<'py>(
        &self,
        py: Python<'py>,
        budget_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .key_default_tiers(&budget_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (user_id, blocked, *, use_writer=false))]
    fn records_by_user_id_and_blocked<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        blocked: bool,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_user_id_and_blocked(&user_id, blocked, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (user_id, team_id, *, use_writer=false))]
    fn records_by_user_id_and_team_id<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        team_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_user_id_and_team_id(&user_id, &team_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn delete_rows_by_token_in<'py>(
        &self,
        py: Python<'py>,
        tokens: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_rows_by_token_in(&tokens)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn delete_rows_by_token<'py>(
        &self,
        py: Python<'py>,
        token: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_rows_by_token(&token)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (user_id, *, use_writer=false))]
    fn unblocked_keys_by_user<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .unblocked_keys_by_user(&user_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_key_allowlists<'py>(
        &self,
        py: Python<'py>,
        model_name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_key_allowlists(&model_name)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn revoke_agent_keys<'py>(
        &self,
        py: Python<'py>,
        agent_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .revoke_agent_keys(&agent_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn increment_spend<'py>(
        &self,
        py: Python<'py>,
        token: String,
        cost: f64,
        active_at: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .increment_spend(&token, cost, active_at)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (project_id, team_id, *, use_writer=false))]
    fn count_outside_project_team<'py>(
        &self,
        py: Python<'py>,
        project_id: String,
        team_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_outside_project_team(&project_id, &team_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn lock_organization_keys<'py>(
        &self,
        py: Python<'py>,
        organization_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_organization_keys(&organization_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn delete_for_organization<'py>(
        &self,
        py: Python<'py>,
        organization_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_for_organization(&organization_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (cursor, take, *, use_writer=false))]
    fn window_limits_page<'py>(
        &self,
        py: Python<'py>,
        cursor: String,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .window_limits_page(&cursor, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn current_window_limits<'py>(
        &self,
        py: Python<'py>,
        row_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .current_window_limits(&row_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn compare_window_limits<'py>(
        &self,
        py: Python<'py>,
        row_id: String,
        expected_json: String,
        updated_json: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .compare_window_limits(&row_id, &expected_json, &updated_json)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (budget_ids, *, use_writer=false))]
    fn rows_for_spend_reset<'py>(
        &self,
        py: Python<'py>,
        budget_ids: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .rows_for_spend_reset(&budget_ids, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn reset_linked_spend<'py>(
        &self,
        py: Python<'py>,
        budgets: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let budgets = super::json_document("budgets", budgets)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .reset_linked_spend(&budgets)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn lock_reset_rows<'py>(
        &self,
        py: Python<'py>,
        budget_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .lock_reset_rows(&budget_ids)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn reset_spend_page<'py>(
        &self,
        py: Python<'py>,
        rows: String,
        guarded: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows = super::json_document("rows", rows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .reset_spend_page(&rows, guarded)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (token, *, use_writer=false))]
    fn creator_billing_details<'py>(
        &self,
        py: Python<'py>,
        token: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .creator_billing_details(&token, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
    #[pyo3(signature = (digests, *, use_writer=false))]
    fn current_digest_details<'py>(
        &self,
        py: Python<'py>,
        digests: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .current_digest_details(&digests, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (after, take, *, use_writer=false))]
    fn global_reset_keys<'py>(
        &self,
        py: Python<'py>,
        after: String,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .global_reset_keys(&after, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_keys_for_global_reset<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .lock_keys_for_global_reset()
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn reset_all_key_spend<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.reset_all_key_spend().await.map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn collection_entities<'py>(
        &self,
        py: Python<'py>,
        entities: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let entities = super::json_document("entities", entities)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .collection_entities(&entities)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (settings, take, skip, kind))]
    fn collection_rules<'py>(
        &self,
        py: Python<'py>,
        settings: String,
        take: i64,
        skip: i64,
        kind: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let settings = super::json_document("settings", settings)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .collection_rules(&settings, take, skip, kind.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn owner_collection_keys<'py>(
        &self,
        py: Python<'py>,
        owner: String,
        dashboard_team: String,
        take: i64,
        skip: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .owner_collection_keys(&owner, &dashboard_team, take, skip)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn model_key_state<'py>(
        &self,
        py: Python<'py>,
        token: String,
        key_alias: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .model_key_state(&token, &key_alias)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_model_key<'py>(
        &self,
        py: Python<'py>,
        identity: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_model_key(&identity)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn insert_with_budget<'py>(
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
                    .insert_with_budget(&values)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn lock_tokens_for_delete<'py>(
        &self,
        py: Python<'py>,
        tokens: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_tokens_for_delete(&tokens)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (tokens, owner))]
    fn remove_owned_keys<'py>(
        &self,
        py: Python<'py>,
        tokens: Vec<String>,
        owner: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .remove_owned_keys(&tokens, owner.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn lock_team_keys_for_delete<'py>(
        &self,
        py: Python<'py>,
        teams: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_team_keys_for_delete(&teams)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn remove_team_keys<'py>(
        &self,
        py: Python<'py>,
        teams: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .remove_team_keys(&teams)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (expires, reset_at, take, *, use_writer=false))]
    fn expiring_budget_keys<'py>(
        &self,
        py: Python<'py>,
        expires: chrono::DateTime<chrono::Utc>,
        reset_at: chrono::DateTime<chrono::Utc>,
        take: Option<i32>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .expiring_budget_keys(expires, reset_at, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (tokens, *, use_writer=false))]
    fn keys_by_spend<'py>(
        &self,
        py: Python<'py>,
        tokens: Option<Vec<String>>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .keys_by_spend(tokens.as_deref(), super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (criteria, *, use_writer=false))]
    fn first_matching_record<'py>(
        &self,
        py: Python<'py>,
        criteria: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let criteria = super::json_document("criteria", criteria)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_matching_record(&criteria, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (token, *, use_writer=false))]
    fn first_record_by_token<'py>(
        &self,
        py: Python<'py>,
        token: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_token(&token, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn insert_key_if_new<'py>(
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
                    .insert_key_if_new(&values)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn change_with_permission<'py>(
        &self,
        py: Python<'py>,
        token: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .change_with_permission(&token, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn change_key<'py>(
        &self,
        py: Python<'py>,
        token: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .change_key(&token, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (now, ceiling, default_cutoff, *, use_writer=false))]
    fn keys_due_for_alert<'py>(
        &self,
        py: Python<'py>,
        now: chrono::DateTime<chrono::Utc>,
        ceiling: chrono::DateTime<chrono::Utc>,
        default_cutoff: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .keys_due_for_alert(now, ceiling, default_cutoff, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (through, *, use_writer=false))]
    fn keys_due_for_rotation<'py>(
        &self,
        py: Python<'py>,
        through: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .keys_due_for_rotation(through, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn replace_key_groups<'py>(
        &self,
        py: Python<'py>,
        token: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .replace_key_groups(&token, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (group_id, *, use_writer=false))]
    fn keys_in_group<'py>(
        &self,
        py: Python<'py>,
        group_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .keys_in_group(&group_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (exact, prefixes, max_rows, *, use_writer=false))]
    fn matching_aliases<'py>(
        &self,
        py: Python<'py>,
        exact: Vec<String>,
        prefixes: Vec<String>,
        max_rows: i32,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .matching_aliases(&exact, &prefixes, max_rows, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (management_route, info_route, all_team_models, ui_team, *, use_writer=false))]
    fn legacy_access_counts<'py>(
        &self,
        py: Python<'py>,
        management_route: String,
        info_route: String,
        all_team_models: String,
        ui_team: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .legacy_access_counts(
                        &management_route,
                        &info_route,
                        &all_team_models,
                        &ui_team,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (aliases, take, *, use_writer=false))]
    fn model_alias_warnings<'py>(
        &self,
        py: Python<'py>,
        aliases: Vec<String>,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .model_alias_warnings(&aliases, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (*, use_writer=false))]
    fn callback_metadata<'py>(
        &self,
        py: Python<'py>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .callback_metadata(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (user_ids, excluded_team, *, use_writer=false))]
    fn key_counts_by_user_id<'py>(
        &self,
        py: Python<'py>,
        user_ids: Vec<String>,
        excluded_team: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .key_counts_by_user_id(&user_ids, &excluded_team, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (team_ids, *, use_writer=false))]
    fn key_counts_by_team_id<'py>(
        &self,
        py: Python<'py>,
        team_ids: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .key_counts_by_team_id(&team_ids, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (team_id, user_ids, *, use_writer=false))]
    fn team_user_keys<'py>(
        &self,
        py: Python<'py>,
        team_id: String,
        user_ids: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .team_user_keys(&team_id, &user_ids, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn delete_team_user_keys<'py>(
        &self,
        py: Python<'py>,
        team_id: String,
        user_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_team_user_keys(&team_id, &user_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn remove_keys_for_users<'py>(
        &self,
        py: Python<'py>,
        user_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .remove_keys_for_users(&user_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn remove_keys_for_team_users<'py>(
        &self,
        py: Python<'py>,
        team_id: String,
        user_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .remove_keys_for_team_users(&team_id, &user_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_key_window_settings<'py>(
        &self,
        py: Python<'py>,
        row_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_key_window_settings(&row_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn release_inactive_alias<'py>(
        &self,
        py: Python<'py>,
        key_alias: String,
        team_id: String,
        user_id: String,
        now: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .release_inactive_alias(&key_alias, &team_id, &user_id, now)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (token, team_id, models, max_budget, permission_id))]
    fn lock_unassigned_key<'py>(
        &self,
        py: Python<'py>,
        token: String,
        team_id: Option<String>,
        models: Vec<String>,
        max_budget: Option<f64>,
        permission_id: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_unassigned_key(
                        &token,
                        team_id.as_deref(),
                        &models,
                        max_budget,
                        permission_id.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn rotate_key<'py>(
        &self,
        py: Python<'py>,
        token: String,
        changes: String,
        new_token: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .rotate_key(&token, &changes, &new_token)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (team_id, now, user_ids, *, use_writer=false))]
    fn active_team_user_keys<'py>(
        &self,
        py: Python<'py>,
        team_id: String,
        now: chrono::DateTime<chrono::Utc>,
        user_ids: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .active_team_user_keys(&team_id, now, &user_ids, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (team_id, now, take, *, use_writer=false))]
    fn active_team_keys<'py>(
        &self,
        py: Python<'py>,
        team_id: String,
        now: chrono::DateTime<chrono::Utc>,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .active_team_keys(&team_id, now, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn change_fleet_limits<'py>(
        &self,
        py: Python<'py>,
        token: String,
        changes: String,
        key_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .change_fleet_limits(&token, &changes, &key_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (key_alias, key_id, *, use_writer=false))]
    fn fleet_key_matches<'py>(
        &self,
        py: Python<'py>,
        key_alias: Option<String>,
        key_id: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .fleet_key_matches(
                        key_alias.as_deref(),
                        key_id.as_deref(),
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (after, take, *, use_writer=false))]
    fn fleet_key_page<'py>(
        &self,
        py: Python<'py>,
        after: Option<String>,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .fleet_key_page(after.as_deref(), take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (scope, search, team_id, *, use_writer=false))]
    fn count_visible_aliases<'py>(
        &self,
        py: Python<'py>,
        scope: (String, bool, Option<String>, Vec<String>),
        search: Option<String>,
        team_id: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (session_team, admin, user_id, teams) = scope;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_visible_aliases(
                        litellm_repositories::CountVisibleAliasesParams {
                            session_team: &session_team,
                            admin,
                            user_id: user_id.as_deref(),
                            teams: &teams,
                            search: search.as_deref(),
                            team_id: team_id.as_deref(),
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (scope, search, team_id, page, *, use_writer=false))]
    fn visible_aliases<'py>(
        &self,
        py: Python<'py>,
        scope: (String, bool, Option<String>, Vec<String>),
        search: Option<String>,
        team_id: Option<String>,
        page: (i64, i64),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (session_team, admin, user_id, teams) = scope;
        let (take, skip) = page;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .visible_aliases(
                        litellm_repositories::VisibleAliasesParams {
                            session_team: &session_team,
                            admin,
                            user_id: user_id.as_deref(),
                            teams: &teams,
                            search: search.as_deref(),
                            team_id: team_id.as_deref(),
                            take,
                            skip,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (filters, ordering, take, skip, *, use_writer=false))]
    fn listed_keys<'py>(
        &self,
        py: Python<'py>,
        filters: String,
        ordering: String,
        take: i64,
        skip: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filters = super::json_document("filters", filters)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .listed_keys(&filters, &ordering, take, skip, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (filters, *, use_writer=false))]
    fn count_listed_keys<'py>(
        &self,
        py: Python<'py>,
        filters: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filters = super::json_document("filters", filters)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_listed_keys(&filters, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
