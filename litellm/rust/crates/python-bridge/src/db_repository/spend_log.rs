use std::sync::Arc;

use chrono::{DateTime, Utc};
use litellm_repositories::{SpendLogOwner, SpendLogRepository};
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

type ToolCallFilters = (
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
);

/// The spend log repository. Each window sum answers the spend one key, team or user logged since a UTC
/// `datetime`, as a float.
#[pyclass(frozen)]
pub(crate) struct RustSpendLogRepository(Arc<SpendLogRepository>);

impl RustSpendLogRepository {
    fn window_spend<'py>(
        &self,
        py: Python<'py>,
        owner: SpendLogOwner,
        owner_id: String,
        since: DateTime<Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .find_window_spend(owner, &owner_id, since)
                    .await
                    .map_err(map_error)
            })?,
        )
    }
}

#[pymethods]
impl RustSpendLogRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(SpendLogRepository::new(
            database.repository_database()?,
        ))))
    }

    fn key_window_spend<'py>(
        &self,
        py: Python<'py>,
        api_key: String,
        since: DateTime<Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.window_spend(py, SpendLogOwner::Key, api_key, since)
    }

    fn team_window_spend<'py>(
        &self,
        py: Python<'py>,
        team_id: String,
        since: DateTime<Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.window_spend(py, SpendLogOwner::Team, team_id, since)
    }

    fn user_window_spend<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        since: DateTime<Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.window_spend(py, SpendLogOwner::User, user_id, since)
    }
    #[pyo3(signature = (request_id, *, use_writer=false))]
    fn record_by_request_id<'py>(
        &self,
        py: Python<'py>,
        request_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_request_id(&request_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (request_id_in, *, use_writer=false))]
    fn records_by_request_id_in<'py>(
        &self,
        py: Python<'py>,
        request_id_in: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_request_id_in(&request_id_in, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn records_by_start_time_desc<'py>(
        &self,
        py: Python<'py>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_start_time_desc(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (start_date, end_date, repositories, casefold_repo, *, use_writer=false))]
    fn branch_spend<'py>(
        &self,
        py: Python<'py>,
        start_date: String,
        end_date: String,
        repositories: String,
        casefold_repo: bool,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let repositories = super::json_document("repositories", repositories)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .branch_spend(
                        &start_date,
                        &end_date,
                        &repositories,
                        casefold_repo,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (interaction_id, *, use_writer=false))]
    fn interaction_billed<'py>(
        &self,
        py: Python<'py>,
        interaction_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .interaction_billed(&interaction_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (entity_id, start_at, *, use_writer=false))]
    fn key_window_seed<'py>(
        &self,
        py: Python<'py>,
        entity_id: String,
        start_at: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .key_window_seed(&entity_id, start_at, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (entity_id, start_at, before, *, use_writer=false))]
    fn key_window_seed_before_batch<'py>(
        &self,
        py: Python<'py>,
        entity_id: String,
        start_at: chrono::DateTime<chrono::Utc>,
        before: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .key_window_seed_before_batch(
                        &entity_id,
                        start_at,
                        before,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (entity_id, start_at, *, use_writer=false))]
    fn team_window_seed<'py>(
        &self,
        py: Python<'py>,
        entity_id: String,
        start_at: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .team_window_seed(&entity_id, start_at, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (entity_id, start_at, before, *, use_writer=false))]
    fn team_window_seed_before_batch<'py>(
        &self,
        py: Python<'py>,
        entity_id: String,
        start_at: chrono::DateTime<chrono::Utc>,
        before: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .team_window_seed_before_batch(
                        &entity_id,
                        start_at,
                        before,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (entity_id, start_at, *, use_writer=false))]
    fn user_window_seed<'py>(
        &self,
        py: Python<'py>,
        entity_id: String,
        start_at: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .user_window_seed(&entity_id, start_at, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (entity_id, start_at, before, *, use_writer=false))]
    fn user_window_seed_before_batch<'py>(
        &self,
        py: Python<'py>,
        entity_id: String,
        start_at: chrono::DateTime<chrono::Utc>,
        before: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .user_window_seed_before_batch(
                        &entity_id,
                        start_at,
                        before,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn insert_spend_log_deliveries<'py>(
        &self,
        py: Python<'py>,
        payloads: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let payloads = super::json_document("payloads", payloads)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .insert_spend_log_deliveries(&payloads)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn delete_spend_log_deliveries<'py>(
        &self,
        py: Python<'py>,
        delivery_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .delete_spend_log_deliveries(&delivery_ids)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn insert_spend_log_rows<'py>(
        &self,
        py: Python<'py>,
        records: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let records = super::json_document("records", records)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .insert_spend_log_rows(&records)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn spend_log_jobs_charged_by_legacy<'py>(
        &self,
        py: Python<'py>,
        request_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .spend_log_jobs_charged_by_legacy(&request_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn take_over_zero_cost_log<'py>(
        &self,
        py: Python<'py>,
        request_id: String,
        call_type: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .take_over_zero_cost_log(&request_id, &call_type, &changes)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (window, filters, scope, *, use_writer=false))]
    fn cache_activity_groups<'py>(
        &self,
        py: Python<'py>,
        window: (chrono::DateTime<chrono::Utc>, chrono::DateTime<chrono::Utc>),
        filters: (String, String, String),
        scope: (bool, Option<String>, String),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (start, end) = window;
        let (aliases, models, excluded) = filters;
        let (unrestricted, owner, teams) = scope;
        let aliases = super::json_document("aliases", aliases)?;
        let models = super::json_document("models", models)?;
        let excluded = super::json_document("excluded", excluded)?;
        let teams = super::json_document("teams", teams)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .cache_activity_groups(
                        litellm_repositories::CacheActivityGroupsParams {
                            start,
                            end,
                            aliases: &aliases,
                            models: &models,
                            excluded: &excluded,
                            unrestricted,
                            owner: owner.as_deref(),
                            teams: &teams,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (window, filters, scope, *, use_writer=false))]
    fn cache_activity_errors<'py>(
        &self,
        py: Python<'py>,
        window: (chrono::DateTime<chrono::Utc>, chrono::DateTime<chrono::Utc>),
        filters: (String, String, String),
        scope: (bool, Option<String>, String),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (start, end) = window;
        let (aliases, models, excluded) = filters;
        let (unrestricted, owner, teams) = scope;
        let aliases = super::json_document("aliases", aliases)?;
        let models = super::json_document("models", models)?;
        let excluded = super::json_document("excluded", excluded)?;
        let teams = super::json_document("teams", teams)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .cache_activity_errors(
                        litellm_repositories::CacheActivityErrorsParams {
                            start,
                            end,
                            aliases: &aliases,
                            models: &models,
                            excluded: &excluded,
                            unrestricted,
                            owner: owner.as_deref(),
                            teams: &teams,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (window, excluded, scope, *, use_writer=false))]
    fn cache_key_alias_options<'py>(
        &self,
        py: Python<'py>,
        window: (chrono::DateTime<chrono::Utc>, chrono::DateTime<chrono::Utc>),
        excluded: String,
        scope: (bool, Option<String>, String),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (start, end) = window;
        let (unrestricted, owner, teams) = scope;
        let excluded = super::json_document("excluded", excluded)?;
        let teams = super::json_document("teams", teams)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .cache_key_alias_options(
                        litellm_repositories::CacheKeyAliasOptionsParams {
                            start,
                            end,
                            excluded: &excluded,
                            unrestricted,
                            owner: owner.as_deref(),
                            teams: &teams,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (window, excluded, scope, *, use_writer=false))]
    fn cache_model_options<'py>(
        &self,
        py: Python<'py>,
        window: (chrono::DateTime<chrono::Utc>, chrono::DateTime<chrono::Utc>),
        excluded: String,
        scope: (bool, Option<String>, String),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (start, end) = window;
        let (unrestricted, owner, teams) = scope;
        let excluded = super::json_document("excluded", excluded)?;
        let teams = super::json_document("teams", teams)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .cache_model_options(
                        litellm_repositories::CacheModelOptionsParams {
                            start,
                            end,
                            excluded: &excluded,
                            unrestricted,
                            owner: owner.as_deref(),
                            teams: &teams,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (window, take, cursor, selection, *, use_writer=false))]
    fn prompt_caching_requests<'py>(
        &self,
        py: Python<'py>,
        window: (String, String),
        take: i32,
        cursor: (Option<String>, Option<String>),
        selection: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (start, end) = window;
        let (cursor_time, cursor_id) = cursor;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .prompt_caching_requests(
                        litellm_repositories::PromptCachingRequestsParams {
                            start: &start,
                            end: &end,
                            take,
                            cursor_time: cursor_time.as_deref(),
                            cursor_id: cursor_id.as_deref(),
                            selection: &selection,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (window, teams, owner, key_scope, *, use_writer=false))]
    fn team_spend_by_user<'py>(
        &self,
        py: Python<'py>,
        window: (String, String),
        teams: Vec<String>,
        owner: Option<String>,
        key_scope: Option<Vec<String>>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (start, end) = window;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .team_spend_by_user(
                        litellm_repositories::TeamSpendByUserParams {
                            start: &start,
                            end: &end,
                            teams: &teams,
                            owner: owner.as_deref(),
                            key_scope: key_scope.as_deref(),
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn alias_history<'py>(
        &self,
        py: Python<'py>,
        digests: Vec<String>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        probe_size: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .alias_history(&digests, start, end, probe_size)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, *, use_writer=false))]
    fn global_activity<'py>(
        &self,
        py: Python<'py>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .global_activity(start, end, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, user_id, *, use_writer=false))]
    fn user_activity<'py>(
        &self,
        py: Python<'py>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        user_id: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .user_activity(start, end, user_id.as_deref(), super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, *, use_writer=false))]
    fn activity_by_model<'py>(
        &self,
        py: Python<'py>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .activity_by_model(start, end, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, user_id, *, use_writer=false))]
    fn user_model_activity<'py>(
        &self,
        py: Python<'py>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        user_id: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .user_model_activity(start, end, user_id.as_deref(), super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, user_id, *, use_writer=false))]
    fn user_provider_spend<'py>(
        &self,
        py: Python<'py>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        user_id: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .user_provider_spend(start, end, user_id.as_deref(), super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, *, use_writer=false))]
    fn global_provider_spend<'py>(
        &self,
        py: Python<'py>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .global_provider_spend(start, end, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (window, api_key, scope, *, use_writer=false))]
    fn report_for_key<'py>(
        &self,
        py: Python<'py>,
        window: (chrono::DateTime<chrono::Utc>, chrono::DateTime<chrono::Utc>),
        api_key: String,
        scope: (Option<String>, Option<String>),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (start, end) = window;
        let (team_id, customer_id) = scope;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .report_for_key(
                        litellm_repositories::ReportForKeyParams {
                            start,
                            end,
                            api_key: &api_key,
                            team_id: team_id.as_deref(),
                            customer_id: customer_id.as_deref(),
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (window, user_id, scope, *, use_writer=false))]
    fn report_for_user<'py>(
        &self,
        py: Python<'py>,
        window: (chrono::DateTime<chrono::Utc>, chrono::DateTime<chrono::Utc>),
        user_id: String,
        scope: (Option<String>, Option<String>),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (start, end) = window;
        let (team_id, customer_id) = scope;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .report_for_user(
                        litellm_repositories::ReportForUserParams {
                            start,
                            end,
                            user_id: &user_id,
                            team_id: team_id.as_deref(),
                            customer_id: customer_id.as_deref(),
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, team_id, customer_id, *, use_writer=false))]
    fn report_by_customer<'py>(
        &self,
        py: Python<'py>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        team_id: Option<String>,
        customer_id: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .report_by_customer(
                        start,
                        end,
                        team_id.as_deref(),
                        customer_id.as_deref(),
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, team_id, customer_id, *, use_writer=false))]
    fn report_by_key<'py>(
        &self,
        py: Python<'py>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        team_id: Option<String>,
        customer_id: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .report_by_key(
                        start,
                        end,
                        team_id.as_deref(),
                        customer_id.as_deref(),
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, api_key, *, use_writer=false))]
    fn key_model_breakdown<'py>(
        &self,
        py: Python<'py>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        api_key: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .key_model_breakdown(start, end, &api_key, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, organization_id, team_ids, *, use_writer=false))]
    fn organization_model_breakdown<'py>(
        &self,
        py: Python<'py>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        organization_id: String,
        team_ids: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .organization_model_breakdown(
                        start,
                        end,
                        &organization_id,
                        &team_ids,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, *, use_writer=false))]
    fn spend_by_team_alias<'py>(
        &self,
        py: Python<'py>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .spend_by_team_alias(start, end, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, *, use_writer=false))]
    fn tag_totals_in_window<'py>(
        &self,
        py: Python<'py>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .tag_totals_in_window(start, end, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, team_id, *, use_writer=false))]
    fn team_model_breakdown<'py>(
        &self,
        py: Python<'py>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        team_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .team_model_breakdown(start, end, &team_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, user_id, *, use_writer=false))]
    fn user_model_breakdown<'py>(
        &self,
        py: Python<'py>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        user_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .user_model_breakdown(start, end, &user_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn all_request_tags<'py>(
        &self,
        py: Python<'py>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .all_request_tags(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn monthly_total<'py>(&self, py: Python<'py>, use_writer: bool) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .monthly_total(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, api_key, *, use_writer=false))]
    fn end_user_totals<'py>(
        &self,
        py: Python<'py>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        api_key: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .end_user_totals(start, end, api_key.as_deref(), super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (api_key, user_id, *, use_writer=false))]
    fn monthly_user_key_spend<'py>(
        &self,
        py: Python<'py>,
        api_key: String,
        user_id: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .monthly_user_key_spend(&api_key, user_id.as_deref(), super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (user_id, *, use_writer=false))]
    fn monthly_user_spend<'py>(
        &self,
        py: Python<'py>,
        user_id: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .monthly_user_spend(user_id.as_deref(), super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (user_id, take, *, use_writer=false))]
    fn top_user_keys<'py>(
        &self,
        py: Python<'py>,
        user_id: Option<String>,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .top_user_keys(user_id.as_deref(), take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn monthly_keys<'py>(&self, py: Python<'py>, use_writer: bool) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .monthly_keys(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (take, *, use_writer=false))]
    fn top_monthly_keys<'py>(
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
                    .top_monthly_keys(take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn monthly_logs<'py>(&self, py: Python<'py>, use_writer: bool) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .monthly_logs(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (api_key, *, use_writer=false))]
    fn monthly_key_logs<'py>(
        &self,
        py: Python<'py>,
        api_key: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .monthly_key_logs(&api_key, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (take, *, use_writer=false))]
    fn top_monthly_models<'py>(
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
                    .top_monthly_models(take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (user_id, take, *, use_writer=false))]
    fn top_user_models<'py>(
        &self,
        py: Python<'py>,
        user_id: Option<String>,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .top_user_models(user_id.as_deref(), take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn daily_team_totals<'py>(
        &self,
        py: Python<'py>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .daily_team_totals(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn refresh_monthly_spend<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .refresh_monthly_spend()
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn monthly_spend_view_kind<'py>(
        &self,
        py: Python<'py>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .monthly_spend_view_kind(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn all_end_users<'py>(&self, py: Python<'py>, use_writer: bool) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .all_end_users(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, *, use_writer=false))]
    fn daily_tag_spend<'py>(
        &self,
        py: Python<'py>,
        start: String,
        end: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .daily_tag_spend(&start, &end, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, tags, *, use_writer=false))]
    fn selected_tag_spend<'py>(
        &self,
        py: Python<'py>,
        start: String,
        end: String,
        tags: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .selected_tag_spend(&start, &end, &tags, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, team_id, customer_id, *, use_writer=false))]
    fn team_report<'py>(
        &self,
        py: Python<'py>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        team_id: Option<String>,
        customer_id: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .team_report(
                        start,
                        end,
                        team_id.as_deref(),
                        customer_id.as_deref(),
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, team_id, customer_id, *, use_writer=false))]
    fn customer_team_report<'py>(
        &self,
        py: Python<'py>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        team_id: String,
        customer_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .customer_team_report(
                        start,
                        end,
                        &team_id,
                        &customer_id,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn disable_bitmap_scans<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.disable_bitmap_scans().await.map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (lookup_id, *, use_writer=false))]
    fn owners_by_request<'py>(
        &self,
        py: Python<'py>,
        lookup_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .owners_by_request(&lookup_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (lookup_id, scope, *, use_writer=false))]
    fn payload_by_request<'py>(
        &self,
        py: Python<'py>,
        lookup_id: String,
        scope: (bool, Option<String>, Vec<String>),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (unrestricted, owner, teams) = scope;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .payload_by_request(
                        litellm_repositories::PayloadByRequestParams {
                            lookup_id: &lookup_id,
                            unrestricted,
                            owner: owner.as_deref(),
                            teams: &teams,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (lookup_id, start, end, *, use_writer=false))]
    fn owners_by_call<'py>(
        &self,
        py: Python<'py>,
        lookup_id: String,
        start: Option<chrono::DateTime<chrono::Utc>>,
        end: Option<chrono::DateTime<chrono::Utc>>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .owners_by_call(&lookup_id, start, end, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (lookup_id, window, scope, *, use_writer=false))]
    fn payload_by_call<'py>(
        &self,
        py: Python<'py>,
        lookup_id: String,
        window: (
            Option<chrono::DateTime<chrono::Utc>>,
            Option<chrono::DateTime<chrono::Utc>>,
        ),
        scope: (bool, Option<String>, Vec<String>),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (start, end) = window;
        let (unrestricted, owner, teams) = scope;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .payload_by_call(
                        litellm_repositories::PayloadByCallParams {
                            lookup_id: &lookup_id,
                            start,
                            end,
                            unrestricted,
                            owner: owner.as_deref(),
                            teams: &teams,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (scope, window, *, use_writer=false))]
    fn tag_breakdown<'py>(
        &self,
        py: Python<'py>,
        scope: (bool, Option<String>, Vec<String>),
        window: (
            Option<chrono::DateTime<chrono::Utc>>,
            Option<chrono::DateTime<chrono::Utc>>,
        ),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (unrestricted, owner, teams) = scope;
        let (start, end) = window;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .tag_breakdown(
                        litellm_repositories::TagBreakdownParams {
                            unrestricted,
                            owner: owner.as_deref(),
                            teams: &teams,
                            start,
                            end,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (session_id, page, scope, *, use_writer=false))]
    fn session_logs<'py>(
        &self,
        py: Python<'py>,
        session_id: String,
        page: (i64, i64),
        scope: (bool, Option<String>, Vec<String>),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (take, skip) = page;
        let (unrestricted, owner, teams) = scope;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .session_logs(
                        litellm_repositories::SessionLogsParams {
                            session_id: &session_id,
                            take,
                            skip,
                            unrestricted,
                            owner: owner.as_deref(),
                            teams: &teams,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (window, filters, *, use_writer=false))]
    fn daily_summary<'py>(
        &self,
        py: Python<'py>,
        window: (chrono::DateTime<chrono::Utc>, chrono::DateTime<chrono::Utc>),
        filters: (
            Option<String>,
            Option<String>,
            Option<String>,
            Option<Vec<String>>,
        ),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (start, end) = window;
        let (api_key, request_id, user_id, organizations) = filters;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .daily_summary(
                        litellm_repositories::DailySummaryParams {
                            start,
                            end,
                            api_key: api_key.as_deref(),
                            request_id: request_id.as_deref(),
                            user_id: user_id.as_deref(),
                            organizations: organizations.as_deref(),
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (session_ids, api_keys, display, organizations, *, use_writer=false))]
    fn session_totals<'py>(
        &self,
        py: Python<'py>,
        session_ids: Vec<String>,
        api_keys: Vec<String>,
        display: (i32, i32),
        organizations: Option<Vec<String>>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (name_size, take) = display;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .session_totals(
                        litellm_repositories::SessionTotalsParams {
                            session_ids: &session_ids,
                            api_keys: &api_keys,
                            name_size,
                            take,
                            organizations: organizations.as_deref(),
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (window, filters, take, *, use_writer=false))]
    fn legacy_logs<'py>(
        &self,
        py: Python<'py>,
        window: (
            Option<chrono::DateTime<chrono::Utc>>,
            Option<chrono::DateTime<chrono::Utc>>,
        ),
        filters: (
            Option<String>,
            Option<String>,
            Option<String>,
            Option<Vec<String>>,
        ),
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (start, end) = window;
        let (api_key, request_id, user_id, organizations) = filters;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .legacy_logs(
                        litellm_repositories::LegacyLogsParams {
                            start,
                            end,
                            api_key: api_key.as_deref(),
                            request_id: request_id.as_deref(),
                            user_id: user_id.as_deref(),
                            organizations: organizations.as_deref(),
                            take,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (session_id, scope, *, use_writer=false))]
    fn count_session_logs<'py>(
        &self,
        py: Python<'py>,
        session_id: String,
        scope: (bool, Option<String>, Vec<String>),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (unrestricted, owner, teams) = scope;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_session_logs(
                        litellm_repositories::CountSessionLogsParams {
                            session_id: &session_id,
                            unrestricted,
                            owner: owner.as_deref(),
                            teams: &teams,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (ids, *, use_writer=false))]
    fn referenced_turns<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .referenced_turns(&ids, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (ids, *, use_writer=false))]
    fn owned_session_turns<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .owned_session_turns(&ids, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (ids, path, *, use_writer=false))]
    fn owned_turns_on_path<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<String>,
        path: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .owned_turns_on_path(&ids, &path, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (ids, *, use_writer=false))]
    fn earlier_owned_turns<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .earlier_owned_turns(&ids, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (dates, scope, page, spellings, *, use_writer=false))]
    fn tool_call_page<'py>(
        &self,
        py: Python<'py>,
        dates: (String, String),
        scope: ToolCallFilters,
        page: (Option<String>, Option<String>, i32),
        spellings: (Option<String>, Option<String>, Option<String>),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (start, end) = dates;
        let (user_id, team_id, server, tool, status) = scope;
        let (cursor, request_id, take) = page;
        let (server_id, name, server_name) = spellings;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .tool_call_page(
                        litellm_repositories::ToolCallPageParams {
                            start: &start,
                            end: &end,
                            user_id: user_id.as_deref(),
                            team_id: team_id.as_deref(),
                            server: server.as_deref(),
                            tool: tool.as_deref(),
                            status: status.as_deref(),
                            cursor: cursor.as_deref(),
                            request_id: request_id.as_deref(),
                            take,
                            server_id: server_id.as_deref(),
                            name: name.as_deref(),
                            server_name: server_name.as_deref(),
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (*, use_writer=false))]
    fn estimated_rows<'py>(
        &self,
        py: Python<'py>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .estimated_rows(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (criteria, *, use_writer=false))]
    fn matching_spend_logs<'py>(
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
                    .matching_spend_logs(&criteria, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn insert_request_if_new<'py>(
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
                    .insert_request_if_new(&values)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
    #[pyo3(signature = (window, facet, ownership, page, *, use_writer=false))]
    fn recent_identities<'py>(
        &self,
        py: Python<'py>,
        window: (chrono::DateTime<chrono::Utc>, chrono::DateTime<chrono::Utc>),
        facet: (bool, Option<String>),
        ownership: (bool, Option<String>, Vec<String>),
        page: (i64, i64, i64),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (start, end) = window;
        let (end_user, search) = facet;
        let (all_rows, owner, teams) = ownership;
        let (scan_limit, take, skip) = page;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .recent_identities(
                        litellm_repositories::RecentIdentitiesParams {
                            start,
                            end,
                            end_user,
                            search: search.as_deref(),
                            all_rows,
                            owner: owner.as_deref(),
                            teams: &teams,
                            scan_limit,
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
    #[pyo3(signature = (window, filters, *, use_writer=false))]
    fn latency_per_token<'py>(
        &self,
        py: Python<'py>,
        window: (
            Option<String>,
            chrono::DateTime<chrono::Utc>,
            chrono::DateTime<chrono::Utc>,
        ),
        filters: (String, String),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (model_group, start, end) = window;
        let (api_key, customer) = filters;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .latency_per_token(
                        litellm_repositories::LatencyPerTokenParams {
                            model_group: model_group.as_deref(),
                            start,
                            end,
                            api_key: &api_key,
                            customer: &customer,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (threshold_seconds, window, filters, *, use_writer=false))]
    fn slow_model_responses<'py>(
        &self,
        py: Python<'py>,
        threshold_seconds: i32,
        window: (
            Option<String>,
            chrono::DateTime<chrono::Utc>,
            chrono::DateTime<chrono::Utc>,
        ),
        filters: (String, String),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (model_group, start, end) = window;
        let (api_key, customer) = filters;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .slow_model_responses(
                        litellm_repositories::SlowModelResponsesParams {
                            threshold_seconds,
                            model_group: model_group.as_deref(),
                            start,
                            end,
                            api_key: &api_key,
                            customer: &customer,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (model_group, start, *, use_writer=false))]
    fn request_first_token_time<'py>(
        &self,
        py: Python<'py>,
        model_group: Option<String>,
        start: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .request_first_token_time(
                        model_group.as_deref(),
                        start,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (model_group, start, end, *, use_writer=false))]
    fn daily_first_token_time<'py>(
        &self,
        py: Python<'py>,
        model_group: Option<String>,
        start: chrono::DateTime<chrono::Utc>,
        end: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .daily_first_token_time(
                        model_group.as_deref(),
                        start,
                        end,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (predicates, scope, page, *, use_writer=false))]
    fn count_filtered_logs<'py>(
        &self,
        py: Python<'py>,
        predicates: LogPredicates,
        scope: LogScope,
        page: (bool, i64),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (criteria, start, end) = predicates;
        let (by_session, limit) = page;
        let criteria = super::json_document("criteria", criteria)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_filtered_logs(
                        litellm_repositories::CountFilteredLogsParams {
                            filters: log_filters(&criteria, start, end, &scope),
                            by_session,
                            limit,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (predicates, scope, page, *, use_writer=false))]
    fn filtered_logs<'py>(
        &self,
        py: Python<'py>,
        predicates: LogPredicates,
        scope: LogScope,
        page: (String, bool, i64, i64),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (criteria, start, end) = predicates;
        let (order_by, descending, take, skip) = page;
        let criteria = super::json_document("criteria", criteria)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .filtered_logs(
                        litellm_repositories::FilteredLogsParams {
                            filters: log_filters(&criteria, start, end, &scope),
                            order_by: &order_by,
                            descending,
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

    #[pyo3(signature = (predicates, scope, page, *, use_writer=false))]
    fn filtered_log_sessions<'py>(
        &self,
        py: Python<'py>,
        predicates: LogPredicates,
        scope: LogScope,
        page: (String, bool, i64, i64),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (criteria, start, end) = predicates;
        let (order_by, descending, take, skip) = page;
        let criteria = super::json_document("criteria", criteria)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .filtered_log_sessions(
                        litellm_repositories::FilteredLogsParams {
                            filters: log_filters(&criteria, start, end, &scope),
                            order_by: &order_by,
                            descending,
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

    #[pyo3(signature = (predicates, scope, requested, *, use_writer=false))]
    fn session_representatives<'py>(
        &self,
        py: Python<'py>,
        predicates: LogPredicates,
        scope: LogScope,
        requested: (Vec<String>, Vec<String>),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (criteria, start, end) = predicates;
        let (sessions, keys) = requested;
        let criteria = super::json_document("criteria", criteria)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .session_representatives(
                        litellm_repositories::SessionRepresentativesParams {
                            filters: log_filters(&criteria, start, end, &scope),
                            sessions: &sessions,
                            keys: &keys,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (predicates, scope, scan, page, *, use_writer=false))]
    fn scan_log_sessions<'py>(
        &self,
        py: Python<'py>,
        predicates: LogPredicates,
        scope: LogScope,
        scan: SessionScan,
        page: (bool, i64, i64),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (criteria, start, end) = predicates;
        let (scan_limit, last_activity, session_key, api_key) = scan;
        let (descending, take, skip) = page;
        let criteria = super::json_document("criteria", criteria)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .scan_log_sessions(
                        litellm_repositories::ScanLogSessionsParams {
                            filters: log_filters(&criteria, start, end, &scope),
                            scan_limit,
                            last_activity: last_activity.as_deref(),
                            session_key: session_key.as_deref(),
                            api_key: api_key.as_deref(),
                            descending,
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
}

type LogPredicates = (String, Option<DateTime<Utc>>, Option<DateTime<Utc>>);
type LogScope = (
    Option<Vec<String>>,
    Option<Vec<String>>,
    Vec<String>,
    Vec<String>,
);
type SessionScan = (Option<i64>, Option<String>, Option<String>, Option<String>);

fn log_filters<'a>(
    criteria: &'a serde_json::value::RawValue,
    start: Option<DateTime<Utc>>,
    end: Option<DateTime<Utc>>,
    scope: &'a LogScope,
) -> litellm_repositories::SpendLogFilters<'a> {
    let (organizations, scope_keys, teams, excluded_keys) = scope;
    litellm_repositories::SpendLogFilters {
        criteria,
        start,
        end,
        organizations: organizations.as_deref(),
        scope_keys: scope_keys.as_deref(),
        teams,
        excluded_keys,
    }
}
