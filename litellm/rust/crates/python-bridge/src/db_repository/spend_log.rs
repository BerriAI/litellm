use std::sync::Arc;

use chrono::{DateTime, Utc};
use litellm_repositories::{SpendLogOwner, SpendLogRepository};
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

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
}
