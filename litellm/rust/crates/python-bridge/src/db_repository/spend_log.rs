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
}
