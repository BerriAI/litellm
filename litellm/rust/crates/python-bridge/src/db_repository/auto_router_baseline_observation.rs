use std::sync::Arc;

use litellm_repositories::AutoRouterBaselineObservationRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustAutoRouterBaselineObservationRepository(
    Arc<AutoRouterBaselineObservationRepository>,
);

#[pymethods]
impl RustAutoRouterBaselineObservationRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(
            AutoRouterBaselineObservationRepository::new(database.repository_database()?),
        )))
    }
    #[pyo3(signature = (scope, after_revision, cursor, page_size, withdraw_from))]
    fn observation_page<'py>(
        &self,
        py: Python<'py>,
        scope: String,
        after_revision: i64,
        cursor: Option<f64>,
        page_size: i32,
        withdraw_from: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .observation_page(&scope, after_revision, cursor, page_size, withdraw_from)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn create_comparison<'py>(
        &self,
        py: Python<'py>,
        scope: String,
        api_key: String,
        session_id: String,
        router_name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .create_comparison(&scope, &api_key, &session_id, &router_name)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn lock_comparison<'py>(&self, py: Python<'py>, scope: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_comparison(&scope)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn append_observation<'py>(
        &self,
        py: Python<'py>,
        request_id: String,
        scope: String,
        started_at: f64,
        revision: i64,
        data: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .append_observation(&request_id, &scope, started_at, revision, &data)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn flag_conflict<'py>(
        &self,
        py: Python<'py>,
        request_id: String,
        scope: String,
        data: String,
        revision: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let data = super::json_document("data", data)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .flag_conflict(&request_id, &scope, &data, revision)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn read_conflict<'py>(
        &self,
        py: Python<'py>,
        request_id: String,
        scope: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .read_conflict(&request_id, &scope)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn advance_revision<'py>(
        &self,
        py: Python<'py>,
        scope: String,
        revision: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .advance_revision(&scope, revision)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn unpublished<'py>(&self, py: Python<'py>, scope: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.unpublished(&scope).await.map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (scope, revision, started_at))]
    fn changed_since<'py>(
        &self,
        py: Python<'py>,
        scope: String,
        revision: i64,
        started_at: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .changed_since(&scope, revision, started_at)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn publish_revision<'py>(
        &self,
        py: Python<'py>,
        scope: String,
        history: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .publish_revision(&scope, &history)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn retire_scopes<'py>(
        &self,
        py: Python<'py>,
        cutoff: chrono::DateTime<chrono::Utc>,
        batch_size: i32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .retire_scopes(cutoff, batch_size)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn remove_observations<'py>(
        &self,
        py: Python<'py>,
        cutoff: chrono::DateTime<chrono::Utc>,
        batch_size: i32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .remove_observations(cutoff, batch_size)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn claim_dirty<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.claim_dirty().await.map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn publish_logs<'py>(
        &self,
        py: Python<'py>,
        changes: String,
        unstored: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        let unstored = super::json_document("unstored", unstored)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .publish_logs(&changes, &unstored)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn publish_sessions<'py>(
        &self,
        py: Python<'py>,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .publish_sessions(&changes)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn publish_user_sessions<'py>(
        &self,
        py: Python<'py>,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .publish_user_sessions(&changes)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn publish_days<'py>(&self, py: Python<'py>, changes: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.publish_days(&changes).await.map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn publish_observations<'py>(
        &self,
        py: Python<'py>,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .publish_observations(&changes)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
