use std::sync::Arc;

use litellm_repositories::PerformanceAlertStateRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustPerformanceAlertStateRepository(Arc<PerformanceAlertStateRepository>);

#[pymethods]
impl RustPerformanceAlertStateRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(PerformanceAlertStateRepository::new(
            database.repository_database()?,
        ))))
    }

    fn count_new_alerts<'py>(
        &self,
        py: Python<'py>,
        cap: i32,
        added: i32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_new_alerts(cap, added)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn start_monitoring<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.start_monitoring().await.map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn initialize_alert_usage<'py>(
        &self,
        py: Python<'py>,
        cap: i64,
        categories: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .initialize_alert_usage(cap, &categories)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (owner, position, counts, initial))]
    fn advance_sweep<'py>(
        &self,
        py: Python<'py>,
        owner: String,
        position: (String, String, String, bool),
        counts: (i32, i32, bool),
        initial: (Option<String>, String),
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (day, scope, cursor, wrapped) = position;
        let (checked, skipped, completed) = counts;
        let (first_scope, first_cursor) = initial;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .advance_sweep(litellm_repositories::AdvanceSweepParams {
                        owner: &owner,
                        day: &day,
                        scope: &scope,
                        cursor: &cursor,
                        wrapped,
                        checked,
                        skipped,
                        completed,
                        first_scope: first_scope.as_deref(),
                        first_cursor: &first_cursor,
                    })
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn index_ready<'py>(&self, py: Python<'py>, index_name: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .index_ready(&index_name)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn set_monitoring<'py>(&self, py: Python<'py>, enabled: bool) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .set_monitoring(enabled)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn claim_sweep<'py>(
        &self,
        py: Python<'py>,
        owner: String,
        duration: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .claim_sweep(&owner, &duration)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn monitor<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.monitor().await.map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn monitor_lock<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.monitor_lock().await.map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn gateway_page<'py>(
        &self,
        py: Python<'py>,
        day: String,
        start: String,
        limit: i32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .gateway_page(&day, &start, limit)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (day, start, limit, cursor, through))]
    fn key_page<'py>(
        &self,
        py: Python<'py>,
        day: String,
        start: String,
        limit: i32,
        cursor: String,
        through: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .key_page(&day, &start, limit, &cursor, through.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (day, start, limit, cursor, through))]
    fn key_next<'py>(
        &self,
        py: Python<'py>,
        day: String,
        start: String,
        limit: i32,
        cursor: String,
        through: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .key_next(&day, &start, limit, &cursor, through.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (day, start, limit, cursor, through))]
    fn model_page<'py>(
        &self,
        py: Python<'py>,
        day: String,
        start: String,
        limit: i32,
        cursor: String,
        through: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .model_page(&day, &start, limit, &cursor, through.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (day, start, limit, cursor, through))]
    fn model_next<'py>(
        &self,
        py: Python<'py>,
        day: String,
        start: String,
        limit: i32,
        cursor: String,
        through: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .model_next(&day, &start, limit, &cursor, through.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (day, start, limit, cursor, through))]
    fn team_page<'py>(
        &self,
        py: Python<'py>,
        day: String,
        start: String,
        limit: i32,
        cursor: String,
        through: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .team_page(&day, &start, limit, &cursor, through.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (day, start, limit, cursor, through))]
    fn team_next<'py>(
        &self,
        py: Python<'py>,
        day: String,
        start: String,
        limit: i32,
        cursor: String,
        through: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .team_next(&day, &start, limit, &cursor, through.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (day, start, limit, cursor, through))]
    fn user_page<'py>(
        &self,
        py: Python<'py>,
        day: String,
        start: String,
        limit: i32,
        cursor: String,
        through: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .user_page(&day, &start, limit, &cursor, through.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (day, start, limit, cursor, through))]
    fn user_next<'py>(
        &self,
        py: Python<'py>,
        day: String,
        start: String,
        limit: i32,
        cursor: String,
        through: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .user_next(&day, &start, limit, &cursor, through.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn limit_scan_resources<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.limit_scan_resources().await.map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
