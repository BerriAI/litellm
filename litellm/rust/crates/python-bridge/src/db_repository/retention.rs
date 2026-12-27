use std::sync::Arc;

use crate::db::{RustDatabase, map_error};
use chrono::{NaiveDate, NaiveDateTime};
use litellm_repositories::{RetentionCutoff, RetentionRepository};
use pyo3::{exceptions::PyValueError, prelude::*};

fn expiry(table: &str, cutoff: &str) -> PyResult<RetentionCutoff> {
    let instant = || {
        cutoff
            .parse::<NaiveDateTime>()
            .map_err(|_| PyValueError::new_err("Expected UTC timestamp cutoff"))
    };
    let day = || {
        cutoff
            .parse::<NaiveDate>()
            .map(|date| date.to_string())
            .map_err(|_| PyValueError::new_err("Expected date cutoff"))
    };
    Ok(match table {
        "LiteLLM_SpendLogs" => RetentionCutoff::Logs(instant()?),
        "LiteLLM_SpendLogToolIndex" => RetentionCutoff::ToolIndex(instant()?),
        "LiteLLM_SpendLogGuardrailIndex" => RetentionCutoff::GuardrailIndex(instant()?),
        "LiteLLM_AutoRouterSession" => RetentionCutoff::RouterSession(instant()?),
        "LiteLLM_AutoRouterUserSession" => RetentionCutoff::RouterUserSession(instant()?),
        "LiteLLM_AutoRouterDailySpend" => RetentionCutoff::RouterDay(day()?),
        "LiteLLM_HealthCheckTable" => RetentionCutoff::Health(instant()?),
        "LiteLLM_DailyTagSpend" => RetentionCutoff::TagDay(day()?),

        _ => return Err(PyValueError::new_err("Unsupported retention target")),
    })
}

#[pyclass(frozen)]
pub(crate) struct RustRetentionRepository(Arc<RetentionRepository>);

#[pymethods]
impl RustRetentionRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(RetentionRepository::new(
            database.repository_database()?,
        ))))
    }
    fn delete_expired<'py>(
        &self,
        py: Python<'py>,
        table: String,
        cutoff: String,
        limit: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let cutoff = expiry(&table, &cutoff)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .delete_expired(&cutoff, limit)
                    .await
                    .map_err(map_error)
            })?,
        )
    }
    fn count_expired<'py>(
        &self,
        py: Python<'py>,
        table: String,
        cutoff: String,
        limit: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let cutoff = expiry(&table, &cutoff)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .count_expired(&cutoff, limit)
                    .await
                    .map_err(map_error)
            })?,
        )
    }
    fn measure_storage<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .measure_storage()
                    .await
                    .map_err(map_error)
                    .map(|s| {
                        (
                            s.allocated_bytes,
                            s.live_rows,
                            s.dead_rows,
                            s.inserted_total,
                            s.deleted_total,
                        )
                    })
            })?,
        )
    }
    fn analyze<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(
                py,
                async move { repository.analyze().await.map_err(map_error) },
            )?,
        )
    }
    fn load_size_state<'py>(&self, py: Python<'py>, param: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.load_size_state(&param).await.map_err(map_error)
            })?,
        )
    }
    fn save_size_state<'py>(
        &self,
        py: Python<'py>,
        param: String,
        state: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .save_size_state(&param, &state)
                    .await
                    .map_err(map_error)
            })?,
        )
    }
    fn size_step_cutoff<'py>(&self, py: Python<'py>, offset: i64) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .size_step_cutoff(offset)
                    .await
                    .map_err(map_error)
                    .map(|instant| instant.map(|time| time.and_utc()))
            })?,
        )
    }
    fn is_partitioned<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.is_partitioned().await.map_err(map_error)
            })?,
        )
    }
    fn list_partitions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .list_partitions()
                    .await
                    .map_err(map_error)
                    .map(|rows| {
                        rows.into_iter()
                            .map(|row| (row.name, row.bound))
                            .collect::<Vec<_>>()
                    })
            })?,
        )
    }
    fn ensure_partition<'py>(
        &self,
        py: Python<'py>,
        name: String,
        lower: NaiveDate,
        upper: NaiveDate,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .ensure_partition(&name, lower, upper)
                    .await
                    .map_err(map_error)
            })?,
        )
    }
    fn drop_partition<'py>(
        &self,
        py: Python<'py>,
        name: String,
        bound: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .drop_partition(&name, &bound)
                    .await
                    .map_err(map_error)
            })?,
        )
    }
}
