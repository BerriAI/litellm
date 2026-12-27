use std::sync::Arc;

use litellm_repositories::DailyModelUsageRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustDailyModelUsageRepository(Arc<DailyModelUsageRepository>);

#[pymethods]
impl RustDailyModelUsageRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(DailyModelUsageRepository::new(
            database.repository_database()?,
        ))))
    }

    fn increment_usage<'py>(
        &self,
        py: Python<'py>,
        identity: (String, String, String, String, String),
        tokens: (f64, i64, i64),
        requests: (i64, i64, i64),
        timings: (i64, i64),
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (date, model_group, model, custom_llm_provider, task_type) = identity;
        let (spend, prompt_tokens, completion_tokens) = tokens;
        let (request_count, successful_requests, failed_requests) = requests;
        let (total_response_time_ms, timed_requests) = timings;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .increment_usage(litellm_repositories::IncrementModelUsageParams {
                        date: &date,
                        model_group: &model_group,
                        model: &model,
                        custom_llm_provider: &custom_llm_provider,
                        task_type: &task_type,
                        spend,
                        prompt_tokens,
                        completion_tokens,
                        request_count,
                        successful_requests,
                        failed_requests,
                        total_response_time_ms,
                        timed_requests,
                    })
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (start, end, *, use_writer=false))]
    fn task_usage<'py>(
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
                    .task_usage(&start, &end, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, *, use_writer=false))]
    fn deployment_usage<'py>(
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
                    .deployment_usage(&start, &end, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, selected, *, use_writer=false))]
    fn selected_daily_usage<'py>(
        &self,
        py: Python<'py>,
        start: String,
        end: String,
        selected: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let selected = super::json_document("selected", selected)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .selected_daily_usage(&start, &end, &selected, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, *, use_writer=false))]
    fn daily_totals<'py>(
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
                    .daily_totals(&start, &end, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
