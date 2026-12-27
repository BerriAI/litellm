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
}
