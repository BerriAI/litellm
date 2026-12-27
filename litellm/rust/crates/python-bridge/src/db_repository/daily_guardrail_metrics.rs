use std::sync::Arc;

use litellm_repositories::DailyGuardrailMetricsRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustDailyGuardrailMetricsRepository(Arc<DailyGuardrailMetricsRepository>);

#[pymethods]
impl RustDailyGuardrailMetricsRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(DailyGuardrailMetricsRepository::new(
            database.repository_database()?,
        ))))
    }
    #[pyo3(signature = (guardrail_id, *, use_writer=false))]
    fn first_record_by_guardrail_id<'py>(
        &self,
        py: Python<'py>,
        guardrail_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_guardrail_id(&guardrail_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
    #[pyo3(signature = (start, end, include_end, guardrail_ids, *, use_writer=false))]
    fn daily_metrics<'py>(
        &self,
        py: Python<'py>,
        start: String,
        end: String,
        include_end: bool,
        guardrail_ids: Option<Vec<String>>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .daily_metrics(
                        &start,
                        &end,
                        include_end,
                        guardrail_ids.as_deref(),
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn add_counts<'py>(
        &self,
        py: Python<'py>,
        guardrail_id: String,
        date: String,
        counts: (i64, i64, i64, i64),
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (requests_evaluated, passed_count, blocked_count, flagged_count) = counts;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .add_counts(litellm_repositories::AddCountsParams {
                        guardrail_id: &guardrail_id,
                        date: &date,
                        requests_evaluated,
                        passed_count,
                        blocked_count,
                        flagged_count,
                    })
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn add_timed_counts<'py>(
        &self,
        py: Python<'py>,
        guardrail_id: String,
        date: String,
        counts: (i64, i64, i64, i64),
        latency: (f64, i64),
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (requests_evaluated, passed_count, blocked_count, flagged_count) = counts;
        let (total_latency_ms, latency_count) = latency;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .add_timed_counts(litellm_repositories::AddTimedCountsParams {
                        guardrail_id: &guardrail_id,
                        date: &date,
                        requests_evaluated,
                        passed_count,
                        blocked_count,
                        flagged_count,
                        total_latency_ms,
                        latency_count,
                    })
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
