use std::sync::Arc;

use litellm_repositories::DailyPolicyMetricsRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustDailyPolicyMetricsRepository(Arc<DailyPolicyMetricsRepository>);

#[pymethods]
impl RustDailyPolicyMetricsRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(DailyPolicyMetricsRepository::new(
            database.repository_database()?,
        ))))
    }
    #[pyo3(signature = (start, end, include_end, *, use_writer=false))]
    fn daily_metrics<'py>(
        &self,
        py: Python<'py>,
        start: String,
        end: String,
        include_end: bool,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .daily_metrics(&start, &end, include_end, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
