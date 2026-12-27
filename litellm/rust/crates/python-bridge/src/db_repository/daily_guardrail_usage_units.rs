use std::sync::Arc;

use litellm_repositories::DailyGuardrailUsageUnitsRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustDailyGuardrailUsageUnitsRepository(Arc<DailyGuardrailUsageUnitsRepository>);

#[pymethods]
impl RustDailyGuardrailUsageUnitsRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(DailyGuardrailUsageUnitsRepository::new(
            database.repository_database()?,
        ))))
    }
    #[pyo3(signature = (start, end, guardrail_ids, *, use_writer=false))]
    fn daily_units<'py>(
        &self,
        py: Python<'py>,
        start: String,
        end: String,
        guardrail_ids: Option<Vec<String>>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .daily_units(
                        &start,
                        &end,
                        guardrail_ids.as_deref(),
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
