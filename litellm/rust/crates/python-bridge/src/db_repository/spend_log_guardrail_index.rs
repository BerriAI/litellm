use std::sync::Arc;

use litellm_repositories::SpendLogGuardrailIndexRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustSpendLogGuardrailIndexRepository(Arc<SpendLogGuardrailIndexRepository>);

#[pymethods]
impl RustSpendLogGuardrailIndexRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(SpendLogGuardrailIndexRepository::new(
            database.repository_database()?,
        ))))
    }
    #[pyo3(signature = (guardrail_ids, policy_id, window, page, *, use_writer=false))]
    fn usage_logs<'py>(
        &self,
        py: Python<'py>,
        guardrail_ids: Option<Vec<String>>,
        policy_id: Option<String>,
        window: (
            Option<chrono::DateTime<chrono::Utc>>,
            Option<chrono::DateTime<chrono::Utc>>,
        ),
        page: (i64, i64),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .usage_logs(
                        guardrail_ids.as_deref(),
                        policy_id.as_deref(),
                        window.0,
                        window.1,
                        page,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (guardrail_ids, policy_id, window, selection, *, use_writer=false))]
    fn usage_action_page<'py>(
        &self,
        py: Python<'py>,
        guardrail_ids: Option<Vec<String>>,
        policy_id: Option<String>,
        window: (
            Option<chrono::DateTime<chrono::Utc>>,
            Option<chrono::DateTime<chrono::Utc>>,
        ),
        selection: (String, i64, i64),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .usage_action_page(
                        guardrail_ids.as_deref(),
                        policy_id.as_deref(),
                        window,
                        &selection.0,
                        (selection.1, selection.2),
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (guardrail_ids, policy_id, start, end, *, use_writer=false))]
    fn usage_log_count<'py>(
        &self,
        py: Python<'py>,
        guardrail_ids: Option<Vec<String>>,
        policy_id: Option<String>,
        start: Option<chrono::DateTime<chrono::Utc>>,
        end: Option<chrono::DateTime<chrono::Utc>>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .usage_log_count(
                        guardrail_ids.as_deref(),
                        policy_id.as_deref(),
                        start,
                        end,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn index_guardrails<'py>(&self, py: Python<'py>, rows: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows = super::json_document("rows", rows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .index_guardrails(&rows)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
