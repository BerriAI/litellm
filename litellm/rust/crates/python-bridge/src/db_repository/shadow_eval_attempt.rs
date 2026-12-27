use std::sync::Arc;

use litellm_repositories::ShadowEvalAttemptRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustShadowEvalAttemptRepository(Arc<ShadowEvalAttemptRepository>);

#[pymethods]
impl RustShadowEvalAttemptRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ShadowEvalAttemptRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (job_id_in, outcome, *, use_writer=false))]
    fn first_record_by_job_id_in_and_outcome_by_created_at_desc<'py>(
        &self,
        py: Python<'py>,
        job_id_in: Vec<String>,
        outcome: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_job_id_in_and_outcome_by_created_at_desc(
                        &job_id_in,
                        &outcome,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
    #[pyo3(signature = (jobs, *, use_writer=false))]
    fn attempts_by_job<'py>(
        &self,
        py: Python<'py>,
        jobs: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .attempts_by_job(&jobs, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn record_attempt<'py>(&self, py: Python<'py>, values: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_attempt(&values)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }
}
