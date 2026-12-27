use std::sync::Arc;

use litellm_repositories::SkillSubmissionRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustSkillSubmissionRepository(Arc<SkillSubmissionRepository>);

#[pymethods]
impl RustSkillSubmissionRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(SkillSubmissionRepository::new(
            database.repository_database()?,
        ))))
    }

    fn scan_result<'py>(
        &self,
        py: Python<'py>,
        submission_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .scan_result(&submission_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
