use std::sync::Arc;

use litellm_repositories::SkillsRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustSkillsRepository(Arc<SkillsRepository>);

#[pymethods]
impl RustSkillsRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(SkillsRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (skill_id, *, use_writer=false))]
    fn record_by_skill_id<'py>(
        &self,
        py: Python<'py>,
        skill_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_skill_id(&skill_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn delete_by_skill_id<'py>(
        &self,
        py: Python<'py>,
        skill_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_skill_id(&skill_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
}
