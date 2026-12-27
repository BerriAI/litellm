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
    #[pyo3(signature = (values, file_content))]
    fn create_skill<'py>(
        &self,
        py: Python<'py>,
        values: String,
        file_content: Option<Vec<u8>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .create_skill(&values, file_content.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    #[pyo3(signature = (owners, skip, take, *, use_writer=false))]
    fn skills_by_creators<'py>(
        &self,
        py: Python<'py>,
        owners: Option<Vec<String>>,
        skip: Option<i64>,
        take: Option<i64>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .skills_by_creators(owners.as_deref(), skip, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
