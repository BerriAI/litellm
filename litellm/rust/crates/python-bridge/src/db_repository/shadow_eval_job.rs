use std::sync::Arc;

use litellm_repositories::ShadowEvalJobRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustShadowEvalJobRepository(Arc<ShadowEvalJobRepository>);

#[pymethods]
impl RustShadowEvalJobRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ShadowEvalJobRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (ends_at_gt, *, use_writer=false))]
    fn records_by_stopped_at_null_and_ends_at_gt<'py>(
        &self,
        py: Python<'py>,
        ends_at_gt: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_stopped_at_null_and_ends_at_gt(ends_at_gt, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (group_id, *, use_writer=false))]
    fn records_by_group_id<'py>(
        &self,
        py: Python<'py>,
        group_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_group_id(&group_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
