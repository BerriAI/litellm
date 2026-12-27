use std::sync::Arc;

use litellm_repositories::AppGroupRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustAppGroupRepository(Arc<AppGroupRepository>);

#[pymethods]
impl RustAppGroupRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(AppGroupRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (app_group_id, *, use_writer=false))]
    fn record_by_app_group_id<'py>(
        &self,
        py: Python<'py>,
        app_group_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_app_group_id(&app_group_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
}
