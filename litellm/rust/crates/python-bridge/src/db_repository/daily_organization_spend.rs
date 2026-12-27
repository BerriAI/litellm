use std::sync::Arc;

use litellm_repositories::DailyOrganizationSpendRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustDailyOrganizationSpendRepository(Arc<DailyOrganizationSpendRepository>);

#[pymethods]
impl RustDailyOrganizationSpendRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(DailyOrganizationSpendRepository::new(
            database.repository_database()?,
        ))))
    }

    fn upsert_daily_org<'py>(&self, py: Python<'py>, rows: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows = super::json_document("rows", rows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_daily_org(&rows)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
