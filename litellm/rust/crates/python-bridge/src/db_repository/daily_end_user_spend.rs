use std::sync::Arc;

use litellm_repositories::DailyEndUserSpendRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustDailyEndUserSpendRepository(Arc<DailyEndUserSpendRepository>);

#[pymethods]
impl RustDailyEndUserSpendRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(DailyEndUserSpendRepository::new(
            database.repository_database()?,
        ))))
    }

    fn customers_for_key_defaults<'py>(
        &self,
        py: Python<'py>,
        user_ids: Vec<String>,
        budget_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .customers_for_key_defaults(&user_ids, &budget_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn upsert_daily_end_user<'py>(
        &self,
        py: Python<'py>,
        rows: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows = super::json_document("rows", rows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_daily_end_user(&rows)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
