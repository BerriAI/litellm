use std::sync::Arc;

use litellm_repositories::DailyCustomerMemberSpendRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustDailyCustomerMemberSpendRepository(Arc<DailyCustomerMemberSpendRepository>);

#[pymethods]
impl RustDailyCustomerMemberSpendRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(DailyCustomerMemberSpendRepository::new(
            database.repository_database()?,
        ))))
    }

    fn upsert_daily_customer_member<'py>(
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
                    .upsert_daily_customer_member(&rows)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
