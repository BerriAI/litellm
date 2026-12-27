use std::sync::Arc;

use litellm_repositories::CustomerBudgetIncreaseRequestRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustCustomerBudgetIncreaseRequestRepository(
    Arc<CustomerBudgetIncreaseRequestRepository>,
);

#[pymethods]
impl RustCustomerBudgetIncreaseRequestRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(
            CustomerBudgetIncreaseRequestRepository::new(database.repository_database()?),
        )))
    }

    #[pyo3(signature = (request_id, *, use_writer=false))]
    fn record_by_request_id<'py>(
        &self,
        py: Python<'py>,
        request_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_request_id(&request_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (customer_member_id, status, *, use_writer=false))]
    fn count_records_by_customer_member_id_and_status<'py>(
        &self,
        py: Python<'py>,
        customer_member_id: String,
        status: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_records_by_customer_member_id_and_status(
                        &customer_member_id,
                        &status,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
