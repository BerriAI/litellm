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

    fn submit<'py>(&self, py: Python<'py>, values: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.submit(&values).await.map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    #[pyo3(signature = (status, customer_member_id, *, use_writer=false))]
    fn matching_count<'py>(
        &self,
        py: Python<'py>,
        status: Option<String>,
        customer_member_id: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .matching_count(
                        status.as_deref(),
                        customer_member_id.as_deref(),
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (status, customer_member_id, skip, take, *, use_writer=false))]
    fn matching_page<'py>(
        &self,
        py: Python<'py>,
        status: Option<String>,
        customer_member_id: Option<String>,
        skip: i64,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .matching_page(
                        status.as_deref(),
                        customer_member_id.as_deref(),
                        skip,
                        take,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (request_id, status, reviewed_by, reviewed_at, notes))]
    fn claim_review<'py>(
        &self,
        py: Python<'py>,
        request_id: String,
        status: String,
        reviewed_by: String,
        reviewed_at: chrono::DateTime<chrono::Utc>,
        notes: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .claim_review(
                        &request_id,
                        &status,
                        &reviewed_by,
                        reviewed_at,
                        notes.as_deref(),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
