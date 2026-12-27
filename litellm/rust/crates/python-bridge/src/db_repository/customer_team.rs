use std::sync::Arc;

use litellm_repositories::CustomerTeamRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustCustomerTeamRepository(Arc<CustomerTeamRepository>);

#[pymethods]
impl RustCustomerTeamRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(CustomerTeamRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (customer_team_id, *, use_writer=false))]
    fn record_by_customer_team_id<'py>(
        &self,
        py: Python<'py>,
        customer_team_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_customer_team_id(&customer_team_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (parent_org_id, *, use_writer=false))]
    fn count_records_by_parent_org_id<'py>(
        &self,
        py: Python<'py>,
        parent_org_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_records_by_parent_org_id(&parent_org_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
