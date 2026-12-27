use std::sync::Arc;

use litellm_repositories::CustomerOrganizationRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustCustomerOrganizationRepository(Arc<CustomerOrganizationRepository>);

#[pymethods]
impl RustCustomerOrganizationRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(CustomerOrganizationRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (customer_org_id, *, use_writer=false))]
    fn record_by_customer_org_id_with_budget<'py>(
        &self,
        py: Python<'py>,
        customer_org_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_customer_org_id_with_budget(
                        &customer_org_id,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (budget_template_ids_has, *, use_writer=false))]
    fn count_records_by_budget_template_ids_has<'py>(
        &self,
        py: Python<'py>,
        budget_template_ids_has: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_records_by_budget_template_ids_has(
                        &budget_template_ids_has,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (budget_id, *, use_writer=false))]
    fn records_by_budget_id<'py>(
        &self,
        py: Python<'py>,
        budget_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_budget_id(&budget_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (alias, take, *, use_writer=false))]
    fn records_by_alias_take<'py>(
        &self,
        py: Python<'py>,
        alias: String,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_alias_take(&alias, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
