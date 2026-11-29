use std::sync::Arc;

use litellm_repositories::CustomerHierarchyRepository;
use pyo3::prelude::*;

use crate::db::{NativeDatabase, map_error};

/// The customer hierarchy repository. `member` answers a member with its organization, its teams in
/// membership order and every budget they link as JSON text, or `None`; `organizations` answers up to
/// two organizations sharing an alias, with their budgets, as JSON text each.
#[pyclass(frozen)]
pub(crate) struct RustCustomerHierarchyRepository(Arc<CustomerHierarchyRepository>);

#[pymethods]
impl RustCustomerHierarchyRepository {
    #[new]
    fn new(database: &NativeDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(CustomerHierarchyRepository::new(
            database.repository_database()?,
        ))))
    }

    fn member<'py>(
        &self,
        py: Python<'py>,
        customer_member_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let member = repository
                    .member(&customer_member_id)
                    .await
                    .map_err(map_error)?;
                super::json(member.as_ref())
            })?,
        )
    }

    fn organizations<'py>(&self, py: Python<'py>, alias: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let found = repository.organizations(&alias).await.map_err(map_error)?;
                super::json_list(&found)
            })?,
        )
    }
}
