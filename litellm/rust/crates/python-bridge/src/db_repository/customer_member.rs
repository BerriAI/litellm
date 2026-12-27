use std::sync::Arc;

use litellm_repositories::CustomerMemberRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustCustomerMemberRepository(Arc<CustomerMemberRepository>);

#[pymethods]
impl RustCustomerMemberRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(CustomerMemberRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (parent_team_ids_has_some, *, use_writer=false))]
    fn records_by_parent_team_ids_has_some<'py>(
        &self,
        py: Python<'py>,
        parent_team_ids_has_some: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_parent_team_ids_has_some(
                        &parent_team_ids_has_some,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
