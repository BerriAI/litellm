use std::sync::Arc;

use litellm_repositories::DeletedTeamRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustDeletedTeamRepository(Arc<DeletedTeamRepository>);

#[pymethods]
impl RustDeletedTeamRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(DeletedTeamRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (team_id, *, use_writer=false))]
    fn first_record_by_team_id_by_deleted_at_desc<'py>(
        &self,
        py: Python<'py>,
        team_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_team_id_by_deleted_at_desc(&team_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
}
