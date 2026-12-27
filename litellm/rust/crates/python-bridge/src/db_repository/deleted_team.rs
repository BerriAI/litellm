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

    fn archive_team<'py>(&self, py: Python<'py>, values: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.archive_team(&values).await.map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }
    #[pyo3(signature = (criteria, *, use_writer=false))]
    fn count_listed_archives<'py>(
        &self,
        py: Python<'py>,
        criteria: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let criteria = super::json_document("criteria", criteria)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_listed_archives(&criteria, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (criteria, ordering, take, skip, *, use_writer=false))]
    fn listed_archives<'py>(
        &self,
        py: Python<'py>,
        criteria: String,
        ordering: Vec<String>,
        take: i64,
        skip: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let criteria = super::json_document("criteria", criteria)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .listed_archives(&criteria, &ordering, take, skip, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn archive_teams<'py>(&self, py: Python<'py>, rows: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows = super::json_document("rows", rows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.archive_teams(&rows).await.map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
