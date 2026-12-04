use std::sync::Arc;

use litellm_repositories::ProjectRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

/// The project repository. `find_with_budget` answers a project with its budget as JSON text, or `None`.
#[pyclass(frozen)]
pub(crate) struct RustProjectRepository(Arc<ProjectRepository>);

#[pymethods]
impl RustProjectRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ProjectRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (project_id, *, use_writer=false))]
    fn find_with_budget<'py>(
        &self,
        py: Python<'py>,
        project_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let side = if use_writer {
            litellm_repositories::Side::Writer
        } else {
            litellm_repositories::Side::Read
        };
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let project = repository
                    .find_with_budget_on_side(&project_id, side)
                    .await
                    .map_err(map_error)?;
                super::json(project.as_ref())
            })?,
        )
    }
}
