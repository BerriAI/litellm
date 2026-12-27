use std::sync::Arc;

use litellm_repositories::ArtifactRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustArtifactRepository(Arc<ArtifactRepository>);

#[pymethods]
impl RustArtifactRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ArtifactRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (user_id, *, use_writer=false))]
    fn count_records_by_user_id<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .count_records_by_user_id(&user_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn delete_by_artifact_id<'py>(
        &self,
        py: Python<'py>,
        artifact_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_artifact_id(&artifact_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
    #[pyo3(signature = (artifact_id, *, use_writer=false))]
    fn record_by_artifact_id<'py>(
        &self,
        py: Python<'py>,
        artifact_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_artifact_id(&artifact_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
}
