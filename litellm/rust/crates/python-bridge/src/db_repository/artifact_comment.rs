use std::sync::Arc;

use litellm_repositories::ArtifactCommentRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustArtifactCommentRepository(Arc<ArtifactCommentRepository>);

#[pymethods]
impl RustArtifactCommentRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ArtifactCommentRepository::new(
            database.repository_database()?,
        ))))
    }

    fn lock_threads<'py>(
        &self,
        py: Python<'py>,
        artifact_id: String,
        comment_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_threads(&artifact_id, &comment_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (artifact_id, comment_id, *, use_writer=false))]
    fn thread<'py>(
        &self,
        py: Python<'py>,
        artifact_id: String,
        comment_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .thread(&artifact_id, &comment_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (artifact_id, comment_id, *, use_writer=false))]
    fn comment<'py>(
        &self,
        py: Python<'py>,
        artifact_id: String,
        comment_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .comment(&artifact_id, &comment_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (artifact_id, parent_id, *, use_writer=false))]
    fn first_reply<'py>(
        &self,
        py: Python<'py>,
        artifact_id: String,
        parent_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_reply(&artifact_id, &parent_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (artifact_id, *, use_writer=false))]
    fn comment_count<'py>(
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
                    .comment_count(&artifact_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn insert_comment<'py>(&self, py: Python<'py>, values: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .insert_comment(&values)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    #[pyo3(signature = (artifact_id, take, *, use_writer=false))]
    fn discussion<'py>(
        &self,
        py: Python<'py>,
        artifact_id: String,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .discussion(&artifact_id, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (artifact_id, comment_id, user_id))]
    fn clear_author_and_body<'py>(
        &self,
        py: Python<'py>,
        artifact_id: String,
        comment_id: String,
        user_id: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .clear_author_and_body(&artifact_id, &comment_id, user_id.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (artifact_id, comment_id, user_id))]
    fn delete_owned_comment<'py>(
        &self,
        py: Python<'py>,
        artifact_id: String,
        comment_id: String,
        user_id: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_owned_comment(&artifact_id, &comment_id, user_id.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn delete_empty_thread<'py>(
        &self,
        py: Python<'py>,
        artifact_id: String,
        comment_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_empty_thread(&artifact_id, &comment_id)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn set_resolved<'py>(
        &self,
        py: Python<'py>,
        artifact_id: String,
        comment_ids: Vec<String>,
        resolved: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .set_resolved(&artifact_id, &comment_ids, resolved)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
