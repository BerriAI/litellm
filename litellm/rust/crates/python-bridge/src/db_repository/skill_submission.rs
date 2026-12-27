use std::sync::Arc;

use litellm_repositories::SkillSubmissionRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustSkillSubmissionRepository(Arc<SkillSubmissionRepository>);

#[pymethods]
impl RustSkillSubmissionRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(SkillSubmissionRepository::new(
            database.repository_database()?,
        ))))
    }

    fn scan_result<'py>(
        &self,
        py: Python<'py>,
        submission_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .scan_result(&submission_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_submission_quota<'py>(
        &self,
        py: Python<'py>,
        owner: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_submission_quota(&owner)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn pending_usage<'py>(&self, py: Python<'py>, owner: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.pending_usage(&owner).await.map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_submission_scan<'py>(
        &self,
        py: Python<'py>,
        submission_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_submission_scan(&submission_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (submission_id, submitted_by))]
    fn visible_submission<'py>(
        &self,
        py: Python<'py>,
        submission_id: String,
        submitted_by: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .visible_submission(&submission_id, submitted_by.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (submitted_by, status, page_size, page_offset))]
    fn visible_submissions<'py>(
        &self,
        py: Python<'py>,
        submitted_by: Option<String>,
        status: Option<String>,
        page_size: i64,
        page_offset: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .visible_submissions(
                        submitted_by.as_deref(),
                        status.as_deref(),
                        page_size,
                        page_offset,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn lock_submission<'py>(
        &self,
        py: Python<'py>,
        submission_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .lock_submission(&submission_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (id_value, *, use_writer=false))]
    fn record_by_id<'py>(
        &self,
        py: Python<'py>,
        id_value: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_id(&id_value, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (submission_id, submitted_by, *, use_writer=false))]
    fn owned_submission<'py>(
        &self,
        py: Python<'py>,
        submission_id: String,
        submitted_by: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .owned_submission(
                        &submission_id,
                        submitted_by.as_deref(),
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (record_id, changes, archive_content))]
    fn edit_submission<'py>(
        &self,
        py: Python<'py>,
        record_id: String,
        changes: String,
        archive_content: Option<Vec<u8>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .edit_submission(&record_id, &changes, archive_content.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (values, archive_content))]
    fn submit_plugin<'py>(
        &self,
        py: Python<'py>,
        values: String,
        archive_content: Option<Vec<u8>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let values = super::json_document("values", values)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .submit_plugin(&values, archive_content.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    #[pyo3(signature = (record_id, changes, archive_content))]
    fn withdraw_submission<'py>(
        &self,
        py: Python<'py>,
        record_id: String,
        changes: String,
        archive_content: Option<Vec<u8>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .withdraw_submission(&record_id, &changes, archive_content.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn store_scan<'py>(
        &self,
        py: Python<'py>,
        record_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .store_scan(&record_id, &changes)
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    fn review_submission<'py>(
        &self,
        py: Python<'py>,
        record_id: String,
        changes: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let changes = super::json_document("changes", changes)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .review_submission(&record_id, &changes)
                    .await
                    .map_err(map_error)
            })?,
        )
    }
}
