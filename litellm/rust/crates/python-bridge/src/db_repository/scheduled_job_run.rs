use std::sync::Arc;

use litellm_repositories::ScheduledJobRunRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustScheduledJobRunRepository(Arc<ScheduledJobRunRepository>);

#[pymethods]
impl RustScheduledJobRunRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ScheduledJobRunRepository::new(
            database.repository_database()?,
        ))))
    }

    fn finish_run<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        worker_id: String,
        status: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .finish_run(&run_id, &worker_id, &status)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn prune_run_history<'py>(
        &self,
        py: Python<'py>,
        job_name: String,
        history_limit: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .prune_run_history(&job_name, history_limit)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn acquire_job_group<'py>(
        &self,
        py: Python<'py>,
        lock_group: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .acquire_job_group(&lock_group)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn reap_run_leases<'py>(
        &self,
        py: Python<'py>,
        lock_group: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .reap_run_leases(&lock_group)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn job_state<'py>(
        &self,
        py: Python<'py>,
        job_name: String,
        lock_group: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .job_state(&job_name, &lock_group)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn pending_runs<'py>(&self, py: Python<'py>, job_name: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .pending_runs(&job_name)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn cancel_run<'py>(&self, py: Python<'py>, run_id: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.cancel_run(&run_id).await.map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn claim_run<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        worker_id: String,
        lease_seconds: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .claim_run(&run_id, &worker_id, lease_seconds)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn schedule_run<'py>(
        &self,
        py: Python<'py>,
        run_id: String,
        job_name: String,
        lock_group: String,
        schedule: String,
        scheduled_for: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .schedule_run(&run_id, &job_name, &lock_group, &schedule, &scheduled_for)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
