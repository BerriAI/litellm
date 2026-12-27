use std::sync::Arc;

use litellm_repositories::ShadowEvalJobRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustShadowEvalJobRepository(Arc<ShadowEvalJobRepository>);

#[pymethods]
impl RustShadowEvalJobRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ShadowEvalJobRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (ends_at_gt, *, use_writer=false))]
    fn records_by_stopped_at_null_and_ends_at_gt<'py>(
        &self,
        py: Python<'py>,
        ends_at_gt: chrono::DateTime<chrono::Utc>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_stopped_at_null_and_ends_at_gt(ends_at_gt, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (group_id, *, use_writer=false))]
    fn records_by_group_id<'py>(
        &self,
        py: Python<'py>,
        group_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_group_id(&group_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn release_expired_claims<'py>(
        &self,
        py: Python<'py>,
        target_ids: Vec<String>,
        target_type: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .release_expired_claims(&target_ids, &target_type)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (direction, keys, teams, users, *, use_writer=false))]
    fn active_claims<'py>(
        &self,
        py: Python<'py>,
        direction: String,
        keys: Vec<String>,
        teams: Vec<String>,
        users: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .active_claims(&direction, &keys, &teams, &users, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn claim_legs<'py>(&self, py: Python<'py>, legs: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let legs = super::json_document("legs", legs)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.claim_legs(&legs).await.map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn seed_funnel<'py>(
        &self,
        py: Python<'py>,
        job_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.seed_funnel(&job_ids).await.map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (job_ids, *, use_writer=false))]
    fn funnel_totals<'py>(
        &self,
        py: Python<'py>,
        job_ids: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .funnel_totals(&job_ids, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (take, target_type, target_id, *, use_writer=false))]
    fn jobs_by_target<'py>(
        &self,
        py: Python<'py>,
        take: i32,
        target_type: String,
        target_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .jobs_by_target(take, &target_type, &target_id, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (take, *, use_writer=false))]
    fn latest_jobs<'py>(
        &self,
        py: Python<'py>,
        take: i32,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .latest_jobs(take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn stop_job<'py>(
        &self,
        py: Python<'py>,
        job_id: String,
        operator: String,
        stopped_at: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .stop_job(&job_id, &operator, stopped_at)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
