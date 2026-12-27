use std::sync::Arc;

use litellm_repositories::OrganizationBudgetEmailRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustOrganizationBudgetEmailRepository(Arc<OrganizationBudgetEmailRepository>);

#[pymethods]
impl RustOrganizationBudgetEmailRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(OrganizationBudgetEmailRepository::new(
            database.repository_database()?,
        ))))
    }

    fn charged_organizations<'py>(
        &self,
        py: Python<'py>,
        organization_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .charged_organizations(&organization_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn clear_pending_recipient<'py>(
        &self,
        py: Python<'py>,
        organization_id: String,
        period: String,
        percentage: String,
        attempt: i32,
        digest: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .clear_pending_recipient(
                        &organization_id,
                        &period,
                        &percentage,
                        attempt,
                        &digest,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn record_crossings<'py>(
        &self,
        py: Python<'py>,
        crossings: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let crossings = super::json_document("crossings", crossings)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_crossings(&crossings)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn renew_recipient<'py>(
        &self,
        py: Python<'py>,
        organization_id: String,
        period: String,
        percentage: String,
        attempt: i32,
        digest: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .renew_recipient(&organization_id, &period, &percentage, attempt, &digest)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn prune_crossings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.prune_crossings().await.map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn reserve_crossings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.reserve_crossings().await.map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
