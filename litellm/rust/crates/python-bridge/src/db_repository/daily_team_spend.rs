use std::sync::Arc;

use litellm_repositories::DailyTeamSpendRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustDailyTeamSpendRepository(Arc<DailyTeamSpendRepository>);

#[pymethods]
impl RustDailyTeamSpendRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(DailyTeamSpendRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (api_key, start, end, *, use_writer=false))]
    fn records_by_api_key_and_date<'py>(
        &self,
        py: Python<'py>,
        api_key: String,
        start: String,
        end: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_api_key_and_date(&api_key, &start, &end, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn upsert_daily_team<'py>(&self, py: Python<'py>, rows: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows = super::json_document("rows", rows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_daily_team(&rows)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn upsert_daily_team_wide<'py>(
        &self,
        py: Python<'py>,
        rows: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows = super::json_document("rows", rows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_daily_team_wide(&rows)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (teams, first, last, take, *, use_writer=false))]
    fn team_keys_in_window<'py>(
        &self,
        py: Python<'py>,
        teams: Vec<String>,
        first: String,
        last: String,
        take: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .team_keys_in_window(&teams, &first, &last, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn delete_deployment_day<'py>(
        &self,
        py: Python<'py>,
        day: String,
        api_key: String,
        model: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_deployment_day(&day, &api_key, &model)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn prune_unpriced_deployments<'py>(
        &self,
        py: Python<'py>,
        day: String,
        api_key: String,
        cutoff: chrono::DateTime<chrono::Utc>,
        model_ids: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .prune_unpriced_deployments(&day, &api_key, cutoff, &model_ids)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn insert_deployment_charges<'py>(
        &self,
        py: Python<'py>,
        day: String,
        api_key: String,
        model: String,
        charges: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let charges = super::json_document("charges", charges)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .insert_deployment_charges(&day, &api_key, &model, &charges)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    fn upsert_deployment_charges<'py>(
        &self,
        py: Python<'py>,
        day: String,
        api_key: String,
        model: String,
        charges: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let charges = super::json_document("charges", charges)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_deployment_charges(&day, &api_key, &model, &charges)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
