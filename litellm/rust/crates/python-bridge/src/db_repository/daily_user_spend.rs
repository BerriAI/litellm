use std::sync::Arc;

use litellm_repositories::DailyUserSpendRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustDailyUserSpendRepository(Arc<DailyUserSpendRepository>);

#[pymethods]
impl RustDailyUserSpendRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(DailyUserSpendRepository::new(
            database.repository_database()?,
        ))))
    }

    fn upsert_daily_user<'py>(&self, py: Python<'py>, rows: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows = super::json_document("rows", rows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_daily_user(&rows)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (model, dates, page, *, use_writer=false))]
    fn keys_using_model<'py>(
        &self,
        py: Python<'py>,
        model: String,
        dates: (String, String),
        page: (i64, i64),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (start, end) = dates;
        let (offset, take) = page;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .keys_using_model(
                        litellm_repositories::KeysUsingModelParams {
                            model: &model,
                            start: &start,
                            end: &end,
                            offset,
                            take,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn owners_by_key<'py>(
        &self,
        py: Python<'py>,
        keys: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository.owners_by_key(&keys).await.map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, providers, *, use_writer=false))]
    fn captured_daily_totals<'py>(
        &self,
        py: Python<'py>,
        start: String,
        end: String,
        providers: Vec<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .captured_daily_totals(&start, &end, &providers, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (user_id, first, last, take, *, use_writer=false))]
    fn user_keys_in_window<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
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
                    .user_keys_in_window(&user_id, &first, &last, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (today, month_start, baseline_start, *, use_writer=false))]
    fn user_alert_totals<'py>(
        &self,
        py: Python<'py>,
        today: String,
        month_start: String,
        baseline_start: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .user_alert_totals(
                        &today,
                        &month_start,
                        &baseline_start,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, take, *, use_writer=false))]
    fn cloudzero_usage<'py>(
        &self,
        py: Python<'py>,
        start: Option<chrono::DateTime<chrono::Utc>>,
        end: Option<chrono::DateTime<chrono::Utc>>,
        take: Option<i64>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .cloudzero_usage(start, end, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, take, *, use_writer=false))]
    fn focus_usage<'py>(
        &self,
        py: Python<'py>,
        start: Option<chrono::DateTime<chrono::Utc>>,
        end: Option<chrono::DateTime<chrono::Utc>>,
        take: Option<i64>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .focus_usage(start, end, take, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (start, end_day, api_key, user_id, *, use_writer=false))]
    fn recorded_router_savings<'py>(
        &self,
        py: Python<'py>,
        start: String,
        end_day: String,
        api_key: Option<String>,
        user_id: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .recorded_router_savings(
                        &start,
                        &end_day,
                        api_key.as_deref(),
                        user_id.as_deref(),
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (start, end, *, use_writer=false))]
    fn roi_by_user_day<'py>(
        &self,
        py: Python<'py>,
        start: String,
        end: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .roi_by_user_day(&start, &end, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (start, end, *, use_writer=false))]
    fn usage_with_top_agent<'py>(
        &self,
        py: Python<'py>,
        start: String,
        end: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .usage_with_top_agent(&start, &end, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
