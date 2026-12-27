use std::sync::Arc;

use litellm_repositories::DailyTagSpendRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustDailyTagSpendRepository(Arc<DailyTagSpendRepository>);

#[pymethods]
impl RustDailyTagSpendRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(DailyTagSpendRepository::new(
            database.repository_database()?,
        ))))
    }

    fn upsert_daily_tag<'py>(&self, py: Python<'py>, rows: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let rows = super::json_document("rows", rows)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_daily_tag(&rows)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (api_keys, start_date, end_date, *, use_writer=false))]
    fn tag_activity<'py>(
        &self,
        py: Python<'py>,
        api_keys: Option<Vec<String>>,
        start_date: Option<String>,
        end_date: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .tag_activity(
                        api_keys.as_deref(),
                        start_date.as_deref(),
                        end_date.as_deref(),
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (api_keys, model, start, end, *, use_writer=false))]
    fn deprecation_tags<'py>(
        &self,
        py: Python<'py>,
        api_keys: Vec<String>,
        model: String,
        start: String,
        end: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .deprecation_tags(&api_keys, &model, &start, &end, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
    #[pyo3(signature = (start, end, tags, pattern, *, use_writer=false))]
    fn daily_active_users<'py>(
        &self,
        py: Python<'py>,
        start: String,
        end: String,
        tags: Vec<String>,
        pattern: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .daily_active_users(
                        &start,
                        &end,
                        &tags,
                        pattern.as_deref(),
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (window, selection, periods, *, use_writer=false))]
    fn monthly_active_users<'py>(
        &self,
        py: Python<'py>,
        window: (String, String),
        selection: (Vec<String>, Option<String>),
        periods: i32,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (start, end) = window;
        let (tags, pattern) = selection;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .monthly_active_users(
                        litellm_repositories::MonthlyActiveUsersParams {
                            start: &start,
                            end: &end,
                            tags: &tags,
                            pattern: pattern.as_deref(),
                            periods,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, tags, pattern, *, use_writer=false))]
    fn usage_by_tag<'py>(
        &self,
        py: Python<'py>,
        start: String,
        end: String,
        tags: Vec<String>,
        pattern: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .usage_by_tag(
                        &start,
                        &end,
                        &tags,
                        pattern.as_deref(),
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (window, selection, periods, *, use_writer=false))]
    fn weekly_active_users<'py>(
        &self,
        py: Python<'py>,
        window: (String, String),
        selection: (Vec<String>, Option<String>),
        periods: i32,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (start, end) = window;
        let (tags, pattern) = selection;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .weekly_active_users(
                        litellm_repositories::WeeklyActiveUsersParams {
                            start: &start,
                            end: &end,
                            tags: &tags,
                            pattern: pattern.as_deref(),
                            periods,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (max_tags, *, use_writer=false))]
    fn distinct_user_agent_tags<'py>(
        &self,
        py: Python<'py>,
        max_tags: i32,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .distinct_user_agent_tags(max_tags, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (start, end, tags, pattern, *, use_writer=false))]
    fn usage_for_selected_tags<'py>(
        &self,
        py: Python<'py>,
        start: String,
        end: String,
        tags: Vec<String>,
        pattern: Option<String>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .usage_for_selected_tags(
                        &start,
                        &end,
                        &tags,
                        pattern.as_deref(),
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
