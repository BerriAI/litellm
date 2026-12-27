use litellm_repositories::{
    ActivityExport, ActivityExportPage, ActivityRollup, ActivityScope, ActivitySource,
    DailyActivityRepository,
};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::sync::Arc;

use crate::db::{RustDatabase, map_error};

type FilterArgs = (
    String,
    String,
    String,
    Option<Vec<String>>,
    Vec<String>,
    Option<Vec<String>>,
    String,
);

type ExportPage = (Option<(String, String, String)>, i64);

struct Filters {
    source: ActivitySource,
    start: String,
    end: String,
    ids: Option<Vec<String>>,
    excluded: Vec<String>,
    keys: Option<Vec<String>>,
    filters: Box<serde_json::value::RawValue>,
}

impl TryFrom<FilterArgs> for Filters {
    type Error = PyErr;
    fn try_from((table, start, end, ids, excluded, keys, filters): FilterArgs) -> PyResult<Self> {
        let source = table
            .parse()
            .map_err(|_| PyValueError::new_err("Invalid daily activity source"))?;
        Ok(Self {
            source,
            start,
            end,
            ids,
            excluded,
            keys,
            filters: super::json_document("filters", filters)?,
        })
    }
}

impl Filters {
    fn scope(&self) -> ActivityScope<'_> {
        ActivityScope {
            source: self.source,
            start: &self.start,
            end: &self.end,
            ids: self.ids.as_deref(),
            excluded: &self.excluded,
            keys: self.keys.as_deref(),
            filters: &self.filters,
        }
    }
}

#[pyclass(frozen)]
pub(crate) struct RustDailyActivityRepository(Arc<DailyActivityRepository>);

#[pymethods]
impl RustDailyActivityRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(DailyActivityRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (scope, kind, limit, page_dates, *, use_writer=false))]
    fn report_rows<'py>(
        &self,
        py: Python<'py>,
        scope: FilterArgs,
        kind: String,
        limit: i64,
        page_dates: Option<(String, String)>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filters = Filters::try_from(scope)?;
        let kind = kind
            .parse::<ActivityRollup>()
            .map_err(|_| PyValueError::new_err("Invalid daily rollup"))?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let result = repository
                    .report_rows(
                        filters.scope(),
                        kind,
                        limit,
                        page_dates
                            .as_ref()
                            .map(|(start, end)| (start.as_str(), end.as_str())),
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(result
                    .into_iter()
                    .map(super::record_json)
                    .collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (scope, kind, limit, *, use_writer=false))]
    fn report_pages<'py>(
        &self,
        py: Python<'py>,
        scope: FilterArgs,
        kind: String,
        limit: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filters = Filters::try_from(scope)?;
        let kind = kind
            .parse::<ActivityRollup>()
            .map_err(|_| PyValueError::new_err("Invalid daily rollup"))?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let result = repository
                    .report_pages(filters.scope(), kind, limit, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok((
                    result.pages,
                    result.api_keys.into_iter().collect::<Vec<_>>(),
                    result.entity_ids.into_iter().collect::<Vec<_>>(),
                ))
            })?,
        )
    }

    #[pyo3(signature = (scope, *, use_writer=false))]
    fn daily_count<'py>(
        &self,
        py: Python<'py>,
        scope: FilterArgs,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filters = Filters::try_from(scope)?;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let result = repository
                    .daily_count(filters.scope(), super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(result)
            })?,
        )
    }

    #[pyo3(signature = (scope, limit, offset, *, use_writer=false))]
    fn daily_page<'py>(
        &self,
        py: Python<'py>,
        scope: FilterArgs,
        limit: i64,
        offset: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filters = Filters::try_from(scope)?;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let result = repository
                    .daily_page(filters.scope(), limit, offset, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(result
                    .into_iter()
                    .map(super::record_json)
                    .collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (scope, limit, offset, *, use_writer=false))]
    fn key_page<'py>(
        &self,
        py: Python<'py>,
        scope: FilterArgs,
        limit: i64,
        offset: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filters = Filters::try_from(scope)?;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let result = repository
                    .key_page(filters.scope(), limit, offset, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(result
                    .into_iter()
                    .map(super::record_json)
                    .collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (scope, limit, offset, *, use_writer=false))]
    fn user_page<'py>(
        &self,
        py: Python<'py>,
        scope: FilterArgs,
        limit: i64,
        offset: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filters = Filters::try_from(scope)?;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let result = repository
                    .user_page(filters.scope(), limit, offset, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(result
                    .into_iter()
                    .map(super::record_json)
                    .collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (scope, search, limit, *, use_writer=false))]
    fn search_keys<'py>(
        &self,
        py: Python<'py>,
        scope: FilterArgs,
        search: String,
        limit: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filters = Filters::try_from(scope)?;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let result = repository
                    .search_keys(filters.scope(), &search, limit, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(result
                    .into_iter()
                    .map(super::record_json)
                    .collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (scope, by_group, model, limit, *, use_writer=false))]
    fn top_keys_for_model<'py>(
        &self,
        py: Python<'py>,
        scope: FilterArgs,
        by_group: bool,
        model: String,
        limit: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filters = Filters::try_from(scope)?;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let result = repository
                    .top_keys_for_model(
                        filters.scope(),
                        by_group,
                        &model,
                        limit,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(result
                    .into_iter()
                    .map(super::record_json)
                    .collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (scope, limit, *, use_writer=false))]
    fn cache_leakage<'py>(
        &self,
        py: Python<'py>,
        scope: FilterArgs,
        limit: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filters = Filters::try_from(scope)?;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let result = repository
                    .cache_leakage(filters.scope(), limit, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(result
                    .into_iter()
                    .map(super::record_json)
                    .collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (scope, row_ids, *, use_writer=false))]
    fn customer_teams<'py>(
        &self,
        py: Python<'py>,
        scope: FilterArgs,
        row_ids: Option<Vec<String>>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filters = Filters::try_from(scope)?;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let result = repository
                    .customer_teams(filters.scope(), row_ids.as_deref(), super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(result
                    .into_iter()
                    .map(super::record_json)
                    .collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (scope, offset, limit, *, use_writer=false))]
    fn customer_rows<'py>(
        &self,
        py: Python<'py>,
        scope: FilterArgs,
        offset: i64,
        limit: i64,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filters = Filters::try_from(scope)?;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let result = repository
                    .customer_rows(filters.scope(), offset, limit, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(result
                    .into_iter()
                    .map(super::record_json)
                    .collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (scope, kind, page, redact, *, use_writer=false))]
    fn export_daily<'py>(
        &self,
        py: Python<'py>,
        scope: FilterArgs,
        kind: String,
        page: ExportPage,
        redact: Option<Vec<String>>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let filters = Filters::try_from(scope)?;
        let (after, limit) = page;
        let kind = kind
            .parse::<ActivityExport>()
            .map_err(|_| PyValueError::new_err("Invalid daily export"))?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let result = repository
                    .export_daily(
                        filters.scope(),
                        ActivityExportPage {
                            kind,
                            after: after.as_ref().map(|(date, entity, key)| {
                                (date.as_str(), entity.as_str(), key.as_str())
                            }),
                            limit,
                            redact: redact.as_deref(),
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(result
                    .into_iter()
                    .map(super::record_json)
                    .collect::<Vec<_>>())
            })?,
        )
    }
}
