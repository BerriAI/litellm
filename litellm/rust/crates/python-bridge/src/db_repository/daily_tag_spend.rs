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
}
