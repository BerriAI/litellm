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
}
