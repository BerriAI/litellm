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
}
