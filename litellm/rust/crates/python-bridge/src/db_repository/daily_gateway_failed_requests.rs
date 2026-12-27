use std::sync::Arc;

use litellm_repositories::DailyGatewayFailedRequestsRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustDailyGatewayFailedRequestsRepository(
    Arc<DailyGatewayFailedRequestsRepository>,
);

#[pymethods]
impl RustDailyGatewayFailedRequestsRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(DailyGatewayFailedRequestsRepository::new(
            database.repository_database()?,
        ))))
    }
    #[pyo3(signature = (start_date, end_date, *, use_writer=false))]
    fn gateway_activity<'py>(
        &self,
        py: Python<'py>,
        start_date: String,
        end_date: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .gateway_activity(&start_date, &end_date, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
