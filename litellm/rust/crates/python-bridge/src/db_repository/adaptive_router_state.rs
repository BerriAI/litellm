use std::sync::Arc;

use litellm_repositories::AdaptiveRouterStateRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustAdaptiveRouterStateRepository(Arc<AdaptiveRouterStateRepository>);

#[pymethods]
impl RustAdaptiveRouterStateRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(AdaptiveRouterStateRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (router_name, *, use_writer=false))]
    fn records_by_router_name<'py>(
        &self,
        py: Python<'py>,
        router_name: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_router_name(&router_name, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn add_signals<'py>(
        &self,
        py: Python<'py>,
        cell: (String, String, String),
        signals: (f64, f64, i32),
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (router, request_type, model) = cell;
        let (alpha, beta, samples) = signals;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .add_signals(litellm_repositories::AddSignalsParams {
                        router: &router,
                        request_type: &request_type,
                        model: &model,
                        alpha,
                        beta,
                        samples,
                    })
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
