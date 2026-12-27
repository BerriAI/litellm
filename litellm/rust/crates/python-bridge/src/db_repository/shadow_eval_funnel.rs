use std::sync::Arc;

use litellm_repositories::ShadowEvalFunnelRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustShadowEvalFunnelRepository(Arc<ShadowEvalFunnelRepository>);

#[pymethods]
impl RustShadowEvalFunnelRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ShadowEvalFunnelRepository::new(
            database.repository_database()?,
        ))))
    }

    fn add_funnel_events<'py>(
        &self,
        py: Python<'py>,
        job_id: String,
        increments: (i32, i32, i32, i32, i32),
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (not_sampled, same_model, unjudgeable, shed, withheld) = increments;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .add_funnel_events(litellm_repositories::AddFunnelEventsParams {
                        job_id: &job_id,
                        not_sampled,
                        same_model,
                        unjudgeable,
                        shed,
                        withheld,
                    })
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
