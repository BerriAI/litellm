use std::sync::Arc;

use litellm_repositories::AutoRouterSessionRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustAutoRouterSessionRepository(Arc<AutoRouterSessionRepository>);

#[pymethods]
impl RustAutoRouterSessionRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(AutoRouterSessionRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (api_key, session_id, *, use_writer=false))]
    fn first_record_by_api_key_and_session_id_by_last_turn_at_desc<'py>(
        &self,
        py: Python<'py>,
        api_key: String,
        session_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_api_key_and_session_id_by_last_turn_at_desc(
                        &api_key,
                        &session_id,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
}
