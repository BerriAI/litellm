use std::sync::Arc;

use litellm_repositories::SpendLogDeliveryRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustSpendLogDeliveryRepository(Arc<SpendLogDeliveryRepository>);

#[pymethods]
impl RustSpendLogDeliveryRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(SpendLogDeliveryRepository::new(
            database.repository_database()?,
        ))))
    }

    fn has_delivery<'py>(
        &self,
        py: Python<'py>,
        delivery_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .has_delivery(&delivery_id)
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
