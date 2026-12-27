use std::sync::Arc;

use litellm_repositories::ProviderDailyBilledSpendRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustProviderDailyBilledSpendRepository(Arc<ProviderDailyBilledSpendRepository>);

#[pymethods]
impl RustProviderDailyBilledSpendRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ProviderDailyBilledSpendRepository::new(
            database.repository_database()?,
        ))))
    }

    fn store_provider_bill<'py>(
        &self,
        py: Python<'py>,
        provider: String,
        days: Vec<String>,
        spend: Vec<f64>,
        scope: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .store_provider_bill(&provider, &days, &spend, &scope)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
