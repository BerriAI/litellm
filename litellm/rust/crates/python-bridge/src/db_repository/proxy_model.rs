use std::sync::Arc;

use litellm_repositories::ProxyModelRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

/// The proxy model repository. Each deployment is answered as JSON text, its parameters still encrypted.
#[pyclass(frozen)]
pub(crate) struct RustProxyModelRepository(Arc<ProxyModelRepository>);

#[pymethods]
impl RustProxyModelRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ProxyModelRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (*, prefer_writer=false))]
    fn find_all<'py>(&self, py: Python<'py>, prefer_writer: bool) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                super::json_list(&repository.find_all(prefer_writer).await.map_err(map_error)?)
            })?,
        )
    }
}
