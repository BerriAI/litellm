use std::sync::Arc;

use litellm_repositories::ConfigOverridesRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustConfigOverridesRepository(Arc<ConfigOverridesRepository>);

#[pymethods]
impl RustConfigOverridesRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ConfigOverridesRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (config_type, *, use_writer=false))]
    fn record_by_config_type<'py>(
        &self,
        py: Python<'py>,
        config_type: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_config_type(&config_type, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn upsert_config_type_and_config_value<'py>(
        &self,
        py: Python<'py>,
        config_type: String,
        config_value: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let config_value = super::json_document("config_value", config_value)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_config_type_and_config_value(&config_type, &config_value)
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }

    fn delete_by_config_type<'py>(
        &self,
        py: Python<'py>,
        config_type: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .delete_by_config_type(&config_type)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
}
