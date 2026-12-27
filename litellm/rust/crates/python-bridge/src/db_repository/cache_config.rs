use std::sync::Arc;

use litellm_repositories::CacheConfigRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustCacheConfigRepository(Arc<CacheConfigRepository>);

#[pymethods]
impl RustCacheConfigRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(CacheConfigRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (id_value, *, use_writer=false))]
    fn record_by_id<'py>(
        &self,
        py: Python<'py>,
        id_value: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_id(&id_value, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn upsert_id_and_cache_settings_with_replacement<'py>(
        &self,
        py: Python<'py>,
        id_value: String,
        cache_settings: String,
        new_cache_settings: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let cache_settings = super::json_document("cache_settings", cache_settings)?;
        let new_cache_settings = super::json_document("new_cache_settings", new_cache_settings)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_id_and_cache_settings_with_replacement(
                        &id_value,
                        &cache_settings,
                        &new_cache_settings,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }
}
