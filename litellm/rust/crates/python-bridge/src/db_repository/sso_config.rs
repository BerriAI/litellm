use std::sync::Arc;

use litellm_repositories::SsoConfigRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustSsoConfigRepository(Arc<SsoConfigRepository>);

#[pymethods]
impl RustSsoConfigRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(SsoConfigRepository::new(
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

    fn update_sso_settings_by_id<'py>(
        &self,
        py: Python<'py>,
        id_value: String,
        sso_settings: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let sso_settings = super::json_document("sso_settings", sso_settings)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_sso_settings_by_id(&id_value, &sso_settings)
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn upsert_id_and_sso_settings_with_replacement<'py>(
        &self,
        py: Python<'py>,
        id_value: String,
        sso_settings: String,
        new_sso_settings: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let sso_settings = super::json_document("sso_settings", sso_settings)?;
        let new_sso_settings = super::json_document("new_sso_settings", new_sso_settings)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_id_and_sso_settings_with_replacement(
                        &id_value,
                        &sso_settings,
                        &new_sso_settings,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }
}
