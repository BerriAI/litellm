use std::sync::Arc;

use litellm_repositories::UiSettingsRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustUiSettingsRepository(Arc<UiSettingsRepository>);

#[pymethods]
impl RustUiSettingsRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(UiSettingsRepository::new(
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

    #[pyo3(signature = (*, use_writer=false))]
    fn find<'py>(&self, py: Python<'py>, use_writer: bool) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .find(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn upsert_id_and_ui_settings_with_replacement<'py>(
        &self,
        py: Python<'py>,
        id_value: String,
        ui_settings: String,
        new_ui_settings: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let ui_settings = super::json_document("ui_settings", ui_settings)?;
        let new_ui_settings = super::json_document("new_ui_settings", new_ui_settings)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .upsert_id_and_ui_settings_with_replacement(
                        &id_value,
                        &ui_settings,
                        &new_ui_settings,
                    )
                    .await
                    .map_err(map_error)?;
                Ok(super::record_json(row))
            })?,
        )
    }
}
