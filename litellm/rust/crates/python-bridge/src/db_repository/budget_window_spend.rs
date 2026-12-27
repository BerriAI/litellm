use std::sync::Arc;

use chrono::{DateTime, Utc};
use litellm_repositories::BudgetWindowSpendRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

/// The budget window spend repository. `find` answers one window's start and spend as JSON text, or `None`.
#[pyclass(frozen)]
pub(crate) struct RustBudgetWindowSpendRepository(Arc<BudgetWindowSpendRepository>);

#[pymethods]
impl RustBudgetWindowSpendRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(BudgetWindowSpendRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (entity_type, entity_id, window_duration, *, use_writer=false))]
    fn find<'py>(
        &self,
        py: Python<'py>,
        entity_type: String,
        entity_id: String,
        window_duration: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let side = super::side(use_writer);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let window = repository
                    .find(&entity_type, &entity_id, &window_duration, side)
                    .await
                    .map_err(map_error)?;
                super::json(window.as_ref())
            })?,
        )
    }

    #[pyo3(signature = (entity_type, entity_id, window_duration, start, replaces))]
    fn open<'py>(
        &self,
        py: Python<'py>,
        entity_type: String,
        entity_id: String,
        window_duration: String,
        start: DateTime<Utc>,
        replaces: Option<DateTime<Utc>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .open(&entity_type, &entity_id, &window_duration, start, replaces)
                    .await
                    .map_err(map_error)
            })?,
        )
    }
    #[pyo3(signature = (entity_id_in, entity_type, *, use_writer=false))]
    fn records_by_entity_id_in_and_entity_type<'py>(
        &self,
        py: Python<'py>,
        entity_id_in: Vec<String>,
        entity_type: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_by_entity_id_in_and_entity_type(
                        &entity_id_in,
                        &entity_type,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    fn roll_window<'py>(
        &self,
        py: Python<'py>,
        entity_type: String,
        entity_id: String,
        duration: String,
        window_start: chrono::DateTime<chrono::Utc>,
        now: chrono::DateTime<chrono::Utc>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .roll_window(&entity_type, &entity_id, &duration, window_start, now)
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
}
