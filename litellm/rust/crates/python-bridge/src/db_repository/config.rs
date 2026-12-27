use std::sync::Arc;

use litellm_repositories::ConfigRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustConfigRepository(Arc<ConfigRepository>);

#[pymethods]
impl RustConfigRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ConfigRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (param_name, *, use_writer=false))]
    fn record_by_param_name<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_by_param_name(&param_name, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn records<'py>(&self, py: Python<'py>, use_writer: bool) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (param_name, *, use_writer=false))]
    fn first_record_by_param_name<'py>(
        &self,
        py: Python<'py>,
        param_name: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_param_name(&param_name, super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }

    fn find_many<'py>(
        &self,
        py: Python<'py>,
        param_names: Vec<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let rows = repository
                    .find_many(&param_names)
                    .await
                    .map_err(map_error)?;
                Ok(rows
                    .into_iter()
                    .map(|row| {
                        (
                            row.param_name,
                            row.param_value.map(super::record_json),
                            row.reload_revision,
                        )
                    })
                    .collect::<Vec<_>>())
            })?,
        )
    }
}
