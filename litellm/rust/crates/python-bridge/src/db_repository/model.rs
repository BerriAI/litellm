use std::sync::Arc;

use litellm_repositories::ModelRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustModelRepository(Arc<ModelRepository>);

#[pymethods]
impl RustModelRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ModelRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (*, use_writer=false))]
    fn records_with_team<'py>(
        &self,
        py: Python<'py>,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .records_with_team(super::side(use_writer))
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }

    #[pyo3(signature = (id_value, model_aliases))]
    fn update_model_aliases_by_id<'py>(
        &self,
        py: Python<'py>,
        id_value: i32,
        model_aliases: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let model_aliases = model_aliases
            .map(|s| super::json_document("model_aliases", s))
            .transpose()?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .update_model_aliases_by_id(id_value, model_aliases.as_deref())
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
}
