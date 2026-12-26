use std::sync::Arc;

use litellm_repositories::{ServiceDefinition, ServiceRepository};
use pyo3::{exceptions::PyValueError, prelude::*};
use serde_json::value::RawValue;

use super::{json, json_list};
use crate::db::{RustDatabase, map_error};

/// A service as Python describes it, its settings and key placements as JSON text.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct Definition {
    name: String,
    r#type: String,
    settings: String,
    source: String,
    auth: String,
    how_to_use: String,
    enabled: bool,
}

struct Parsed {
    definition: Definition,
    settings: Box<RawValue>,
    auth: Box<RawValue>,
}

impl Parsed {
    fn new(definition: Definition) -> PyResult<Self> {
        let raw = |text: &str| {
            RawValue::from_string(text.to_owned())
                .map_err(|error| PyValueError::new_err(format!("not JSON: {error}")))
        };
        Ok(Self {
            settings: raw(&definition.settings)?,
            auth: raw(&definition.auth)?,
            definition,
        })
    }

    fn as_definition(&self) -> ServiceDefinition<'_> {
        ServiceDefinition {
            name: &self.definition.name,
            r#type: &self.definition.r#type,
            settings: &self.settings,
            source: &self.definition.source,
            auth: &self.auth,
            how_to_use: &self.definition.how_to_use,
            enabled: self.definition.enabled,
        }
    }
}

/// The service repository. Services come back as JSON text.
#[pyclass(frozen)]
pub(crate) struct RustServiceRepository(Arc<ServiceRepository>);

#[pymethods]
impl RustServiceRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(ServiceRepository::new(
            database.repository_database()?,
        ))))
    }

    /// `False` when the name is taken.
    fn insert<'py>(
        &self,
        py: Python<'py>,
        service_id: String,
        service: Definition,
        created_by: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let service = Parsed::new(service)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .insert(&service_id, &service.as_definition(), created_by.as_deref())
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    /// `False` when no service has this name.
    fn update<'py>(
        &self,
        py: Python<'py>,
        service: Definition,
        updated_by: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let service = Parsed::new(service)?;
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository
                    .update(&service.as_definition(), updated_by.as_deref())
                    .await
                    .map_err(map_error)
            })?,
        )
    }

    /// `False` when no service had this name.
    fn delete<'py>(&self, py: Python<'py>, name: String) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                repository.delete(&name).await.map_err(map_error)
            })?,
        )
    }

    /// The services with these names, or every one when `names` is `None`.
    fn find<'py>(
        &self,
        py: Python<'py>,
        names: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                json_list(&repository.find(names.as_deref()).await.map_err(map_error)?)
            })?,
        )
    }

    /// What the teams this person is in are given.
    fn find_for_person<'py>(
        &self,
        py: Python<'py>,
        user_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                json(Some(
                    &repository
                        .find_for_person(&user_id)
                        .await
                        .map_err(map_error)?,
                ))
            })?,
        )
    }
}
