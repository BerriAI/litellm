//! A `register_model` write over the published table and the registration kept for a key, through model-catalog's
//! merge rule with Python's own values

use std::collections::BTreeSet;

use indexmap::IndexMap;
use litellm_model_catalog::{Current, HostValue, WriteSource};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt};

use super::published::{Field, dict};

/// The Python values a write builds
pub(super) struct PyValues<'py>(pub(super) Python<'py>);

impl<'py> WriteSource<Field<'py>> for PyValues<'py> {
    fn new_none(&self) -> Field<'py> {
        Field(self.0.None().into_bound(self.0))
    }

    fn new_int(&self, number: i64) -> Field<'py> {
        Field(PyInt::new(self.0, number).into_any())
    }

    fn new_float(&self, number: f64) -> Field<'py> {
        Field(PyFloat::new(self.0, number).into_any())
    }

    fn new_map(&self, fields: IndexMap<String, Field<'py>>) -> Field<'py> {
        dict(self.0, fields).map_or_else(|_| self.new_none(), |fields| Field(fields.into_any()))
    }
}

/// A row as a write reads it: its fields, the fields registrations wrote to it and the names that share it, as
/// `AliasedCostEntry` holds them and a plain dict holds none of the last two
pub(super) struct Row<'py> {
    pub(super) fields: IndexMap<String, Field<'py>>,
    pub(super) registered_fields: BTreeSet<String>,
    pub(super) names: Vec<String>,
}

impl<'py> Row<'py> {
    pub(super) fn read(row: &Bound<'py, PyAny>) -> Self {
        let py = row.py();
        let attribute = |name| row.getattr(name).ok();
        Self {
            fields: Field(row.clone()).as_map().unwrap_or_default(),
            registered_fields: attribute(intern!(py, "registered_fields"))
                .and_then(|fields| fields.extract().ok())
                .unwrap_or_default(),
            names: attribute(intern!(py, "names"))
                .and_then(|names| names.extract().ok())
                .unwrap_or_default(),
        }
    }

    pub(super) fn current(&self) -> Current<'_, Field<'py>> {
        Current {
            fields: &self.fields,
            registered_fields: &self.registered_fields,
        }
    }
}

/// The registration kept for a key: `registration` merged into the one kept before it
pub(super) fn kept<'py>(
    previous: Option<&Bound<'py, PyDict>>,
    registration: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let py = registration.py();
    let previous = previous.and_then(|previous| Field(previous.clone().into_any()).as_map());
    let registration = Field(registration.clone()).as_map().unwrap_or_default();
    dict(
        py,
        litellm_model_catalog::kept_registration(previous.as_ref(), &registration, &PyValues(py)),
    )
}
