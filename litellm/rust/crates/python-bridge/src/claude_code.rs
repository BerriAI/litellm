//! `litellm_claude::listing` for the proxy's `/v1/models` and its auth step, with the routes a
//! caller can reach given as any Python container of names.

use litellm_claude::listing::{self, Routes};
use pyo3::prelude::*;
use pyo3::types::PyString;

struct PythonRoutes<'a, 'py>(&'a Bound<'py, PyAny>);

impl Routes for PythonRoutes<'_, '_> {
    type Error = PyErr;

    fn owns(&self, name: &str) -> PyResult<bool> {
        self.0.contains(name)
    }
}

#[pyfunction]
pub(crate) fn claude_code_listed_id(
    name: &Bound<'_, PyString>,
    max_input_tokens: Option<f64>,
    routes: &Bound<'_, PyAny>,
) -> PyResult<String> {
    listing::convert_litellm_name_to_claude_code(
        &name.to_string_lossy(),
        max_input_tokens.map(|tokens| tokens as u64),
        &PythonRoutes(routes),
    )
}

#[pyfunction]
pub(crate) fn claude_code_read_back(
    id: &Bound<'_, PyString>,
    routes: &Bound<'_, PyAny>,
) -> PyResult<Option<String>> {
    listing::convert_claude_code_name_to_litellm(&id.to_string_lossy(), &PythonRoutes(routes))
}

#[pyfunction]
pub(crate) fn claude_code_looks_listed(id: &Bound<'_, PyString>) -> bool {
    listing::looks_listed(&id.to_string_lossy())
}

#[pyfunction]
pub(crate) fn claude_code_picker_accepts(name: &Bound<'_, PyString>) -> bool {
    listing::picker_accepts(&name.to_string_lossy())
}
