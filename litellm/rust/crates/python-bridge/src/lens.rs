use pyo3::prelude::*;
use serde_json::Value;

#[pyfunction]
pub fn lens_label(request: &Bound<'_, PyAny>) -> Option<(&'static str, u8)> {
    let request: Value = litellm_host_python::from_py(request).ok()?;
    litellm_lens::label(&request).map(|label| (label.task.into(), label.difficulty))
}
