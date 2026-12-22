use std::sync::{Arc, Mutex, PoisonError};

use litellm_host_python::json_from_py;
use litellm_model_catalog::Catalog;
use pyo3::{exceptions::PyValueError, prelude::*};

pub(crate) const MODEL_CAPABILITIES_MODULE: &str = "litellm.rust_bridge.host.model_capabilities";

type Version = (usize, usize, u64);

static LIVE: Mutex<Option<(Version, Arc<Catalog>)>> = Mutex::new(None);

/// The live model map, parsed again only when Python has changed it.
pub(crate) fn live_catalog(py: Python<'_>) -> PyResult<Arc<Catalog>> {
    let known = LIVE.lock().unwrap_or_else(PoisonError::into_inner).clone();
    let (version, document): (Version, Option<Bound<'_, PyAny>>) = py
        .import(MODEL_CAPABILITIES_MODULE)?
        .getattr("model_cost_document")?
        .call1((known.as_ref().map(|(version, _)| *version),))?
        .extract()?;
    let Some(document) = document else {
        return known
            .map(|(_, catalog)| catalog)
            .ok_or_else(|| PyValueError::new_err("the model map came back without a document"));
    };
    let body = serde_json::to_vec(&json_from_py(&document)?)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let catalog = Arc::new(
        py.detach(|| Catalog::parse(&body))
            .map_err(|error| PyValueError::new_err(error.to_string()))?
            .value,
    );
    *LIVE.lock().unwrap_or_else(PoisonError::into_inner) = Some((version, Arc::clone(&catalog)));
    Ok(catalog)
}
