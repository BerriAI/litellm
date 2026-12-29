use std::sync::{Arc, Mutex, PoisonError};

use litellm_host_python::json_from_py;
use litellm_llms::{
    anthropic::model_capabilities::{
        anthropic_model_capabilities, bedrock_model_capabilities, capability_row_names,
        messages_route_capabilities,
    },
    base_llm::messages::context::{BedrockCapabilities, MessagesModelCapabilities},
    vertex_ai::common_utils::supported_regions,
};
use litellm_model_catalog::Catalog;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBool, PyDict, PyMapping},
};

use super::host::MODEL_CAPABILITIES_MODULE;

type Version = (usize, usize, u64);

/// The catalog parsed from the live model map, with the rows it was parsed from. The rows stay referenced, so a row
/// replaced in the map never shares an address with the one the catalog read.
struct Live {
    version: Version,
    catalog: Arc<Catalog>,
    rows: Py<PyDict>,
}

static LIVE: Mutex<Option<Live>> = Mutex::new(None);

fn live_catalog(py: Python<'_>) -> PyResult<Arc<Catalog>> {
    live_catalog_reading(py, &[])
}

/// The live catalog, parsed again when a row under one of `names` was replaced without moving the map's version, as
/// `litellm.model_cost[name] = row` does.
fn live_catalog_reading(py: Python<'_>, names: &[String]) -> PyResult<Arc<Catalog>> {
    let rows = py
        .import("litellm")?
        .getattr("model_cost")?
        .cast_into::<PyDict>()?;
    let known = LIVE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .map(|live| {
            (
                live.version,
                Arc::clone(&live.catalog),
                live.rows.clone_ref(py),
            )
        });
    let current = match known {
        Some((version, catalog, read)) if holds_the_same(&rows, read.bind(py), names)? => {
            Some((version, catalog))
        }
        _ => None,
    };
    let snapshot = rows.copy()?;
    let (version, document): (Version, Option<Bound<'_, PyAny>>) = py
        .import(MODEL_CAPABILITIES_MODULE)?
        .getattr("model_cost_document")?
        .call1((current.as_ref().map(|(version, _)| *version),))?
        .extract()?;
    let Some(document) = document else {
        return current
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
    *LIVE.lock().unwrap_or_else(PoisonError::into_inner) = Some(Live {
        version,
        catalog: Arc::clone(&catalog),
        rows: snapshot.unbind(),
    });
    Ok(catalog)
}

fn holds_the_same(
    rows: &Bound<'_, PyDict>,
    read: &Bound<'_, PyDict>,
    names: &[String],
) -> PyResult<bool> {
    for name in names {
        let same = match (rows.get_item(name)?, read.get_item(name)?) {
            (Some(row), Some(read)) => row.is(&read),
            (row, read) => row.is_none() && read.is_none(),
        };
        if !same {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The live model map's `supported_regions` for a Claude on Vertex AI model.
pub(super) fn vertex_supported_regions(py: Python<'_>, model: &str) -> PyResult<Vec<String>> {
    Ok(supported_regions(&*live_catalog(py)?, model))
}

fn declared_flags<'py>(
    model_info: Option<Bound<'py, PyAny>>,
) -> impl Fn(&str) -> Option<bool> + use<'py> {
    let model_info = model_info.and_then(|info| info.cast_into::<PyMapping>().ok());
    move |name: &str| {
        model_info
            .as_ref()
            .and_then(|info| info.get_item(name).ok())
            .and_then(|value| value.cast_into::<PyBool>().ok())
            .map(|flag| flag.is_true())
    }
}

/// The deployment's own `model_info` verdict on taking `output_config` on a message.
pub(super) fn declared_per_turn_effort(model_info: Option<Bound<'_, PyAny>>) -> Option<bool> {
    declared_flags(model_info)("supports_per_turn_effort")
}

/// The deployment's `model_info.deferred_tools`, whatever its operator wrote there.
pub(super) fn declared_deferred_tools(
    model_info: Option<Bound<'_, PyAny>>,
) -> PyResult<Option<serde_json::Value>> {
    model_info
        .and_then(|info| info.cast_into::<PyMapping>().ok())
        .and_then(|info| info.get_item("deferred_tools").ok())
        .filter(|setting| !setting.is_none())
        .map(|setting| json_from_py(&setting))
        .transpose()
}

pub(super) fn bedrock_capabilities(
    py: Python<'_>,
    model: &str,
    base_model: Option<&str>,
    model_info: Option<Bound<'_, PyAny>>,
) -> PyResult<BedrockCapabilities> {
    Ok(bedrock_model_capabilities(
        &*live_catalog(py)?,
        model,
        base_model,
        &declared_flags(model_info),
    ))
}

/// The capabilities the live model map gives `model`, without what the deployment's `model_info` declares.
pub(super) fn mapped_capabilities(
    py: Python<'_>,
    model: &str,
    custom_llm_provider: Option<&str>,
) -> PyResult<MessagesModelCapabilities> {
    let names = capability_row_names(model, custom_llm_provider);
    Ok(anthropic_model_capabilities(
        &*live_catalog_reading(py, &names)?,
        model,
        custom_llm_provider,
        None,
        &|_| None,
    ))
}

/// The capabilities a route reads, all from the Rust catalog of the live model map.
pub(super) fn route_capabilities(
    py: Python<'_>,
    model: &str,
    custom_llm_provider: Option<&str>,
    model_info: Option<Bound<'_, PyAny>>,
) -> PyResult<MessagesModelCapabilities> {
    Ok(messages_route_capabilities(
        &*live_catalog(py)?,
        model,
        custom_llm_provider,
        None,
        &declared_flags(model_info),
    ))
}
