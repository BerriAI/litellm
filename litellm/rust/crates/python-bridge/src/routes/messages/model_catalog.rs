use litellm_llms::{
    anthropic::model_capabilities::{bedrock_model_capabilities, messages_route_capabilities},
    base_llm::messages::context::{BedrockCapabilities, MessagesModelCapabilities},
    vertex_ai::common_utils::supported_regions,
};
use pyo3::{
    prelude::*,
    types::{PyBool, PyMapping},
};

use crate::routes::model_catalog::live_catalog;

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
