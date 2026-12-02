//! A model's spellings, as `get_potential_model_names`, the `get_model_info` order and the
//! `runtime_model_cost_registrations` helpers read them

use litellm_model_catalog::{MODEL_INFO_ORDER, REGISTRATION_KEYS, Spelling, Spellings, Through};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::host;

/// The `PotentialModelNamesAndCustomLLMProvider` field each spelling fills
const POTENTIAL_MODEL_NAMES: [(&str, Spelling); 6] = [
    ("split_model", Spelling::Split),
    ("combined_model_name", Spelling::Combined),
    (
        "region_free_combined_model_name",
        Spelling::RegionFreeCombined,
    ),
    ("stripped_model_name", Spelling::Stripped),
    ("combined_stripped_model_name", Spelling::CombinedStripped),
    ("provider_prefixed_model_name", Spelling::ProviderPrefixed),
];

fn read(
    py: Python<'_>,
    model: &str,
    custom_llm_provider: Option<&str>,
) -> PyResult<(Spellings, Option<String>)> {
    Spellings::read(model, custom_llm_provider, |model| {
        host::inferred_provider(py, model)
    })
}

/// `get_potential_model_names(model, custom_llm_provider)`
#[pyfunction]
#[pyo3(signature = (model, custom_llm_provider = None))]
pub(crate) fn potential_model_names<'py>(
    py: Python<'py>,
    model: &str,
    custom_llm_provider: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let (spellings, provider) = read(py, model, custom_llm_provider)?;
    let names = PyDict::new(py);
    for (field, spelling) in POTENTIAL_MODEL_NAMES {
        names.set_item(field, spellings.spelling(spelling))?;
    }
    names.set_item("custom_llm_provider", provider)?;
    Ok(names)
}

/// The names `get_model_info` checks against the cost map keys for `model`, in its order, each once
#[pyfunction]
#[pyo3(signature = (model, custom_llm_provider = None))]
pub(crate) fn model_info_names<'py>(
    py: Python<'py>,
    model: &str,
    custom_llm_provider: Option<&str>,
) -> PyResult<Bound<'py, PyTuple>> {
    let (spellings, _) = read(py, model, custom_llm_provider)?;
    PyTuple::new(py, spellings.in_order(&MODEL_INFO_ORDER))
}

/// The keys `runtime_model_cost_registrations` reads `register_model` prices from, in its order, each once
#[pyfunction]
pub(crate) fn model_registration_keys<'py>(
    py: Python<'py>,
    model: &str,
    custom_llm_provider: &str,
) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(
        py,
        Spellings::of(model, Through::Named(custom_llm_provider)).in_order(&REGISTRATION_KEYS),
    )
}
