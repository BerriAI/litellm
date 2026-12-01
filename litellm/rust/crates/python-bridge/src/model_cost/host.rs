//! Calls into `litellm.rust_bridge.host.model_cost`

use std::collections::HashSet;

use litellm_model_catalog::KnownNames;
use pyo3::call::PyCallArgs;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::snapshot::Generation;

pub(crate) const MODULE: &str = "litellm.rust_bridge.host.model_cost";

fn call<'py>(
    py: Python<'py>,
    name: &str,
    args: impl PyCallArgs<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    py.import(MODULE)?.getattr(name)?.call1(args)
}

/// The row object every name in `names` shares, the owner first
pub(crate) fn entry<'py>(
    fields: Bound<'py, PyAny>,
    names: &[String],
) -> PyResult<Bound<'py, PyAny>> {
    entry_with(fields, names, &std::collections::BTreeSet::new())
}

/// The row object every name in `names` shares, with the fields registrations wrote to it
pub(crate) fn entry_with<'py>(
    fields: Bound<'py, PyAny>,
    names: &[String],
    registered_fields: &std::collections::BTreeSet<String>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = fields.py();
    let registered = pyo3::types::PyFrozenSet::new(py, registered_fields)?;
    call(py, "entry", (fields, PyTuple::new(py, names)?, registered))
}

/// The published table, the generation a pricing snapshot of it is keyed on, and the Python-held state it reads
pub(crate) fn generation(py: Python<'_>) -> PyResult<GenerationRead<'_>> {
    let (rows, version, configs): (
        Bound<'_, PyDict>,
        (usize, usize, u64, u64),
        Bound<'_, PyTuple>,
    ) = call(py, "generation", ())?.extract()?;
    let (table, size, writes, rules) = version;
    let (discounts, margins, rule_list) = configs.extract()?;
    Ok(GenerationRead {
        rows,
        generation: Generation {
            table,
            size,
            writes,
            rules,
        },
        discounts,
        margins,
        rules: rule_list,
    })
}

/// The table, its generation, `cost_discount_config`, `cost_margin_config` and the `fallback_generalizations` rules
pub(crate) struct GenerationRead<'py> {
    pub(crate) rows: Bound<'py, PyDict>,
    pub(crate) generation: Generation,
    pub(crate) discounts: Bound<'py, PyAny>,
    pub(crate) margins: Bound<'py, PyAny>,
    pub(crate) rules: Bound<'py, PyAny>,
}

/// The cost map behind `litellm.model_cost`
pub(crate) fn inputs(py: Python<'_>) -> PyResult<Bound<'_, super::NativeModelCostMap>> {
    Ok(call(py, "inputs", ())?.cast_into()?)
}

pub(crate) fn known_names(py: Python<'_>) -> PyResult<KnownNames> {
    let (providers, renamed_models) = call(py, "known_names", ())?.extract()?;
    Ok(KnownNames {
        providers,
        renamed_models,
    })
}

/// `provider`'s own cost map key for `model`, `None` for a provider without one
pub(crate) fn provider_cost_key(
    py: Python<'_>,
    model: &str,
    provider: &str,
) -> PyResult<Option<String>> {
    call(py, "provider_cost_key", (model, provider))?.extract()
}

/// `match_capability_generalizations(name)`
pub(crate) fn capability_fields<'py>(
    py: Python<'py>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let fields = call(py, "capability_fields", (name,))?;
    Ok((!fields.is_none()).then_some(fields))
}

/// `match_fill_missing_generalizations(key, provider)`
pub(crate) fn filling_fields<'py>(
    py: Python<'py>,
    key: &str,
    provider: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let fields = call(py, "filling_fields", (key, provider))?;
    Ok((!fields.is_none()).then_some(fields))
}

/// `get_llm_provider(model)` as the split model and provider, `None` when it raises
pub(crate) fn inferred_provider(py: Python<'_>, model: &str) -> PyResult<Option<(String, String)>> {
    call(py, "inferred_provider", (model,))?.extract()
}

/// The model an Azure deployment name stands for, `None` for any other name
pub(crate) fn azure_model(py: Python<'_>, model: &str) -> PyResult<Option<String>> {
    call(py, "azure_model", (model,))?.extract()
}

/// The Vertex model names the lookup reads a bare one as
pub(crate) struct VertexModels {
    pub(crate) llama3: HashSet<String>,
    pub(crate) mistral: HashSet<String>,
    pub(crate) ai21: HashSet<String>,
}

pub(crate) fn vertex_models(py: Python<'_>) -> PyResult<VertexModels> {
    let (llama3, mistral, ai21) = call(py, "vertex_models", ())?.extract()?;
    Ok(VertexModels {
        llama3,
        mistral,
        ai21,
    })
}

pub(crate) fn published(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    Ok(call(py, "published", ())?.cast_into::<PyDict>()?)
}

/// Writes `written` into `rows`, the published table, through the host, which tracks the table's version
pub(crate) fn write(rows: &Bound<'_, PyDict>, written: &Bound<'_, PyDict>) -> PyResult<()> {
    call(rows.py(), "write", (rows, written)).map(drop)
}

/// `register_model(rows, persist_across_reloads=False)`, naming `model` in the missing cache price warning, landing
/// each row only on one of `custom_llm_provider`'s, and adding the keys to the provider model sets when
/// `add_to_provider_model_sets`
pub(crate) fn register_model(
    rows: &Bound<'_, PyDict>,
    model: Option<&str>,
    custom_llm_provider: Option<&str>,
    add_to_provider_model_sets: bool,
) -> PyResult<()> {
    call(
        rows.py(),
        "register_model",
        (rows, model, custom_llm_provider, add_to_provider_model_sets),
    )
    .map(drop)
}

/// `get_model_info(model, custom_llm_provider=provider)`: the key, fields and whether a capability rule answered,
/// `None` when it raises
pub(crate) fn backend_model_info<'py>(
    py: Python<'py>,
    model: &str,
    provider: Option<&str>,
) -> PyResult<Option<(String, Bound<'py, PyAny>, bool)>> {
    call(py, "backend_model_info", (model, provider))?.extract()
}

pub(crate) fn unpriced_bedrock_arn(py: Python<'_>, model: &str) -> PyResult<bool> {
    call(py, "unpriced_bedrock_arn", (model,))?.extract()
}

pub(crate) fn contains_bedrock_arn(py: Python<'_>, model: &str) -> PyResult<bool> {
    call(py, "contains_bedrock_arn", (model,))?.extract()
}

/// `cost_map_key_declared_prices(key)`
pub(crate) fn declared_prices<'py>(py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    call(py, "declared_prices", (key,))
}

/// `bedrock_profile_pricing(profile_key, overrides)`
pub(crate) fn profile_pricing<'py>(
    py: Python<'py>,
    profile_key: &str,
    overrides: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    call(py, "profile_pricing", (profile_key, overrides))
}

/// `ptu_terms(model_info) is not None and is_ptu_cost_attribution_enabled()`
pub(crate) fn attributes_ptu_cost(
    py: Python<'_>,
    model_info: &Bound<'_, PyDict>,
) -> PyResult<bool> {
    call(py, "attributes_ptu_cost", (model_info,))?.extract()
}
