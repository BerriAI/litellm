//! Calls into `litellm.rust_bridge.host.model_cost`

use litellm_model_catalog::{InferredProvider, KnownNames};
use pyo3::call::PyCallArgs;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::snapshot::Generation;

pub(crate) const MODULE: &str = "litellm.rust_bridge.host.model_cost";

/// Where a registration lands in the published table and the row it starts from
#[derive(FromPyObject)]
pub(crate) struct Landing<'py> {
    #[pyo3(attribute)]
    pub(crate) key: String,
    #[pyo3(attribute)]
    pub(crate) base: Bound<'py, PyAny>,
    #[pyo3(attribute)]
    pub(crate) matched_builtin: bool,
}

fn call<'py>(
    py: Python<'py>,
    name: &str,
    args: impl PyCallArgs<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    py.import(MODULE)?.getattr(name)?.call1(args)
}

/// The row object every name in `names` shares, the owner first
pub(crate) fn build_entry<'py>(
    fields: Bound<'py, PyAny>,
    names: &[String],
) -> PyResult<Bound<'py, PyAny>> {
    let py = fields.py();
    call(py, "entry", (fields, PyTuple::new(py, names)?))
}

/// Where `registration` lands in `rows`, `None` when `rows` is no longer the published table. `rows` of `None` is the
/// published table
pub(crate) fn resolve<'py>(
    rows: Option<&Bound<'py, PyDict>>,
    key: &str,
    registration: &Bound<'py, PyAny>,
    custom_llm_provider: Option<&str>,
) -> PyResult<Option<Landing<'py>>> {
    call(
        registration.py(),
        "resolve",
        (rows, key, registration, custom_llm_provider),
    )?
    .extract()
}

/// The row `registration` writes over `current`
pub(crate) fn merge_registration<'py>(
    current: Option<&Bound<'py, PyAny>>,
    landing: &Landing<'py>,
    registration: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    call(
        registration.py(),
        "merged",
        (current, &landing.base, registration),
    )
}

/// The registration kept for a key: `registration` merged into the one kept before it
pub(crate) fn merge_kept_registration<'py>(
    previous: Option<&Bound<'py, PyDict>>,
    registration: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    Ok(call(registration.py(), "kept", (previous, registration))?.cast_into::<PyDict>()?)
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
pub(crate) fn inputs(py: Python<'_>) -> PyResult<Bound<'_, super::ModelCostMap>> {
    Ok(call(py, "inputs", ())?.cast_into()?)
}

pub(crate) fn known_names(py: Python<'_>) -> PyResult<KnownNames> {
    let (providers, renamed_models) = call(py, "known_names", ())?.extract()?;
    Ok(KnownNames {
        providers,
        renamed_models,
    })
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
pub(crate) fn inferred_provider(py: Python<'_>, model: &str) -> PyResult<Option<InferredProvider>> {
    let inferred: Option<(String, String)> = call(py, "inferred_provider", (model,))?.extract()?;
    Ok(inferred.map(|(split_model, provider)| InferredProvider {
        split_model,
        provider,
    }))
}

/// The name `get_model_info` reads `model` as before it looks it up through `provider`
pub(crate) fn renamed_model(
    py: Python<'_>,
    model: &str,
    provider: Option<&str>,
) -> PyResult<String> {
    call(py, "renamed_model", (model, provider))?.extract()
}

pub(crate) fn find_published_table(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    Ok(call(py, "published", ())?.cast_into::<PyDict>()?)
}

/// Writes `written` into `rows`, the published table, through the host, which tracks the table's version
pub(crate) fn write(rows: &Bound<'_, PyDict>, written: &Bound<'_, PyDict>) -> PyResult<()> {
    call(rows.py(), "write", (rows, written)).map(drop)
}
