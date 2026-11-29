//! A deployment's shared backend rows over the published table, written and taken back through model-catalog's
//! placement rule

use indexmap::IndexMap;
use litellm_model_catalog::{Backend, Entry, SHARED_ONLY_WHEN_TRUE};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyMapping, PyString};

use super::published::{Field, Published, dict, fields};
use super::{NativeModelCostMap, host};

/// `entry[section]` when it is a mapping, the way `_entry_section` reads a router entry
fn section<'py>(
    entry: &Bound<'py, PyAny>,
    section: &str,
) -> PyResult<Option<Bound<'py, PyMapping>>> {
    let value = entry.call_method1("get", (section,))?;
    Ok(value.cast_into::<PyMapping>().ok())
}

/// A router entry as withdrawal reads it: its backend and only the flags a shared row takes back
fn entry<'py>(entry: &Bound<'py, PyAny>) -> PyResult<Entry<Field<'py>>> {
    let text = |params: &Bound<'py, PyMapping>, key: &str| -> Option<String> {
        params
            .get_item(key)
            .ok()
            .and_then(|value| value.cast::<PyString>().ok().map(|text| text.to_string()))
    };
    let backend = section(entry, "litellm_params")?.and_then(|params| {
        Some(Backend {
            model: text(&params, "model")?,
            custom_llm_provider: text(&params, "custom_llm_provider"),
        })
    });
    let model_info = match section(entry, "model_info")? {
        Some(model_info) => SHARED_ONLY_WHEN_TRUE
            .into_iter()
            .filter_map(|flag| Some((flag.to_owned(), Field(model_info.get_item(flag).ok()?))))
            .collect(),
        None => IndexMap::new(),
    };
    Ok(Entry {
        backend,
        model_info,
    })
}

pub(super) fn distinct_withdrawals<'py>(
    py: Python<'py>,
    written: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    let items: Vec<Bound<'py, PyAny>> = written.try_iter()?.collect::<PyResult<_>>()?;
    let read = items.iter().map(entry).collect::<PyResult<Vec<_>>>()?;
    PyList::new(
        py,
        litellm_model_catalog::distinct_withdrawals(&read)
            .into_iter()
            .map(|index| &items[index]),
    )
}

pub(super) fn withdrawal<'py>(
    map: &NativeModelCostMap,
    py: Python<'py>,
    removed: &Bound<'py, PyAny>,
    replacement: Option<&Bound<'py, PyAny>>,
    served: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let removed = entry(removed)?;
    let source = Published::new(map, host::published(py)?);
    let replacement = replacement.map(entry).transpose()?;
    let served = || served.try_iter()?.map(|item| entry(&item?)).collect();
    let restored =
        litellm_model_catalog::withdrawal(&removed, replacement.as_ref(), served, &source)?;
    let written = PyDict::new(py);
    for (key, fields) in restored {
        written.set_item(key, fields)?;
    }
    Ok(written)
}

pub(super) fn shared_registrations<'py>(
    map: &NativeModelCostMap,
    py: Python<'py>,
    model: &str,
    custom_llm_provider: Option<&str>,
    registered: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let source = Published::new(map, host::published(py)?);
    let fields = fields(registered.as_mapping())?;
    let placed =
        litellm_model_catalog::shared_registrations(model, custom_llm_provider, &fields, &source)?;
    let written = PyDict::new(py);
    for (key, fields) in placed {
        written.set_item(key, dict(py, fields)?)?;
    }
    Ok(written)
}
